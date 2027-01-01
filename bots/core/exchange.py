# Copyright (C) 2025-now yui-mhcp project author. All rights reserved.
# Licenced under the Affero GPL v3 Licence (the "Licence").
# you may not use this file except in compliance with the License.
# See the "LICENCE" file at the root of the directory for the licence information.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
    An exchange : one input of a user (a typed message, a push-to-talk utterance, a sentence
    detected in a call) and the response of the bot to it.

    The `ExchangeRegistry` owns the lifecycle shared by every conversational mode, so that a
    mode only implements *what* it does with an input :
        - the **concurrency policy** of a channel (by `channel_key` : an inner conversation of a channel has its
          own exchanges) : a superseding input (voice by default)
          aborts the running exchange of its channel and the pending superseding ones — a new
          utterance always wins over what was still being generated or spoken — while the other
          inputs (text) wait for their turn on the lock of their conversation (`Bot.conversation_lock`), like in a messaging app ;
        - the **statuses** : `queued` (held by its bot, or waiting for the lock) → `running` → exactly **one** final
          status (`done` / `aborted` / `superseded` / `error`, or `heard` for an input heard without
          answer, never run), whatever happens in the handler ;
        - the **abort** : explicit (`abort`) or by supersession, emitted at once (a client
          flushes its playback queue on it) and propagated to the callbacks the mode registered
          (e.g. the per-request abort of a LLM generation) ;
        - the **snapshot** of a channel : the open exchanges and the last closed ones, with the
          last state of their messages, which resynchronizes a reconnecting client. A closed id
          is remembered : an input re-sent with it (after a lost connection) is answered with
          the final status of its exchange instead of being run twice. A new conversation
          session (`new_session`) is a boundary : the exchanges closed before it leave the
          snapshot (the thread starts again from a blank page), but their ids are still known.
"""

import re
import time
import uuid
import asyncio
import logging
import collections

from .events import (
    QUEUED, RUNNING, DONE, ABORTED, SUPERSEDED, ERROR, HEARD, FINAL_STATUSES, USER, VOICE,
    INTERNAL_ERROR, INVALID_EXCHANGE, DUPLICATE_EXCHANGE, ExchangeStatus, MessageEvent
)
from .message import GROUP_KIND, channel_key, conversation_kind

logger = logging.getLogger(__name__)

EXCHANGE_ID_RE  = re.compile(r'^[A-Za-z0-9_.:-]{1,64}$')

# how many closed exchanges a channel remembers (snapshot + re-sent inputs)
DEFAULT_RECENT  = 16

# the data of an exchange resuming its conversation after an inner conversation (`{'result' : …}`) : it has no input
RESUME  = 'resume'
# the data naming the inner conversation a resumption follows (its name)
RESUME_INNER    = 'resume_inner'
# the data of an exchange whose turn answers the inputs held before it as well (`[{text, files}]`, in order) : e.g. the
# messages of a conversation that waited for its inner conversation, answered once (see `Exchange.turn_text`)
MERGED  = 'merged'

class ExchangeError(Exception):
    """ A failure of an exchange that the user is told about, by its `code` """
    def __init__(self, code, detail = None):
        super().__init__(detail or code)
        self.code   = code
        self.detail = detail

class Exchange:
    """
        Arguments :
            - id    : the exchange id, also the trace id of everything it causes
            - origin    : the `Message` that started it (identity, channel, platform context)
            - modality  : how the user expressed the input (`text`, `voice`, ...)
            - data  : the content of the input (e.g. `text`, or `audio` + `rate`)
            - attachments   : the ids of the files attached to the input
            - files : the paths of these files, resolved by the bot when the exchange opens
    """
    def __init__(self, id, origin, modality, *, data = None, attachments = (), files = ()):
        self.id = id
        self.origin = origin
        self.modality   = modality
        self.data   = dict(data or {})
        self.attachments    = list(attachments)
        self.files  = list(files)

        self.created    = time.time()
        self.status = None
        self.error_code = None
        # the last state of each message of the exchange, by `(role, index)`
        self.messages   = {}
        # the views its calls showed, in order (`[{call_id, tool, display}]`, see `DisplayEvent`)
        self.displays   = []
        # the name of the inner conversation its turn opened (`None` : none)
        self.inner_opened   = None

        self._abort_callbacks   = []

    @property
    def channel_id(self):
        return self.origin.channel_id

    @property
    def channel_key(self):
        """ The key of its exchanges : its channel, or its inner conversation (see `message.channel_key`) """
        return channel_key(self.origin)

    @property
    def inner(self):
        return getattr(self.origin, 'inner', None)

    @property
    def user(self):
        return self.origin.user

    @property
    def user_id(self):
        return self.origin.user_id

    @property
    def text(self):
        return self.data.get('text', None)

    @property
    def turn_text(self):
        """ The text its turn answers : the texts of the inputs merged into it (`MERGED`), then its own """
        texts = [item.get('text', None) for item in self.data.get(MERGED, None) or ()] + [self.text]
        texts = [text.strip() for text in texts if text and text.strip()]
        return '\n\n'.join(texts) if texts else self.text

    @property
    def turn_files(self):
        """ The files of its turn : those of the inputs merged into it (`MERGED`), then its own """
        merged = [path for item in self.data.get(MERGED, None) or () for path in item.get('files', None) or ()]
        return list(dict.fromkeys(merged + list(self.files)))

    @property
    def inner_resumed(self):
        """ The name of the inner conversation its conversation resumes after (`None` : not a resumption) """
        return self.data.get(RESUME_INNER, None) if RESUME in self.data else None

    @property
    def attached_files(self):
        """ `[{id, name, kind}]` : the description of its uploads (see `DocumentManager.upload_info`) """
        from .document_manager import DocumentManager

        return [info for info in map(DocumentManager.upload_info, self.files) if info is not None]

    @property
    def is_final(self):
        return self.status in FINAL_STATUSES

    @property
    def aborted(self):
        """ Whether the exchange was aborted (explicitly or superseded) : a mode must unwind """
        return self.status in (ABORTED, SUPERSEDED)

    @property
    def is_valid(self):
        """ Whether the mode may keep working on this exchange (i.e. it is not over) """
        return not self.is_final

    def __repr__(self):
        return '<Exchange id={} modality={} user={} status={}>'.format(
            self.id, self.modality, self.user, self.status
        )

    def snapshot(self):
        """ The json-able state of the exchange : its status, the last state of its messages and what its
            calls showed """
        snapshot = {
            'exchange_id'   : self.id,
            'status'    : self.status,
            'modality'  : self.modality,
            'created'   : self.created,
            'messages'  : [message.to_dict() for message in self.ordered_messages()]
        }
        if self.error_code: snapshot['error_code'] = self.error_code
        if self.inner_opened: snapshot['opens'] = self.inner_opened
        if self.inner_resumed: snapshot['resumes'] = self.inner_resumed
        if self.displays: snapshot['displays'] = list(self.displays)
        return snapshot

    def user_message(self, text):
        """ The `MessageEvent` of its user : `text`, its attachments, its author in a room and in an inner conversation
            (an agent by its id) """
        authors = conversation_kind(self.origin) == GROUP_KIND or self.inner is not None
        author  = getattr(self.origin, 'agent', None) or self.user_id
        return MessageEvent(
            self.id, USER, text,
            final   = True,
            attachments = self.attachments or None,
            files   = self.attached_files or None,
            user    = self.user if authors else None,
            user_id = str(author) if authors and author is not None else None
        )

    def ordered_messages(self):
        """ The last state of the messages, in thread order : the user's, then the answers """
        return [
            self.messages[key] for key in sorted(self.messages, key = lambda k: (k[0] != USER, k[1]))
        ]

    def on_abort(self, callback):
        """
            Register `callback()`, called when the exchange is aborted (e.g. to abort the LLM
            request it started). Called right away if it already is
        """
        if self.aborted:
            _call(callback)
        else:
            self._abort_callbacks.append(callback)
        return callback

    def _abort(self, status):
        self.status = status
        callbacks, self._abort_callbacks = self._abort_callbacks, []
        for callback in callbacks: _call(callback)

class ExchangeRegistry:
    """
        The open exchanges of a bot, per channel (see the module docstring) : a `channel` argument is the key of the
        exchanges of a channel (`message.channel_key` : its id, or the key of one of its inner conversations)

        Arguments :
            - bot   : the `Bot` emitting the statuses
            - superseding   : the modalities whose input supersedes the running exchange
            - recent    : how many closed exchanges each channel remembers
    """
    def __init__(self, bot, *, superseding = (VOICE, ), recent = DEFAULT_RECENT):
        self.bot    = bot
        self.superseding    = tuple(superseding)

        self._open  = {}
        self._closed    = collections.defaultdict(lambda: collections.deque(maxlen = recent))
        # the time of the last new session of each channel (see `new_session`)
        self._session_start = {}
        # the futures of `wait_closed`
        self._waiters   = []

    def __len__(self):
        return sum(len(exchanges) for exchanges in self._open.values())

    def channels(self):
        """ The channels that had an exchange (open or recently closed) """
        return list(dict.fromkeys(list(self._open) + list(self._closed)))

    def get(self, channel, exchange_id = None):
        """ The open exchange `exchange_id` of `channel`, or its running one if `None` """
        for exchange in self._open.get(channel, ()):
            if exchange_id is None and exchange.status == RUNNING:
                return exchange
            elif exchange_id is not None and exchange.id == exchange_id:
                return exchange
        return None

    def recent(self, channel, exchange_id):
        """ The closed exchange `exchange_id` of `channel`, if it is still remembered """
        if exchange_id is None or channel not in self._closed: return None
        for exchange in self._closed[channel]:
            if exchange.id == exchange_id: return exchange
        return None

    def snapshot(self, channel, history = ()):
        """
            The snapshots of the recent then open exchanges of `channel`, oldest first. The
            exchanges closed before the last new session of the channel are left out

            Arguments :
                - channel   : the key of the channel (`message.channel_key`)
                - history   : older exchanges of the channel, already in the snapshot shape
                              (e.g. read from the persisted conversation) : merged in, unless
                              the registry knows them (its own state is the most recent one)
        """
        start   = self._session_start.get(channel, None)
        closed  = [
            ex for ex in self._closed.get(channel, ()) if start is None or ex.created >= start
        ]
        snapshots = [ex.snapshot() for ex in closed + list(self._open.get(channel, ()))]

        known = {snapshot['exchange_id'] for snapshot in snapshots}
        snapshots.extend(
            snapshot for snapshot in history
            if snapshot['exchange_id'] not in known
            and (start is None or (snapshot.get('created', None) or 0) >= start)
        )
        return sorted(snapshots, key = lambda snapshot: snapshot.get('created', None) or 0)

    def new_session(self, channel):
        """
            Mark the start of a new conversation session on `channel` : the exchanges closed
            so far leave its snapshot (they are still `recent`, so a re-sent input is not run
            twice). The open ones stay : their answer is still coming
        """
        self._session_start[channel] = time.time()

    def record(self, channel, event):
        """ Keep the last state of a `MessageEvent` in its (open) exchange, for the snapshots """
        exchange = self.get(channel, event.exchange_id) if event.exchange_id else None
        if exchange is not None: exchange.messages[event.key] = event
        return exchange

    def record_display(self, channel, event):
        """ Keep the view of a `DisplayEvent` in its (open) exchange, for the snapshots """
        exchange = self.get(channel, event.exchange_id) if event.exchange_id else None
        if exchange is not None:
            exchange.displays.append({'call_id' : event.call_id, 'tool' : event.tool, 'display' : event.display})
        return exchange

    async def open(self, origin, modality, *, exchange_id = None, ** kwargs):
        """
            Open a new exchange for `origin`'s channel, and apply the supersession policy
            **immediately** (not once the lock is acquired) : the exchanges it supersedes must
            unwind instead of finishing their answer first

            `exchange_id` is the id chosen by the client (so that it can match the events with
            its own input before any answer), or a new one if `None`
        """
        if exchange_id is None:
            exchange_id = uuid.uuid4().hex
        elif not isinstance(exchange_id, str) or not EXCHANGE_ID_RE.match(exchange_id):
            raise ExchangeError(INVALID_EXCHANGE, 'Invalid exchange id : {!r}'.format(exchange_id))
        elif self.get(channel_key(origin), exchange_id) is not None:
            raise ExchangeError(DUPLICATE_EXCHANGE, 'Exchange {} is already open'.format(exchange_id))

        superseded = []
        if modality in self.superseding:
            superseded = [
                ex for ex in self._open.get(channel_key(origin), ())
                if ex.status == RUNNING or ex.modality in self.superseding
            ]

        exchange = Exchange(exchange_id, origin, modality, ** kwargs)
        self._open.setdefault(exchange.channel_key, []).append(exchange)

        for previous in superseded: await self._finish(previous, SUPERSEDED)

        return exchange

    async def submit(self, exchange, handler, *, hold = None):
        """
            Run `await handler(exchange)` once the channel lock is acquired, and emit the
            statuses of the exchange (see the module docstring)

            `hold(exchange)` : what the exchange waits for **before** the lock (an awaitable, `None` : nothing), e.g.
            the end of the inner conversation its conversation is suspended on — whatever must run first in the
            conversation takes the lock meanwhile. It is asked again once the lock is acquired (the exchange before it
            may have suspended the conversation) : a held exchange leaves the lock, waits, then queues again. The
            exchange is `queued` while held, and an abort ends the wait

            Exceptions are turned into an `error` status : an `ExchangeError` with its own
            code, anything else as `internal` (and logged). A final status is always emitted,
            and the exchange is closed whatever happens
        """
        lock = self.bot.conversation_lock(exchange.origin)
        try:
            if exchange.is_final: return exchange

            waiter = hold(exchange) if hold is not None else None
            while True:
                if waiter is not None:
                    if exchange.status != QUEUED: await self._set_status(exchange, QUEUED)
                    await self._hold(exchange, waiter)
                    if exchange.is_final: return exchange

                if lock.locked() and exchange.status != QUEUED: await self._set_status(exchange, QUEUED)

                async with lock:
                    if exchange.is_final: return exchange
                    waiter = hold(exchange) if hold is not None else None
                    if waiter is None:
                        await self._set_status(exchange, RUNNING)
                        await handler(exchange)
                        break

            await self._finish(exchange, DONE)
        except ExchangeError as e:
            logger.info('Exchange {} failed : {}'.format(exchange.id, e))
            await self._finish(exchange, ERROR, e.code)
        except asyncio.CancelledError:
            await self._finish(exchange, ABORTED)
            raise
        except Exception as e:
            logger.error('Exchange {} failed : {}'.format(exchange.id, e), exc_info = e)
            await self._finish(exchange, ERROR, INTERNAL_ERROR)
        finally:
            self._close(exchange)

        return exchange

    async def _hold(self, exchange, waiter):
        """ Wait for `waiter` (an awaitable), until the exchange is aborted """
        aborted = asyncio.Event()
        exchange.on_abort(aborted.set)
        futures = [asyncio.ensure_future(waiter), asyncio.ensure_future(aborted.wait())]
        try:
            await asyncio.wait(futures, return_when = asyncio.FIRST_COMPLETED)
        finally:
            for future in futures:
                if not future.done(): future.cancel()
        # a failure of the hold is the failure of the exchange
        if futures[0].done() and not futures[0].cancelled() and futures[0].exception() is not None:
            raise futures[0].exception()

    async def close_heard(self, exchange):
        """ Close the open `exchange` without running it : an input heard without answer (final status `heard`) """
        try:
            await self._finish(exchange, HEARD)
        finally:
            self._close(exchange)
        return exchange

    async def abort(self, channel, exchange_id = None):
        """ Abort the exchange `exchange_id` (or the running one) of `channel`, if open """
        exchange = self.get(channel, exchange_id)
        if exchange is None: return None

        await self._finish(exchange, ABORTED)
        return exchange

    async def abort_all(self, modalities = None, *, where = None):
        """
            Abort every open exchange (of `modalities` if provided, matching `where(exchange)`
            if provided), e.g. to release models or when the client of an exchange is gone
        """
        aborted = []
        for exchanges in list(self._open.values()):
            for exchange in list(exchanges):
                if modalities is not None and exchange.modality not in modalities: continue
                if where is not None and not where(exchange): continue
                if await self._finish(exchange, ABORTED): aborted.append(exchange)
        return aborted

    async def wait_closed(self):
        """ Wait until no exchange is open """
        while self._open:
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
            await waiter

    async def _set_status(self, exchange, status, error_code = None):
        exchange.status, exchange.error_code = status, error_code
        await self.bot.emit(exchange.origin, ExchangeStatus(
            exchange_id = exchange.id,
            status  = status,
            modality    = exchange.modality,
            error_code  = error_code,
            resumes = exchange.inner_resumed
        ))

    async def _finish(self, exchange, status, error_code = None):
        """ Emit the final `status` of `exchange`, unless it already has one """
        if exchange.is_final: return False

        if status in (ABORTED, SUPERSEDED):
            logger.info('Exchange {} is {}'.format(exchange.id, status))
            exchange._abort(status)

        await self._set_status(exchange, status, error_code)
        return True

    def _close(self, exchange):
        key = exchange.channel_key
        exchanges = self._open.get(key, [])
        if exchange in exchanges:
            exchanges.remove(exchange)
            # the heavy content of the input is not kept (e.g. the audio of a push)
            exchange.data = {'text' : exchange.text} if exchange.text is not None else {}
            self._closed[key].append(exchange)
        if not exchanges: self._open.pop(key, None)
        if not self._open:
            waiters, self._waiters = self._waiters, []
            for waiter in waiters:
                if not waiter.done(): waiter.set_result(None)

def _call(callback):
    try:
        callback()
    except Exception as e:
        logger.error('An abort callback failed : {}'.format(e))
