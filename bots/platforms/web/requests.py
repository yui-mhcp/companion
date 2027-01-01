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
    `WebRequests` : what the clients of a `WebPlatform` send (the frames of `protocol`), checked and given to the `Bot`.
"""

import logging

from ...core.audio import pcm_to_array
from ...core.commands import command_name
from ...core.events import ERROR, UNAUTHORIZED, UNSUPPORTED_MODALITY, ExchangeStatus
from ...core.exchange import ExchangeError
from ...core.message import channel_key
from . import protocol

logger = logging.getLogger(__name__)

# the control actions served by a regular command (its permissions included)
CONTROL_COMMANDS    = {
    protocol.NEW_SESSION    : 'new',
    protocol.SHUTDOWN   : 'shutdown'
}
# the requests whose effect shows in the events (the state of the models, a notice) : only their failure is answered
SILENT_REQUESTS = (protocol.Control, protocol.Command)

class WebRequests:
    """
        The frames of a session are handled in the order of the socket (`handle`) :
            - an **input** becomes an exchange (`Bot.open_exchange`), an **abort** ends one ;
            - a **request** (every other message, with a `ref`) is answered to its session only, by a `reply` or an
              `error` : its handler `(session, request)` returns the data of the reply, or raises. It runs in the
              background, an `upload` excepted : the `input` following it may reference it.
    """
    def __init__(self, platform):
        self.platform   = platform

        self._inputs    = {
            protocol.Input  : self._input,
            protocol.Abort  : self._abort
        }
        self._requests  = {
            protocol.Upload : self._upload,
            protocol.Control    : self._control,
            protocol.Command    : self._command,
            protocol.Admin  : self._admin,
            protocol.Room   : self._room,
            protocol.Memory : self._memory,
            protocol.Inner  : self._inner,
            protocol.Accounts   : self._accounts
        }

    @property
    def bot(self):
        return self.platform.bot

    async def handle(self, session, frame):
        """ Handle a raw client frame. A session whose token is no longer accepted is closed instead """
        if not self.platform.sessions.is_valid(session):
            await self.platform.sessions.revoke(session)
            return
        try:
            message = protocol.decode(frame)
        except protocol.ProtocolError as e:
            logger.info('Rejected a frame of session {} : {}'.format(session.id, e))
            if e.exchange_id is not None:
                # a refused input is a failed exchange for every device of the channel : its client stops re-sending it
                await self.bot.emit(self.platform.to_message(session), ExchangeStatus(
                    exchange_id = e.exchange_id, status = ERROR, error_code = e.code
                ))
            else:
                session.send(protocol.error_message(e.code, e.detail))
            return

        if isinstance(message, protocol.Upload):
            await self._answer(session, message)
        elif type(message) in self._requests:
            self.bot.schedule(self._answer(session, message))
        else:
            try:
                await self._inputs[type(message)](session, message)
            except Exception as e:
                # a failing message never closes the socket (and the session)
                logger.error('Failed to handle {} : {}'.format(message, e), exc_info = e)
                session.send(protocol.error_message(protocol.INTERNAL, str(e)))

    async def abort_orphans(self, session):
        """ Abort the exchanges of the closed `session` whose output nobody else receives (`origin_bound`) """
        if not self.platform.origin_bound: return
        await self.bot.exchanges.abort_all(
            self.platform.origin_bound, where = lambda exchange: exchange.origin.context is session
        )

    """ The exchanges """

    async def _input(self, session, message):
        is_binary = message.modality in protocol.BINARY_MODALITIES
        try:
            origin = self.platform.to_message(session, message.text, channel = message.channel, inner = message.inner)
            if not origin.is_dm and is_binary: raise ExchangeError(UNSUPPORTED_MODALITY, 'A room takes text only')
            self._check_open(origin)
        except ExchangeError as e:
            # told to the session only : the members of a room never see an input that was not opened
            logger.info('Input of session {} refused : {}'.format(session.id, e))
            status = ExchangeStatus(
                exchange_id = message.exchange_id, status = ERROR, modality = message.modality, error_code = e.code
            ).to_dict()
            if message.channel is not None: status['channel'] = message.channel
            if message.inner is not None: status['inner'] = message.inner
            session.send(status)
            return

        if is_binary:
            data = {'audio' : pcm_to_array(message.payload, message.dtype), 'rate' : message.rate}
        else:
            data = {'text' : message.text}

        exchange = await self.bot.open_exchange(
            origin, message.modality,
            exchange_id = message.exchange_id,
            data    = data,
            attachments = message.attachments,
            speech  = not origin.is_dm or origin.inner is not None
        )
        if exchange is not None: self.bot.schedule(self.bot.run_exchange(exchange))

    async def _abort(self, session, message):
        """ Abort an exchange of a channel of `session` (its running one by default) : in a room, one of its user —
            any of them for an admin """
        # a room its account just left : nothing to abort anymore
        if self.platform.channel_id(session, message.channel) is None: return

        origin   = self.platform.to_message(session, channel = message.channel, inner = message.inner)
        exchange = self.bot.exchanges.get(channel_key(origin), message.exchange_id)
        if exchange is None: return
        if not origin.is_dm and str(exchange.user_id) != str(session.user_id) and not session.is_admin:
            logger.info('Session {} may not abort the exchange {} of {}'.format(session.id, exchange.id, exchange.user_id))
            session.send(protocol.error_message(UNAUTHORIZED, 'Not your exchange'))
            return
        await self.bot.exchanges.abort(channel_key(origin), exchange.id)

    """ The requests """

    async def _answer(self, session, request):
        """ Run `request` : its result answered to `session`, or its failure, with its `ref` """
        name = type(request).__name__
        try:
            data = await self._requests[type(request)](session, request)
        except ExchangeError as e:
            logger.info('{} of session {} refused : {}'.format(name, session.id, e))
            session.send(protocol.error_message(e.code, e.detail, request.ref))
        except Exception as e:
            # the client waits for the answer of its `ref` : a failure is one too
            logger.error('{} of session {} failed'.format(name, session.id), exc_info = e)
            session.send(protocol.error_message(getattr(e, 'code', None) or protocol.INTERNAL, None, request.ref))
        else:
            if not isinstance(request, SILENT_REQUESTS): session.send(protocol.reply_message(request.ref, data))

    async def _upload(self, session, upload):
        origin = self._origin(session, upload)
        self.bot.admit(origin)
        self._check_open(origin)
        await self.bot.save_upload(origin, upload.id, upload.payload, upload.extension, name = upload.name)
        return {'id' : upload.id}

    async def _control(self, session, control):
        origin = self._origin(session, control)
        self.bot.admit(origin)
        if control.action in CONTROL_COMMANDS:
            command = CONTROL_COMMANDS[control.action]
            if command not in self.bot.commands:
                raise ExchangeError(protocol.UNSUPPORTED, 'No `{}` command'.format(command))
            # refused with a code (never the text of a notice) : the client reacts to it. A new session of a room is
            # an admin's
            if not self.bot.may_run(origin, self.bot.commands[command]) or (
                not origin.is_dm and not self.bot.is_admin(origin)
            ):
                raise ExchangeError(UNAUTHORIZED, 'Not allowed to `{}`'.format(command))
            await self.bot.execute_command(origin, command)
            return

        resources = self.bot.resources
        if resources is None: raise ExchangeError(protocol.UNSUPPORTED, 'No resource manager')
        if control.action == protocol.LOAD:
            await resources.ensure(control.profile, origin)
        else:
            await resources.release(control.profile, origin)

    async def _command(self, session, message):
        # never a free text : it would escape the lock of a room
        if command_name(message.text) is None:
            raise ExchangeError(protocol.INVALID_MESSAGE, 'A `command` is a command (`/name ...`)')
        await self.bot.handle_message(self._origin(session, message, message.text))

    async def _admin(self, session, admin):
        """ An action of the administration of the memory (`Bot.memory_admin`, which checks the admin) """
        return await self.bot.memory_admin(
            self._origin(session, admin), admin.action, conv = admin.conv, key = admin.key, reason = admin.reason,
            limit = admin.limit, layer = admin.layer, card = admin.card, line = admin.line
        )

    async def _accounts(self, session, message):
        """ The people an account of the app may be created for (`persons`) """
        accounts = self.platform.accounts_registry
        if accounts is None: raise ExchangeError(protocol.UNSUPPORTED, 'No accounts on this platform')
        self._check_admin(session, message)
        return {'persons' : accounts.persons()}

    async def _memory(self, session, message):
        return await self.bot.room_memory(self._origin(session, message))

    async def _inner(self, session, message):
        return await self.bot.inner_action(
            self._origin(session, message), message.action, reason = message.reason, edits = message.edits,
            reviewed = message.reviewed
        )

    async def _room(self, session, message):
        """ An action of the administration of the rooms """
        rooms = self.platform.rooms
        if rooms is None: raise ExchangeError(protocol.UNSUPPORTED, 'No room on this platform')
        origin = self._check_admin(session, message)

        run = {
            protocol.CREATE : lambda: rooms.create(session.user_id, message.name, message.members, message.description),
            protocol.UPDATE : lambda: rooms.update(message.room, name = message.name, description = message.description),
            protocol.INVITE : lambda: rooms.invite(message.room, message.members),
            protocol.REMOVE : lambda: rooms.remove(message.room, message.members),
            protocol.UNLOCK : lambda: rooms.unlock(message.room, origin),
            protocol.LOCK   : lambda: rooms.lock(message.room, origin),
            protocol.DELETE : lambda: rooms.delete(message.room, origin)
        }[message.action]
        return {'room' : (await run()).id}

    """ Helpers """

    def _origin(self, session, request, text = ''):
        """ The message of `request`, in the channel and the inner conversation it names """
        return self.platform.to_message(
            session, text,
            data    = {'ref' : request.ref},
            channel = getattr(request, 'channel', None),
            inner   = getattr(request, 'inner', None)
        )

    def _check_admin(self, session, request):
        """ The message of `request`, an `ExchangeError` (`unauthorized`) when its author is not an admin """
        origin = self._origin(session, request)
        if not self.bot.is_admin(origin):
            raise ExchangeError(UNAUTHORIZED, 'A `{}` is reserved to the admins'.format(type(request).__name__.lower()))
        return origin

    def _check_open(self, origin):
        """ An `ExchangeError` when the channel of `origin` takes no input (a locked room) """
        code = self.platform.input_refusal(origin)
        if code is not None: raise ExchangeError(code, 'The room {} is {}'.format(origin.channel_id, code))
