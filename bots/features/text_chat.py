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

import time
import asyncio
import logging

from contextlib import aclosing

from ..core import Translation, command
from ..core.events import ASSISTANT, TEXT, WAITING, Activity, ChannelNotice, MessageEvent, Notice
from ..core.exchange import RESUME
from ..core.message import GROUP_KIND, channel_key, conversation_kind
from .conversation_mode import NO_ANSWER_DETAILS, ConversationMode, refusal_error
from .speech import SpeechRule, author_of

logger = logging.getLogger(__name__)

# the minimal delay between two updates of a streamed answer : each update carries the whole answer so far
DEFAULT_INTERVAL    = 0.1

# how long the result of a request without answer is awaited for its `error`
RESULT_TIMEOUT  = 5.

# the refusals a turn waits for (the agent in another conversation), at most `busy_wait` seconds
WAIT_CODES  = ('busy', 'handover')
# the refusal of a resumption whose conversation already resumed : nothing left to do
NOT_SUSPENDED   = 'not_suspended'
# the keys of the output of a turn answered without text : a call opening an inner conversation, the events of its
# inner conversation a turn ends on (e.g. the proposal of its delivery), a change of its state (e.g. a draft written), a
# resumption
ANSWERED_KEYS   = ('inner', 'inner_events', 'inner_changed', 'resumed')
BUSY_WAIT   = 3600.
BUSY_RETRY  = 60.

WAITING_MESSAGE = Translation(
    en  = "I am in another conversation : I will answer you as soon as I am free.",
    fr  = "Je suis dans une autre conversation : je te réponds dès que je suis libre."
)

# the reaction confirming a pause (see `TextChat.pause`), and the texts of a platform without reactions
PAUSE_EMOJI = '⏸️'
PAUSED_MESSAGE  = Translation(
    en  = '⏸️ {agent} will not answer until someone calls them (a mention, or a message starting with « {agent} »).',
    fr  = '⏸️ {agent} ne répondra plus avant qu\'on l\'appelle (une mention, ou un message qui commence par « {agent} »).'
)
PAUSE_IN_DM_MESSAGE = Translation(
    en  = 'The pause is for a room : in a direct message, {agent} answers every message.',
    fr  = 'La pause sert dans un salon : en message privé, {agent} répond à chaque message.'
)

class TextChat(ConversationMode):
    """
        The `text` modality : the message of the user (its text, its attachments), then the answer streamed as
        `message`s of the assistant (the cumulated text, at most one update per `interval`, `final` once a generation
        is over ; a new generation of the answer is a new `index`), the `Activity` of the turn while the answer waits,
        and the `Trace`s `llm_start`, `first_token`, `llm_end`.

        The free texts of a chat platform (`handle_text`) go through the decision of speech (`SpeechRule`) : a retained
        message opens an exchange, a message left in a room is heard (`LLMFeature.observe`) without answer. The inputs of
        a room of the web are exchanges decided by the bot with the same rule (the hooks `speech_decision` and
        `hear_message`). The files
        an author sent in the channel without answer, within `thread_window`, join its next exchange : read once per
        exchange, consumed only once it is answered.

        An exchange of an inner conversation (`Message.inner`) is a turn of it : its author is shown, the files pending
        in its channel are not its own. Its decision of speech is the one of its kind (`speech_kind` : a single person,
        the rule of a DM ; several speakers or an agent, the rule of a room), its state kept apart from its channel's.
        An exchange with the data `RESUME` is the **resumption** of its conversation after its inner conversation : no
        input, the answer of the agent continues the exchange of the call (see `LLMFeature.inner`). An exchange may
        answer the inputs held before it as well (`Exchange.turn_text` / `turn_files` : the messages merged into it while
        its conversation waited). A turn ending on the call that opens an inner conversation, or on an event of its inner
        conversation (the proposal of its delivery, its abandon), is answered, even without text.

        A turn refused because the agent is in another conversation (`WAIT_CODES`) waits : a `Notice` and the `Activity`
        `waiting`, then the turn asked again when the occupant becomes inactive (`ConversationBusy.until`), when the
        agent is released (`LLMFeature.wait_release`), else every `busy_retry` seconds, until `busy_wait`. The exchange
        keeps the lock of its conversation meanwhile. An abort ends the wait.

        Arguments :
            - models    : see `ConversationMode`
            - interval  : the minimal delay between two updates of an answer, in seconds
            - speech    : the kwargs of the `SpeechRule` (`names` default to the `agent` of the configuration of the LLM)
            - busy_wait / busy_retry    : see above (`0` / `None` : a busy turn is refused at once)
    """
    modalities  = (TEXT, )

    def __init__(self, *, models = None, interval = DEFAULT_INTERVAL, speech = None, busy_wait = BUSY_WAIT,
                 busy_retry = BUSY_RETRY):
        super().__init__(models = models)

        self.interval   = interval
        self.speech_options = dict(speech or {})
        self.busy_wait  = busy_wait
        self.busy_retry = busy_retry
        self._speech    = None
        self._waiting   = set()     # the conversations whose exchange waits for the agent

    @property
    def speech(self):
        """ The `SpeechRule` of the free texts, built at its first use (the name of the agent is the LLM's) """
        if self._speech is None:
            options = dict(self.speech_options)
            if 'names' not in options:
                agent = (getattr(self.llm, 'config', None) or {}).get('agent', None)
                options['names'] = [agent] if agent else []
            self._speech = SpeechRule(** options)
        return self._speech

    def speech_kind(self, message):
        """ The kind of the speech of `message` : the kind of its conversation, or of its inner conversation (a single
            person : `dm`, several speakers : a room, see `InnerConversations.speech_kind`) """
        inner = getattr(self.llm, 'inner', None) if getattr(message, 'inner', None) is not None else None
        return inner.speech_kind(message) if inner is not None else conversation_kind(message)

    def speech_decision(self, message):
        """ The rule retaining `message` (`SpeechRule.decide`), `None` : left — the `Bot.speech_decision` hook of the
            inputs of a room or of an inner conversation of a platform whose inputs are exchanges (the web) """
        return self.speech.decide(message, kind = self.speech_kind(message))

    async def hear_message(self, message, *, exchange_id = None):
        """ A message of a room left by the decision of speech, heard (the `Bot.hear_message` hook) : `exchange_id` is
            the id of its exchange, persisted with it """
        await self._hear(message, exchange_id = exchange_id)

    async def handle_text(self, message):
        """ A free text of a chat platform : an exchange when the decision of speech retains it, else heard """
        if self.speech.decide(message, kind = self.speech_kind(message)) is None:
            await self._hear(message)
        else:
            await self.bot.start_exchange(message, TEXT, data = {'text' : message.text})
        return None

    @command(name = 'pause', everyone = True, description = Translation(
        en  = 'In a room : the agent no longer answers until it is called (a mention, its name)',
        fr  = 'Dans un salon : l\'agent ne répond plus avant qu\'on l\'appelle (une mention, son nom)'
    ))
    async def pause(self, message, * _, ** __):
        """ Break the thread of the exchange in the room of `message` (`SpeechRule.pause`), confirmed by a reaction —
            on a platform without reactions, by a notice to the whole room (`ChannelNotice`) """
        agent = self.speech.names[0] if self.speech.names else self.bot.name
        if self.speech_kind(message) != GROUP_KIND: return PAUSE_IN_DM_MESSAGE.format(agent = agent)[self.bot.lang]

        self.speech.pause(channel_key(message), message.user_id, getattr(message, 'timestamp', None))
        if await self.bot.react(message, PAUSE_EMOJI): return None
        await self.bot.emit(message, ChannelNotice(
            text = PAUSED_MESSAGE.format(agent = agent)[self.bot.lang], ref = (getattr(message, 'data', None) or {}).get('ref', None)
        ))
        return None

    async def _hear(self, message, *, exchange_id = None):
        """ A message of a room (or of an inner conversation of several speakers) left by the decision of speech :
            recorded by the model, under the lock of its conversation """
        if self.speech_kind(message) != GROUP_KIND: return
        # a room waiting for the agent has no open session : nothing to hear
        if self.bot.conversation_key(message) in self._waiting: return
        async with self.bot.conversation_lock(message):
            try:
                await self.llm.observe(message, exchange_id = exchange_id)
            except Exception as e:
                logger.warning('The message of {} in {} could not be heard : {}'.format(message.user_id, message.channel_id, e))

    async def handle_exchange(self, exchange):
        if RESUME in exchange.data: return await self._resume(exchange)
        now = await self.open_turn(exchange, exchange.text or '')
        await self._answer(exchange, now)

    async def _resume(self, exchange):
        """ The resumption of the conversation of `exchange` after its inner conversation (`exchange.data[RESUME]`, the
            kwarg `resume` of the model) : the answer of the agent, without user message """
        refusal = await self._generate(exchange, time.time(), [], resume = dict(exchange.data[RESUME] or {}))
        if refusal is None or refusal[0] == NOT_SUSPENDED: return
        raise refusal_error(refusal[0])

    async def _answer(self, exchange, now):
        """ The answer of `exchange`, waiting for the agent when it is in another conversation """
        start, key, aborted = None, self.bot.conversation_key(exchange.origin), None
        # read once : the same files at every try, given back to the channel unless answered
        pending = self._pending_files(exchange)
        files   = list(dict.fromkeys(exchange.turn_files + pending))
        try:
            while True:
                refusal = await self._generate(exchange, now, files)
                if refusal is None:
                    if exchange.is_valid: self._consume(exchange, pending)
                    return
                code, error = refusal
                deadline = (start or time.time()) + (self.busy_wait or 0)
                if code not in WAIT_CODES or not self.busy_wait or time.time() >= deadline:
                    raise refusal_error(code)

                if start is None:
                    start = time.time()
                    aborted = asyncio.Event()
                    exchange.on_abort(aborted.set)
                    self._waiting.add(key)
                    logger.info('The exchange {} waits for the agent (busy : {})'.format(exchange.id, code))
                    await self.bot.emit(exchange.origin, Notice(WAITING_MESSAGE[self.bot.lang]))
                await self.bot.emit(exchange.origin, Activity(exchange.id, WAITING))
                await self._wait_agent(aborted, getattr(error, 'until', None), deadline)
                if not exchange.is_valid: return

                now = time.time()
                await self.llm.announce_boundary(exchange.origin, now)
        finally:
            self._waiting.discard(key)

    async def _wait_agent(self, aborted, until, deadline):
        """ Wait until `until` (else `busy_retry` seconds), the release of the agent or the abort (`aborted`), never
            beyond `deadline` """
        delay = until - time.time() + 1. if until is not None else self.busy_retry
        delay = max(1., min(delay, deadline - time.time()))
        waits = [asyncio.ensure_future(self.llm.wait_release()), asyncio.ensure_future(aborted.wait())]
        try:
            await asyncio.wait(waits, timeout = delay, return_when = asyncio.FIRST_COMPLETED)
        finally:
            for future in waits:
                if not future.done(): future.cancel()

    async def _generate(self, exchange, now, files, ** kwargs):
        """ One try of the answer of `exchange` : `None` when answered (or the exchange is over), else `(code, error)`
            of its refusal. `kwargs` : the extra kwargs of the request (`resume`) """
        from models.nlu.conversations import TurnRefused

        state = self.request_state(exchange)
        if not exchange.is_valid: return None
        await self.trace(exchange, 'llm_start')

        stream = _AnswerStream(self, exchange)
        on_event = self.activity_listener(exchange, before = stream.push)

        try:
            # a resumption has no text, an exchange answers the inputs merged into it as well
            text = None if 'resume' in kwargs else exchange.turn_text or ''
            async with aclosing(self.llm.astream(
                text, state = state, wait_finalization = False, on_event = on_event,
                ** self.turn_config(exchange, now, files, ** kwargs)
            )) as generation:
                async for text, out, _ in generation:
                    if not exchange.is_valid: break
                    # `out` is a `str` while the generation runs : anything else ends it
                    await stream.update(text, final = not isinstance(out, str))
        except TurnRefused as e:
            return e.code, e

        await self.trace(exchange, 'llm_end', messages = stream.n_messages)
        if not exchange.is_valid: return None

        # the last update of a generation may have been delayed by the interval
        await stream.flush()
        if stream.n_messages > 0:
            self.speech.answered(
                exchange.channel_key, author_of(exchange.origin), since = getattr(exchange.origin, 'timestamp', None)
            )
            return None
        return await _request_error(state)

    def _pending_files(self, exchange):
        """ The files the author of `exchange` sent in its channel without answer (within `thread_window`), left new —
            none in an inner conversation (they belong to the conversation of the channel) """
        if exchange.user_id is None or exchange.inner is not None: return []
        return self.bot.document_manager.get_new_files(
            exchange.user_id, exchange.channel_id, pop = False, max_age = self.speech.thread_window
        )

    def _consume(self, exchange, files):
        """ The pending `files` of the answered `exchange` are no longer new """
        if exchange.user_id is not None and files:
            self.bot.document_manager.consume_new_files(
                exchange.user_id, exchange.channel_id, files, max_age = self.speech.thread_window
            )

class _AnswerStream:
    """ The messages of the assistant in an exchange : each generation (`index`) updated at most once per `interval`,
        its last state always sent (`final`, or `flush`) """
    def __init__(self, feature, exchange):
        self.feature    = feature
        self.exchange   = exchange

        self.index  = 0
        self.n_messages = 0

        self._text  = None      # the cumulated text of the current generation
        self._sent  = None      # its last sent state
        self._last_time = None  # when the last update was sent

    async def update(self, text, *, final = False):
        if text is None: return
        if self.n_messages == 0 and self._text is None:
            await self.feature.trace(self.exchange, 'first_token')

        self._text = text
        if final:
            await self._send(final = True)
            self.index, self._text, self._sent = self.index + 1, None, None
        elif text != self._sent and (
            self._last_time is None or time.monotonic() - self._last_time >= self.feature.interval
        ):
            await self._send(final = False)

    async def push(self):
        """ Send the current state of the generation now, whatever the interval (e.g. before an activity) """
        if self._text is not None and self._text != self._sent:
            await self._send(final = False)

    async def flush(self):
        """ Send the last state of the current generation, as final """
        if self._text is not None and self._text.strip():
            await self._send(final = True)

    async def _send(self, *, final):
        if not self._text or not self._text.strip(): return
        if self._sent is None: self.n_messages += 1

        self._sent, self._last_time = self._text, time.monotonic()
        await self.feature.bot.emit(self.exchange.origin, MessageEvent(
            self.exchange.id, ASSISTANT, self._text, final = final, index = self.index
        ))

async def _request_error(state):
    """ `(code, error)` of a request that gave no text, from its result awaited once (`LLMFeature.astream` : the
        caller owns it) : `code` is `None` when unknown, `error` the refusal of the memories (e.g. its `until`) — `None`
        when it was answered without text (`ANSWERED_KEYS` : a call opening an inner conversation, an event or a change of
        the state of its inner conversation, a resumption). Never raises """
    result = state.get('result', None)
    if result is None: return None, None
    try:
        output = await asyncio.wait_for(result.aget(), RESULT_TIMEOUT)
    except Exception as e:
        code = getattr(e, 'code', None)
        if code in NO_ANSWER_DETAILS: return code, e
        logger.info('The result of request {} is unavailable : {}'.format(state.get('request_id', None), e))
        return None, None
    if isinstance(output, dict) and any(output.get(key, None) for key in ANSWERED_KEYS): return None
    return (output.get('error', None) if isinstance(output, dict) else None), None
