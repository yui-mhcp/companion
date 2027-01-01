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

import os
import time
import queue
import inspect
import logging
import asyncio
import threading

from contextlib import aclosing

from ...core import Translation, command
from ...core.events import (
    CLOSED, CONVERSATION, EXPLICIT, INACTIVITY, JOURNAL, NOT_RETRACTABLE, NOT_SHAREABLE, RETRACT, REVIEW, SHARE, SPACES,
    UNKNOWN_LINE, SessionEvent
)
from ...core.exchange import ExchangeError
from ...core.message import conversation_kind, room_name
from ..process_feature import ProcessFeature
from . import admin, sessions
from .agents import agent_factories
from .inner import InnerConversations
from .config import EMBEDDING_MODEL, EMBEDDING_TEXT_FORMAT, LLM_CONFIG, QUANTIZATION, USE_TRTLLM
from .config import load_experiment_config, resolve_model_config
from .streaming import (
    END_OF_REQUEST, END_OF_STREAM, MAX_LLM_TEXT_LENGTH, MIN_LLM_TEXT_LENGTH, ONLY_EVENTS, dispatch_events, get_new_text,
    latest_output, log_result
)
from .tables import AgentTables
from ...core.people import Refused

logger = logging.getLogger(__name__)

# how long an action of the sub-process may take (the close of a session : its final summary, its memory cards)
ACTION_TIMEOUT  = 600
# how long a heard message may wait for the model (recorded only : no generation)
OBSERVE_TIMEOUT = 60

NEW_SESSION_MESSAGE = Translation(
    en  = "New session : I start again from a blank page in this channel.",
    fr  = "Nouvelle session : je repars d'une page blanche dans ce salon."
)
CLOSED_SESSION_MESSAGE  = Translation(
    en  = "Session `{session}` closed : the next message opens a new one.",
    fr  = "Session `{session}` fermée : le prochain message en ouvre une nouvelle."
)
NO_SESSION_MESSAGE  = Translation(
    en  = "No active session in this channel.",
    fr  = "Aucune session active dans ce salon."
)
SUSPENDED_MESSAGE   = Translation(
    en  = "The conversation is in the workshop « {inner} » : it resumes once the workshop is over.",
    fr  = "La conversation est dans l'atelier « {inner} » : elle reprendra une fois l'atelier terminé."
)
# the same, while the workshop has no name yet (its id stays technical)
SUSPENDED_UNNAMED_MESSAGE   = Translation(
    en  = "The conversation is in a workshop : it resumes once the workshop is over.",
    fr  = "La conversation est dans un atelier : elle reprendra une fois l'atelier terminé."
)
HANDOVER_MESSAGE    = Translation(
    en  = "Handover done : {shared} line(s) shared, {private} kept private. Another conversation may start.",
    fr  = "Passation faite : {shared} ligne(s) partagée(s), {private} gardée(s) privée(s). Une autre conversation peut commencer."
)
HANDOVER_FAILED_MESSAGE = Translation(
    en  = "The handover failed : this channel keeps the agent (see the logs), the next one tries again.",
    fr  = "La passation a échoué : ce salon garde l'agent (voir les logs), la prochaine réessaiera."
)
NO_HANDOVER_MESSAGE = Translation(
    en  = "Nothing to hand over in this channel.",
    fr  = "Rien à passer dans ce salon."
)
RETRACT_MESSAGE = Translation(
    en  = 'Line `{key}` retracted : back in the card `{card}` of the conversation `{conv}`, private there.',
    fr  = 'Ligne `{key}` retirée : revenue dans la fiche `{card}` de la conversation `{conv}`, privée là-bas.'
)
RETRACT_UNKNOWN_MESSAGE = Translation(
    en  = 'No line `{key}` in the shared layers.',
    fr  = 'Aucune ligne `{key}` dans les couches partagées.'
)
RETRACT_FAILED_MESSAGE  = Translation(
    en  = 'The line `{key}` is not retracted : {error}',
    fr  = "La ligne `{key}` n'est pas retirée : {error}"
)
RETRACT_USAGE_MESSAGE   = Translation(
    en  = 'Usage : `retract <layer:id> [reason]` (the keys : `journal`).',
    fr  = 'Usage : `retract <couche:id> [raison]` (les clés : `journal`).'
)
JOURNAL_USAGE_MESSAGE   = Translation(
    en  = 'Usage : `journal [n]` (the number of changes, 10 by default).',
    fr  = 'Usage : `journal [n]` (le nombre de changements, 10 par défaut).'
)
EMPTY_JOURNAL_MESSAGE   = Translation(
    en  = 'The shared identity has not changed yet.',
    fr  = "L'identité partagée n'a pas encore changé."
)
ACCOUNTS_MESSAGE    = Translation(
    en  = 'Tables reloaded : {people} known people, {names} names, {channels} described channels.',
    fr  = 'Tables rechargées : {people} personnes connues, {names} noms, {channels} salons décrits.'
)
ACCOUNTS_FAILED_MESSAGE = Translation(
    en  = 'The tables were not reloaded (the previous ones are kept) : {error}',
    fr  = "Les tables n'ont pas été rechargées (les précédentes sont gardées) : {error}"
)
NO_MEMORY_MESSAGE   = Translation(
    en  = "The memory is disabled.",
    fr  = "La mémoire est désactivée."
)
MEMORY_MESSAGE  = Translation(
    en  = "Session `{session}` — what I keep at hand :{items}",
    fr  = "Session `{session}` — ce que je garde sous la main :{items}"
)
EMPTY_MEMORY_MESSAGE    = Translation(
    en  = "\n(nothing for now)",
    fr  = "\n(rien pour l'instant)"
)

# the reason of a heard message kept until its conversation resumes after its inner conversation (`observe`)
DEFERRED    = 'deferred'

class LLMFeature(ProcessFeature):
    """
        The LLM of the bot, run in a sub-process (`models.nlu.stream`). Its agent is `bot.channels_dir` : a
        conversation (a channel, or the DM of a known person) lives forever there, its session resolved at each turn
        (inactivity, or the `new` command).

        Arguments :
            - use_documents / channel_specific_documents    : the RAG documents of the requests (the files of the user,
              in the channel only)
            - use_trtllm    : `model` is a HF-derived name turned into the TRT-LLM engine name (see
              `resolve_model_config`) — `False` : a model of the registry (`models.get_pretrained`), used as is
            - quantization  : the suffix of the engine name (`use_trtllm`)
            - names / channels  : the tables of the agent (see `AgentTables`) ; its people are the ones of the bot
              (`Bot.people`)
            - agents    : `{agent id : factory(agent id) -> AgentMember}`, the agents the inner conversations may have
              (see `inner.py`) — a spec instead of a factory (a `dict` with its `adapter`, or the path of a YAML file) is
              built by `agents.agent_factories`
            - kwargs    : the generation / prompt configuration of every request (`model`, `max_new_tokens`, `agent`,
              `user`, `memory`, `templates`, `tools`, ...)

        The **inner conversations** (`inner.py`) : a call of a tool opening one (an `InnerTool` of `tools`)
        suspends its conversation, whose exchanges are held until it resumes (the hook `exchange_hold`). A request of an
        inner conversation (`Message.inner`) is a turn of an inner conversation of the model (`inner_id`), the roles of the policies
        of the tools are given at each request (`roles` : the admins of the bot).
    """
    tells_progress  = True

    def __init__(self,
                 *,
                 use_documents  = True,
                 channel_specific_documents = True,

                 use_trtllm = USE_TRTLLM,
                 quantization   = QUANTIZATION,

                 names  = None,
                 channels   = None,
                 agents = None,

                 ** kwargs
                ):
        super().__init__()

        self.config = {** LLM_CONFIG, ** kwargs}
        self.tables = AgentTables(
            names, channels, agent = self.config.get('agent', None), user = self.config.get('user', None)
        )
        self.use_trtllm = use_trtllm
        self.quantization   = quantization
        self.use_documents  = use_documents
        self.channel_specific_documents = channel_specific_documents

        self.stream_manager = None

        # the conversations whose next request opens a new session (`new` command), consumed by `prepare_config`
        self._new_sessions  = set()
        self._new_sessions_lock = threading.Lock()
        # set when the agent may be free for another conversation (a close or a handover, see `wait_release`)
        self._release   = None
        # the inner conversations of the agent, on the side of the bot (its agents : factories, or their specs)
        self.inner  = InnerConversations(self, agents = agent_factories(agents))

    @property
    def fn(self):
        from models.nlu import stream
        return stream

    @property
    def agent_dir(self):
        """ The directory of the agent (its conversations, its memories) : `bot.channels_dir` """
        return self.bot.channels_dir

    def set_bot(self, bot):
        """ The tables are validated against the people of `bot` """
        super().set_bot(bot)
        self.tables.bind(bot.people)
        self.inner.attach(bot)
        return self

    @property
    def is_loaded(self):
        """ Whether the model is up : ready in the `ResourceManager` of the bot (when it owns it), its process alive """
        name = self._resource_name()
        if name is not None and self.bot.resources.states.get(name, None) != 'ready': return False
        return self.is_alive()

    """ The process and its requests """

    def get_config(self, ** kwargs):
        from utils import StreamRequestManager, get_module_version

        self.stream_manager, child_process_manager = StreamRequestManager()

        config = {
            ** self.config,
            ** kwargs,
            # the cumulated text (not deltas) : `latest_output` drops the intermediate items
            'stream_mode'   : 'text',
            'request_manager'   : child_process_manager,
            'max_workers'   : 4
        }
        config.update(resolve_model_config(
            config['model'],
            use_trtllm  = self.use_trtllm,
            quantization    = self.quantization,
            trtllm_version  = get_module_version('tensorrt_llm') if self.use_trtllm else None
        ))
        return config

    async def ensure_started(self, origin = None):
        """ Start the model : through the `ResourceManager` of the bot when it owns it (its state and its permissions),
            directly otherwise """
        name = self._resource_name()
        if name is not None:
            await self.bot.resources.ensure_model(name, origin)
        else:
            await self.bot._execute(self.start)

    def prepare_config(self, text, user_id, channel_id, attachments = None, origin = None, ** kwargs):
        """ The kwargs of `infer` for a request of `user_id` in `channel_id`. With `origin` (the message of the
            request) : its conversation and its user given by `identity` (a refused one raises its `TurnRefused`), its
            inner conversation (`inner_id`) and the agent who wrote it (`Message.agent` : the speaker) """
        conv_id, model_user = self.identity(origin) if origin is not None else (channel_id, user_id)
        inner, agent = getattr(origin, 'inner', None), getattr(origin, 'agent', None)
        if agent is not None: model_user = agent
        documents = self.bot.document_manager
        if attachments is None:
            attachments = documents.get_new_files(user_id, channel_id, return_dict = True)

        if self.use_documents:
            files = documents.get_user_files(
                user_id, channel_id = channel_id if self.channel_specific_documents else None, return_dict = True
            )
            kwargs.update({
                'documents' : files.get('text', None),
                'attachments'   : attachments.get('text', None),
                'paragraphs_selector'   : {
                    'name'  : kwargs.get('paragraphs_selector', 'rag'),
                    'embedding_model'   : EMBEDDING_MODEL,
                    'format'    : EMBEDDING_TEXT_FORMAT,
                    'directory' : os.path.join(self.agent_dir, conv_id, EMBEDDING_MODEL)
                },
            })
        else:
            kwargs['paragraphs_selector'] = None
            if attachments.get('text', None): kwargs['attachments'] = attachments['text']

        # the `new` command : this request closes the active session (reason `explicit`), even if it is aborted later —
        # never a turn of an inner conversation, nor a resumption (it continues the session of its exchange)
        if inner is not None:
            kwargs['inner_id'] = inner
        elif kwargs.get('resume', None) is None and self.consume_new_session(conv_id):
            kwargs['new_session'] = True
        # the tools opening an inner conversation are offered only where the bot hosts one
        if origin is not None:
            kwargs['host_inner'] = self.inner.can_host(origin)
            # what the calls show is asked only where the clients show it
            kwargs['host_display'] = self.shows_displays(origin)
        roles = self.roles()
        if roles: kwargs['roles'] = roles

        if not kwargs.get('lang', None): kwargs['lang'] = self.bot.lang
        # the known name of the speaker, else the one of its account : the `user` of the configuration is only the
        # default of a request without speaker
        if agent is not None:
            name = getattr(origin, 'user', None) or agent
        else:
            name = self.tables.speaker_label(origin, model_user, default = kwargs.get('user', None), user_id = user_id)
        if name: kwargs['user'] = name
        conv_name = room_name(origin)
        if conv_name: kwargs['conv_name'] = conv_name
        if model_user is not None: kwargs['user_id'] = str(model_user)
        audience = self.audience(origin) if origin is not None else None
        if audience: kwargs['audience'] = audience
        description = self.tables.description(channel_id)
        if description: kwargs['description'] = description
        kwargs.update({'text' : text, 'directory' : self.agent_dir, 'conv_id' : conv_id})
        for k in ('audio', 'image', 'video'):
            if k in attachments:
                kwargs.setdefault(k, []).extend(attachments[k])

        if logger.isEnabledFor(logging.DEBUG): logger.debug('Attachments : {}'.format(attachments))
        return kwargs

    def shows_displays(self, origin):
        """ Whether the clients of `origin` show the views of the calls of the agent (`Platform.displays`) """
        platform_of = getattr(self.bot, 'platform_of', None)
        try:
            platform = platform_of(origin) if platform_of is not None else None
        except LookupError:
            return False
        return bool(getattr(platform, 'displays', False))

    def finalize_request(self, request_id):
        self.stream_manager.finalize_request(request_id)

    def abort_request(self, request_id):
        """ Abort the request `request_id` only (the other requests of the model are untouched), if any """
        if request_id is not None and self.stream_manager is not None:
            self.stream_manager.abort_request(request_id)

    async def astream(self, text, *, state = None, wait_finalization = False, on_event = None, ** kwargs):
        """
            Async generator of a streamed generation : `(text, out, request_id)` for each new cumulated text

            Arguments :
                - text  : the user request
                - state : optional `dict`, filled with `request_id` and `result` as soon as the request is submitted (an
                          abort may then cut its pre-generation). The caller owns `result` (an `AsyncResult` : `aget`
                          at most once)
                - wait_finalization : whether the generation waits for `finalize_request` before being committed
                - on_event  : optional `async` callable, awaited with each event of the request (`Turn.notify`), in the
                              order of the stream. A failing `on_event` is logged, never raised. The handover of
                              other conversations by the admission of the turn (see `_handed_over`) and the events of
                              the inner conversations (see `InnerConversations.on_turn_event`) are handled here, never
                              given to it
                - kwargs    : see `prepare_config`
            Yields :
                - (text, out, request_id) : the cumulated text, the raw item (a `str` while generating,
                  `END_OF_STREAM` at the end of a generation, with the last text) and the id of the request

            Leaving the iteration early aborts the request : close the generator (`contextlib.aclosing`) for the abort
            to be immediate
        """
        request_id = self.stream_manager.init_request()
        async_result = self(self.prepare_config(
            text = text, request_id = request_id, wait_finalization = wait_finalization, ** kwargs
        ), loop = self.bot.loop)

        if state is not None:
            state.update({'request_id' : request_id, 'result' : async_result})

        from models.nlu.base_llm import HANDOVER

        origin, exchange_id = kwargs.get('origin', None), kwargs.get('exchange_id', None)
        async def on_turn_event(event):
            if isinstance(event, dict) and HANDOVER in event:
                await self._handed_over(event[HANDOVER], INACTIVITY)
            elif await self.inner.on_turn_event(origin, event, exchange_id = exchange_id):
                return
            elif on_event is not None:
                await on_event(event)

        finished, cumulated = False, None
        try:
            out = True
            while out is not END_OF_REQUEST:
                out, new_text, before, after = await self._next_output(request_id)
                await dispatch_events(on_turn_event, before, request_id)

                if new_text: cumulated = new_text
                # an `END_OF_STREAM` carries no text : it is yielded with the last one (the end of a generation)
                if cumulated is None or (not new_text and out is not END_OF_STREAM):
                    await dispatch_events(on_turn_event, after, request_id)
                    continue

                yield cumulated, out, request_id
                await dispatch_events(on_turn_event, after, request_id)

            finished = True
        finally:
            if not finished:
                logger.info('Aborting request {}'.format(request_id))
                self.stream_manager.abort_request(request_id)

            logger.info('Stream {} finished'.format(request_id))

    async def astream_sentences(self, text, *, min_length = MIN_LLM_TEXT_LENGTH, max_length = MAX_LLM_TEXT_LENGTH,
                                ** kwargs):
        """ Async generator of the speakable segments of a streamed generation : `(segment, out, request_id)` (see
            `astream` and `get_new_text`). A segment counts as emitted once the consumer asks for the next one """
        emitted = []
        async with aclosing(self.astream(text, ** kwargs)) as stream:
            async for cumulated, out, request_id in stream:
                segment = get_new_text(
                    cumulated, emitted, final = not isinstance(out, str), min_length = min_length, max_length = max_length
                )
                if not segment: continue

                yield segment, out, request_id

                if out is END_OF_STREAM:
                    emitted.clear()
                else:
                    emitted.extend(line.strip() for line in segment.split('\n'))

    def generate(self, text, ** kwargs):
        """ The answer to `text`, without stream (blocking) """
        result = self(self.prepare_config(text, request_manager = None, ** kwargs)).get()
        log_result(result)
        return result.get('predicted', None)

    def stream(self, text, callback, *, wait_finalization = False, ** kwargs):
        """ Stream the answer to `text` (blocking) : `callback(text, out = out, request_id = request_id)` with each new
            cumulated text, the request aborted when it returns a falsy value. Return the result of the request """
        request_id = self.stream_manager.init_request()
        async_result = self(self.prepare_config(
            text, request_id = request_id, wait_finalization = wait_finalization, ** kwargs
        ))

        cumulated = None
        while True:
            # the events of the request are not relayed
            out, new_text, _, _ = latest_output(self.stream_manager, request_id)
            if out is END_OF_REQUEST: break
            elif out is ONLY_EVENTS: continue

            if new_text: cumulated = new_text
            if not callback(cumulated, out = out, request_id = request_id):
                self.stream_manager.abort_request(request_id)
                break

        logger.info('Stream finished for request {}'.format(request_id))
        result = async_result.get()
        log_result(result, request_id)
        return result

    async def _next_output(self, request_id):
        """ Await the next item of `request_id` then drain everything already available (see `latest_output`) """
        try:
            out = self.stream_manager.get_nowait(request_id)
        except queue.Empty:
            out = None

        if out is not None: return latest_output(self.stream_manager, request_id, out)
        # `latest_output` blocks on `stream_manager.get` : off the event loop
        return await asyncio.get_running_loop().run_in_executor(
            self.bot.executor, latest_output, self.stream_manager, request_id
        )

    async def _run_action(self, action, * , timeout = ACTION_TIMEOUT, ** payload):
        """ Run the `action` of the model (`models.nlu.base_llm`) on the agent, and return its result """
        return await asyncio.wait_for(self(
            {'action' : action, 'directory' : self.agent_dir, ** payload}, loop = self.bot.loop
        ).aget(), timeout)

    def _resource_name(self):
        """ The name of this model in the `ResourceManager` of the bot, `None` if it does not own it """
        resources = getattr(self.bot, 'resources', None)
        if resources is None: return None
        return next((name for name, model in resources.models.items() if model is self), None)

    """ The people and the conversations """

    def identity(self, origin):
        """ `(conv_id, user_id)` of the message `origin` (see `Bot.identity`) : a refused one raises its `TurnRefused` """
        from models.nlu.conversations import TurnRefused

        try:
            return self.bot.identity(origin)
        except Refused as e:
            raise TurnRefused(e.code, e.message)

    def roles(self):
        """ The roles of the people the policies of the inner conversations name (`{'admin' : [ids]}`) : the admins of
            the bot (its people, and the admin accounts of its platforms) """
        admins = set(str(person) for person in getattr(self.bot.people, 'admins', None) or ())
        for platform in (getattr(self.bot, 'platforms', None) or {}).values():
            admins.update(str(admin) for admin in getattr(platform, 'admin_ids', None) or ())
        return {'admin' : sorted(admins)} if admins else None

    def audience(self, origin):
        """ The people who may read the conversation of `origin` (see `Bot.audience`), `None` : unknown — what the agent
            checks before showing it what another conversation holds """
        audience = getattr(self.bot, 'audience', None)
        return audience(origin) if audience is not None else None

    def conversation_of(self, origin):
        """ The conversation of `origin`, its channel when it is refused (see `Bot.conversation_key`) """
        return self.bot.conversation_key(origin)

    async def update_tables(self, names = None, channels = None, *, overwrite = True):
        """ Add entries to the tables (see `AgentTables.update`) : the `Bot.update_tables` hook """
        return await self.bot._execute(self.tables.update, names, channels, overwrite = overwrite)

    def known_names(self, ids):
        """ `{id : name}` of the `ids` (people, accounts) the agent knows a name of : the `Bot.known_names` hook """
        return self.tables.known_names(ids)

    """ The sessions """

    def request_new_session(self, conv_id):
        """ The next request of the conversation `conv_id` opens a new session """
        with self._new_sessions_lock:
            self._new_sessions.add(conv_id)

    def has_new_session(self, conv_id):
        """ Whether a new session was requested for `conv_id` (not consumed yet) """
        with self._new_sessions_lock:
            return conv_id in self._new_sessions

    def consume_new_session(self, conv_id):
        """ Whether a new session was requested for `conv_id` (the request is consumed) """
        with self._new_sessions_lock:
            if conv_id not in self._new_sessions: return False
            self._new_sessions.discard(conv_id)
            return True

    async def wait_release(self):
        """ Wait until the agent may be free for another conversation : a session closed, or handed over """
        if self._release is None: self._release = asyncio.Event()
        await self._release.wait()

    def released(self):
        """ The agent may be free : the turns waiting for it are asked again """
        event, self._release = self._release, None
        if event is not None: event.set()

    async def history(self, origin, *, limit = sessions.MAX_HISTORY):
        """ The `limit` last exchanges of the active session of `origin` (of its inner conversation : `origin.inner`, see
            `sessions.history_exchanges`), read from the disk ; empty once a new session is requested (the
            `Bot.get_history` hook) """
        inner = getattr(origin, 'inner', None)
        if inner is not None:
            return await self.bot._execute(
                sessions.load_history, self.agent_dir, self.inner.conv_id_of(origin), inner = inner, limit = limit
            )
        conv_id = self.conversation_of(origin)
        if self.has_new_session(conv_id): return []
        return await self.bot._execute(sessions.load_history, self.agent_dir, conv_id, limit = limit)

    async def announce_boundary(self, origin, now):
        """
            Tell the clients of `origin` when an input at `now` closes the active session for inactivity (a `closed`
            session event), read from the disk. The input must be run with this very `now`. Nothing when a new session
            is already requested

            Return :
                - boundary  : `{session_id, end}` of the session the input closes, or `None`
        """
        # the session of an inner conversation is never closed by inactivity while it is open
        if getattr(origin, 'inner', None) is not None: return None
        conv_id = self.conversation_of(origin)
        if self.has_new_session(conv_id): return None

        boundary = await self.bot._execute(
            sessions.session_boundary, self.agent_dir, conv_id, now, inactivity = self.config.get('inactivity', None)
        )
        if boundary is not None: await self._emit_closed(origin, INACTIVITY, ** boundary)
        return boundary

    async def close_session(self, origin):
        """
            Close the active session of `origin` now (`BaseLLM.close_session` : persisted, then the close of its
            memories). The model must be loaded, and the caller holds the lock of the conversation

            Return :
                - closed    : `{conv_id, session_id, start, end, reason}`, `None` without active session
        """
        from models.nlu.base_llm import CLOSE_SESSION

        conv_id = self.conversation_of(origin)
        self.consume_new_session(conv_id)
        closed = await self._run_action(CLOSE_SESSION, conv_id = conv_id)

        if closed is not None:
            logger.info('Session {} of {} closed'.format(closed['session_id'], conv_id))
            await self._emit_closed(origin, EXPLICIT, session_id = closed['session_id'], end = closed['end'])
        self.released()
        return closed

    async def hand_over(self, origin):
        """
            Hand the agent over from `origin` now (`BaseLLM.hand_over` : its active session closed, then the gate of a
            shared memory, the agent freed). The model must be loaded, and the caller holds the lock of the conversation

            Return :
                - result    : `{conv_id, session_id, end, surface}`
        """
        from models.nlu.base_llm import HAND_OVER

        conv_id = self.conversation_of(origin)
        self.consume_new_session(conv_id)
        result = await self._run_action(HAND_OVER, conv_id = conv_id)

        if result is not None and result.get('session_id', None) is not None:
            logger.info('Session {} of {} closed for a handover'.format(result['session_id'], conv_id))
            await self._emit_closed(origin, EXPLICIT, session_id = result['session_id'], end = result.get('end', None))
        self.released()
        return result

    async def close_sessions(self, origins):
        """ Close the active session of the conversation of each message of `origins`, one at a time under its lock,
            when the model is loaded (the `Bot.close_sessions` hook) — never a conversation suspended on an inner
            conversation (it resumes in its session). A failure is logged, never raised. Return the closed sessions """
        if not self.is_loaded: return []

        closed = []
        for origin in origins:
            if self.inner.suspension_of(origin) is not None: continue
            try:
                async with self.bot.conversation_lock(origin):
                    session = await self.close_session(origin)
                if session is not None: closed.append(session)
            except Exception as e:
                logger.error('Failed to close the session of {} : {}'.format(origin.channel_id, repr(e)))
        return closed

    async def observe(self, message, *, now = None, timeout = OBSERVE_TIMEOUT, exchange_id = None):
        """
            Record the text of `message` as heard without answer (`BaseLLM.observe` : in the open session of its
            channel only), with the id of its exchange (`exchange_id`, when it has one). Nothing is sent when the model is not loaded, the message has no text, or a new session is
            requested. A refused room raises. The caller holds the lock of the conversation. A message of a conversation
            suspended on an inner conversation is kept until it resumes (`InnerConversations.defer`)

            Return :
                - result    : `{heard, reason, conv_id, session_id, message_id}` (`reason = 'deferred'` : kept), `None`
                  when nothing was sent
        """
        from models.nlu.base_llm import OBSERVE

        text = (getattr(message, 'text', None) or '').strip()
        if not text: return None
        if self.inner.defer(message, exchange_id):
            return {'heard' : False, 'reason' : DEFERRED, 'conv_id' : self.inner.conv_id_of(message)}
        if not self.is_loaded: return None
        conv_id, user_id = self.identity(message)
        inner, agent = getattr(message, 'inner', None), getattr(message, 'agent', None)
        if inner is None and self.has_new_session(conv_id): return None

        return await self._run_action(
            OBSERVE,
            timeout     = timeout,
            conv_id     = conv_id,
            text        = text,
            now         = now if now is not None else time.time(),
            user        = (message.user or agent) if agent is not None else self.tables.speaker_label(message, user_id),
            user_id     = agent if agent is not None else (str(user_id) if user_id is not None else None),
            kind        = conversation_kind(message),
            conv_name   = room_name(message),
            audience    = self.audience(message),
            lang        = self.bot.lang,
            ** ({'metadata' : {'exchange_id' : exchange_id}} if exchange_id else {}),
            ** ({'inner_id' : inner, 'tools' : self.config.get('tools', None)} if inner is not None else {})
        )

    async def claim(self, origin):
        """
            Claim the agent for the conversation of `origin` (`BaseLLM.claim`, the `Bot.claim` hook : e.g. a room an admin
            unlocks) : the conversation holding it is handed over now, even while it is active — its session closed
            (its clients told), then its handover. Under the lock of the occupant, so that none of its turns runs
            meanwhile. The model must be loaded

            Return :
                - result    : `{conv_id, closed}` (see `BaseLLM.claim`)
        """
        from models.nlu.base_llm import CLAIM, OCCUPANT

        conv_id, _ = self.identity(origin)
        claim = lambda: self._run_action(
            CLAIM, conv_id = conv_id, kind = conversation_kind(origin), conv_name = room_name(origin),
            audience = self.audience(origin)
        )
        occupant = await self._run_action(OCCUPANT, conv_id = conv_id)
        if occupant is None:
            result = await claim()
        else:
            logger.info('The conversation {} claims the agent held by {}'.format(conv_id, occupant))
            async with self.bot.channel_locks[occupant]:
                result = await claim()

        await self._handed_over(result, EXPLICIT)
        self.released()
        return result

    async def _handed_over(self, handover, reason):
        """ Other conversations handed the agent over (`handover` : `{closed, handed}`, by a claim or the admission of a
            turn) : the clients of their closed sessions told (`reason`), then the `handed_over(conv_ids)` hooks of the
            bot (e.g. the rooms of the web locked again) """
        for closed in (handover or {}).get('closed', None) or []:
            other = self._origin_of(closed['conv_id'])
            if other is not None:
                await self._emit_closed(other, reason, session_id = closed['session_id'], end = closed['end'])

        handed = [str(conv_id) for conv_id in (handover or {}).get('handed', None) or []]
        if not handed: return
        logger.info('The conversations {} handed the agent over'.format(handed))
        for hook in self.bot.hooks('handed_over'):
            try:
                result = hook(handed)
                if inspect.isawaitable(result): await result
            except Exception as e:
                logger.error('The hook `handed_over` failed : {}'.format(repr(e)))

    def _origin_of(self, conv_id):
        """ A bare message of the conversation `conv_id` (see `Bot.conversation_origins`), `None` when unknown """
        for origin in self.bot.conversation_origins():
            if self.conversation_of(origin) == conv_id: return origin
        return None

    async def _emit_closed(self, origin, reason, ** session):
        """ Tell the clients of `origin` that a session closed (`session` : its `session_id`, its `end`) """
        await self.bot.emit(origin, SessionEvent(action = CLOSED, reason = reason, ** session))

    """ The inner conversations (see `inner.py`) """

    def exchange_hold(self, exchange):
        """ The `Bot.run_exchange` hook : what an exchange waits for before its lock (`InnerConversations.exchange_hold`) """
        return self.inner.exchange_hold(exchange)

    async def inner_conversations(self, origin):
        """ The `Bot.inner_conversations` hook (`InnerConversations.inner_conversations`) """
        return await self.inner.inner_conversations(origin)

    async def inner_action(self, origin, action, *, reason = None, edits = None, reviewed = None):
        """ The `Bot.inner_action` hook (`InnerConversations.inner_action`, the read of a review : `review`) """
        if action == REVIEW: return await self.inner.review(origin)
        return await self.inner.inner_action(origin, action, reason = reason, edits = edits, reviewed = reviewed)

    """ The memory cards """

    async def retract(self, key, *, reason = None):
        """ Retract the line `key` (`{layer}:{id}`) of a shared layer (`BaseLLM.retract`) : back in its conversation,
            private there. The model must be loaded. Return `{key, conv, card, line}`, `None` when it is not there """
        from models.nlu.base_llm import RETRACT as RETRACT_ACTION

        return await self._run_action(RETRACT_ACTION, key = key, reason = reason)

    async def share(self, layer, *, conv = None, card = None, line = None, key = None, reason = None):
        """ Share into the shared layer `layer` the line `line` of the card `card` of `conv`, or the line `key` of
            another layer (`BaseLLM.share`). The model must be loaded. Return `{conv, card, line, layer, key,
            previous}`, `None` when the line is not where it is said to be """
        from models.nlu.base_llm import SHARE as SHARE_ACTION

        return await self._run_action(
            SHARE_ACTION, layer = layer, conv_id = conv, card = card, line = line, key = key, reason = reason,
            agent = self.config.get('agent', None)
        )

    async def memory_admin(self, origin, action, *, conv = None, key = None, reason = None, limit = None, layer = None,
                           card = None, line = None):
        """
            An action of the administration of the memory cards (the `Bot.memory_admin` hook, which checks the
            permissions) : the reads from the disk (`spaces`, `conversation` of `conv`, `journal` of `limit` events,
            see `admin`), or the writes run by the model, started when needed (`retract` of `key`, `share` into `layer`
            — see `retract` / `share`). Raises an `ExchangeError` with the code of a failure
        """
        agent = self.config.get('agent', None)
        if action == SPACES:
            return await self.bot._execute(admin.spaces, self.agent_dir, agent = agent, known_names = self.tables.known_names)
        elif action == CONVERSATION:
            return await self.bot._execute(
                admin.conversation, self.agent_dir, conv, agent = agent, known_names = self.tables.known_names
            )
        elif action == JOURNAL:
            return await self.bot._execute(admin.journal, self.agent_dir, limit)
        elif action == RETRACT:
            await self.ensure_started(origin)
            try:
                result = await self.retract(key, reason = reason)
            except ValueError as e:
                raise ExchangeError(NOT_RETRACTABLE, str(e))
            if result is None: raise ExchangeError(UNKNOWN_LINE, 'No line {} in the shared layers'.format(key))
            logger.info('Line {} retracted by {} : back in the conversation {}'.format(key, origin.user_id, result['conv']))
            return result
        elif action == SHARE:
            await self.ensure_started(origin)
            try:
                result = await self.share(layer, conv = conv, card = card, line = line, key = key, reason = reason)
            except ValueError as e:
                # a `ShareRefused` of the model : its code (a plain `ValueError` : refused)
                raise ExchangeError(getattr(e, 'code', None) or NOT_SHAREABLE, str(e))
            if result is None: raise ExchangeError(UNKNOWN_LINE, 'No such line ({})'.format(key or '{}/{}'.format(conv, card)))
            logger.info('Line {} of the conversation {} shared in {} by {}'.format(
                result['key'], result['conv'], result['layer'], origin.user_id
            ))
            return result
        raise ValueError('Unknown action of the administration : {!r}'.format(action))

    async def room_memory(self, origin):
        """ The cards of the room of `origin`, read only (the `Bot.room_memory` hook, which admits it) : read from the
            disk (see `admin.room_memory`) """
        return await self.bot._execute(
            admin.room_memory, self.agent_dir, self.conversation_of(origin), agent = self.config.get('agent', None),
            known_names = self.tables.known_names
        )

    """ Commands """

    def _suspended_notice(self, message):
        """ The notice refusing a command on the conversation of `message` while it waits for its inner conversation —
            sent from it or from the inner conversation itself (`None` : not suspended), naming it by its name, never
            by its id """
        conv_id = self.inner.conv_id_of(message)
        suspension = self.inner.suspended().get(conv_id, None)
        if suspension is None: return None
        name = self.inner.name_of(conv_id, suspension['inner'])
        return SUSPENDED_MESSAGE.format(inner = name) if name else SUSPENDED_UNNAMED_MESSAGE

    @command(description = Translation(
        fr  = 'Démarre une nouvelle session : le contexte de ce salon repart de zéro',
        en  = 'Start a new session : the context of this channel starts from scratch'
    ))
    async def new(self, message, * args, ** kwargs):
        """ Request a new session : the active one is closed by the next request (reason `explicit`), its clients told
            now (a `closed` session event) — refused while the conversation is suspended on an inner conversation """
        suspended = self._suspended_notice(message)
        if suspended is not None: return suspended
        conv_id = self.conversation_of(message)
        self.request_new_session(conv_id)
        active = await self.bot._execute(sessions.session_boundary, self.agent_dir, conv_id)
        if active is not None: await self._emit_closed(message, EXPLICIT, ** active)
        return NEW_SESSION_MESSAGE

    @command(description = Translation(
        fr  = 'Ferme la session de ce salon maintenant (résumé final, fiches mémoire)',
        en  = 'Close the session of this channel now (final summary, memory cards)'
    ))
    async def close(self, message, * args, ** kwargs):
        """ Close the active session of the channel now, the model started if needed (see `close_session`) """
        suspended = self._suspended_notice(message)
        if suspended is not None: return suspended
        await self.ensure_started(message)
        async with self.bot.conversation_lock(message):
            closed = await self.close_session(message)
        if closed is None: return NO_SESSION_MESSAGE
        return CLOSED_SESSION_MESSAGE.format(session = closed['session_id'])

    @command(admin = True, description = Translation(
        fr  = "Passe la main : ferme la session de ce salon, publie ce que la porte laisse partager et libère l'agent",
        en  = 'Hand over : close the session of this channel, publish what the gate lets through and free the agent'
    ))
    async def handover(self, message, * args, ** kwargs):
        """ Hand the agent over from the channel now, the model started if needed (see `hand_over`) """
        suspended = self._suspended_notice(message)
        if suspended is not None: return suspended
        await self.ensure_started(message)
        async with self.bot.conversation_lock(message):
            result = await self.hand_over(message)
        return handover_message(result)

    @command(name = 'retract', admin = True, description = Translation(
        fr  = "Retire une ligne de l'identité partagée (sa clé `couche:id`, puis une raison) : elle revient dans sa conversation",
        en  = 'Retract a line of the shared identity (its key `layer:id`, then a reason) : it goes back to its conversation'
    ))
    async def retract_line(self, message, key = None, * reason, ** kwargs):
        """ Retract a line of a shared layer, the model started if needed (see `retract`) """
        if not key: return RETRACT_USAGE_MESSAGE
        await self.ensure_started(message)
        try:
            result = await self.retract(key, reason = ' '.join(reason) or None)
        except ValueError as e:
            return RETRACT_FAILED_MESSAGE.format(key = key, error = e)
        if result is None: return RETRACT_UNKNOWN_MESSAGE.format(key = key)
        return RETRACT_MESSAGE.format(key = key, conv = result['conv'], card = result['card'])

    @command(admin = True, description = Translation(
        fr  = "Affiche les derniers changements de l'identité partagée (leur nombre, 10 par défaut)",
        en  = 'Show the last changes of the shared identity (their number, 10 by default)'
    ))
    async def journal(self, message, n = 10, * args, ** kwargs):
        """ The last `n` events of the journal of the shared layers, read from the disk """
        if not str(n).isdigit(): return JOURNAL_USAGE_MESSAGE
        events = (await self.bot._execute(admin.journal, self.agent_dir, max(1, int(n))))['events']
        if not events: return EMPTY_JOURNAL_MESSAGE
        return '\n'.join(admin.journal_line(event) for event in events)

    @command(admin = True, description = Translation(
        fr  = 'Recharge les tables des comptes, des noms et des salons (validées : une table invalide garde les précédentes)',
        en  = 'Reload the tables of the accounts, the names and the channels (validated : an invalid one keeps the previous ones)'
    ))
    async def accounts(self, message, * args, ** kwargs):
        """ Reload the people of the bot (`People.reload`), then the tables (`AgentTables.reload`), from their files """
        people = self.bot.people
        previous = people.accounts
        try:
            people.reload()
            tables = self.tables.reload()
        except Exception as e:
            people.accounts = previous
            logger.error('The tables could not be reloaded : {}'.format(e))
            return ACCOUNTS_FAILED_MESSAGE.format(error = e)
        return ACCOUNTS_MESSAGE.format(people = len(people.accounts), names = len(tables.names), channels = len(tables.channels))

    @command(description = Translation(
        fr  = 'Affiche ce que la mémoire de session garde sous la main dans ce salon',
        en  = 'Show what the session memory keeps at hand in this channel'
    ))
    async def memory(self, message, * args, ** kwargs):
        """ The working memory of the active session of the channel, rebuilt from the disk (the decision of the last
            turn may not be applied yet) """
        config = self.config.get('memory', None)
        if not config: return NO_MEMORY_MESSAGE

        items = await self.bot._execute(sessions.load_working_memory, self.agent_dir, self.conversation_of(message), config)
        if items is None: return NO_SESSION_MESSAGE

        session_id, texts = items
        return MEMORY_MESSAGE.format(
            session = session_id,
            items   = ''.join('\n- {}'.format(text) for text in texts) if texts else EMPTY_MEMORY_MESSAGE[self.bot.lang]
        )

    @command(description = Translation(
        fr  = 'Pose une question', en  = 'Ask a question'
    ))
    async def ask(self, message, * args, lang = None, stream = True, ** kwargs):
        """ Answer the text of the command, streamed in a message edited as it is generated (or at once) """
        await self.ensure_started(message)
        async with self.bot.conversation_lock(message):
            kwargs.update({
                'lang'  : lang or self.bot.lang,
                'user'  : message.user,
                'user_id'   : message.user_id,
                'channel_id'    : message.channel_id,
                'kind'  : conversation_kind(message),
                'origin'    : message
            })
            text = ' '.join(str(a) for a in args)
            if not stream:
                result = await self(self.prepare_config(text, request_manager = None, ** kwargs), loop = self.bot.loop).aget()
                log_result(result)
                return result.get('predicted', None)
            return await self._reply_streamed(message, text, ** kwargs)

    async def _reply_streamed(self, message, text, *, wait_time = 0.4, ** kwargs):
        """ Answer `text` in a reply edited as it is generated (at most one edit per `wait_time`), a new reply for each
            generation. Return the result of the request """
        state, response, last = {}, None, None
        async with aclosing(self.astream(text, state = state, wait_finalization = False, ** kwargs)) as stream:
            async for new_text, out, _ in stream:
                # a platform may refuse an edit that changes nothing
                if new_text == last: continue
                last = new_text

                emit_time = asyncio.get_running_loop().time()
                if response is None:
                    response = await self.bot.reply(message, new_text)
                else:
                    response = await self.bot.edit(message, response, new_text)

                if isinstance(out, str):
                    remaining = wait_time - (asyncio.get_running_loop().time() - emit_time)
                    if remaining > 0: await asyncio.sleep(remaining)
                elif out is END_OF_STREAM:
                    response = None

        result = await state['result'].aget()
        log_result(result, state['request_id'])
        return result

    @classmethod
    def from_experiment(cls, path, ** kwargs):
        """ The `LLMFeature` of the agent of an experiment config (see `load_experiment_config`) : a model of the
            registry (`use_trtllm = False`), `kwargs` overriding the config """
        return cls(** {** load_experiment_config(path), 'use_trtllm' : False, ** kwargs})

def handover_message(result):
    """ The answer of the `handover` command for the `result` of `LLMFeature.hand_over` """
    surface = (result or {}).get('surface', None) or {}
    if surface.get('cards_occupant', None) is not None and str(surface['cards_occupant']) == str(result.get('conv_id', None)):
        return HANDOVER_FAILED_MESSAGE
    gate = surface.get('cards_gate', None)
    if gate is None and (result or {}).get('session_id', None) is None: return NO_HANDOVER_MESSAGE
    gate = gate or {}
    return HANDOVER_MESSAGE.format(shared = gate.get('shared', 0), private = gate.get('private', 0))
