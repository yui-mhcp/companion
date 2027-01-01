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
import shutil
import tempfile
import logging
import threading
import collections

from abc import ABC, abstractmethod

from ..conversations.refusal import INNER_CLOSED, TurnRefused

logger = logging.getLogger(__name__)

# what is kept of the record of a request (`perf_recorder` of the runtime : durations in seconds, `None` when unknown)
REQUEST_KEYS    = (
    'n_prompt', 'n_cached', 'n_output', 'finish_reason', 'host_prepare_s', 'submit_to_arrival_s', 'queue_s', 'prefill_s',
    'decode_s', 'decode_until_done_s', 'total_s'
)
# the metadata of an answer kept in the surface of its turn (`Turn.answer_metadata`, absent when they tell nothing)
METADATA_KEYS   = (
    'prompt_hash', 'n_prompt_tokens', 'n_output_tokens', 'n_reasoning_tokens', 'n_passes', 'finish_reason', 'truncated'
)

class Target(ABC):
    """
        Adapter between the scenario runner and the system under evaluation.

        The runner only ever sees this protocol — `open_scenario(scenario_id)` /
        `open_session(time, lang = ..., session_id = ...)` / `send(text, now)` (or
        `ingest(text, answer, now)` for a scripted turn) / `close_session()` /
        `close_scenario()` — which is what keeps it agnostic of *what* is being measured : a bare
        `BaseLLM` (`LLMTarget`) or, later, a workflow root, without any change to the runner.

        A **scenario** is the unit of history : what a system carries from one session to the
        next (a conversation log, a memory store) lives between `open_scenario` and
        `close_scenario` ; a **session** is a contiguous stretch of turns at one virtual time
        (the memory layer's hard cut).
    """

    # `False` : the last session of a scenario may be dropped rather than closed (see `runner.play_scenario`)
    final_close = True

    @property
    def meta(self):
        """ Description persisted in the artifact meta (`type`, model, history policy, ...) """
        return {'type' : self.__class__.__name__}

    def warmup(self):
        """ Pays the one-off costs of the system (engine warm-up, lazy loading, ...) before the
            first measured turn, so that they do not skew the mechanistic surface (`latency`) """

    def open_scenario(self, scenario_id, *, state = None, timezone = None, conversations = None, persist = False):
        """ Opens a new scenario : whatever history the system keeps across sessions starts
            empty here (`None` when driven outside of the runner), or from the initial `state`
            of the scenario (`Scenario.state`, given only when declared). `timezone` : the
            calendar of the scenario (`Scenario.timezone`, given only when declared) ;
            `conversations` : the conversations its sessions name (given only when some do) ; `persist` : its
            conversations kept on a disk (e.g. its inner conversations, given only when it has some) """

    def open_session(self, time, *, lang = None, session_id = None, conversation = None, user = None, kind = None,
                     description = None, conv_name = None, audience = None, roles = None):
        """
            Opens a new scenario session starting at (virtual) `time`, whose prompts are in
            `lang` (`None` = the system's own default).

            `session_id` is the id of the session **in its source** (`ScenarioSession.id` : a
            dataset session id, a hand-authored label), `None` when it has none. A system that
            has a notion of session records it as its origin, so that what it remembers can be
            traced back to the source session (e.g. the LongMemEval evidence sessions).
            `conversation` / `user` / `kind` / `description` / `conv_name` : the conversation of the agent the session
            belongs to, the user of its turns, the kind of its conversation, what it is and its readable name ;
            `audience` : the people who may read its
            conversation (`None` in it : the user of the target) ; `roles` : the ids of the roles of its turns
            (`ScenarioSession`, given only when declared)
        """

    @abstractmethod
    def send(self, text, now):
        """
            Plays one user turn at virtual time `now` and returns a `dict` with :
                - predicted : the answer text (`None` if the turn was aborted)
                - surface   : free-form mechanistic observations (latency, tokens, ...)
            A turn of a room may name its author (`user`, given only when the scenario declares it) ; a turn may send
            images with its message (`images` : their paths, given only when the scenario declares some)
        """

    def ingest(self, text, answer, now):
        """
            Injects a **scripted** turn — the user `text` and the pre-written assistant `answer`
            at virtual time `now` — into the session history, without generating anything.

            May return a `dict` with a `surface` (the cost of the ingestion : latency, memory
            observation, ...), or `None` when there is nothing to observe
        """
        raise NotImplementedError('{} does not support scripted turns'.format(self.__class__.__name__))

    def observe(self, text, now, *, user = None, user_id = None):
        """
            Plays a message **heard** by the system without answer — the `text` of `user` (`None` : the user of the
            session, `user_id` : their stable id, given only when the scenario declares it) at virtual time `now`, in a room. May return a `dict` with a `surface` (the result of the recording,
            its cost), or `None`
        """
        raise NotImplementedError('{} does not support heard turns'.format(self.__class__.__name__))

    def inner_event(self, event, now, *, by = None, by_name = None, reason = None):
        """ An event of the inner conversation the conversation is suspended on (an approval, an interruption…), decided
            by `by`. May return a `dict` with a `surface` and the `inner_id` """
        raise NotImplementedError('{} does not support inner conversations'.format(self.__class__.__name__))

    def write_files(self, path, name, now):
        """ The folder `path` written as `name` in the folder the agents of the inner conversation the conversation is
            suspended on work in (as its agent would) """
        raise NotImplementedError('{} does not support inner conversations'.format(self.__class__.__name__))

    def resume(self, now):
        """ The resumption of the conversation suspended on an inner conversation : `{predicted, surface}` (as `send`)
            """
        raise NotImplementedError('{} does not support inner conversations'.format(self.__class__.__name__))

    def close_session(self):
        """
            Closes the current session. May return a `dict` with a `surface` (the cost of the
            close and the state it leaves, e.g. `close_latency` and the memory observation after
            the final fold), or `None` when there is nothing to observe
        """

    def drop_session(self):
        """
            Ends the last session of a scenario when nothing reads what its close would write (`final_close = False`,
            see `runner.play_scenario`). By default a regular close
        """
        return self.close_session()

    def close_scenario(self):
        """ Closes the current scenario (its history is dropped) """

    def close(self):
        """ Releases the target resources (end of run) """


class LLMTarget(Target):
    """
        A `BaseLLM` with, optionally, its memories (`memory`).

        The history is **per scenario**, like the bots' permanent conversation per channel :
        one in-memory `Conversation` spans the scenario (a blank agent), and each scenario
        session is a structural `Session` of it (`open_session` forces a new one, `close_session`
        closes it explicitly). What a turn actually sees of the past is decided by the context
        selectors of the model (`gen_params`, e.g. `messages_selector`) : the default recent
        window of the **current session** (the control group : ~0 cross-session recall by
        construction), or the whole conversation (`scope : conversation`) for a full-context
        baseline. `meta.history` records the policy.

        `model` is a name (resolved lazily through `models.get_pretrained`, so building the
        target imports nothing heavy) or an already-built instance exposing the
        `BaseLLM.infer` signature (`scripted_answer` included) — in which case its `name` is what `meta`
        records (the identifier that reloads it, and that the artifact resume guard checks).

        The prompt language is a per-session setting (`open_session(lang = ...)`, driven by
        `runner.run(lang = ...)` / the scenario language) : it overrides `gen_params['lang']`
        for every turn of the session — the memories' classifiers included, which read the turn
        `lang`.

        `open_session(session_id = ...)` (the id of the session in its source) is recorded in
        the structural `Session.metadata` as `source_session_id`, on the turn that actually
        opens the session — which is how a LongMemEval evidence session can be traced.

        A scenario of **several conversations** (`open_scenario(conversations = ...)`, the sessions naming theirs) is
        played on a temporary agent directory (its conversations persisted there, the agent-level stores shared by
        them : e.g. the layers of the `cards` memory), released and removed with the scenario ; `open_session(user =
        ...)` : the user of its turns.

        The initial `state` of a scenario (`open_scenario(state = ...)`) is meant for the memories
        that support it, through their configuration for this scenario (ignored otherwise : the
        baseline sees nothing of it) : with a `cards` memory in `memory`, the state (`cards` /
        `agenda`) is its `seed` for the scenario. The in-memory `Conversation` of a scenario has its
        `timezone` : the calendar the seeded dates are read in.

        `skills` is the source of the skills of the agent (see `models.nlu.tools.skills.SkillLibrary`, `None` : none),
        given to every request of a scenario : a scenario giving its `skills` or enabling tools (`state.tools`) is
        played on a temporary repository of skills (removed with it) — its skills (copied into its `skills/`) only,
        whatever the folders of the configuration.

        `memory` is the memory configuration (`dict`, e.g. `{'session_memory' : {...}}`, or
        `True` for the defaults), `None` = off (the baseline : the prompt is then
        byte-identical). The model resolves one `MemoryList` per session (`output['memories']`),
        and the target **waits for the memories' background jobs** after every turn (`flush`),
        so the decisions of turn N are applied before turn N + 1 : the run is deterministic
        whatever the scheduling. The per-turn `surface` then carries the memory observation
        (`session` / `segment` ids, working-memory content, decisions of the turn : `pin` /
        `new_topic`) next to the `Turn` surface (`context_digest` lists what was injected), and
        `gate_wait` : the time spent waiting for the classifiers (≈ their latency, as they are
        submitted at the end of the turn).

        **Inner conversations** : a scenario with inner conversations is played on a temporary agent directory
        (`persist`) ; the tools it enables (`state.tools`, names) are taken among the configured tools of the target
        (`tools`, e.g. the `tools` of the section `bot` of an experiment config) — a tool working on the skills given
        the skills of the scenario by the model. A turn (`send(in_inner = True)`) or a heard message of the inner
        conversation the conversation is suspended on, its events (`inner_event`), the files its agent writes
        (`write_files`, into the `workspace` its tool gives), and the resumption (`resume`) — the `roles` of the session
        given to every turn. An inner conversation turn without an inner conversation to play in is skipped
        (`surface.skipped`), so is a turn of the conversation while it is suspended on its inner conversation. `keep` :
        a folder keeping the agent directory of each such scenario (`{keep}/{scenario id}`, its cards, its inner
        conversations), read after the run.

        Scripted turns go through `BaseLLM.infer(scripted_answer = ...)` : the memories see
        them exactly like generated ones (session expiry, segment registration, classification
        of the scripted answer), and their `surface` records the ingestion cost
        (`ingest_latency`, classifier wait included) plus the memory observation.
    """

    # generation budget of the `warmup` call : enough to exercise the decoding loop
    warmup_max_new_tokens   = 16

    def __init__(self, model, *, memory = None, skills = None, tools = None, keep = None, final_close = True, ** gen_params):
        self._model = model
        self.final_close    = final_close
        # the folder keeping the agent directory of each scenario played on one (`{keep}/{scenario id}`, `None` : a
        # temporary one, removed with the scenario) : what its memories wrote, read after the run
        self.keep   = keep
        # the tools the scenarios may enable (`state.tools`), by name
        self.tools  = {_tool_name(spec) : spec for spec in tools or ()}
        # resolved once : the lazy `model` property replaces `_model` by the instance
        self.model_name = model if isinstance(model, str) else getattr(model, 'name', str(model))
        self.gen_params = gen_params
        self.memory_config  = memory
        self.skills_config  = skills

        self._conv  = None
        self._convs = {}                # the conversations of a scenario of several conversations, by name
        self._scenario_id   = None
        self._agent_dir     = None      # the temporary agent directory of a scenario of several conversations
        self._skills_dir    = None      # the temporary repository of skills of a scenario
        self._user  = None
        self._kind  = None
        self._description   = None
        self._conv_name = None
        self._audience  = None
        # the memory configuration of the current scenario (`memory_config` + its initial state), its skills
        self._memory    = memory
        self._skills    = skills
        self._last_now  = None
        self._lang      = None
        self._timezone  = None
        self._new_session   = False
        self._session_metadata  = None
        self._roles     = None
        self._tools     = None          # the tools of the current scenario (specs)
        self._inner_id  = None          # the inner conversation of the conversation : the last one opened
        self._requests  = collections.deque()   # the records of the requests of the runtime, not taken yet
        self._recorded  = None          # the runtime recording in it
        self._thread    = None          # the thread of the step in progress : the one of the passes of the turn

    @property
    def model(self):
        if isinstance(self._model, str):
            from models import get_pretrained

            self._model = get_pretrained(self._model)
        return self._model

    @property
    def meta(self):
        return {
            'type'  : 'llm',
            'model' : self.model_name,
            'history'   : 'scenario',
            'gen_params'    : self.gen_params,
            'components'    : {'memory' : self.memory_config, ** ({'skills' : self.skills_config} if self.skills_config else {})},
            ** ({'tools' : sorted(self.tools)} if self.tools else {}),
            ** ({} if self.final_close else {'final_close' : False})
        }

    def warmup(self):
        """
            One throwaway generation through the same prompt path as the measured turns (same
            `gen_params`, hence same templates), on a fresh conversation that is never persisted
            — only the generation budget is reduced.

            With the memory on, the turn goes through the memory configuration too, then its
            session is closed and the memories released : the lazily loaded components (e.g. the
            embedder of the episodic memory) and the background paths (classifier, final fold)
            are paid here, not by the first measured turn
        """
        from ..conversations import Conversation

        logger.info('Warming up {}'.format(self.model_name))
        conv = Conversation()
        output = self.model.infer(
            'Hello !', conv = conv, save = False, memory = self.memory_config or None,
            return_output = True,
            ** {** self.gen_params, 'max_new_tokens' : self.warmup_max_new_tokens}
        )
        if not self.memory_config: return

        memories = output.get('memories', None) if isinstance(output, dict) else None
        if memories: memories.flush()
        self.model.close_session(conv = conv)
        manager = getattr(self.model, '_memory_manager', None)
        if manager is not None: manager.pop(conv)

    def open_scenario(self, scenario_id = None, *, state = None, timezone = None, conversations = None, persist = False):
        from ..conversations import Conversation

        self.close_scenario()
        self._timezone  = timezone
        self._memory    = self._scenario_memory(state)
        self._skills    = self._scenario_skills(state)
        self._tools     = self._scenario_tools(state)
        self._scenario_id   = scenario_id

        if conversations or persist:
            if self.keep:
                self._agent_dir = os.path.join(self.keep, scenario_id or 'scenario')
                shutil.rmtree(self._agent_dir, ignore_errors = True)
                os.makedirs(self._agent_dir)
            else:
                self._agent_dir = tempfile.mkdtemp(prefix = 'scenario-')
            self._conv = self._conversation(None)
            return
        # in-memory (no `directory`) : never persisted, dropped with the scenario
        self._conv = Conversation(id = scenario_id, timezone = timezone) if scenario_id else Conversation(timezone = timezone)

    def _conversation(self, name):
        """ The conversation `name` of a scenario of several conversations (`None` : the conversation of the scenario),
            created in its agent directory at its first session """
        from ..conversations import Conversation

        if name not in self._convs:
            conv_id = '{}.{}'.format(self._scenario_id or 'scenario', name) if name else (self._scenario_id or 'scenario')
            self._convs[name] = Conversation(id = conv_id, timezone = self._timezone, directory = self._agent_dir)
        return self._convs[name]

    def open_session(self, time, *, lang = None, session_id = None, conversation = None, user = None, kind = None,
                     description = None, conv_name = None, audience = None, roles = None):
        if self._conv is None: self.open_scenario()
        self._roles     = dict(roles) if roles else None
        if self._agent_dir is not None: self._conv = self._conversation(conversation)
        elif conversation is not None:
            raise ValueError('The session names the conversation {!r} : open the scenario with its conversations'.format(conversation))
        self._user      = user
        self._kind      = kind
        self._description   = description
        self._conv_name = conv_name
        self._audience  = list(audience) if audience is not None else None
        self._last_now  = time
        self._lang      = lang
        # the next turn opens a new structural session (the previous one, if still active,
        # is closed explicitly), carrying the source session id in its metadata
        self._new_session   = True
        self._session_metadata  = {'source_session_id' : session_id} if session_id is not None else None

    def send(self, text, now, *, user = None, user_id = None, in_inner = False, images = None):
        if self._conv is None: self.open_session(now)
        self._last_now = now
        # the images of the message : items of its content, as the bots give them (`infer(image = …)`)
        media = {'image' : list(images)} if images else {}
        t0 = self._start_requests()

        if not in_inner and self._suspended_on() is not None:
            # a turn of a conversation suspended on its inner conversation is refused (`ConversationSuspended`)
            return self._skipped('suspended')
        if in_inner:
            if self._suspended_on() is None: return self._skipped()
            try:
                output = self.model.infer(
                    text, now = now, conv = self._conv, inner_id = self._suspended_on(), return_output = True,
                    memory = self._memory or None, ** self._turn_params(user, user_id, in_inner = True), ** media
                )
            except TurnRefused as e:
                # the inner conversation closed by an earlier turn (e.g. the agent abandoned it) : the next ones are
                # skipped
                if e.code != INNER_CLOSED: raise
                return self._skipped(INNER_CLOSED)
        else:
            output = self.model.infer(
                text, now = now, conv = self._conv, new_session = self._new_session,
                session_metadata = self._session_metadata,
                return_output = True, memory = self._memory or None, ** self._turn_params(user, user_id), ** media
            )
            self._new_session, self._session_metadata = False, None
        return self._turn_output(output, inner_id = self._suspended_on() if in_inner else None, turn_time = time.time() - t0)

    def _turn_output(self, output, *, inner_id = None, turn_time = None):
        """ `{predicted, surface, inner_id}` of the output of a turn : its memories awaited, the inner conversation it
            opened or was played in (`inner_id`) ; `turn_time` : the whole turn as its caller waits for it (the context, the
            tools and every pass), `requests` : what the runtime did meanwhile (`_take_requests`) """
        opened = output.get('inner', None)
        if isinstance(opened, dict) and opened.get('inner_id', None): self._inner_id = opened['inner_id']
        surface  = self._extract_surface(output)
        if turn_time is not None: surface['turn_time'] = turn_time
        for key in ('inner', 'inner_events', 'resumed'):
            if output.get(key, None): surface[key] = output[key]
        memories = output.get('memories', None)
        if memories:
            # the classifiers were submitted at the end of the turn : waiting for them is (almost)
            # their whole latency, the cost a live turn would see as extra GPU load
            t0 = time.time()
            memories.flush()
            surface['gate_wait'] = time.time() - t0
            surface['memory'] = memories.surface()
        surface.update(self._take_requests())

        return {
            'predicted' : output.get('predicted', None),
            'surface'   : surface,
            'inner_id'  : inner_id
        }

    def _suspended_on(self):
        """ The inner conversation the conversation is suspended on (`None` : not suspended) """
        suspended = getattr(self._conv, 'suspended', None) if self._conv is not None else None
        return (suspended or {}).get('inner_id', None)

    def _skipped(self, reason = 'no_inner'):
        logger.warning('[eval] A turn of an inner conversation is skipped : {}'.format(reason))
        return {'predicted' : None, 'surface' : {'skipped' : reason}, 'inner_id' : None}

    def _inner_memories(self, inner_id):
        """ The memories of the active session of the inner conversation `inner_id`, their jobs awaited : their surface
            """
        manager = getattr(self.model, '_memory_manager', None)
        if manager is None or not self._memory or inner_id is None: return None
        inner = self.model.conv_manager.get_inner(self._conv, inner_id)
        if inner.active_session is None: return None
        memories = manager.resolve(self._memory, inner, inner.active_session)
        memories.flush()
        return memories.surface()

    def inner_event(self, event, now, *, by = None, by_name = None, reason = None):
        inner_id = self._suspended_on()
        if inner_id is None: return self._skipped()
        self._last_now = now
        params = self._turn_params()
        try:
            result = self.model.inner_event(
                event, conv = self._conv, inner_id = inner_id, by = by, by_name = by_name, reason = reason, now = now,
                memory = self._memory or None, lang = params.get('lang', None), tools = params.get('tools', None),
                skills = params.get('skills', None)
            )
        except Exception as e:
            logger.warning('[eval] The event {} of {} is refused : {}'.format(event, inner_id, e))
            return {'surface' : {'refused' : str(e)}, 'inner_id' : inner_id}
        surface = {'event' : result['event'], 'status' : result['status'], 'name' : result.get('name', None)}
        memory  = self._inner_memories(inner_id)
        if memory: surface['memory'] = memory
        return {'surface' : surface, 'inner_id' : inner_id}

    def write_files(self, path, name, now):
        inner_id = self._suspended_on()
        if inner_id is None: return self._skipped()
        inner_convs = self.model.inner_conversations(
            conv = self._conv, tools = self._turn_params().get('tools', None),
            skills = self._turn_params().get('skills', None), inner_id = inner_id
        )['inner_conversations']
        workspace = next((view.get('workspace', None) for view in inner_convs if view['inner_id'] == inner_id), None)
        if not workspace: return {'surface' : {'skipped' : 'no_workspace'}, 'inner_id' : inner_id}
        target = os.path.join(workspace, name)
        if os.path.exists(target): shutil.rmtree(target)

        from ..tools.skills import copy_skill

        copy_skill(path, target)
        return {'surface' : {'files' : name}, 'inner_id' : inner_id}

    def resume(self, now):
        if self._suspended_on() is None: return self._skipped('not_suspended')
        self._last_now = now
        t0 = self._start_requests()
        params = {k : v for k, v in self._turn_params().items() if k not in ('user', 'user_id')}
        output = self.model.infer(
            None, resume = True, now = now, conv = self._conv, return_output = True, memory = self._memory or None,
            ** params
        )
        return {** self._turn_output(output, turn_time = time.time() - t0), 'inner_id' : None}

    def ingest(self, text, answer, now, *, user = None, user_id = None):
        """
            Replays the scripted exchange through `BaseLLM.infer(scripted_answer = ...)` (both
            messages tagged `scripted` in the log) : the next generated turns see it as regular
            history, and the memory layer processes it like a live turn. The generation
            parameters of `gen_params` are ignored by the model for a scripted turn. The
            returned `surface` is the cost of the ingestion — `ingest_latency` (the classifier
            wait included, as the target waits for it) and the memory observation
        """
        if self._conv is None: self.open_session(now)
        self._last_now = now

        t0 = self._start_requests()
        output = self.model.infer(
            text, scripted_answer = answer, now = now, conv = self._conv,
            new_session = self._new_session, session_metadata = self._session_metadata,
            return_output = True, memory = self._memory or None, ** self._turn_params(user, user_id)
        )
        self._new_session, self._session_metadata = False, None

        surface  = {}
        memories = output.get('memories', None)
        if memories:
            memories.flush()
            surface['memory'] = memories.surface()
        surface['ingest_latency'] = time.time() - t0
        surface.update(self._take_requests())

        return {
            'predicted' : output.get('predicted', answer),
            'surface'   : surface
        }

    def observe(self, text, now, *, user = None, user_id = None, in_inner = False):
        """
            Records the heard message through `BaseLLM.observe` : in the open session of the scenario session only (a
            heard message never opens one — the first turn does), or in the inner conversation the conversation is
            suspended on (`in_inner`). The `surface` holds the result of the recording (`heard`), its cost
            (`ingest_latency`, the jobs of the memories awaited) and the memory observation
        """
        if self._conv is None: self.open_session(now)
        self._last_now = now
        params = self._turn_params(user, user_id)

        t0 = self._start_requests()
        if in_inner:
            inner_id = self._suspended_on()
            if inner_id is None: return self._skipped()
            try:
                result = self.model.observe(
                    text, now = now, conv = self._conv, inner_id = inner_id, memory = self._memory or None,
                    user = params.get('user', None), user_id = params.get('user_id', None), tools = params.get('tools', None),
                    skills = params.get('skills', None), lang = params.get('lang', None)
                )
            except TurnRefused as e:
                if e.code != INNER_CLOSED: raise
                return self._skipped(INNER_CLOSED)
            surface = {'heard' : {k : result.get(k, None) for k in ('heard', 'reason', 'name')}}
            memory  = self._inner_memories(inner_id)
            if memory: surface['memory'] = memory
            surface['ingest_latency'] = time.time() - t0
            surface.update(self._take_requests())
            return {'predicted' : None, 'surface' : surface, 'inner_id' : inner_id}

        result = {'heard' : False, 'reason' : 'no_session'}
        if not self._new_session:
            result = self.model.observe(
                text, now = now, conv = self._conv, memory = self._memory or None, user = params.get('user', None),
                user_id = params.get('user_id', None), kind = params.get('kind', None)
            )

        surface = {'heard' : {k : result.get(k, None) for k in ('heard', 'reason')}}
        manager = getattr(self.model, '_memory_manager', None)
        session = self._conv.active_session
        if result.get('heard', False) and manager is not None and self._memory and session is not None:
            memories = manager.resolve(self._memory, self._conv, session)
            memories.flush()
            surface['memory'] = memories.surface()
        surface['ingest_latency'] = time.time() - t0
        surface.update(self._take_requests())
        return {'predicted' : None, 'surface' : surface}

    def close_session(self):
        """
            Explicit close of the scenario session (its memory, if any, is closed with it). The
            returned `surface` holds `close_latency` (the close waits for the memories' jobs,
            the final fold of the summaries included : what the first turn after an implicit
            close waits for) and, with the memory on, the memory observation after the close
        """
        output = None
        if self._suspended_on() is not None:
            logger.warning('[eval] The session ends while its conversation is suspended on {}'.format(self._suspended_on()))
            output = {'surface' : {'suspended' : self._suspended_on()}}
        elif self._conv is not None and self._last_now is not None:
            t0 = self._start_requests()
            closed = self.model.close_session(self._last_now, conv = self._conv, return_output = True) or {}
            surface = {'close_latency' : time.time() - t0}
            memories = closed.get('memories', None) if isinstance(closed, dict) else None
            if memories: surface['memory'] = memories.surface()
            surface.update(self._take_requests())
            output = {'surface' : surface}

        self._lang = None
        self._new_session = False
        self._session_metadata = None
        return output

    def drop_session(self):
        """
            The session is left open, its memories released with the scenario (`close_scenario`) : the jobs of its last
            turn are already applied, those of a close (final fold, writing of the cards, gate) never launched. A
            regular close when the agent directory is kept (`keep` : its cards are read after the run), or when the
            conversation is suspended
        """
        if self.keep or self._suspended_on() is not None: return self.close_session()

        self._lang = None
        self._new_session = False
        self._session_metadata = None
        return {'surface' : {'dropped' : True}}

    def close_scenario(self):
        # releases the memory of a session left open (e.g. an interrupted scenario)
        manager = getattr(self._model, '_memory_manager', None) if not isinstance(self._model, str) else None
        if manager is not None:
            for conv in [self._conv, * self._convs.values()]:
                if conv is not None: manager.pop(conv)
        if self._agent_dir is not None:
            if manager is not None: manager.release_directory(self._agent_dir)
            if not self.keep: shutil.rmtree(self._agent_dir, ignore_errors = True)
        if self._skills_dir is not None:
            from ..tools.skills import SkillLibrary

            SkillLibrary.release(self._skills_dir)
            shutil.rmtree(self._skills_dir, ignore_errors = True)
        self._conv      = None
        self._skills_dir    = None
        self._tools     = None
        self._inner_id    = None
        self._roles     = None
        self._convs     = {}
        self._agent_dir = None
        self._scenario_id   = None
        self._user      = None
        self._kind      = None
        self._description   = None
        self._conv_name = None
        self._audience  = None
        self._memory    = self.memory_config
        self._skills    = self.skills_config
        self._last_now  = None
        self._lang      = None
        self._timezone  = None
        self._new_session   = False
        self._session_metadata  = None

    def close(self):
        self.close_scenario()
        if self._recorded is not None:
            self._recorded.perf_recorder = None
            self._recorded = None

    def _scenario_memory(self, state):
        """ The memory configuration of a scenario : `memory_config`, its `cards` memory (if any)
            seeded with the initial `state` of the scenario """
        config = self.memory_config
        if not state or not isinstance(config, dict) or not config.get('cards', None): return config

        cards = config['cards'] if isinstance(config['cards'], dict) else {}
        seed  = {'cards' : list(state.get('cards', None) or []), 'agenda' : list(state.get('agenda', None) or [])}
        if state.get('shared', None): seed['shared'] = {layer : list(layer_cards) for layer, layer_cards in state['shared'].items()}
        return {** config, 'cards' : {** cards, 'seed' : seed}}

    def _scenario_tools(self, state):
        """ The configured tools a scenario enables (`state.tools`) : a name, or `{tool : name, ** kwargs}` (the
            configured spec of the tool with `kwargs` over it) """
        specs = (state or {}).get('tools', None)
        if not specs: return None
        names   = [spec['tool'] if isinstance(spec, dict) else spec for spec in specs]
        unknown = [name for name in names if name not in self.tools]
        if unknown: raise ValueError('The scenario enables tools the target has not : {}'.format(unknown))
        tools = []
        for name, spec in zip(names, specs):
            configured = self.tools[name]
            if isinstance(spec, dict) and len(spec) > 1:
                if not isinstance(configured, (dict, str)):
                    raise ValueError('The tool {!r} of the target is an instance : a scenario cannot change it'.format(name))
                base = configured if isinstance(configured, dict) else {'tool' : configured}
                configured = {** base, ** {k : v for k, v in spec.items() if k != 'tool'}}
            tools.append(configured)
        return tools

    def _scenario_skills(self, state):
        """ The skills of a scenario : `skills_config`, on a temporary repository of skills when the scenario gives its
            skills or enables tools (the skills of its state, if any, copied into its `skills/`) """
        options = self.skills_config
        state   = state or {}
        if not options or (state.get('skills', None) is None and not state.get('tools', None)): return options

        from ..tools.skills import relocated_source

        self._skills_dir = tempfile.mkdtemp(prefix = 'skills-')
        skills = state.get('skills', None) or {}
        return relocated_source(options, self._skills_dir, source = skills.get('path', None), names = skills.get('names', None) or ())

    def _turn_params(self, user = None, user_id = None, *, in_inner = False):
        """ The per-turn kwargs : `gen_params` with the session prompt language, its user (`user` : the author of a
            turn of a room, else the user of the session ; `user_id` : their stable id, when declared), the kind of its conversation, its description, its
            audience and the scenario time zone applied """
        params = self.gen_params
        if self._lang is not None:
            params = {** params, 'lang' : self._lang}
        user = user if user is not None else self._user
        if user is not None:
            params = {** params, 'user' : user}
        if user_id is not None:
            params = {** params, 'user_id' : user_id}
        if self._kind is not None and not in_inner:
            params = {** params, 'kind' : self._kind}
        if self._roles:
            params = {** params, 'roles' : self._roles}
        if self._tools:
            params = {** params, 'tools' : list(params.get('tools', None) or []) + list(self._tools)}
        if self._skills:
            params = {** params, 'skills' : self._skills}
        if self._description is not None:
            params = {** params, 'description' : self._description}
        if self._conv_name is not None:
            params = {** params, 'conv_name' : self._conv_name}
        if self._audience is not None:
            # `None` : the user of the target (the default user of its turns)
            default  = self._user if self._user is not None else self.gen_params.get('user', None)
            audience = [person if person is not None else default for person in self._audience]
            params   = {** params, 'audience' : list(dict.fromkeys(str(p) for p in audience if p is not None))}
        if self._timezone is not None:
            params = {** params, 'timezone' : self._timezone}
        return params

    def _start_requests(self):
        """ Records the requests of the runtime from now on, when it can (`perf_recorder`), those of an earlier step
            forgotten. Returns the time """
        runtime = getattr(self.model, 'model', None)
        if self._recorded is None and getattr(runtime, 'perf_recorder', False) is None:
            runtime.perf_recorder = self._requests.append
            self._recorded = runtime
        self._requests.clear()
        self._thread = threading.current_thread().name
        return time.time()

    def _take_requests(self):
        """
            `{requests : [...]}`, what the runtime did since `_start_requests`, in the order of their ends (`{}` : nothing, or
            a runtime recording nothing) : the `REQUEST_KEYS` of each request, `background` for those of the memories (run by
            another thread than the turn) — the others are the passes of the turn
        """
        requests = []
        while self._requests:
            record  = self._requests.popleft()
            request = {key : record[key] for key in REQUEST_KEYS if record.get(key, None) is not None}
            request = {key : round(value, 5) if isinstance(value, float) else value for key, value in request.items()}
            if record.get('thread', None) != self._thread: request['background'] = True
            requests.append(request)
        return {'requests' : requests} if requests else {}

    def _extract_surface(self, output):
        """
            Collects the mechanistic `Turn` surface of the turn : `latency` / input tokens / `n_input_chars` (the length
            of the prompt, comparable between two tokenizers) from the `infer` output, the fields only persisted in the
            assistant message metadata (`METADATA_KEYS`, `context` — see `Turn.answer_metadata`), and the native calls
            of its tool rounds (`tool_rounds` : their name, arguments and error)
        """
        surface = {}
        if output.get('latency', None) is not None:
            surface['latency'] = output['latency']
        if output.get('input_tokens', None) is not None:
            surface['n_input_tokens'] = int(len(output['input_tokens']))
        if isinstance(output.get('prompt', None), str): surface['n_input_chars'] = len(output['prompt'])

        messages = getattr(output.get('session', None), 'messages', None) or []
        if messages and messages[-1].role == 'assistant':
            metadata = messages[-1].metadata
            for key in METADATA_KEYS:
                if metadata.get(key, None) is not None: surface[key] = metadata[key]
            if metadata.get('context', None) is not None: surface['context_digest'] = metadata['context']

        # the calls of the turn (their name, arguments and error : their outputs are in the prompt of the next passes)
        if output.get('tool_rounds', None):
            surface['tool_rounds'] = [{
                'index' : record.get('index', None), 'mode' : record.get('mode', None),
                'calls' : [
                    {'name' : call.get('name', None), 'arguments' : call.get('arguments', None), 'error' : call.get('error', None)}
                    for call in record.get('calls', None) or []
                ]
            } for record in output['tool_rounds']]
        return surface


def _tool_name(spec):
    """ The name of a configured tool : `{tool : name, ...}`, a name, or a `Tool` """
    if isinstance(spec, dict): return spec['tool']
    return spec if isinstance(spec, str) else spec.name

def build_target(experiment, *, model = None):
    """
        Builds the `Target` described by an experiment config :
        the per-role models (`roles.conversation.{model, gen_params}`) and the pipeline
        components toggled by the ablation (`components.memory`, absent / `null` = off). The
        `templates` entry (a path or a list of paths, relative to the working directory like the
        scenarios) registers prompt templates first (`prompts.load_templates`, e.g. the persona of
        the `task` of the `gen_params`)

        `model` overrides the `roles.conversation.model` entry with an already-built instance
        (e.g. a TRT-LLM engine loaded with runtime-specific kwargs `get_pretrained` cannot
        guess) : everything else (`gen_params`, `components`) still comes from the config, and
        the instance `name` is what the target `meta` records

        `final_close : false` = the last session of a scenario is not closed when nothing reads what its close writes
        (faster, see `runner.play_scenario`) ; recorded in the `meta` : a run never mixes both
    """
    target_type = experiment.get('target', 'llm')
    if target_type == 'llm':
        role = (experiment.get('roles', None) or {}).get('conversation', None) or {}
        if 'model' not in role:
            raise ValueError(
                'The experiment config requires a `roles.conversation.model` entry : {}'.format(
                    experiment
                )
            )
        if 'lang' in (role.get('gen_params', None) or {}):
            raise ValueError(
                'The prompt language is not an experiment setting anymore : remove '
                '`roles.conversation.gen_params.lang` and use `run(lang = ...)` (default : the '
                'language of each scenario)'
            )

        templates = experiment.get('templates', None) or []
        if templates:
            from ..prompts import load_templates

            for path in [templates] if isinstance(templates, str) else templates: load_templates(path)

        components = experiment.get('components', None) or {}
        # the packages of the configured tools (e.g. the tools of the application) : found by their names from now on
        if components.get('tool_packages', None):
            from ..tools import register_packages

            register_packages(components['tool_packages'])
        # the tools a scenario may enable (`state.tools`) : those of the section `bot` of the config (never offered
        # otherwise)
        tools = (experiment.get('bot', None) or {}).get('tools', None)
        return LLMTarget(
            role['model'] if model is None else model,
            memory  = components.get('memory', None) or None,
            skills  = components.get('skills', None) or None,
            ** ({'tools' : tools} if tools else {}),
            ** ({} if experiment.get('final_close', True) else {'final_close' : False}),
            ** (role.get('gen_params', None) or {})
        )

    raise ValueError('Unknown target type : {}'.format(target_type))
