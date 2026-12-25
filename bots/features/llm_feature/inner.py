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
    The inner conversations of the agent, on the side of the bot : `InnerConversations`, owned by the `LLMFeature` (its
    hooks `exchange_hold`, `inner_conversations` and `inner_action`), and `AgentMember`, an agent taking part in them.

    An inner conversation (`models.nlu.conversations.InnerConversation`) is opened by a call of a tool of the agent (an
    `InnerTool`) in the turn of an exchange : its conversation is **suspended** until it
    closes, then **resumes** with its outcome. On the side of the bot :
        - the clients of its channel see it (`InnerEvent` : `opened`, `changed`, `resumed`), its exchanges are those of
          its channel with its name (`Message.inner`, keyed by `channel_key`) ;
        - nothing is recorded in the suspended conversation until it resumes : its exchanges are **held** before its
          lock (`exchange_hold`), the messages heard in it **deferred** (`defer`). Once it resumed, they are released
          under its lock, in their order : the deferred messages heard, the held texts **merged** into the last one (its
          turn answers them all : `MERGED`, the others closed `heard`), the other inputs (a voice) run as they are ;
        - its close (an approval, the agent ending it, its idle timeout, an abandon) opens the exchange of the
          **resumption** (`resume-{call id}`, the data `RESUME`, answered by the text mode : the result of the inner
          conversation is the one its tool gave). A resumption that failed is opened again by the next exchange of the
          conversation, so is the resumption missed by a restart of the bot. A close whose event was missed is found
          when the inner conversation is read again (`refresh`, after each exchange of it) ;
        - the people decide its events (`inner_action`) : who may decide one is checked by the model (`TurnRefused`) ;
        - an inner conversation waiting for the approval of its opening (`proposed`) or open is interrupted by its idle
          timeout (`InnerPolicy.idle_timeout`) : a conversation is never suspended for ever ;
        - its agents (`AgentMember`, built by the `agents` factories of the `LLMFeature`) are started when it opens (or
          when the bot starts again while it is open), in the folder its tool gives them (`workspace`), with what it gives
          them besides (`resources` of the view, e.g. the repository they read), told each final
          message of it (whether it addresses them, by the decision of speech of their names), stopped when it closes.
          Their messages go through the decision of speech of the agent of the bot like any other (answered when they
          address it, else heard, see `AgentMember.say`). An agent opened from a DM starts with the person of the DM as
          its interlocutor : the message of this person following its first message continues the exchange with it,
          without naming it, within `agent_thread_window` seconds ;
        - **the cap of the exchanges between agents** (`budget.max_agent_exchanges` of its policy, `MAX_AGENT_EXCHANGES`
          when it has agents) : after that many messages of agents (its agents, the agent of the bot) in a row without a
          message of a person, nobody answers anymore — it waits for a person (`waiting`), until the next message of one ;
        - its **name** (given by its tool once it knows it, e.g. the skill its agent wrote) and whether its delivery has
          something to review (`reviewable`), read from the model (`inner_conversations`) : its clients told when they
          change (`refresh`, after each exchange of it).
        - **what its tool shows of it** (`display` : a draft, a board) : its clients told as soon as a call changes it
          (`_displayed`), then at the end of the exchange (what an aborted turn showed is taken back) ;
                    Its **review** (what its approvers read, and the texts they may edit, given by its tool) is read on demand
          (`review`) : an approval names the version reviewed (`reviewed`) and carries the edits (`edits`), refused
          while one of its agents works (`inner_busy`) ;
        - **what its agents do** (`AgentMember.activity`, e.g. the file a coding agent edits) : its clients told
          (`InnerEvent` `activity`), and the events of its journal told to its agents (`AgentMember.on_event` : a
          refusal of the delivery with its reason, the edits of an approver) ;
        - its **kind of speech** (`speech_kind`) : the rule of a DM when a single person speaks in it without agent (the
          agent of the bot answers every message), the rule of a room otherwise (it answers when it is addressed, or
          continues the exchange of its interlocutor).

    Its state (the suspended conversations, the status of their inner conversation) is read from the disk at its first
    use, then kept by the events of the turns and of the actions.
"""

import os
import time
import asyncio
import logging
import dataclasses

from ...core.events import (
    AGENT_ACTIVITY, APPROVE_CLOSE, CHANGED, INNER_BUSY, INNER_CLOSED, INNER_EDITS, INNER_REVIEW, INNER_STALE, INNER_STATUS,
    IN_INNER, OPENED, REFUSE_CLOSE, RESUMED, TEXT, UNAUTHORIZED, USER, Activity, ExchangeStatus, InnerEvent, MessageEvent
)
from ...core.displays import client_display
from ...core.exchange import MERGED, RESUME, RESUME_INNER, ExchangeError
from ...core.message import DM_KIND, GROUP_KIND, channel_key, conversation_kind
from ..speech import SpeechRule, author_of
from . import sessions
from .sessions import event_record

logger = logging.getLogger(__name__)

# the status of an inner conversation (`models.nlu.conversations.inner`)
PROPOSED    = 'proposed'
OPEN        = 'open'
PENDING     = 'pending_validation'
ACTIVE_STATUSES = (OPEN, PENDING)
CLOSED_STATUSES = ('delivered', 'refused', 'abandoned', 'interrupted')

# the event of the model interrupting an inner conversation (its idle timeout)
INTERRUPT   = 'interrupt'
# the messages of agents in a row without a message of a person, in an inner conversation with agents (the default of
# `budget.max_agent_exchanges` of its policy)
MAX_AGENT_EXCHANGES = 3
# the prefix of the ids of the agents taking part in an inner conversation (e.g. `agent:claude`)
AGENT_PREFIX    = 'agent:'
# the author of the messages of the agent of the bot (the model's `AGENT_ACTOR`) for the decision of speech of an agent
AGENT_ACTOR_ID  = '@agent'
# how long the exchange with an agent lasts after its message, in seconds (the thread of its decision of speech) : the
# message of an agent is long to read (a plan, a report)
AGENT_THREAD_WINDOW = 1800.

# the code of the exchange error of a refusal of the model on an inner conversation (`INNER_STATUS` by default)
REFUSALS    = {
    'speaker' : UNAUTHORIZED, 'approver' : UNAUTHORIZED, 'inner_status' : INNER_STATUS, 'inner_closed' : INNER_CLOSED,
    'unknown_inner' : INNER_CLOSED, 'edits_invalid' : INNER_EDITS, 'review_stale' : INNER_STALE,
    'review_failed' : INNER_REVIEW
}

class ResumptionFailed(ExchangeError):
    """ The conversation could not resume after its inner conversation : the exchanges it held fail with it """

class AgentMember:
    """
        An agent taking part in an inner conversation besides its people and the agent of the bot (e.g. a coding agent,
        an id `agent:…` of the policy of the tool) : started when the inner conversation opens (or when the bot starts
        again while it is open), in the folder its tool gives (`workspace`, `None` : none), told each final message of
        it and the events of its journal (`on_event`), stopped when it closes. A subclass implements `start`, `deliver`
        and `stop`, speaks with `say`, tells what it does with `activity`, and says whether it works (`busy` : the
        delivery waits). The result of the inner conversation is the one of its tool, never of its agents. An agent of the
        model prompted by the bot : `agents.PromptedMember`.

        Arguments :
            - id    : its id (the one of the policy of the tool, e.g. `agent:claude`)
            - name  : the name its messages carry (default : the end of its id)
    """
    def __init__(self, id, *, name = None):
        self.id     = str(id)
        self.name   = name or self.id.split(':')[-1]

        # set by `InnerConversations` before `start` : the folder its tool gives it to work in (`workspace`), its own
        # folder in the inner conversation (`directory`, its state : `{inner}/agents/{name}`)
        self.conversations  = None
        self.origin = None
        self.view   = None
        self.workspace  = None
        self.directory  = None
        # the decision of speech of its names (who addresses it), and the author of the last message addressing it (at
        # its start : the person of the DM it was opened from)
        self.speech     = None
        self.addresser  = None

    @property
    def busy(self):
        """ Whether it works (e.g. a run in progress) : its work may change, the delivery waits """
        return False

    def __repr__(self):
        return '<{} {}>'.format(self.__class__.__name__, self.id)

    async def start(self, view, *, restarted = False):
        """ The inner conversation `view` (see `sessions.inner_view`) opens, or is open when the bot starts again
            (`restarted`) """

    async def deliver(self, event, *, addressed = False):
        """ A final `MessageEvent` of the inner conversation, of someone else (its author : `user`, `user_id`, none for
            the agent of the bot) : `addressed`, whether it addresses this agent (the decision of speech of its name : a
            mention, its name, or the next message of its interlocutor ; a message of the agent of the bot by its name
            only) """

    async def on_event(self, event):
        """ An event of the journal of the inner conversation, while it goes on (`{event, by, by_name, time, status,
            reason, edits, edited_by, edited_by_name}`, see `InnerEvent.event`) """

    async def stop(self, status):
        """ The inner conversation is over (its final `status`) """

    async def activity(self, action = None, target = None):
        """ Tells the clients what it is doing (`action`, e.g. `edit`, on `target`, e.g. a file), `None` : nothing """
        if self.conversations is None: return
        await self.conversations.agent_activity(self, action, target)

    async def say(self, text, *, answer = None):
        """ A message of the agent in the inner conversation : answered by the agent of the bot when the decision of
            speech retains it (`answer = None` : it names the agent of the bot, …), else heard — `answer` forces it.
            Returns its exchange """
        if self.conversations is None: raise RuntimeError('{} is not in an inner conversation'.format(self))
        return await self.conversations.agent_says(self, text, answer = answer)

class InnerConversations:
    """
        Arguments :
            - llm   : the `LLMFeature` (its bot, its model actions, its configuration)
            - agents    : `{agent id : factory(agent id) -> AgentMember}`, the agents the policies of the tools may name
            - agent_thread_window   : how long the exchange with an agent lasts after its message, in seconds (the
              `thread_window` of the decision of speech of its names)
    """
    def __init__(self, llm, *, agents = None, agent_thread_window = AGENT_THREAD_WINDOW):
        self.llm    = llm
        self.agents = dict(agents or {})
        self.agent_thread_window    = agent_thread_window

        self._suspended = None      # `{conv_id : {inner, call_id, tool, exchange_id}}` (read at the first use)
        self._status    = {}        # `{(conv_id, inner) : status}`
        self._origins   = {}        # `{conv_id : bare message of the conversation}`
        self._resumed   = {}        # `{conv_id : Future}` : set when the conversation resumes (or fails to)
        self._resuming  = set()     # the conversations whose resumption runs
        self._releasing = set()     # the conversations resumed, whose held inputs are not released yet
        self._pending   = {}        # `{conv_id : [Exchange | (message, exchange_id)]}` : the held / deferred inputs
        self._members   = {}        # `{(conv_id, inner) : [AgentMember]}`
        self._timers    = {}        # `{(conv_id, inner) : (TimerHandle, timeout)}`
        self._views     = {}        # `{(conv_id, inner) : view}` : the last view read of each inner conversation
        self._streaks   = {}        # `{(conv_id, inner) : n}` : the messages of agents since the last one of a person
        self._waiting   = set()     # the inner conversations waiting for a person (the cap of their agents)
        self._activities    = {}    # `{(conv_id, inner) : {agent, name, action, target}}` : what their agents do
        self._agent_rule    = None  # the names of the agent of the bot (a message opening with one is never an agent's)
        self._live      = set()     # the inner conversations showing what a turn did not commit yet
        self._restored  = False

    @property
    def bot(self):
        return self.llm.bot

    def attach(self, bot):
        """ Listens to the messages of the inner conversations (their idle timeout, their agents), when `bot` has
            listeners """
        add_listener = getattr(bot, 'add_listener', None)
        if add_listener is not None: add_listener(self._listen)

    def suspended(self):
        """ `{conv_id : {inner, call_id, tool, exchange_id}}` : the conversations suspended on an inner conversation """
        self._ensure_state()
        return self._suspended

    def is_suspended(self, conv_id):
        return str(conv_id) in self.suspended()

    def speech_kind(self, origin):
        """ The kind of the speech of the inner conversation of `origin` : `dm` when a single person may speak in it,
            without agent (the agent of the bot answers every message), else `group` (the rule of a room) — the kind of
            its conversation while it is unknown """
        kind = conversation_kind(origin)
        view = self._views.get((self.conv_id_of(origin), getattr(origin, 'inner', None)), None)
        if view is None or kind == GROUP_KIND: return kind
        speakers = view.get('speakers', None)
        if speakers is None: return GROUP_KIND
        people = [speaker for speaker in speakers if not str(speaker).startswith(AGENT_PREFIX)]
        return DM_KIND if len(people) <= 1 and not view.get('agents', None) else GROUP_KIND

    def can_host(self, origin):
        """ Whether an inner conversation may be opened from the conversation of `origin` : a DM (the resumption of a room
            is not supported yet) out of an inner conversation, on a platform whose clients show them
            (`Platform.inner_conversations`) — the agent is offered no tool opening one elsewhere """
        if origin is None or getattr(origin, 'inner', None) is not None or not getattr(origin, 'is_dm', False): return False
        platform_of = getattr(self.bot, 'platform_of', None)
        try:
            platform = platform_of(origin) if platform_of is not None else None
        except LookupError:
            return False
        return bool(getattr(platform, 'inner_conversations', False))

    def name_of(self, conv_id, inner):
        """ The name of the inner conversation `inner` of `conv_id` (`None` : none yet, or unknown) : the one of its last
            view, else read from the disk """
        view = self._views.get((str(conv_id), inner), None)
        if view is None and self.llm.agent_dir: view = sessions.load_inner(self.llm.agent_dir, str(conv_id), inner)
        return (view or {}).get('name', None)

    def suspension_of(self, origin):
        """ The suspension of the conversation of `origin` (`None` : not suspended, or an inner conversation) """
        if getattr(origin, 'inner', None) is not None: return None
        return self.suspended().get(self.conv_id_of(origin), None)

    ##############################
    #           Hooks            #
    ##############################

    def exchange_hold(self, exchange):
        """ What an exchange of a conversation suspended on an inner conversation waits for : its resumption (`None` :
            not held — an exchange of an inner conversation, the resumption itself, a conversation not suspended) """
        if exchange.inner is not None or RESUME in exchange.data: return None
        conv_id = self.conv_id_of(exchange.origin)
        state   = self.suspended().get(conv_id, None)
        if state is None and conv_id not in self._releasing: return None
        pending = self._pending.setdefault(conv_id, [])
        if exchange not in pending: pending.append(exchange)
        return self._held(exchange, conv_id, state)

    def defer(self, message, exchange_id = None):
        """ Keeps `message`, heard in a suspended conversation, until it resumes (heard then, in its order with the held
            exchanges) : whether it was kept (`False` : its conversation is not suspended) """
        if getattr(message, 'inner', None) is not None: return False
        conv_id = self.conv_id_of(message)
        if conv_id not in self.suspended() and conv_id not in self._releasing: return False
        self._pending.setdefault(conv_id, []).append((message, exchange_id))
        return True

    def _holding(self, conv_id):
        """ Whether the inputs of `conv_id` wait : suspended, or resumed but not released yet """
        return conv_id in self.suspended() or conv_id in self._releasing

    async def inner_conversations(self, origin):
        """ The inner conversations of the conversation of `origin` its clients show (see `sessions.inner_conversations`),
            the authors of the events of their journal named """
        self._ensure_state()
        conv_id = self.conv_id_of(origin)
        views   = await self.bot._execute(sessions.inner_conversations, self.llm.agent_dir, conv_id)
        views   = await self._details(conv_id, views)
        for view in views:
            self._keep(conv_id, view)
            self._views[(conv_id, view['inner'])] = view
        return [self._named(view) for view in views]

    async def inner_action(self, origin, action, *, reason = None, edits = None, reviewed = None):
        """
            The action `action` of the author of `origin` on its inner conversation (`origin.inner`) : the event of the
            model of the same name (`BaseLLM.inner_event`), decided by its person, under the lock of the inner
            conversation (the agent learns it in a heard message). A decision of its delivery (`approve_close` /
            `refuse_close`) may name the version of the review it was taken on (`reviewed`) and carry the `edits` of the
            delivery (`{key : text}`), refused while one of its agents works. Raises an `ExchangeError` (`unauthorized` :
            not one who may decide it, `inner_status` : invalid in its status, `inner_closed` : closed, `inner_busy` :
            an agent works, `inner_edits` : edits refused, its reason in the detail, `inner_stale` : the delivery changed
            since it was reviewed, `inner_review` : its tool could not make the review of an approval). Returns
            `{inner, status}`
        """
        from models.nlu.base_llm import INNER_EVENT
        from models.nlu.conversations import TurnRefused

        self._ensure_state()
        conv_id, by = self.llm.identity(origin)
        await self.llm.ensure_started(origin)
        async with self.bot.conversation_lock(origin):
            if action in (APPROVE_CLOSE, REFUSE_CLOSE) and (edits or action == APPROVE_CLOSE):
                busy = [member for member in self._members.get((str(conv_id), origin.inner), ()) if member.busy]
                if busy: raise ExchangeError(INNER_BUSY, '{} works in {}'.format(busy[0].name, origin.inner))
            try:
                result = await self.llm._run_action(
                    INNER_EVENT,
                    conv_id = conv_id,
                    inner_id = origin.inner,
                    event   = action,
                    by      = str(by) if by is not None else None,
                    by_name = self.llm.tables.speaker_label(origin, by, user_id = origin.user_id),
                    reason  = reason,
                    now     = time.time(),
                    memory  = self.llm.config.get('memory', None),
                    lang    = self.bot.lang,
                    tools   = self.llm.config.get('tools', None),
                    edits   = edits or None,
                    reviewed    = reviewed
                )
            except TurnRefused as e:
                raise ExchangeError(REFUSALS.get(e.code, INNER_STATUS), e.message or str(e))

        logger.info('[inner] {} of {} in {}/{} : {}'.format(action, by, conv_id, origin.inner, result['status']))
        await self._changed(conv_id, origin.inner, result['event'], origin = parent_origin(origin))
        return {'inner' : origin.inner, 'status' : result['status']}

    async def review(self, origin):
        """
            The review of the delivery of the inner conversation of `origin` (given by its tool, `InnerTool.review` :
            `{preview, editable, version}`, `None` : nothing to review, its preview as the clients read it :
            `client_review`), for one who decides it — its texts in the language of the bot, and
            whether one of its agents works (`busy`). Raises an `ExchangeError`
            (`unauthorized` : not one who approves its delivery, `inner_closed` : unknown or closed)
        """
        from models.nlu.base_llm import INNER_CONVERSATIONS

        self._ensure_state()
        conv_id, by = self.llm.identity(origin)
        view = self._views.get((str(conv_id), origin.inner), None) or await self._view(str(conv_id), origin.inner)
        if view is None or view.get('status', None) not in ACTIVE_STATUSES:
            raise ExchangeError(INNER_CLOSED, 'No active inner conversation {}'.format(origin.inner))
        approvers = (view.get('approvers', None) or {}).get('close', None)
        if approvers is not None and (by is None or str(by) not in [str(a) for a in approvers]):
            raise ExchangeError(UNAUTHORIZED, '{} does not approve the delivery of {}'.format(by, origin.inner))
        await self.llm.ensure_started(origin)
        listed = await self.llm._run_action(
            INNER_CONVERSATIONS, conv_id = conv_id, inner_id = origin.inner, review = True, lang = self.bot.lang,
            tools = self.llm.config.get('tools', None)
        )
        found  = next(iter(listed.get('inner_conversations', None) or ()), None) or {}
        busy   = any(member.busy for member in self._members.get((str(conv_id), origin.inner), ()))
        return {'inner' : origin.inner, 'review' : client_review(found.get('review', None)), 'busy' : busy}

    ##############################
    #       Events of turns      #
    ##############################

    async def on_turn_event(self, origin, event, *, exchange_id = None):
        """ An event of a turn about the inner conversations (`BaseLLM` : `inner`, `inner_events`, `inner_display`,
            `resumed`) : whether it was one """
        from models.nlu.base_llm import RESUMED as RESUMED_KEY, INNER_DISPLAY_KEY, INNER_KEY, INNER_EVENTS_KEY

        if not isinstance(event, dict): return False
        if INNER_KEY in event:
            await self._opened(origin, event[INNER_KEY], exchange_id)
        elif INNER_EVENTS_KEY in event:
            for record in event[INNER_EVENTS_KEY]:
                await self._changed(str(record['conv_id']), record['inner_id'], record, origin = parent_origin(origin))
        elif INNER_DISPLAY_KEY in event:
            await self._displayed(origin, event[INNER_DISPLAY_KEY])
        elif RESUMED_KEY in event:
            await self._on_resumed(str(event[RESUMED_KEY]['conv_id']), event[RESUMED_KEY], origin = parent_origin(origin))
        else:
            return False
        return True

    async def _opened(self, origin, record, exchange_id = None):
        """ A turn of `origin` opened an inner conversation (`record` : `{conv_id, inner_id, status, tool, call_id}`) : its
            conversation suspended, its clients told, its agents started when it is open """
        self._ensure_state()
        conv_id, name = str(record['conv_id']), record['inner_id']
        origin = parent_origin(origin)
        self._origins[conv_id] = origin
        self._suspended[conv_id] = {
            'inner' : name, 'call_id' : record.get('call_id', None), 'tool' : record.get('tool', None),
            'exchange_id' : exchange_id
        }
        self._status[(conv_id, name)] = record.get('status', None)
        exchange = self.bot.exchanges.get(channel_key(origin), exchange_id) if exchange_id else None
        if exchange is not None: exchange.inner_opened = name

        view = await self._view(conv_id, name)
        logger.info('[inner] {} is suspended on {} ({})'.format(conv_id, name, record.get('status', None)))
        fields = _event_fields(view)
        fields.update({'inner' : name, 'exchange_id' : exchange_id or fields['exchange_id']})
        if fields['status'] is None: fields['status'], fields['tool'] = record.get('status', None), record.get('tool', None)
        await self.bot.emit(origin, InnerEvent(OPENED, ** fields))
        if view is None: return
        if view['status'] == OPEN:      await self._activate(conv_id, view)
        elif view['status'] == PROPOSED: self._arm((conv_id, name), view.get('idle_timeout', None))

    async def _displayed(self, origin, record):
        """ A turn changed what the clients show of its inner conversation (`record` : `{conv_id, inner_id, display}`) :
            told at once, read again once its exchange is over (`refresh`) """
        key, display = (str(record['conv_id']), record['inner_id']), client_display(record['display'])
        self._live.add(key)
        if key in self._views: self._views[key]['display'] = display
        await self.bot.emit(parent_origin(origin), InnerEvent(CHANGED, inner = key[1], display = display))

    async def _changed(self, conv_id, name, record, *, origin = None):
        """ The event `record` of the inner conversation `name` of `conv_id` (an approval, the agent ending it, …) : its
            clients told, its agents started (opened) or stopped (closed), its resumption opened once it is closed """
        self._ensure_state()
        if origin is not None: self._origins.setdefault(conv_id, origin)
        previous = self._status.get((conv_id, name), None)
        view = await self._view(conv_id, name)
        if view is None: return
        self._status[(conv_id, name)] = view['status']

        parent = self._origin(conv_id)
        event  = event_record(record)
        if event is not None: event = self._name_event(event)
        if parent is not None: await self.bot.emit(parent, InnerEvent(CHANGED, event = event, ** _event_fields(view)))
        if event is not None and view['status'] in ACTIVE_STATUSES:
            for member in self._members.get((conv_id, name), ()):
                try:
                    await member.on_event(event)
                except Exception as e:
                    logger.error('[inner] The agent {} could not take the event {} : {}'.format(member, event, repr(e)))

        if view['status'] in ACTIVE_STATUSES and previous not in ACTIVE_STATUSES:
            await self._activate(conv_id, view)
        elif view['status'] in CLOSED_STATUSES:
            await self._closed(conv_id, name, view['status'])

    async def _closed(self, conv_id, name, status):
        """ The inner conversation `name` of `conv_id` is closed (`status`) : its timer cancelled, its agents stopped, the
            resumption of the conversation suspended on it opened """
        self._status[(conv_id, name)] = status
        await self._deactivate(conv_id, name, status)
        if (self._suspended.get(conv_id, None) or {}).get('inner', None) == name:
            self.bot.schedule(self.resume(conv_id))

    async def _on_resumed(self, conv_id, record, *, origin = None):
        """ The conversation `conv_id` resumed after its inner conversation : no longer suspended, its held exchanges
            go on, its clients told """
        self._ensure_state()
        if origin is not None: self._origins.setdefault(conv_id, origin)
        state = self._suspended.pop(conv_id, None)
        name  = record.get('inner_id', None) or (state or {}).get('inner', None)
        if name is not None:
            self._status[(conv_id, name)] = record.get('status', None)
            await self._deactivate(conv_id, name, record.get('status', None))

        # its held inputs are released once the resumption is over (under the lock of the conversation)
        self._releasing.add(conv_id)
        self.bot.schedule(self._release(conv_id))
        logger.info('[inner] {} resumed after {} ({})'.format(conv_id, name, record.get('status', None)))

        parent = self._origin(conv_id)
        if parent is not None and name is not None:
            view = await self._view(conv_id, name) or {'inner' : name, 'status' : record.get('status', None)}
            await self.bot.emit(parent, InnerEvent(RESUMED, ** _event_fields(view)))
        # the agent may be free for the conversations waiting for it
        self.llm.released()

    ##############################
    #         Resumption         #
    ##############################

    async def resume(self, conv_id):
        """
            Opens then runs the exchange resuming `conv_id` after its closed inner conversation (`resume-{call id}`, the
            data `RESUME` : `{}`, the result being the one of its tool, and `RESUME_INNER` : its name) — nothing when it
            is not suspended, its inner conversation is not closed or its resumption already runs. A resumption that fails fails the exchanges it
            held : the next exchange of the conversation opens it again
        """
        state = self.suspended().get(conv_id, None)
        if state is None or conv_id in self._resuming: return None
        if self._status.get((conv_id, state['inner']), None) not in CLOSED_STATUSES: return None
        origin = self._origin(conv_id)
        if origin is None:
            logger.error('[inner] {} cannot resume : no message of its channel is known'.format(conv_id))
            return None

        self._resuming.add(conv_id)
        exchange = None
        try:
            # the text profile is ensured by the exchange (`Bot.run_exchange`)
            exchange = await self.bot.open_exchange(
                origin, TEXT, exchange_id = self._resume_id(origin, state), data = {
                    RESUME : {}, RESUME_INNER : state['inner']
                }
            )
            if exchange is not None: await self.bot.run_exchange(exchange)
        except Exception as e:
            logger.error('[inner] The resumption of {} failed : {}'.format(conv_id, repr(e)))
        finally:
            self._resuming.discard(conv_id)

        if conv_id in self._suspended:
            # not resumed (a failure, the bot closing) : the exchanges it held fail, the next one opens it again
            future = self._resumed.pop(conv_id, None)
            if future is not None and not future.done():
                future.set_exception(ResumptionFailed(
                    getattr(exchange, 'error_code', None) or INNER_STATUS, 'The conversation {} did not resume'.format(conv_id)
                ))
        return exchange

    async def _held(self, exchange, conv_id, state):
        """ Holds `exchange` until `conv_id` resumes and its held inputs are released : its activity tells it, the
            resumption is opened when the inner conversation is already closed """
        if state is not None: await self.bot.emit(exchange.origin, Activity(exchange.id, IN_INNER, target = state['inner']))
        while self._holding(conv_id):
            future = self._resumed.get(conv_id, None)
            if future is None or future.done():
                future = self._resumed[conv_id] = asyncio.get_running_loop().create_future()
            state = self.suspended().get(conv_id, None)
            if state is not None and conv_id not in self._resuming and (
                self._status.get((conv_id, state['inner']), None) in CLOSED_STATUSES
            ):
                self.bot.schedule(self.resume(conv_id))
            await asyncio.shield(future)

    async def _release(self, conv_id):
        """ Releases the inputs held while `conv_id` was suspended, under its lock (after its resumption) : the deferred
            messages heard, the held texts merged into the last one (`MERGED`), the others closed `heard` """
        try:
            origin = self._origin(conv_id)
            lock   = self.bot.conversation_lock(origin) if origin is not None else asyncio.Lock()
            async with lock:
                await self._merge(conv_id)
        except Exception as e:
            logger.error('[inner] The held inputs of {} could not be merged : {}'.format(conv_id, repr(e)))
        finally:
            self._releasing.discard(conv_id)
            future = self._resumed.pop(conv_id, None)
            if future is not None and not future.done(): future.set_result(True)
            self._pending.pop(conv_id, None)

    async def _merge(self, conv_id):
        """ The held inputs of `conv_id`, in their order : a deferred message heard, the held texts merged into the last
            one, which answers them all (the others : their message shown, then closed `heard`) """
        pending = [
            item for item in self._pending.pop(conv_id, None) or ()
            if isinstance(item, tuple) or not item.is_final
        ]
        texts = [item for item in pending if not isinstance(item, tuple) and item.modality == TEXT]
        for item in pending:
            if isinstance(item, tuple):
                message, exchange_id = item
                try:
                    await self.llm.observe(message, exchange_id = exchange_id)
                except Exception as e:
                    logger.warning('[inner] The message of {} could not be heard : {}'.format(message.user_id, repr(e)))
        if len(texts) < 2: return

        target, merged = texts[-1], texts[:-1]
        target.data[MERGED] = [{'text' : exchange.text, 'files' : list(exchange.files)} for exchange in merged]
        for exchange in merged:
            authors = conversation_kind(exchange.origin) == GROUP_KIND
            await self.bot.emit(exchange.origin, MessageEvent(
                exchange.id, USER, exchange.text or '',
                final   = True,
                attachments = exchange.attachments or None,
                files   = exchange.attached_files or None,
                user    = exchange.user if authors else None,
                user_id = str(exchange.user_id) if authors and exchange.user_id is not None else None
            ))
            await self.bot.exchanges.close_heard(exchange)
        logger.info('[inner] {} held texts of {} merged into {}'.format(len(merged), conv_id, target.id))

    def _resume_id(self, origin, state):
        """ The id of the exchange of a resumption : `resume-{call id}`, numbered when it is tried again """
        base, key = sessions.RESUME_EXCHANGE.format(state.get('call_id', None) or 'call'), channel_key(origin)
        exchange_id, n = base, 1
        while self.bot.exchanges.recent(key, exchange_id) is not None or self.bot.exchanges.get(key, exchange_id) is not None:
            n += 1
            exchange_id = '{}-{}'.format(base, n)
        return exchange_id

    ##############################
    #           Agents           #
    ##############################

    async def agent_says(self, member, text, *, answer = None):
        """ The message `text` of the agent `member` in its inner conversation : an exchange of its channel, through the
            decision of speech of the agent of the bot (the `speech_decision` hook) — answered when it retains it (or
            `answer`), else heard (its message shown, then recorded by the model) """
        if not text or not text.strip(): return None
        origin   = dataclasses.replace(member.origin, text = text, user = member.name, agent = member.id, data = {})
        decide   = self.bot._hook('speech_decision') if hasattr(self.bot, '_hook') else None
        retained = decide(origin) is not None if decide is not None else False
        if answer is None: answer = retained
        key = (self.conv_id_of(origin), origin.inner)
        # the cap of the exchanges between agents : the agent of the bot does not answer a message reaching it
        if answer and self.reaches_cap(key): answer = False
        # the agent has spoken : the next message of its interlocutor addresses it
        if member.speech is not None and member.addresser is not None:
            member.speech.answered(channel_key(origin), member.addresser)
        exchange = await self.bot.exchanges.open(origin, TEXT, data = {'text' : text})
        if answer:
            self.bot.schedule(self.bot.run_exchange(exchange))
            return exchange

        await self.bot.emit(origin, MessageEvent(
            exchange.id, USER, text, final = True, user = member.name, user_id = member.id
        ))
        await self.bot.exchanges.close_heard(exchange)
        async with self.bot.conversation_lock(origin):
            try:
                await self.llm.observe(origin, exchange_id = exchange.id)
            except Exception as e:
                logger.warning('[inner] The message of {} could not be heard : {}'.format(member, repr(e)))
        await self.refresh(* key)
        return exchange

    async def refresh_member(self, member):
        """ The view of the inner conversation of the agent `member` read again (e.g. its `workspace` and its `resources`,
            unknown while the model was not loaded) : given to it """
        if member.origin is None: return
        view = await self._view(self.conv_id_of(member.origin), member.origin.inner)
        if view is None: return
        member.view = view
        if view.get('workspace', None): member.workspace = view['workspace']

    async def refresh(self, conv_id, name):
        """ Reads the inner conversation `name` of `conv_id` again : its clients told when its name, what its tool shows
            or whether it is reviewable changed — or when they were shown what a turn had not committed yet. Found closed
            while its conversation is suspended on it as an open one (its event missed) : its clients are told, its
            conversation resumes """
        self._ensure_state()
        key = (conv_id, name)
        previous, live = dict(self._views.get(key, None) or {}), key in self._live
        self._live.discard(key)
        view = await self._view(conv_id, name)
        if view is None: return
        missed = (
            view['status'] in CLOSED_STATUSES and self._status.get(key, None) not in CLOSED_STATUSES
            and (self._suspended.get(conv_id, None) or {}).get('inner', None) == name
        )
        if not live and not missed and all(
            view.get(k, None) == previous.get(k, None) for k in ('name', 'display', 'reviewable')
        ): return
        parent = self._origin(conv_id)
        if parent is not None: await self.bot.emit(parent, InnerEvent(CHANGED, ** _event_fields(view)))
        if missed:
            logger.warning('[inner] {}/{} is found closed ({}) : its event was missed'.format(conv_id, name, view['status']))
            await self._closed(conv_id, name, view['status'])

    ##############################
    #   Exchanges between agents #
    ##############################

    def capped(self, key):
        """ Whether the inner conversation `key` waits for a person : its agents reached the cap of their exchanges """
        return key in self._waiting

    def reaches_cap(self, key):
        """ Whether one more message of an agent reaches the cap of the inner conversation `key` (or it waits already) """
        cap = self._cap(key)
        return self.capped(key) or (cap is not None and self._streaks.get(key, 0) + 1 >= cap)

    def _cap(self, key):
        """ The cap of the messages of agents in a row in the inner conversation `key` (`None` : none, no agent) """
        view = self._views.get(key, None) or {}
        if not view.get('agents', None): return None
        budget = view.get('budget', None) or {}
        return budget.get('max_agent_exchanges', MAX_AGENT_EXCHANGES) if isinstance(budget, dict) else MAX_AGENT_EXCHANGES

    def _count(self, key, origin, event):
        """ Counts the final message `event` of the inner conversation `key` : a message of a person resets the count
            (and the wait), a message of an agent (an agent of the inner conversation, the agent of the bot) adds one.
            Returns whether the inner conversation starts waiting for a person """
        agent = event.role != USER or (event.user_id is not None and str(event.user_id).startswith(AGENT_PREFIX))
        if not agent:
            self._streaks[key] = 0
            if key in self._waiting:
                self._waiting.discard(key)
                self.bot.schedule(self._waits(key, False))
            return False
        self._streaks[key] = self._streaks.get(key, 0) + 1
        cap = self._cap(key)
        if cap is None or self._streaks[key] < cap or key in self._waiting: return False
        self._waiting.add(key)
        logger.info('[inner] {}/{} waits for a person : {} messages of agents in a row'.format(* key, self._streaks[key]))
        self.bot.schedule(self._waits(key, True))
        return True

    async def _waits(self, key, waiting):
        """ The clients of the inner conversation `key` told whether it waits for a person """
        view = self._views.get(key, None)
        parent = self._origin(key[0])
        if view is None or parent is None: return
        await self.bot.emit(parent, InnerEvent(CHANGED, ** {** _event_fields(view), 'waiting' : waiting}))

    async def _activate(self, conv_id, view, *, restarted = False):
        """ The inner conversation `view` of `conv_id` is open : its agents started, its idle timeout armed """
        key = (conv_id, view['inner'])
        self._arm(key, view.get('idle_timeout', None))
        if key in self._members: return

        parent = self._origin(conv_id)
        members = []
        for agent_id in view.get('agents', None) or ():
            factory = self.agents.get(agent_id, None)
            if factory is None:
                logger.warning('[inner] No agent `{}` for {}/{}'.format(agent_id, conv_id, view['inner']))
                continue
            member = factory(agent_id)
            member.conversations, member.view = self, view
            member.workspace = view.get('workspace', None)
            member.directory = agent_folder(self.llm.agent_dir, conv_id, view['inner'], member.name)
            member.speech = SpeechRule(names = [member.name], thread_window = self.agent_thread_window)
            member.origin = dataclasses.replace(parent, inner = view['inner']) if parent is not None else None
            # opened from a DM : its person is its interlocutor, until another one addresses it
            if parent is not None and conversation_kind(parent) == DM_KIND: member.addresser = author_of(parent)
            try:
                await member.start(view, restarted = restarted)
            except Exception as e:
                logger.error('[inner] The agent {} could not start : {}'.format(member, repr(e)))
                continue
            members.append(member)
        self._members[key] = members

    async def _deactivate(self, conv_id, name, status):
        """ The inner conversation `name` of `conv_id` is over (`status`) : its timer cancelled, its agents stopped """
        key = (conv_id, name)
        self._activities.pop(key, None)
        timer = self._timers.pop(key, None)
        if timer is not None: timer[0].cancel()
        for member in self._members.pop(key, ()):
            try:
                await member.stop(status)
            except Exception as e:
                logger.error('[inner] The agent {} did not stop : {}'.format(member, repr(e)))

    async def agent_activity(self, member, action = None, target = None):
        """ What the agent `member` is doing in its inner conversation (`action` on `target`, `None` : nothing) : kept
            in its view, its clients told """
        if member.origin is None: return
        key = (self.conv_id_of(member.origin), member.origin.inner)
        if key not in self._members: return
        activity = {'agent' : member.id, 'name' : member.name, 'action' : action, 'target' : target}
        if action is None: self._activities.pop(key, None)
        else: self._activities[key] = activity
        parent = self._origin(key[0])
        if parent is not None:
            await self.bot.emit(parent, InnerEvent(AGENT_ACTIVITY, inner = key[1], activity = activity))

    def _calls_agent(self, text):
        """ Whether `text` opens with a name of the agent of the bot (« Totoro, … ») """
        if self._agent_rule is None:
            agent = (getattr(self.llm, 'config', None) or {}).get('agent', None)
            self._agent_rule = SpeechRule(names = [agent] if agent else [])
        return self._agent_rule.opens_with_name(text)

    ##############################
    #        Idle timeout        #
    ##############################

    def _arm(self, key, timeout):
        """ (Re)arms the idle timeout of the inner conversation `key` (`None` : none) """
        previous = self._timers.pop(key, None)
        if previous is not None: previous[0].cancel()
        if not timeout: return
        handle = asyncio.get_running_loop().call_later(timeout, lambda: self.bot.schedule(self._idle(* key)))
        self._timers[key] = (handle, timeout)

    async def _idle(self, conv_id, name):
        """ The inner conversation `name` of `conv_id` is idle : interrupted (by the bot itself), its conversation resumes """
        from models.nlu.base_llm import INNER_EVENT
        from models.nlu.conversations import TurnRefused

        self._timers.pop((conv_id, name), None)
        logger.info('[inner] {}/{} is idle : interrupted'.format(conv_id, name))
        origin = self._origin(conv_id)
        try:
            if origin is not None: await self.llm.ensure_started(origin)
            inner_origin = dataclasses.replace(origin, inner = name) if origin is not None else None
            lock = self.bot.conversation_lock(inner_origin) if inner_origin is not None else asyncio.Lock()
            async with lock:
                result = await self.llm._run_action(
                    INNER_EVENT, conv_id = conv_id, inner_id = name, event = INTERRUPT, now = time.time(),
                    memory = self.llm.config.get('memory', None), lang = self.bot.lang,
                    tools = self.llm.config.get('tools', None)
                )
        except TurnRefused as e:
            logger.info('[inner] {}/{} is not interrupted : {}'.format(conv_id, name, e))
            return
        except Exception as e:
            logger.error('[inner] The interruption of {}/{} failed : {}'.format(conv_id, name, repr(e)))
            return
        await self._changed(conv_id, name, result['event'])

    async def _refresh_after(self, origin):
        """ Reads the inner conversation of `origin` again once its exchange is over (its lock released) """
        async with self.bot.conversation_lock(origin):
            await self.refresh(self.conv_id_of(origin), origin.inner)

    def _listen(self, origin, event, payload = None):
        """ A listener of the bot : a final message of an inner conversation re-arms its idle timeout and is given to its
            agents (except its author), it is read again after each of its exchanges """
        if isinstance(event, ExchangeStatus) and event.is_final and getattr(origin, 'inner', None) is not None:
            self.bot.schedule(self._refresh_after(origin))
            return
        if not isinstance(event, MessageEvent) or not event.final or getattr(origin, 'inner', None) is None: return
        try:
            key = (self.conv_id_of(origin), origin.inner)
        except Exception:
            return
        if key in self._timers: self._arm(key, self._timers[key][1])
        self._count(key, origin, event)
        capped = self.capped(key)
        for member in self._members.get(key, ()):
            if event.user_id is not None and str(event.user_id) == member.id: continue
            addressed = self._addresses(member, origin, event) and not capped
            self.bot.schedule(member.deliver(event, addressed = addressed))

    def _addresses(self, member, origin, event):
        """ Whether the final message `event` (of `origin`) addresses the agent `member` : the decision of speech of its
            names, in the rule of a room (a message of the agent of the bot is one of an agent : by its name only) — never
            a message of a person opening with the name of the agent of the bot (it breaks the exchange with `member`) """
        if member.speech is None: return False
        if event.role == USER:
            message = dataclasses.replace(origin, text = event.text or '')
        else:
            message = dataclasses.replace(
                origin, text = event.text or '', user = None, user_id = AGENT_ACTOR_ID, agent = AGENT_ACTOR_ID
            )
        addressed = member.speech.decide(message, kind = GROUP_KIND) is not None
        if addressed and event.role == USER and message.agent is None and self._calls_agent(message.text): addressed = False
        if addressed: member.addresser = author_of(message)
        return addressed

    ##############################
    #           State            #
    ##############################

    def _ensure_state(self):
        """ Reads the suspended conversations and the status of their inner conversation from the disk (once), then
            restores their agents and their timers in the background """
        if self._suspended is not None: return
        agent_dir = self.llm.agent_dir
        self._suspended = {}
        for conv_id, suspended in sessions.suspended_conversations(agent_dir).items():
            view = sessions.load_inner(agent_dir, conv_id, suspended['inner_id'])
            self._suspended[conv_id] = {
                'inner' : suspended['inner_id'], 'call_id' : suspended.get('call_id', None),
                'tool' : suspended.get('tool', None), 'exchange_id' : (view or {}).get('exchange_id', None)
            }
            if view is not None: self._status[(conv_id, suspended['inner_id'])] = view['status']
        if self._suspended and not self._restored:
            self._restored = True
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return
            self.bot.schedule(self._restore())

    async def _restore(self):
        """ The bot starts again : the agents and the timers of the open inner conversations restored, the resumption of
            the closed ones opened """
        for conv_id, state in list(self._suspended.items()):
            view = await self._view(conv_id, state['inner'])
            if view is None: continue
            if view['status'] in ACTIVE_STATUSES:
                await self._activate(conv_id, view, restarted = True)
            elif view['status'] == PROPOSED:
                self._arm((conv_id, state['inner']), view.get('idle_timeout', None))
            elif view['status'] in CLOSED_STATUSES and self.llm.is_loaded:
                self.bot.schedule(self.resume(conv_id))

    async def _view(self, conv_id, name):
        """ The view of the inner conversation `name` of `conv_id` (read from the disk, then completed by the model :
            see `_details`), kept (`None` : unknown) """
        view = await self.bot._execute(sessions.load_inner, self.llm.agent_dir, conv_id, name)
        if view is None: return None
        view = (await self._details(conv_id, [view]))[0]
        self._keep(conv_id, view)
        view['waiting'] = (conv_id, name) in self._waiting
        view['activity'] = self._activities.get((conv_id, name), None)
        self._views[(conv_id, name)] = view
        return self._named(view)

    def _keep(self, conv_id, view):
        """ What the model could not tell of the active `view` (not loaded) is what it told last """
        previous = self._views.get((conv_id, view['inner']), None)
        if previous is None or view.get('status', None) not in ACTIVE_STATUSES: return
        for key in ('display', 'reviewable'):
            if key not in view and key in previous: view[key] = previous[key]

    async def _details(self, conv_id, views):
        """ `views` of inner conversations of `conv_id` completed by their tool (`BaseLLM.inner_conversations`, when the model is
            loaded and one of them is active) : the folder of their agents (`workspace`), what their clients show of them
            (`display`, see `client_display`), whether their delivery has something to review (`reviewable`) """
        from models.nlu.base_llm import INNER_CONVERSATIONS

        active = [view for view in views if view.get('status', None) in ACTIVE_STATUSES]
        if not active or not self.llm.is_loaded or not self.llm.config.get('tools', None): return views
        try:
            listed = await self.llm._run_action(
                INNER_CONVERSATIONS, conv_id = conv_id, tools = self.llm.config.get('tools', None), lang = self.bot.lang
            )
        except Exception as e:
            logger.warning('[inner] The inner conversations of {} could not be read from the model : {}'.format(
                conv_id, repr(e)
            ))
            return views
        details = {found['inner_id'] : found for found in listed.get('inner_conversations', None) or ()}
        for view in views:
            found = details.get(view['inner'], None)
            if found is None: continue
            view.update({
                'workspace' : found.get('workspace', None), 'resources' : found.get('resources', None),
                'reviewable' : bool(found.get('reviewable', False)), 'display' : client_display(found.get('display', None))
            })
            if found.get('name', None): view['name'] = found['name']
        return views

    def _named(self, view):
        """ `view` (see `sessions.inner_view`) with the authors of the events of its journal named (`by_name`) """
        view['events'] = [self._name_event(event) for event in view.get('events', None) or ()]
        return view

    def _name_event(self, event):
        """ `event` of a journal with the name of its author (`by_name`) : its known name, the name of an agent of
            the inner conversations, else nothing (the agent of the bot, an unknown id) """
        from models.nlu.conversations.inner import AGENT_ACTOR

        named = dict(event)
        for key in ('by', 'edited_by'):
            by = event.get(key, None)
            if by is None or by == AGENT_ACTOR: continue
            name = self.llm.tables.speaker_name(by)
            if not name and by.startswith(AGENT_PREFIX): name = by[len(AGENT_PREFIX) :]
            if name: named[key + '_name'] = name
        return named

    def conv_id_of(self, origin):
        """ The conversation of the model of `origin` (its channel's, without its inner conversation) """
        return str(self.llm.identity(origin)[0])

    def _origin(self, conv_id):
        """ A bare message of the conversation `conv_id` (the last one known, else one of the platforms) """
        if conv_id not in self._origins:
            origin = self.llm._origin_of(conv_id)
            if origin is None: return None
            self._origins[conv_id] = parent_origin(origin)
        return self._origins[conv_id]

def agent_folder(agent_dir, conv_id, inner, name):
    """ The folder of the agent `name` in the inner conversation `inner` of `conv_id` (`{inner}/agents/{name}`, `None`
        without agent directory) """
    if not agent_dir: return None
    from models.nlu.conversations.storage import conversation_dir, inner_dir

    return os.path.join(inner_dir(conversation_dir(agent_dir, conv_id), inner), 'agents', str(name).lower())

def client_review(review):
    """ `review` (see `InnerConversations.review`) as its clients read it : its `preview` like any view (`client_display`) """
    if not isinstance(review, dict): return review
    return {** review, 'preview' : client_display(review.get('preview', None))}

def parent_origin(origin):
    """ A bare message of the conversation of the channel of `origin` (out of its inner conversation, of its account) """
    if origin is None: return None
    return dataclasses.replace(origin, text = '', files = [], data = {}, inner = None, agent = None)

def _event_fields(view):
    """ The fields of an `InnerEvent` from the view of an inner conversation """
    view = view or {}
    return {
        key : view.get(key, None)
        for key in (
            'inner', 'name', 'status', 'tool', 'description', 'exchange_id', 'speakers', 'agents', 'approvers', 'events',
            'display', 'reviewable', 'waiting', 'activity'
        )
    }
