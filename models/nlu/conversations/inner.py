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
    An **inner conversation** : a place of conversation anchored in another conversation (its **parent**), e.g. a
    workshop opened by a tool of the agent, or an inner conversation of a platform. It is a `Conversation` of kind
    `inner` — its own sessions, messages and memories —, stored under its parent and read by its parent only through
    what is given back to it.

        {conv_dir of the parent}/inner/{inner_id}/config.json       the inner conversation (`InnerConversation`)
        {conv_dir of the parent}/inner/{inner_id}/{session}/        its sessions, as for any conversation
        {conv_dir of the parent}/inner/{inner_id}/memory/           its conversation-scoped memories

    A single level : an inner conversation has no inner conversation. Its id within the agent is `{parent}~{inner_id}`
    (`inner_conv_id`) : the caches keyed by conversation tell an inner conversation from its parent, and its messages
    name it.

    What it inherits from its parent : its **audience** (refreshed at each resolution, see
    `ConversationManager.get_inner`) and the kind it reads as (`parent_kind`, see `conversations.audience`). Its
    **members** (stable ids of people) and its **agents** (ids of agents, e.g. `agent:claude` : they speak in the inner
    conversation without being of its audience) come from its **policy** (`InnerPolicy`), declared by the tool that
    opens it in roles and resolved in ids when it is opened (`resolve`).

    **Status** (an inner conversation opened by a tool) :

        proposed            waits for the approval of its opening (`approve_open` → `open`, `refuse_open` → `refused`)
        open                its members talk in it
        pending_validation  its delivery is proposed (`finish`) : `approve_close` → `delivered`, `refuse_close` → `open`
                            (`delivery_failed` → `open` : its delivery approved, but the tool could not make it)
        delivered | refused | abandoned | interrupted       closed : its parent resumes with its outcome

    The **events** (`record`) are journaled in its `config.json`, with who decided them : an approval comes from an
    approver of the policy only (`TurnRefused`, `approver`), an event invalid in the status refuses (`inner_status`).
    The agent itself proposes the delivery (`finish`) or abandons (`abandon`) as `AGENT_ACTOR` ; `by = None` is the
    caller itself (e.g. a bot interrupting an inner conversation on its idle timeout, the model recording a failed
    delivery).

    **Its names** : `inner_id`, its id within its parent (`{tool}-{n}` for an inner conversation opened by a tool), is
    technical ; its `name` (`Conversation.name`) is the readable one its tool gives once it knows it, kept afterwards
    (`set_name`) — the name of the root of its cards and of its reopening (`label` : its name, else its id).
"""

import re

from typing import Any, Dict, List, Tuple
from dataclasses import dataclass, field

from .conversation import INNER, Conversation
from .refusal import APPROVER, SPEAKER, INNER_STATUS, TurnRefused
from .storage import conversation_dir, load_config, inner_dir

# the status of an inner conversation
PROPOSED    = 'proposed'
OPEN        = 'open'
PENDING     = 'pending_validation'
DELIVERED   = 'delivered'
REFUSED     = 'refused'
ABANDONED   = 'abandoned'
INTERRUPTED = 'interrupted'

# the status in which the inner conversation is talked in, and those of a closed inner conversation
ACTIVE_STATUSES = (OPEN, PENDING)
CLOSED_STATUSES = (DELIVERED, REFUSED, ABANDONED, INTERRUPTED)

# the events of an inner conversation : `{event : (the status it applies in, the status it leads to)}` — `finish`
# delivers at once without approver of the delivery (see `InnerConversation.record`)
APPROVE_OPEN    = 'approve_open'
REFUSE_OPEN     = 'refuse_open'
FINISH          = 'finish'
APPROVE_CLOSE   = 'approve_close'
REFUSE_CLOSE    = 'refuse_close'
ABANDON         = 'abandon'
INTERRUPT       = 'interrupt'
DELIVERY_FAILED = 'delivery_failed'
INNER_EVENTS    = {
    APPROVE_OPEN    : ((PROPOSED, ), OPEN),
    REFUSE_OPEN     : ((PROPOSED, ), REFUSED),
    FINISH          : ((OPEN, ), PENDING),
    APPROVE_CLOSE   : ((OPEN, PENDING), DELIVERED),
    REFUSE_CLOSE    : ((PENDING, ), OPEN),
    ABANDON         : ((PROPOSED, OPEN, PENDING), ABANDONED),
    INTERRUPT       : ((PROPOSED, OPEN, PENDING), INTERRUPTED),
    DELIVERY_FAILED : ((OPEN, PENDING), OPEN)
}

# the author of the events the agent decides itself (its tools `finish` / `abandon`)
AGENT_ACTOR = '@agent'

# the roles of a policy, resolved in ids when the inner conversation is opened (any other name : a role given by the
# caller, else an id)
CALLER      = 'caller'
AUDIENCE    = 'audience'
MEMBERS     = 'members'
AGENTS      = 'agents'
ADMIN       = 'admin'

# what an agent of the inner conversation sees (`InnerPolicy.agent_context`) : the description of the inner conversation
# only, or the copies of the messages of the parent as well
BRIEF       = 'brief'
COPIES      = 'copies'

# the separator of the id of an inner conversation within its agent (`inner_conv_id`), and the form of the name of an
# inner conversation
SEPARATOR   = '~'
_INNER_ID_RE    = re.compile(r'^[A-Za-z0-9_.\-]+$')

def inner_conv_id(parent, inner_id):
    """ The id of the inner conversation `inner_id` of the conversation `parent` within its agent """
    return '{}{}{}'.format(parent, SEPARATOR, inner_id)

def check_inner_id(inner_id):
    """ Raises a `ValueError` for a name of inner conversation that is not a slug (letters, digits, `_`, `.`, `-`) """
    if not isinstance(inner_id, str) or not _INNER_ID_RE.match(inner_id):
        raise ValueError('The name of an inner conversation is a slug (letters, digits, `_`, `.`, `-`), got {!r}'.format(inner_id))

@dataclass(frozen = True)
class InnerPolicy:
    """
        What a tool opening an inner conversation declares about it, in **roles** (`caller`, `admin` or any role the
        caller gives, `audience` : the audience of the parent, `members`, `agents`) or ids :
            - members   : the people invited
            - agents    : the agents taking part (ids, e.g. `agent:claude`) : they speak without being of the audience
            - speak     : who may speak in the inner conversation (`None` : anyone)
            - approve_open  : who approves its opening (`None` : opened at once)
            - implicit_approval : whether an opening is approved at once when every person of the audience of the
              parent is an approver (e.g. in the DM of the admin, the call counts as the approval) — `False` : it always
              waits for an explicit approval (`approve_open`), e.g. to cancel a call made by mistake
            - approve_close : who approves its delivery (`None` : delivered when the agent proposes it)
            - agent_context : what an agent sees (`brief` : the description of the inner conversation, `copies` : the
              copies of the messages of the parent too) — applied by the caller running the agent
            - family    : the family of cards of the inner conversations of the tool (`None` : none) : its name (the
              prefix of the root of each inner conversation, `{family}-{inner_id}`), or its description `{name, kind,
              description, cap, name_bonus, index}` (declared to the agent by the memory of the cards)
            - copies    : the number of messages of the parent copied at the start of its first session
            - summaries : the number of summaries of the inner conversation given back to the parent at its resumption
            - budget / idle_timeout : the limits of the inner conversation, applied by the caller (`budget` : a `dict`)
    """
    members : Tuple[str, ...]   = (CALLER, ADMIN)
    agents  : Tuple[str, ...]   = ()
    speak   : Tuple[str, ...]   = (MEMBERS, AGENTS)
    approve_open    : Tuple[str, ...]   = None
    implicit_approval   : bool  = True
    approve_close   : Tuple[str, ...]   = None
    agent_context   : str   = BRIEF
    family  : str   = None
    copies  : int   = 10
    summaries   : int   = 2
    budget  : Any   = None
    idle_timeout    : float = None

    def __post_init__(self):
        for key in ('members', 'agents', 'speak', 'approve_open', 'approve_close'):
            value = getattr(self, key)
            if isinstance(value, str): object.__setattr__(self, key, (value, ))
            elif value is not None: object.__setattr__(self, key, tuple(value))
        if self.agent_context not in (BRIEF, COPIES):
            raise ValueError('`agent_context` is `{}` or `{}`, got {!r}'.format(BRIEF, COPIES, self.agent_context))
        if self.family is not None and not isinstance(self.family, str) and not (
            isinstance(self.family, dict) and isinstance(self.family.get('name', None), str)
        ):
            raise ValueError('`family` is a name or `{{name, ...}}`, got {!r}'.format(self.family))

    @property
    def family_name(self):
        """ The name of the family of cards of the inner conversations (`None` : none) """
        return self.family['name'] if isinstance(self.family, dict) else self.family

    @property
    def family_spec(self):
        """ The description of the family of cards of the inner conversations (`{name, ...}`, `None` : none) """
        if self.family is None: return None
        return dict(self.family) if isinstance(self.family, dict) else {'name' : self.family}

    def __hash__(self):
        # `family` and `budget` may be `dict`s
        return hash((self.members, self.agents, self.speak, self.approve_open, self.approve_close, self.family_name))

    def resolve(self, roles = None, *, caller = None, audience = None):
        """
            The policy in ids (a `dict`, kept by the inner conversation) : its roles resolved with `roles` (`{role :
            [ids]}`, e.g. the admins, given by the caller), the `caller` (the author of the turn opening the inner
            conversation) and the `audience` of the parent
        """
        roles   = {str(name) : [str(person) for person in (ids or ())] for name, ids in (roles or {}).items()}
        base    = {CALLER : [str(caller)] if caller is not None else [], AUDIENCE : [str(p) for p in audience or ()]}
        agents  = _resolve(self.agents, roles, base)
        members = [person for person in _resolve(self.members, roles, base) if person not in agents]
        base.update({MEMBERS : members, AGENTS : agents})
        return {
            'members'   : members,
            'agents'    : agents,
            'speak'     : _resolve(self.speak, roles, base) if self.speak is not None else None,
            'approve_open'  : _resolve(self.approve_open, roles, base) if self.approve_open is not None else None,
            'implicit_approval' : bool(self.implicit_approval),
            'approve_close' : _resolve(self.approve_close, roles, base) if self.approve_close is not None else None,
            'agent_context' : self.agent_context,
            'family'    : self.family_name,
            'copies'    : self.copies,
            'summaries' : self.summaries,
            'budget'    : self.budget,
            'idle_timeout'  : self.idle_timeout
        }

    def unreachable(self, roles = None, *, caller = None, audience = None):
        """
            The entries (roles or ids) of `members`, `approve_open` and `approve_close` that no reader of the parent
            represents — none of their ids is of the `audience` of the parent (nor an agent), e.g. the admins in the DM
            of another person : an inner conversation never widens the audience of its parent, and a decision needs
            someone who reads it. `[]` : every entry is represented. The `audience` unknown (`None`) : every entry
        """
        roles   = {str(name) : [str(person) for person in (ids or ())] for name, ids in (roles or {}).items()}
        base    = {CALLER : [str(caller)] if caller is not None else [], AUDIENCE : [str(p) for p in audience or ()]}
        agents  = set(_resolve(self.agents, roles, base))
        readers = set(base[AUDIENCE]) | agents
        entries = list(self.members) + list(self.approve_open or ()) + list(self.approve_close or ())

        missing = []
        for entry in dict.fromkeys(str(entry) for entry in entries):
            # the caller wrote in the parent : one of its readers
            if entry in (CALLER, MEMBERS, AGENTS): continue
            if not any(person in readers for person in _resolve((entry, ), roles, base)): missing.append(entry)
        return missing

@dataclass(unsafe_hash = True)
class InnerConversation(Conversation):
    """
        An inner conversation (see the module docstring). Arguments, besides those of `Conversation` :
            - parent    : the id of the parent conversation
            - parent_kind   : the kind of the parent (`dm` / `group`, `None` : unknown) : how the inner conversation
                              reads the other conversations (see `conversations.audience`)
            - inner_id  : the id of the inner conversation within its parent (a slug)
            - opener    : what opened it (`{kind : tool | platform, tool, call_id, message_id}`), the last opening for
                          an inner conversation opened again
            - members / agents  : the ids of its people and of its agents (from its resolved policy)
            - policy    : its resolved policy (`InnerPolicy.resolve`)
            - status    : its status (see the module docstring)
            - events    : the journal of its events (`{event, by, time, status, reason}`)
            - result    : the outcome given back to its parent at its last resumption
            - state     : the state its tool keeps in it (json-able values, see `tools.inner.InnerState`), kept when it
                          is opened again
    """
    parent  : str   = field(default = None, hash = False)
    parent_kind : str   = field(default = None, hash = False, repr = False)
    inner_id : str   = field(default = None, hash = False)
    opener  : Dict[str, Any]    = field(default = None, hash = False, repr = False)
    members : List[str] = field(default_factory = list, hash = False, repr = False)
    agents  : List[str] = field(default_factory = list, hash = False, repr = False)
    policy  : Dict[str, Any]    = field(default_factory = dict, hash = False, repr = False)
    status  : str   = field(default = None, hash = False)
    events  : List[Dict[str, Any]]  = field(default_factory = list, hash = False, repr = False)
    result  : Any   = field(default = None, hash = False, repr = False)
    state   : Dict[str, Any]    = field(default_factory = dict, hash = False, repr = False)

    __state_fields__    = Conversation.__state_fields__ + ('status', 'events')

    def __post_init__(self):
        if self.parent is None or self.inner_id is None:
            raise ValueError('An inner conversation needs its `parent` and its name (`inner conversation`)')
        check_inner_id(self.inner_id)
        self.parent = str(self.parent)
        self.id     = inner_conv_id(self.parent, self.inner_id)
        if self.kind is None: self.kind = INNER
        super().__post_init__()
        if self.kind != INNER:
            raise ValueError('An `InnerConversation` is of kind `{}`, got {!r}'.format(INNER, self.kind))

    @property
    def conv_dir(self):
        """ `{conv_dir of the parent}/inner/{inner_id}` (`None` for an in-memory inner conversation) """
        if not self.directory: return None
        return inner_dir(conversation_dir(self.directory, self.parent), self.inner_id)

    @property
    def is_active(self):
        """ Whether the inner conversation is talked in (`open` or `pending_validation`) """
        return self.status in ACTIVE_STATUSES

    @property
    def is_closed(self):
        return self.status in CLOSED_STATUSES

    @property
    def label(self):
        """ How the inner conversation is named : its `name`, else its id within its parent (`inner_id`) """
        return self.name or self.inner_id

    @property
    def speakers(self):
        """ The ids of the people and agents who may speak in the inner conversation (`None` : anyone) """
        speak = self.policy.get('speak', None)
        return None if speak is None else [str(person) for person in speak]

    def check_participant(self, participant):
        """ Refuses (`TurnRefused`, `speaker`) a turn of `participant` (a stable id, `None` : unknown) who may not speak
            in the inner conversation — nothing is recorded """
        if participant is None: return
        speakers = self.speakers
        if speakers is not None and str(participant) not in speakers:
            raise TurnRefused(SPEAKER, '{!r} may not speak in the inner conversation {}'.format(participant, self.id))

    def set_name(self, name):
        """ Gives the inner conversation its readable `name` when it has none (a name is kept once given). Returns
            whether it changed """
        if self.name or not isinstance(name, str) or not name.strip(): return False
        self.rename(name)
        return True

    def approvers(self, event):
        """ The ids who may decide `event` (`None` : nobody is required, see `record`) """
        if event in (APPROVE_OPEN, REFUSE_OPEN):    key = 'approve_open'
        elif event in (APPROVE_CLOSE, REFUSE_CLOSE): key = 'approve_close'
        else: return None
        approvers = self.policy.get(key, None)
        return None if approvers is None else [str(person) for person in approvers]

    def opens_at_once(self, audience):
        """ Whether an opening needs no approval : no approver of the opening, or every person of the `audience` of the
            parent is one (nobody else reads the place), unless the policy asks for an explicit approval
            (`implicit_approval = False`) """
        approvers = self.approvers(APPROVE_OPEN)
        if approvers is None: return True
        if not self.policy.get('implicit_approval', True): return False
        audience = [str(person) for person in audience or ()]
        return bool(audience) and all(person in approvers for person in audience)

    def check_event(self, event, by = None):
        """ The status `event` leads to, decided by `by` (see `record`) — raises `TurnRefused` (`inner_status` : invalid
            in the current status, `approver` : `by` may not decide it) """
        if event not in INNER_EVENTS:
            raise ValueError('Unknown inner conversation event {!r} (expected one of {})'.format(event, list(INNER_EVENTS)))
        sources, target = INNER_EVENTS[event]
        if self.status not in sources:
            raise TurnRefused(INNER_STATUS, 'the inner conversation {} is `{}` : `{}` is invalid'.format(
                self.id, self.status, event
            ))

        by = str(by) if by is not None else None
        if not self._may_decide(event, by):
            raise TurnRefused(APPROVER, '{!r} may not decide `{}` in the inner conversation {}'.format(by, event, self.id))
        # without approver of the delivery, its proposal delivers it
        if event == FINISH and self.approvers(APPROVE_CLOSE) is None: target = DELIVERED
        return target

    def record(self, event, *, by = None, now = None, reason = None, edits = None, edited_by = None):
        """
            Applies `event` (see `INNER_EVENTS`) decided by `by` (a stable id, `AGENT_ACTOR` : the agent, `None` : the
            caller itself) at time `now` : the status changes, the event is journaled — with the `edits` an approver
            made to its delivery just before (`{key : difference}`, see `InnerTool.apply_edits`) and who made
            them (`edited_by`). Who may decide it :
                - `approve_*` / `refuse_*`  : an approver of the policy (opening, delivery)
                - `finish`  : the agent, or an approver of the delivery
                - `abandon` : the agent, the caller, or an approver
                - `interrupt`   : the caller, or an approver
                - `delivery_failed` : the caller only (the model, the delivery of its tool failing)
            Returns the journaled event
        """
        target  = self.check_event(event, by)
        record  = {
            'event' : event, 'by' : str(by) if by is not None else None, 'time' : now, 'from' : self.status,
            'status' : target
        }
        if reason: record['reason'] = str(reason)
        if edits:
            record['edits'] = {str(key) : str(diff) for key, diff in edits.items()}
            record['edited_by'] = str(edited_by) if edited_by is not None else record['by']
        self.status = target
        self.events.append(record)
        return record

    def reopen(self, *, opener, policy, audience = None, now = None):
        """ Opens the inner conversation again (a new call on the same subject) : its new `opener` and resolved
            `policy`, its status `open` when the opening needs no approval (see `opens_at_once`), else `proposed`.
            Returns the status """
        if self.status is not None and not self.is_closed:
            raise TurnRefused(INNER_STATUS, 'the inner conversation {} is `{}` : it cannot be opened again'.format(
                self.id, self.status
            ))
        self.opener     = dict(opener)
        self.policy     = dict(policy)
        self.members    = list(policy.get('members', None) or [])
        self.agents     = list(policy.get('agents', None) or [])
        self.result     = None
        previous, self.status = self.status, (OPEN if self.opens_at_once(audience) else PROPOSED)
        self.events.append({'event' : 'open', 'by' : None, 'time' : now, 'from' : previous, 'status' : self.status})
        return self.status

    def _may_decide(self, event, by):
        approvers = self.approvers(event)
        if approvers is not None:   return by in approvers
        if event == FINISH:
            return by is None or by == AGENT_ACTOR or by in (self.approvers(APPROVE_CLOSE) or ())
        if event == ABANDON:
            return by is None or by == AGENT_ACTOR or by == self._caller() or by in self._all_approvers()
        if event == INTERRUPT:      return by is None or by in self._all_approvers()
        return by is None

    def _caller(self):
        caller = (self.opener or {}).get('caller', None)
        return str(caller) if caller is not None else None

    def _all_approvers(self):
        return set(self.approvers(APPROVE_OPEN) or ()) | set(self.approvers(APPROVE_CLOSE) or ())

    @classmethod
    def load_inner(cls, directory, parent, inner_id):
        """ Rebuilds the inner conversation `inner_id` of the conversation `parent` of the agent `directory` (`None` if
            unknown) """
        config = load_config(inner_dir(conversation_dir(directory, parent), inner_id))
        if config is None: return None

        config = {
            k : v for k, v in config.items()
            if k in cls.__dataclass_fields__ and k not in cls.__config_exclude__ and k != 'id'
        }
        return cls(directory = directory, ** config)

def _resolve(entries, roles, base):
    """ The ids of `entries` (roles or ids), in order, each once """
    ids = []
    for entry in entries or ():
        entry = str(entry)
        if entry in base:       values = base[entry]
        elif entry in roles:    values = roles[entry]
        else:                   values = [entry]
        for value in values:
            if value not in ids: ids.append(value)
    return ids
