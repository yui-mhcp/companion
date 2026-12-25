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
import re
import uuid
import collections

from typing import List, Dict, Any
from dataclasses import dataclass, field

from utils import dump_data
from .refusal import DM_PARTICIPANT, KIND_MISMATCH, TurnRefused
from .session import Session, INACTIVITY, EXPLICIT, make_session_id, session_sort_key
from .storage import CONFIG_FILE, conversation_dir, load_config, session_ids as stored_session_ids

# `scope` of the history (see `Conversation.history`)
SESSION         = 'session'
CONVERSATION    = 'conversation'

# `Conversation.kind` : a single user (a DM, a web chat), a room (a channel of several people), or an inner conversation
# (a place anchored in another conversation, see `InnerConversation`)
DM      = 'dm'
GROUP   = 'group'
INNER   = 'inner'
KINDS   = (DM, GROUP, INNER)

# closed sessions kept in memory by a persisted conversation (they are immutable and saved :
# evicting them is lossless, a conversation-wide history reloads them on demand)
_max_sessions_in_memory = 10

@dataclass(unsafe_hash = True)
class Conversation:
    """
        A `Conversation` is the **permanent place** of an interaction : a Discord channel, a DM,
        a web chat, an evaluation scenario... A continuous interaction in it is a `Session` : a
        conversation holds a sequence of sessions (one active at a time).

        Hierarchy :
            agent (the `BaseLLM` + its `directory`)  ->  Conversation  ->  Session  ->  Message

        The conversation carries what the caller declares about the place (`kind`, `description`,
        `name`, `audience`, see `declare`), its participants and the state required to resolve the
        current session without listing its directory (`last_session`). It has **no** `messages`
        attribute on purpose : what a turn sees of the past is decided by the selectors
        (`history(scope, session)`), never implicitly.

        Arguments :
            - id    : the conversation id (e.g. the channel id)
            - name  : the conversation name (for readability, e.g. the name of a room on its platform : `rename`),
                      a path when it has several parts (« Server / #channel », the most specific last) — rendered in a
                      prompt by its `handle` only

            - kind  : `dm` (a single user), `group` (a room of several people) or `inner` (an `InnerConversation`,
                      never declared by a caller), `None` = not declared. Fixed by its first declaration
                      (`declare_kind`, a contradiction refuses the turn) : the memories read it, never the participants
                      of a session
            - description   : what the conversation is (e.g. the purpose of a room : « a channel of help for the
                              revisions »), given by the caller (`describe`, the last one given is kept), `None` = not
                              described. The templates render it (`conv_description`)
            - participants  : the (stable) ids of the users who took part in the conversation, in order of arrival
                              (a `dm` admits a single one, see `check_participant`)
            - audience  : the (stable) ids of the people who may read the whole history of the conversation (e.g. the
                          members of a room), given by the caller (`declare_audience`, the last one given is kept),
                          `None` = not declared (see `known_audience` and `conversations.audience`)

            - inactivity    : inactivity gap (seconds) closing a session (`None` = the agent's)
            - timezone  : the time zone of the conversation (IANA name, e.g. `'Europe/Brussels'`),
                          the calendar its dates are read in (`None` = the agent's)
            - last_session  : id of the last session (active or closed)
            - last_time     : last activity of `last_session` (informational, see `save`)
            - suspended     : the conversation waits for one of its inner conversations (`None` : it does not) —
                              `{inner_id, call_id, tool, session, message, answer, since}` : the call of a turn that
                              opened the inner conversation, the session and the messages of that turn (see `suspend`).
                              Its turns are refused until the resumption (`ConversationSuspended`), its session is never
                              closed by inactivity

            - metadata  : additional information
            - directory : the **agent** directory the conversation is persisted in (`None` =
                          in-memory, never persisted). The conversation lives in
                          `{directory}/conversations/{id}/` (see `conv_dir` and `storage.py`)
    """
    id      : Any   = field(default_factory = lambda: str(uuid.uuid4()), repr = False)
    name    : str   = field(default = None, hash = False)

    kind    : str   = field(default = None, hash = False)
    description : str   = field(default = None, hash = False, repr = False)
    participants    : List[Any] = field(default_factory = list, hash = False, repr = False)
    audience    : List[Any] = field(default = None, hash = False, repr = False)

    inactivity  : float = field(default = None, hash = False, repr = False)
    timezone    : str   = field(default = None, hash = False, repr = False)
    last_session    : str   = field(default = None, hash = False)
    last_time   : float = field(default = None, hash = False, repr = False)
    suspended   : Dict[str, Any] = field(default = None, hash = False, repr = False)

    metadata    : Dict[str, Any] = field(default_factory = dict, hash = False, repr = False)

    directory   : str   = field(default = None, hash = False, repr = False, compare = False)

    # the loaded sessions (`{id : Session}`) : every session of an in-memory conversation, the
    # active one + a bounded cache of closed ones for a persisted conversation
    _sessions   : Any   = field(default_factory = collections.OrderedDict, hash = False, repr = False, compare = False)
    # the known session ids (sorted), listed lazily from the directory
    _session_ids    : Any   = field(default = None, hash = False, repr = False, compare = False)

    # fields a caller may set when the conversation is created (see `ConversationManager.get_conv`)
    # (the `kind`, the `description` and the `audience` are declared apart : `declare`)
    __init_fields__     = ('name', 'inactivity', 'timezone', 'metadata')
    __state_fields__    = (
        'kind', 'description', 'participants', 'audience', 'last_session', 'last_time', 'suspended', '_sessions',
        '_session_ids'
    )
    __config_exclude__  = ('directory', '_sessions', '_session_ids')

    def __post_init__(self):
        self.id = str(self.id)
        check_kind(self.kind)

    @property
    def conv_dir(self):
        """ The conversation directory (`None` for an in-memory conversation) """
        if not self.directory: return None
        return conversation_dir(self.directory, self.id)

    @property
    def is_persisted(self):
        return bool(self.directory)

    @property
    def is_group(self):
        """ Whether the conversation is declared a room of several people (`kind = group`) """
        return self.kind == GROUP

    @property
    def is_inner(self):
        """ Whether the conversation is an inner conversation of another one (`InnerConversation`) """
        return self.kind == INNER

    @property
    def is_suspended(self):
        return self.suspended is not None

    @property
    def known_audience(self):
        """ The ids of the people who may read the conversation (`str`, in order) : its declared `audience`, else the
            single participant of a `dm` (nobody else reads a `dm`) — `None` : unknown (never deduced for a room : its
            speakers are not its members) """
        if self.audience: return [str(person) for person in self.audience]
        if self.kind == DM and len(self.participants) == 1: return [str(self.participants[0])]
        return None

    @property
    def handle(self):
        """ The short name of the conversation : the slug of the last part of its `name` (« Server / #revisions » ->
            `revisions`), `None` without one — how the memories of another conversation name it """
        if not self.name: return None
        from utils.text import convert_to_ascii

        part = self.name.rsplit('/', 1)[-1]
        return re.sub(r'[^a-z0-9]+', '-', convert_to_ascii(part).lower()).strip('-') or None

    @property
    def session_ids(self):
        """
            Ids of the sessions of the conversation, oldest first. A sub-directory is a session
            only if it holds a session `config.json` (what makes it loadable, see `Session.save`) :
            the other ones (e.g. `memory/`, the data of the conversation-scoped memories) are not
        """
        if self._session_ids is None:
            ids = set(self._sessions.keys()) | set(stored_session_ids(self.conv_dir))
            self._session_ids = sorted(ids, key = session_sort_key)
        return list(self._session_ids)

    @property
    def active_session(self):
        """ The open session (`None` if the last one is closed, or if there is none) """
        if self.last_session is None: return None
        session = self.get_session(self.last_session)
        return session if session is not None and not session.is_closed else None

    def declare(self, *, kind = None, description = None, name = None, audience = None):
        """ Declares what the caller of a turn tells about the place (`None` : unchanged) : its `kind`
            (`declare_kind`, a contradiction refuses the turn), its `description` (`describe`), its `name` (`rename`) and
            its `audience` (`declare_audience`) """
        self.declare_kind(kind)
        self.describe(description)
        self.rename(name)
        self.declare_audience(audience)

    def declare_kind(self, kind):
        """ Declares the `kind` of the conversation (`None` : nothing declared) : fixed by its first declaration, a
            contradiction refuses the turn (`TurnRefused`, `kind`) """
        check_kind(kind)
        if kind is None or kind == self.kind: return
        if self.kind is not None:
            raise TurnRefused(KIND_MISMATCH, 'the conversation {} is a `{}`, not a `{}`'.format(self.id, self.kind, kind))
        self.kind = kind

    def describe(self, description):
        """ Keeps `description` as what the conversation is (`None` : unchanged) """
        if description is None: return
        if not isinstance(description, str):
            raise ValueError('The `description` of a conversation is a text, got {!r}'.format(description))
        self.description = description.strip() or None

    def rename(self, name):
        """ Keeps `name` as the readable name of the conversation (`None` : unchanged) """
        if name is None: return
        if not isinstance(name, str):
            raise ValueError('The `name` of a conversation is a text, got {!r}'.format(name))
        self.name = name.strip() or self.name

    def declare_audience(self, audience):
        """ Keeps `audience` (stable ids) as the people who may read the conversation (`None` : unchanged) """
        if audience is None: return
        if isinstance(audience, (str, bytes)) or not isinstance(audience, (list, tuple, set, frozenset)):
            raise ValueError('The `audience` of a conversation is a list of ids, got {!r}'.format(audience))
        self.audience = list(dict.fromkeys(str(person) for person in audience if person is not None and str(person)))

    def check_participant(self, participant):
        """ Refuses (`TurnRefused`, `dm`) a turn of `participant` (a stable id, `None` : unknown) in a `dm` that already
            has another participant — nothing is recorded (see `add_participant`) """
        if participant is None or self.kind != DM: return
        others = [other for other in self.participants if str(other) != str(participant)]
        if others:
            raise TurnRefused(DM_PARTICIPANT, 'the conversation {} is the `dm` of {} : {!r} is refused'.format(
                self.id, others[0], participant
            ))

    def add_participant(self, participant):
        """ Records `participant` (a stable id, `None` : unknown) among the participants of the conversation """
        if participant is None or any(str(other) == str(participant) for other in self.participants): return
        self.check_participant(participant)
        self.participants.append(participant)

    def suspend(self, *, inner_id, call_id, tool = None, session = None, message = None, answer = None, since = None):
        """ Suspends the conversation on its inner conversation `inner_id`, opened by the call `call_id` of the tool
            `tool` in the turn whose user message is `message` and whose assistant message is `answer` (ids), in
            `session` (see `suspended`) """
        if self.suspended is not None:
            raise RuntimeError('The conversation {} is already suspended on {}'.format(
                self.id, self.suspended['inner_id']
            ))
        self.suspended = {
            'inner_id'  : str(inner_id),
            'call_id'   : call_id,
            'tool'      : tool,
            'session'   : str(session) if session is not None else None,
            'message'   : str(message) if message is not None else None,
            'answer'    : str(answer) if answer is not None else None,
            'since'     : since
        }
        return self.suspended

    def resume(self):
        """ Ends the suspension of the conversation : the record of its suspension (`None` : it was not suspended) """
        suspended, self.suspended = self.suspended, None
        return suspended

    def get_session_dir(self, session_id):
        return os.path.join(self.conv_dir, str(session_id)) if self.conv_dir else None

    def get_session(self, session_id):
        """ The `Session` with id `session_id`, loaded if needed (`None` if unknown) """
        session_id = str(session_id)
        session = self._sessions.get(session_id, None)
        if session is not None:
            self._sessions.move_to_end(session_id)
        elif self.conv_dir:
            session = Session.load(self.get_session_dir(session_id))
            if session is not None:
                self._sessions[session_id] = session
                self._evict_sessions()
        return session

    def iter_sessions(self, *, before = None, reverse = True):
        """ Iterates (lazily) over the sessions, most recent first by default, optionally
            restricted to the ones strictly `before` the given session id """
        ids = self.session_ids
        if before is not None:
            before = session_sort_key(before)
            ids = [sid for sid in ids if session_sort_key(sid) < before]
        if reverse: ids = ids[::-1]

        for session_id in ids:
            session = self.get_session(session_id)
            if session is not None: yield session

    def history(self, scope = SESSION, session = None):
        """
            The messages a selector may pick from, for the current `session` :
                - `session`     : the messages of `session` only (a `list`, copies included : they
                                  are the starting point of a resumed session)
                - `conversation`    : every message of the conversation up to `session`, as a
                                  lazy `History` (the previous sessions are only loaded when a
                                  selector iterates back that far). Copies are skipped : their
                                  originals are already in the previous sessions
        """
        if session is None: session = self.active_session

        if scope == SESSION:
            return list(session.messages) if session is not None else []
        elif scope == CONVERSATION:
            return History(self, session)
        raise ValueError('Unknown history scope : {} (expected `{}` or `{}`)'.format(
            scope, SESSION, CONVERSATION
        ))

    def resolve_session(self, now, *, session_id = None, new_session = False, inactivity = None, metadata = None):
        """
            Resolves the session of a turn at time `now` :
                1) `new_session`   : the active session is closed (`explicit`), a new one opens
                2) `session_id` = the active session   : it is used as is
                3) `session_id` = a closed session  : it is **never** reopened, a new session
                   `continues` it (starting from copies of its messages)
                4) otherwise, the active session is resumed if `now - last_time <= inactivity`,
                   else closed (`inactivity`, with `end = last_time` — the last activity, not the
                   `now` of the turn detecting it) and a new session opens
                5) no session : a new one opens

            Arguments :
                - now   : the turn time (injectable clock)
                - session_id    : explicit session (see above)
                - new_session   : whether to force a new session
                - inactivity    : the **effective** inactivity gap (`None` = never by inactivity)
                - metadata  : `Session.metadata` of the session this call **opens** (ignored when
                  an existing session is resumed) — e.g. the id of the external benchmark session
                  a scenario session replays (`source_session_id`), which is what makes a
                  session-level recall assertion possible
            Return :
                - (session, closed) : the session of the turn, and the sessions closed by the
                  resolution (to persist, and to notify to the memories)
        """
        closed = []
        active = self.active_session

        if new_session:
            if active is not None: closed.append(self.close_session(reason = EXPLICIT))
            return self._open_session(now, metadata = metadata), closed

        if session_id is not None and (active is None or str(session_id) != active.id):
            previous = self.get_session(session_id)
            if previous is None:
                raise ValueError('Unknown session `{}` in conversation `{}`'.format(session_id, self.id))

            if active is not None: closed.append(self.close_session(reason = EXPLICIT))
            return self._open_session(now, continues = previous, metadata = metadata), closed

        if active is not None:
            if session_id is not None or inactivity is None or now - active.last_time <= inactivity:
                return active, closed

            closed.append(self.close_session(reason = INACTIVITY))

        return self._open_session(now, metadata = metadata), closed

    def close_session(self, now = None, *, reason = EXPLICIT):
        """
            Closes the active session at time `now` (`None` = its last activity, never before
            it), returning it (`None` if no session is active). `last_time` stays the last
            **activity** of the session (not its `end`), like `save` sets it
        """
        session = self.active_session
        if session is None: return None

        session.close(now, reason)
        self.last_time = session.last_time
        return session

    def _open_session(self, now, *, continues = None, metadata = None):
        session = Session(
            id      = make_session_id(now, existing = set(self.session_ids)),
            conv_id = self.id,
            start   = now,
            continues   = continues.id if continues is not None else None,
            metadata    = dict(metadata) if metadata else {}
        )
        if continues is not None:
            session.add_copies(continues.messages)

        self._sessions[session.id] = session
        self._session_ids   = sorted(self.session_ids + [session.id], key = session_sort_key)
        self.last_session   = session.id
        self.last_time      = now
        self._evict_sessions()
        return session

    def _evict_sessions(self):
        """ Bounded cache of the closed sessions of a persisted conversation (see `get_session`) """
        if not self.conv_dir: return

        for session_id in list(self._sessions.keys()):
            if len(self._sessions) <= _max_sessions_in_memory: break
            session = self._sessions[session_id]
            if session.is_closed and session._n_logged == len(session.messages):
                self._sessions.pop(session_id)

    def get_state(self):
        """
            State rolled back when a request is aborted : what a turn may declare (`declare`, its
            `name` aside), the participants and the session pointers — a session opened by an aborted turn is discarded
            with it. The sessions themselves are not copied : a session closed
            by the resolution stays closed (it is a fact, persisted right away)
        """
        return {
            k : v.copy() if hasattr(v, 'copy') else v
            for k, v in ((k, self.__dict__[k]) for k in type(self).__state_fields__)
        }

    def set_state(self, state):
        # copied (like `get_state`) : the same `state` can be restored several times
        self.__dict__.update({
            k : v.copy() if hasattr(v, 'copy') else v for k, v in state.items()
        })

    def get_config(self):
        """ The conversation state **minus** the sessions (persisted in their own directories) """
        return {
            k : getattr(self, k) for k in self.__dataclass_fields__
            if k not in self.__config_exclude__
        }

    def save(self, * sessions):
        """
            Persists the conversation : its `sessions` (new messages appended to their log, config
            rewritten), then its `config.json` (atomically). Returns the config file, `None` for an
            in-memory conversation (nothing written)
        """
        if not self.conv_dir: return None

        for session in sessions:
            if session is None: continue
            session.save(self.get_session_dir(session.id))
            if session.id == self.last_session: self.last_time = session.last_time

        filename = os.path.join(self.conv_dir, CONFIG_FILE)
        dump_data(filename, self.get_config(), indent = 2, atomic = True)
        return filename

    @classmethod
    def load(cls, directory, conv_id):
        """ Rebuilds the conversation `conv_id` of the agent `directory` (`None` if unknown) """
        config = load_config(conversation_dir(directory, conv_id))
        if config is None: return None

        config = {
            k : v for k, v in config.items()
            if k in cls.__dataclass_fields__ and k not in cls.__config_exclude__
        }
        return cls(directory = directory, ** config)

class History:
    """
        Lazy conversation-wide history (see `Conversation.history`) : the messages of the
        current `session` then of the previous sessions, loaded **backward** on demand.

        `reversed(history)` is lazy (a recency-based selector stops loading as soon as its
        budget is exhausted) ; any other access (`len`, iteration, indexing) loads the whole
        conversation once and caches it.
    """
    def __init__(self, conv, session):
        self.conv   = conv
        self.session    = session

        self._messages  = None

    def __reversed__(self):
        if self._messages is not None:
            yield from reversed(self._messages)
            return

        if self.session is not None:
            for message in reversed(self.session.messages):
                if message.copied_from is None: yield message

        before = self.session.id if self.session is not None else None
        for session in self.conv.iter_sessions(before = before):
            for message in reversed(session.messages):
                if message.copied_from is None: yield message

    def __bool__(self):
        return next(iter(reversed(self)), None) is not None

    def to_list(self):
        if self._messages is None:
            self._messages = list(reversed(self))[::-1]
        return self._messages

    def __len__(self):
        return len(self.to_list())

    def __iter__(self):
        return iter(self.to_list())

    def __getitem__(self, idx):
        return self.to_list()[idx]

    def copy(self):
        return self.to_list().copy()

def check_kind(kind):
    """ Raises a `ValueError` for an unknown kind of conversation (`None` : not declared) """
    if kind is not None and kind not in KINDS:
        raise ValueError('The `kind` of a conversation is one of {}, got {!r}'.format(KINDS, kind))
