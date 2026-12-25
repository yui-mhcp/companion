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
import collections

from utils import load_json
from ..dates import get_timezone
from .session import EXPLICIT
from .storage import CONFIG_FILE, inner_ids
from .conversation import Conversation
from .inner import InnerConversation, inner_conv_id
from .refusal import UNKNOWN_INNER, TurnRefused

_max_conv_in_memory = 10

class ConversationManager:
    """
        Registry of the `Conversation`s of the agents a `BaseLLM` serves, keyed by
        `(directory, conv_id)` — `directory` being the **agent** (`None` = the in-memory agent,
        never persisted).

        Only the active session of a conversation is loaded ; the previous ones are loaded on
        demand (conversation-wide history, see `Conversation.history`).

        It persists the session boundaries (`Conversation.save`) : a session closed by the
        resolution (inactivity, `new_session`, ...) is saved right away, as it is a fact that
        does not depend on the outcome of the turn (an aborted turn does not reopen it).

        Arguments :
            - inactivity    : the default inactivity gap (seconds) closing a session. It is
              overridden by the agent configuration (`{directory}/config.json`), then by the
              conversation's (`Conversation.inactivity`), then by the `infer(inactivity = ...)`
              argument — except for a conversation suspended on an inner conversation, and an active inner
              conversation : their sessions are never closed by inactivity (see `get_inactivity`)

        The **inner conversations** of a conversation (`InnerConversation`) are registered like the conversations, under
        their own id (`{parent}~{inner_id}`) : `get_inner` resolves one from its parent, `create_inner` creates one,
        `open_inner_session` opens its session (with copies of the last messages of the parent).
    """
    def __init__(self, *, inactivity = 1800.):
        self.inactivity = inactivity

        self._convs     = collections.OrderedDict()
        self._agents    = {}

    def __len__(self):
        return len(self._convs)

    def __contains__(self, key):
        return key in self._convs

    def get_agent_config(self, directory):
        """ The general configuration of the agent `directory` (`{directory}/config.json`, cached) """
        if not directory: return {}
        if directory not in self._agents:
            self._agents[directory] = load_json(
                os.path.join(directory, CONFIG_FILE), default = {}
            ) or {}
        return self._agents[directory]

    def get_conv(self, *, conv_id = None, directory = None, kind = None, description = None, conv_name = None, audience = None,
                 ** kwargs):
        """
            The `Conversation` `conv_id` of the agent `directory`, loaded (or created) if needed.
            `kwargs` may hold the initial configuration of a **new** conversation
            (`Conversation.__init_fields__`), the other entries are ignored. Its `kind`, `description`,
            name `conv_name` and `audience` are declared (`Conversation.declare` : a contradicting kind
            raises `TurnRefused`), for a new conversation as for an existing one
        """
        if conv_id is None: conv_id = 'cli'

        key  = (directory, str(conv_id))
        conv = self._convs.get(key, None)
        if conv is None and directory:
            conv = Conversation.load(directory, conv_id)

        if conv is None:
            conv = Conversation(
                id = conv_id,
                directory = directory,
                ** {k : v for k, v in kwargs.items() if k in Conversation.__init_fields__}
            )
        conv.declare(kind = kind, description = description, name = conv_name, audience = audience)

        self._register(key, conv)
        return conv

    def _register(self, key, conv):
        self._convs[key] = conv
        self._convs.move_to_end(key)
        self._evict_old_convs()

    def _evict_old_convs(self):
        """
            Bounded LRU eviction of the conversations. Only the persisted ones are evicted —
            they are flushed to disk on each turn, so dropping them is lossless. The in-memory
            conversations are never evicted (they are not persisted anywhere)
        """
        for key in list(self._convs.keys()):
            if len(self._convs) <= _max_conv_in_memory:
                break
            if key[0] is None:
                continue
            self._convs.pop(key, None)

    def pop(self, conv_id, *, directory = None):
        """ Forgets the conversation `conv_id` (a `Conversation` or an id) of the agent `directory` """
        if isinstance(conv_id, Conversation):
            directory, conv_id = conv_id.directory, conv_id.id
        return self._convs.pop((directory, str(conv_id)), None)

    def get_inner(self, parent, inner_id):
        """ The inner conversation `inner_id` of the conversation `parent` (an `InnerConversation`), loaded if needed —
            `TurnRefused` (`unknown_inner`) when it does not exist. Its audience is the parent's (refreshed : the
            audience of a room may change) """
        key  = (parent.directory, inner_conv_id(parent.id, inner_id))
        conv = self._convs.get(key, None)
        if conv is None and parent.directory:
            conv = InnerConversation.load_inner(parent.directory, parent.id, inner_id)
        if conv is None:
            raise TurnRefused(UNKNOWN_INNER, 'the conversation {} has no inner conversation {!r}'.format(parent.id, inner_id))
        self._register(key, conv)
        conv.audience = parent.known_audience
        if conv.parent_kind is None: conv.parent_kind = parent.kind
        return conv

    def create_inner(self, parent, inner_id, ** kwargs):
        """ A new inner conversation `inner_id` of `parent` (`kwargs` : the fields of `InnerConversation`), registered,
            not saved """
        conv = InnerConversation(
            parent = parent.id, parent_kind = parent.kind, inner_id = inner_id, directory = parent.directory,
            timezone = parent.timezone, ** kwargs
        )
        conv.audience = parent.known_audience
        self._register((parent.directory, conv.id), conv)
        return conv

    def find_inner(self, parent, inner_id):
        """ The inner conversation `inner_id` of `parent`, `None` when it does not exist """
        try:
            return self.get_inner(parent, inner_id)
        except TurnRefused:
            return None

    def inner_ids(self, parent):
        """ The names of the inner conversations of `parent`, persisted or registered """
        names = set(inner_ids(parent.conv_dir))
        names.update(
            conv.inner_id for (directory, _), conv in self._convs.items()
            if isinstance(conv, InnerConversation) and directory == parent.directory and conv.parent == str(parent.id)
        )
        return sorted(names)

    def open_inner_session(self, parent, inner, now, *, anchor = None, copies = None):
        """
            Opens a new session of the inner conversation `inner` at time `now` (its active session closed first,
            `explicit`), anchored on the call `anchor` (`Session.metadata.anchor`), starting with copies of the last `copies` messages of the active
            session of `parent` (its heard messages included, never its copies), the session of the parent it was opened
            from recorded (`metadata.parent_session` : e.g. its summaries shown in the inner conversation). The session
            is **unannounced** (`metadata.announced = False`) : the memories of the inner conversation receive
            `session_open` at its first turn or heard message. Returns `(session, closed)`, both persisted
        """
        source = parent.active_session
        session, closed = self.resolve_session(inner, now, new_session = True, metadata = {
            'anchor' : anchor, 'announced' : False, 'parent_session' : source.id if source is not None else None
        })
        if source is not None and copies:
            messages = [message for message in source.messages if message.copied_from is None]
            session.add_copies(messages[- copies :])
        self.save(inner, session, * closed)
        return session, closed

    def get_inactivity(self, conv, inactivity = None):
        """ The effective inactivity gap of `conv` (see the class docstring for the priorities), `None` (never) for a
            conversation suspended on an inner conversation and for an active inner conversation """
        if conv.is_suspended or getattr(conv, 'is_active', False): return None
        if inactivity is not None:      return inactivity
        if conv.inactivity is not None: return conv.inactivity
        return self.get_agent_config(conv.directory).get('inactivity', self.inactivity)

    def get_timezone(self, conv, timezone = None):
        """
            The effective time zone of `conv` (an IANA name, `None` = the machine's local time) :
            the `infer(timezone = ...)` argument, else the conversation's, else the agent
            configuration's (`{directory}/config.json`). Only a **calendar** (how the dates are
            read / written) : the time itself always comes from the injectable clock (`now`).
            Validated here (an unknown zone raises)
        """
        if timezone is None: timezone = conv.timezone
        if timezone is None: timezone = self.get_agent_config(conv.directory).get('timezone', None)
        get_timezone(timezone)
        return timezone

    def resolve_session(self, conv, now, *, session_id = None, new_session = False, inactivity = None, metadata = None):
        """
            Resolves the session of a turn at time `now` (see `Conversation.resolve_session`),
            persisting the sessions it closed. Returns `(session, closed)`
        """
        session, closed = conv.resolve_session(
            now,
            session_id  = session_id,
            new_session = new_session,
            inactivity  = self.get_inactivity(conv, inactivity),
            metadata    = metadata
        )
        if closed: self.save(conv, * closed)
        return session, closed

    def close_session(self, conv, now = None, *, reason = EXPLICIT):
        """ Explicitly closes the active session of `conv` at time `now` (`None` if none is active) """
        session = conv.close_session(now, reason = reason)
        if session is not None: self.save(conv, session)
        return session

    def save(self, conv, * sessions):
        """ Persists `conv` and its `sessions` (`Conversation.save`) : whether something was written (`False` for an
            in-memory conversation) """
        return conv.save(* sessions) is not None
