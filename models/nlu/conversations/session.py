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
import uuid

from typing import List, Dict, Any
from datetime import datetime, timezone
from dataclasses import dataclass, field

from utils import load_data, dump_data, dump_json
from .message import Message, pop_content
from .storage import CONFIG_FILE, MESSAGES_FILE, load_config

# `Session.reason` (why a session was closed)
INACTIVITY  = 'inactivity'
EXPLICIT    = 'explicit'

# Readable **and** sortable (see `session_sort_key` for the collision suffixes), filesystem-safe
SESSION_ID_FORMAT   = '%Y-%m-%d_%H-%M-%S'

@dataclass(unsafe_hash = True)
class Session:
    """
        A `Session` is a **continuous interaction** within a `Conversation` : the unit of the
        default ("raw") context, of the session-scoped memories (working memory, segments) and
        the hard cut of the segmentation. It is **structural** : it exists whether the memory
        layer is enabled or not, and its boundaries are *recorded*, never re-derived from a
        configuration (see `Conversation.resolve_session`).

        A session is closed by inactivity (`end` = its last activity) or explicitly (`new_session`,
        command, end of an evaluation session), and is **immutable** once closed : "resuming" it
        opens a new session that `continues` it, starting from copies of its messages
        (`add_copies`).

        Arguments :
            - id    : the session id = its start date (see `make_session_id`), sortable
            - conv_id   : the id of the `Conversation` it belongs to

            - start / end   : start time (the first turn's `now`) / end time (`None` while open)
            - reason    : why the session was closed (`inactivity`, `explicit`, ...)
            - continues : id of the (closed) session this one resumes, if any
            - participants  : the (stable) ids of the users who took part in the session (the speakers of the
                              heard messages included)

            - messages  : the list of `Message` of the session
            - metadata  : additional information (e.g. the id of an external benchmark session)

        Persistence (see `save` / `load`), in `{conv_dir}/{session.id}/` :
            config.json     : everything but the messages (rewritten atomically)
            messages.jsonl  : append-only, **messages only** (the memories store their own data)
    """
    id      : str
    conv_id : Any   = field(default = None, repr = False)

    start   : float = field(default = None, hash = False)
    end     : float = field(default = None, hash = False)
    reason  : str   = field(default = None, hash = False)
    continues   : str   = field(default = None, hash = False)
    participants    : List[Any] = field(default_factory = list, hash = False, repr = False)

    messages    : List[Message] = field(default_factory = list, hash = False, repr = False)
    metadata    : Dict[str, Any]    = field(default_factory = dict, hash = False, repr = False)

    # number of messages already flushed to `messages.jsonl` (describes the file, not the
    # session : excluded from the config and from `get_state` / `set_state`)
    _n_logged   : int   = field(default = 0, hash = False, repr = False, compare = False)

    __state_fields__    = ('messages', 'participants')
    __config_exclude__  = ('messages', '_n_logged')

    @property
    def is_closed(self):
        return self.end is not None

    @property
    def last_time(self):
        """
            Time of the last activity of the session : its last **own** message that is not heard, else its
            `start`. The copies of a resumed session keep their original (older) time, so they
            never count as an activity of this session (otherwise it could end before it starts). A
            heard message (`Message.heard`) is not an activity either : the agent listening to a room
            does not keep its session open
        """
        for message in reversed(self.messages):
            if message.copied_from is None and not message.heard: return message.time
        return self.start

    @property
    def last_message_time(self):
        """ Time of the last **own** message of the session, heard ones included (`None` without any) : the end
            of a session is never before it """
        for message in reversed(self.messages):
            if message.copied_from is None: return message.time
        return None

    def __len__(self):
        return len(self.messages)

    def __getitem__(self, idx):
        return self.messages[idx]

    def __contains__(self, message_id):
        """ Returns whether `message_id` (or a `Message`) is in the session """
        message_id = str(getattr(message_id, 'id', message_id))
        return any(str(msg.id) == message_id for msg in reversed(self.messages))

    def get_message(self, message_id):
        """ The `Message` with id `message_id` (`None` if not in the session) """
        message_id = str(message_id)
        for message in reversed(self.messages):
            if str(message.id) == message_id: return message
        return None

    def _append(self, content, /, role, metadata = None, ** kwargs):
        if self.is_closed:
            raise RuntimeError('The session {} is closed : it cannot receive new messages'.format(self.id))

        if metadata is None:
            metadata = {
                k : kwargs.pop(k) for k in list(kwargs.keys())
                if k not in Message.__dataclass_fields__
            }
        message = Message(
            content = content,
            role    = role,
            conv_id = self.conv_id,
            session_id  = self.id,
            metadata    = metadata,
            ** kwargs
        )
        self.messages.append(message)

        if role == 'user' and message.copied_from is None:
            participant = message.user_id if message.user_id is not None else message.user
            if participant is not None and participant not in self.participants:
                self.participants.append(participant)

        return message

    def add_message(self, _message = None, /, ** kwargs):
        """ Add a new message to the session """
        if _message is not None:
            if isinstance(_message, str):       kwargs['text'] = _message
            elif isinstance(_message, dict):    kwargs.update(_message)

        return self._append(pop_content(kwargs), ** kwargs)

    def add_copies(self, messages):
        """
            Appends **copies** of `messages` (the starting point of a session resuming a closed
            one, see `Conversation.resolve_session`). Each copy gets a new id and is marked with
            `copied_from` = the id of the *original* message (a copy of a copy points to the
            original), so that the conversation-wide history counts it once and the memories
            never re-process it
        """
        copies = []
        for message in messages:
            data = message.to_json()
            data.update({
                'id'    : uuid.uuid4(),
                'conv_id'   : self.conv_id,
                'session_id'    : self.id,
                'copied_from'   : str(message.copied_from or message.id)
            })
            copy = Message.from_dict(data)
            self.messages.append(copy)
            copies.append(copy)
        return copies

    def close(self, end, reason):
        """ Closes the session at time `end` (`None` : its last activity), never before its last own message (a
            heard one included) """
        if self.is_closed:
            raise RuntimeError('The session {} is already closed'.format(self.id))

        if end is None: end = self.last_time
        for bound in (self.last_time, self.last_message_time):
            if bound is not None and (end is None or end < bound): end = bound

        self.end    = end
        self.reason = reason
        return self

    def get_state(self):
        return {k : self.__dict__[k].copy() for k in self.__state_fields__}

    def set_state(self, state):
        # copied (like `get_state`) : the same `state` can be restored several times
        self.__dict__.update({k : v.copy() for k, v in state.items()})

    def get_config(self):
        """ The session state **minus** the message stream (see `save`) """
        return {
            k : getattr(self, k) for k in self.__dataclass_fields__
            if k not in self.__config_exclude__
        }

    def save(self, directory):
        """
            Persists the session in `directory` (its own directory) : rewrites `config.json`
            atomically, then appends the new messages to `messages.jsonl`. Returns the number of
            logged messages.

            The config is written **first** : it is what makes the session loadable (see
            `load`), so a crash between the two writes loses at most the new messages, never
            the whole session. A partial trailing line (crash mid-write) is terminated before
            the append, otherwise the first new message would be glued to it and dropped at
            load time
        """
        os.makedirs(directory, exist_ok = True)
        dump_json(os.path.join(directory, CONFIG_FILE), self.get_config(), indent = 2, atomic = True)

        new_messages = self.messages[self._n_logged :]
        if new_messages:
            _terminate_partial_line(os.path.join(directory, MESSAGES_FILE))
            dump_data(
                os.path.join(directory, MESSAGES_FILE),
                [message.to_json() for message in new_messages],
                mode = 'a'
            )
            self._n_logged = len(self.messages)

        return self._n_logged

    @classmethod
    def load(cls, directory):
        """
            Rebuilds the session persisted in `directory`, or returns `None` if there is none.
            Messages logged twice (e.g. an interrupted flush) are loaded once (`Message.id`)
        """
        config = load_config(directory)
        if config is None: return None

        config = {k : v for k, v in config.items() if k in cls.__dataclass_fields__ and k not in cls.__config_exclude__}

        messages, ids = [], set()
        for data in load_data(os.path.join(directory, MESSAGES_FILE), default = []) or []:
            if not isinstance(data, dict): continue

            message = Message.from_dict(data)
            if str(message.id) in ids: continue

            ids.add(str(message.id))
            messages.append(message)

        return cls(messages = messages, _n_logged = len(messages), ** config)

def make_session_id(start, existing = ()):
    """
        Session id = its start date (UTC, `SESSION_ID_FORMAT`), e.g. `2026-09-19_14-03-12`.
        A collision (two sessions started within the same second) is resolved by a numeric
        suffix (`_1`, `_2`, ...) : the id stays a pure function of the log, so a replay produces
        the same ids
    """
    base = datetime.fromtimestamp(start, tz = timezone.utc).strftime(SESSION_ID_FORMAT)

    session_id, n = base, 0
    while session_id in existing:
        n += 1
        session_id = '{}_{}'.format(base, n)
    return session_id

def session_sort_key(session_id):
    """
        Chronological sort key of a session id (see `make_session_id`) : the numeric collision
        suffix is compared as an `int`, so that `..._10` sorts after `..._9` (a plain
        lexicographic sort would not). The id itself is the final tie-break (total order)
    """
    session_id = str(session_id)
    base, _, suffix = session_id.rpartition('_')
    if base and suffix.isdigit():
        return (base, int(suffix), session_id)
    return (session_id, 0, session_id)

def _terminate_partial_line(filename):
    """ Appends a `\\n` to `filename` if it is non-empty and does not end with one """
    if not os.path.exists(filename): return

    with open(filename, 'rb') as file:
        file.seek(0, os.SEEK_END)
        if file.tell() == 0: return
        file.seek(-1, os.SEEK_END)
        if file.read(1) == b'\n': return

    with open(filename, 'ab') as file:
        file.write(b'\n')
