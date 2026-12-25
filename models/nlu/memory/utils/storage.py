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
    The storage layout of the memories (pure helpers : no `Memory` here).

        {session_dir}/memory/config.json        the configuration of the session's `MemoryList`
                                                (rebuilds it for its close after a restart)
        {session_dir}/memory/{name}/            the storage of a memory of scope `session`
        {conv_dir}/memory/{name}/               the storage of a memory of scope `conversation`
        {memory storage}/{log}/data.jsonl       an append-only log of a memory (`get_memory_log`)

    A memory **only reads its own storage** (see `Memory`) : the only exception is a memory reading
    the storage of its own name in another session (e.g. `SummaryMemory` copying the summaries of
    the session it resumes), through these helpers. Nothing is written for a conversation that is
    not persisted (in-memory conversation : every directory is `None`).
"""

import os

from utils import load_data, dump_data
from utils.databases import JSONLDatabase

# `Memory.scope` : the lifetime of the state of a memory
SESSION_SCOPE       = 'session'
CONVERSATION_SCOPE  = 'conversation'

# `{session_dir}/{MEMORY_DIR}/{CONFIG_FILE}`
MEMORY_DIR  = 'memory'
CONFIG_FILE = 'config.json'

def get_memory_dir(conv, session = None, scope = SESSION_SCOPE):
    """
        Where the memories of `scope` persist their data (`None` for an in-memory conversation) :
            - `session`         : `{session_dir}/memory` (`session` : a `Session` or its id)
            - `conversation`    : `{conv_dir}/memory` (`session` is ignored)
    """
    if scope == CONVERSATION_SCOPE:
        return os.path.join(conv.conv_dir, MEMORY_DIR) if conv.conv_dir else None
    elif scope != SESSION_SCOPE:
        raise ValueError('Unsupported memory scope : {}'.format(scope))

    session_dir = conv.get_session_dir(getattr(session, 'id', session))
    return os.path.join(session_dir, MEMORY_DIR) if session_dir else None

def get_memory_path(conv, name, session = None, scope = SESSION_SCOPE):
    """ The storage of the memory `name` of `scope` (`{memory dir}/{name}`, `None` in memory) """
    directory = get_memory_dir(conv, session, scope)
    return os.path.join(directory, name) if directory else None

def get_memory_log(path):
    """
        The append-only log stored in `path` (`{path}/data.jsonl`, in-memory if `path` is `None`),
        read from the disk : a private instance (`cache = False`, see `DatabaseLoader`) — a reader
        of the logs written by another process is never stale — whose records are appended in
        memory and flushed by `save_data`
    """
    return JSONLDatabase(path, 'id', autoflush = False, cache = False)

def has_memory(conv, session):
    """ Whether `session` has persisted memory data (its memory directory exists) """
    directory = get_memory_dir(conv, session)
    return directory is not None and os.path.isdir(directory)

def load_config(conv, session):
    """ The memory configuration persisted by `session` (`None` if none) """
    directory = get_memory_dir(conv, session)
    if directory is None: return None
    return load_data(os.path.join(directory, CONFIG_FILE), default = None)

def save_config(directory, config):
    """ Persists the memory configuration of a session in its memory `directory` """
    dump_data(os.path.join(directory, CONFIG_FILE), config)
