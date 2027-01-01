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
    `MemoryManager` : the registry `BaseLLM` holds, the counterpart of `ConversationManager`
    for the memory layer. It answers "which `MemoryList` for this session ?" and resolves the
    `infer(memory = ...)` argument :

        - `None` / `False`  : memory layer off (an empty `MemoryList` : baseline, prompt
                              byte-identical)
        - `True`            : on, with the manager's default configuration
        - `dict`            : on, with exactly this configuration (experiment / bot config)
        - `MemoryList`      : used as is

    A configuration lists the **enabled** memories, `{name : kwargs}` (`Memory.name`, the
    registered memories, see the package `__init__.py`), plus the size of the worker pool running their
    background jobs :

        {'session_memory' : {'max_items' : 10, 'min_turns' : 3, 'classifier' : {...}}, 'memory_workers' : 1}
        {'working_memory' : {...}, 'segments' : {...}}      # one question per memory

    **Levels** : a configuration may also override itself for a kind of conversation and for one conversation —
    agent (the configuration itself) > kind (`kinds : {dm | group | inner : {...}}`) > conversation (`conversations :
    {conv_id : {...}}`), merged in that order (`resolve_config`, `merge_config` : a `dict` merged key by key, a `None` removing the
    key — a memory disabled, an option back to its default —, any other value replacing it) :

        {'session_memory' : {}, 'state' : {}, 'kinds' : {'group' : {'state' : None}}}   # no state in a room

    A level never changes an option of the agent (`Memory.agent_options`, e.g. the placement of the cards, and
    `memory_workers`) : `ValueError`. Every entry point resolves the configuration for its conversation (`config_for`),
    the lists are built and persisted with the resolved one.

    `memory_workers = 0` runs the jobs inline (unit tests, the keras runtime) ; the executors
    are shared by every session of the manager (one per pool size). The default pool has 2
    workers : a long job (a summary, see `SummaryMemory`) does not delay the classifiers of the
    next turn — the order of the results is only guaranteed per memory anyway. The results
    finished between two turns are applied by the **applier**, a single thread shared by the
    lists with an executor (see `MemoryList`) : a chain of jobs (e.g. the cards over their cap,
    rethemed one by one) goes on without waiting for the next message.

    A `MemoryList` is cached by `(directory, conv_id, session_id)` and follows its `Session`
    object : when the session is reloaded (LRU eviction, process restart) or the configuration
    changes, the list is **rebuilt** from the memories' own storage (`MemoryList.load`), so its
    state never has to be persisted on its own. It lives as long as its session : the manager is
    notified of every structural session close (`close_session`), whatever the memory
    configuration of the turn that closed it — the list is then rebuilt with the configuration
    persisted by the session (`{session_dir}/memory/config.json`).

    **Admission** (`admit`) : before the session of a turn is resolved, the class of each configured memory may
    refuse the turn or name a conversation holding the agent, to close first (`Memory.admit`, see `admission.py`) —
    atomically with the resolution of the session when a memory requires it (`serial`). The conversation holding the
    agent is then **handed over** (`handover`) : its memories complete what must precede another conversation, and free
    the agent (`vacate` for a conversation without memory data).

    The close is **sequential** within a conversation : `close_session` waits for every job of
    the session, those launched by `session_close` included (e.g. the final summary), before the
    next session of the conversation is opened. Two lists of the same conversation are therefore
    never alive at the same time — which is what lets a memory of scope `conversation` be shared
    between them without lock. The cost is on the first turn after an implicit close
    (inactivity, `new_session`) ; the planned optimization is to close the inactive sessions in
    the background (an inactivity sweep), off the turn's path.

    Memories of scope `conversation` (`Memory.scope`) : **one instance per conversation**, kept
    in a conversation-level cache (`(directory, conv_id, name)`) and re-used by every session
    list built with the same kwargs (`build_memories(shared = ...)`) — the instance follows the
    session (`Memory.attach`), its state survives the sessions (and is never reloaded from its
    storage while alive). It is released with its conversation (`pop`, `close`) or by the LRU
    eviction, which skips a conversation that still has a live session list.

    Threading : the caches of the manager are guarded by a lock held for their updates only — a list is never closed
    nor flushed under it (a flush waits for the jobs of its session) : the turns of several conversations served at
    once never wait for the close of another one.

    What is shared *between* conversations is keyed by agent (`directory`) : an agent-level store
    is opened once per directory and shared by the memory of every conversation (e.g. the
    `CardStore` of the `cards` memory with `store : agent`, its shared layers) — no `agent` scope is needed in this
    manager. `release_directory` forgets them (a temporary agent removed).
"""

import os
import copy
import logging
import threading
import collections

from concurrent.futures import ThreadPoolExecutor

from .memory_list import MemoryList
from ..conversations.conversation import KINDS
from .utils import CONVERSATION_SCOPE, get_memory_dir, get_memory_path, has_memory, load_config

logger = logging.getLogger(__name__)

# the configuration of `memory = True` (the joint layer)
DEFAULT_CONFIG  = {'session_memory' : {}}
DEFAULT_WORKERS = 2

# the entries of a configuration that are not memories : the size of the worker pool, the levels
WORKERS_KEY         = 'memory_workers'
KINDS_KEY           = 'kinds'
CONVERSATIONS_KEY   = 'conversations'
LEVEL_KEYS      = (KINDS_KEY, CONVERSATIONS_KEY)
RESERVED_KEYS   = (WORKERS_KEY, ) + LEVEL_KEYS

_max_memories_in_cache  = 10
# conversations whose `conversation`-scoped memories are kept alive (LRU, see `_evict`)
_max_conversations_in_cache = 10

class MemoryManager:
    """
        Arguments :
            - model : the conversational model (the agent), given to the memories (`Memory.model`)
            - defaults  : the configuration used for `memory = True` (and to close a session
              whose configuration was not persisted). Default : `{'session_memory' : {}}`
    """
    def __init__(self, *, model = None, ** defaults):
        self.model      = model
        self.defaults   = defaults or dict(DEFAULT_CONFIG)

        self._lists     = collections.OrderedDict()
        # `{(directory, conv_id) : {name : (kwargs, memory)}}` : the `conversation`-scoped
        # memories, shared by the lists of the successive sessions of a conversation
        self._conv_memories = collections.OrderedDict()
        self._executors = {}
        self._applier   = None
        self._lock      = threading.RLock()

    def __len__(self):
        return len(self._lists)

    def __contains__(self, key):
        return key in self._lists

    def resolve(self, memory, conv, session):
        """ Resolves an `infer(memory = ...)` value (see the module docstring) to a `MemoryList` """
        if memory is None or memory is False:   return MemoryList(conv = conv, session = session)
        if isinstance(memory, MemoryList):      return memory
        return self.get(conv, session, self.config_for(memory, conv))

    def config_for(self, memory, conv):
        """ The configuration of the memories of `conv` for an `infer(memory = ...)` value, its levels resolved (see
            `resolve_config`), completed by what the agent declared (`Memory.declared_kwargs`, see
            `declared_config`) : `None` for none and for a `MemoryList` """
        if memory is None or memory is False or isinstance(memory, MemoryList): return None
        if memory is True: return declared_config(resolve_config(self.defaults, conv), conv)
        if isinstance(memory, dict): return declared_config(resolve_config(memory, conv), conv)
        raise ValueError(
            '`memory` should be `None`, a `bool`, a config `dict` or a `MemoryList`, got {}'.format(type(memory))
        )

    def declare_families(self, directory, families):
        """ The families of cards the tools of a turn declare to the agent `directory` (`Memory.declare_families` of
            every registered memory) : whether something changed — the configurations completed by them change with it,
            the lists built with the previous one are rebuilt at their next use """
        from . import get_memory_class, get_memory_names

        if not families: return False
        changed = False
        for name in get_memory_names():
            changed = get_memory_class(name).declare_families(directory, families) or changed
        return changed

    def configured(self, memory, conv):
        """ `[(memory class, kwargs)]` of the memories `memory` (an `infer(memory = ...)` value) enables in `conv`, `[]`
            for none and for a `MemoryList` """
        from . import get_memory_class

        config = self.config_for(memory, conv)
        return [(get_memory_class(name), kwargs) for name, kwargs in memory_entries(config or {})]

    def admit(self, conv, memory, *, now, participant = None):
        """ The admission of a turn of `participant` in `conv` at `now` by the memories of `memory` (an `infer(memory = ...)`
            value) : `None`, or the first `admission.Occupant` a memory asks to close first ; a refusal raises (see
            `Memory.admit`). A `MemoryList` is admitted as is """
        for cls, kwargs in self.configured(memory, conv):
            occupant = cls.admit(conv, kwargs, now = now, participant = participant)
            if occupant is not None: return occupant
        return None

    def occupant(self, conv, memory):
        """ The first `admission.Occupant` a memory of `memory` (an `infer(memory = ...)` value) sees holding the agent
            instead of `conv` (see `Memory.occupant`), `None` : free — read only, nothing changes """
        for cls, kwargs in self.configured(memory, conv):
            occupant = cls.occupant(conv, kwargs)
            if occupant is not None: return occupant
        return None

    def serial(self, conv, memory):
        """ Whether the admission of a turn of `conv` with `memory` must be atomic with the resolution of its session, for
            the agent (`Memory.serial_admission`) """
        return any(cls.serial_admission(conv, kwargs) for cls, kwargs in self.configured(memory, conv))

    def get(self, conv, session, config):
        """
            The memories of `session` (cached), rebuilt from their storage when unknown, when the
            `Session` object changed (reloaded) or when the configuration changed
        """
        key = _get_key(conv, session)

        with self._lock:
            memories = self._lists.get(key, None)
            stale    = memories is not None and (memories.session is not session or memories.config != config)
            if stale: self._lists.pop(key)
        if stale:
            if memories.session is session:
                logger.info('The memory configuration of session {} changed : rebuilding it'.format(session.id))
            memories.close()

        with self._lock:
            memories = self._lists.get(key, None)
            if memories is None:
                memories = self.build(conv, session, config).load()
                self._lists[key] = memories
            self._lists.move_to_end(key)
            evicted = self._evict_lists()
        self._close_evicted(evicted)
        return memories

    def build(self, conv, session, config):
        """ Builds (without loading) the `MemoryList` of `session` for `config`, with the
            manager's model and executor, re-using the live `conversation`-scoped memories of
            `conv` (`shared_memories`) """
        executor = self.get_executor(config.get(WORKERS_KEY, DEFAULT_WORKERS))
        return build_memories(
            conv, session, config,
            directory   = get_memory_dir(conv, session),
            model       = self.model,
            executor    = executor,
            applier     = self.get_applier() if executor is not None else None,
            shared      = self.shared_memories(conv)
        )

    def shared_memories(self, conv):
        """ The cache `{name : (kwargs, memory)}` of the `conversation`-scoped memories of `conv`
            (created if needed, marked as recently used) """
        key = _get_conv_key(conv)
        with self._lock:
            if key not in self._conv_memories: self._conv_memories[key] = {}
            self._conv_memories.move_to_end(key)
            return self._conv_memories[key]

    def get_executor(self, workers):
        """ The shared executor of `workers` inner conversations (`None` = inline, for `workers <= 0`) """
        if not workers or workers <= 0: return None
        with self._lock:
            if workers not in self._executors:
                self._executors[workers] = ThreadPoolExecutor(
                    max_workers = workers, thread_name_prefix = 'memory'
                )
            return self._executors[workers]

    def get_applier(self):
        """ The single-thread executor applying the results finished between two turns (shared by
            every list, see `MemoryList`) """
        with self._lock:
            if self._applier is None:
                self._applier = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = 'memory-apply')
            return self._applier

    def close_session(self, conv, session):
        """
            Structural close of `session` : its memories apply their pending jobs, receive the
            `session_close` event (open segment closed, working memory cleared, final summary),
            apply the jobs this event launched, are persisted and released — the close is
            complete when this method returns (sequential close, see the module docstring).

            Memories that are not alive (evicted, process restart) but have data on disk
            (`has_memory`) are rebuilt from it first (`MemoryList.load`, no LLM call), with the
            configuration the session persisted (the manager's defaults for a session without
            one), so the session boundary is never lost
        """
        memories = self._take(conv, session)
        if memories is None: return None

        # the results of the session's turns are applied *before* its close (a late pin would
        # otherwise outlive the cleared working memory)
        memories.flush(hurried = True)
        memories.emit('session_close', session)
        # waits for the jobs launched by `session_close` (e.g. the final summary) and persists
        memories.flush(hurried = True)
        memories.emit('session_closed', session)
        memories.close()
        return memories

    def handover(self, conv):
        """
            The agent held by `conv` is handed over to another conversation (see `admission.py`) : the memories of its
            last session, already closed (alive, or rebuilt from their storage with the configuration it persisted —
            e.g. after a restart, their pending jobs resumed), receive `handover` and apply the jobs it launches (e.g.
            the gate of the cards) — complete when this method returns. Returns the `MemoryList` (`None` : the last
            session is not closed, or has no memory data)
        """
        session = conv.get_session(conv.last_session) if conv.last_session is not None else None
        if session is None or not session.is_closed: return None

        memories = self._take(conv, session)
        if memories is None: return None

        memories.emit('handover', session)
        memories.close()
        return memories

    def vacate(self, conv, memory):
        """ Frees what `conv` holds for the memories of `memory` (an `infer(memory = ...)` value, resolved for `conv`, see
            `Memory.vacate`) : its last session is closed and has no memory data to hand over (see `handover`) """
        for cls, kwargs in self.configured(memory, conv): cls.vacate(conv, kwargs)

    def notify_agent(self, directory, event, data = None):
        """ An event of the agent `directory` itself, outside of any turn (e.g. `layers_changed` : an admin changed its
            shared layers) : dispatched to the live `conversation`-scoped memories of its conversations (`Memory.on_event`),
            whose handlers only mark what they must render again. Returns the number of memories told """
        directory = os.path.abspath(directory)
        with self._lock:
            memories = [
                memory for key, cache in self._conv_memories.items() if key[0] and os.path.abspath(key[0]) == directory
                for _, memory in cache.values()
            ]
        for memory in memories: memory.on_event(event, data)
        return len(memories)

    def release_directory(self, directory):
        """ Forgets the lists of the conversations of the agent `directory`, then what each registered memory keeps open
            for it (`Memory.release_directory`) — before the directory is removed """
        from . import get_memory_class, get_memory_names

        with self._lock:
            popped = [self._lists.pop(key) for key in [key for key in self._lists if key[0] == directory]]
        for memories in popped: memories.close()
        with self._lock:
            for key in [key for key in self._conv_memories if key[0] == directory]: self._release(key)
        for name in get_memory_names(): get_memory_class(name).release_directory(directory)

    def pop(self, conv, session = None):
        """
            Forgets (and closes) the memories of `session`, or of every session of `conv` —
            the `conversation`-scoped memories of `conv` included (persisted, then released)
        """
        with self._lock:
            if session is not None:
                keys = [_get_key(conv, session)]
            else:
                keys = [key for key in self._lists if key[:2] == _get_conv_key(conv)]
            popped = [self._lists.pop(key) for key in keys if key in self._lists]
        for memories in popped: memories.close()

        if session is None:
            with self._lock: self._release(_get_conv_key(conv))
        return popped

    def _take(self, conv, session):
        """ The `MemoryList` of `session` taken out of the cache — or rebuilt from its storage with the configuration the
            session persisted (the manager's defaults for a session without one) when it is not alive and has data on
            disk (`has_memory`, no LLM call) — `None` : none """
        with self._lock:
            memories = self._lists.pop(_get_key(conv, session), None)
            if memories is None and has_memory(conv, session):
                memories = self.build(conv, session, load_config(conv, session) or self.config_for(True, conv)).load()
            return memories

    def _release(self, conv_key):
        """ Persists then forgets the `conversation`-scoped memories of a conversation """
        for _, memory in self._conv_memories.pop(conv_key, {}).values(): _save_shared(memory)

    def _evict_lists(self):
        """ Bounded LRU (under the lock) : the lists taken out of the cache, to close (`_close_evicted`) — an evicted list
            is rebuilt from its storage when needed again """
        evicted = []
        while len(self._lists) > _max_memories_in_cache: evicted.append(self._lists.popitem(last = False)[1])
        return evicted

    def _close_evicted(self, evicted):
        """ Closes the evicted lists (out of the lock), then evicts the `conversation`-scoped memories of a conversation
            none of whose session lists is alive (a live list would otherwise hold an instance that a new one of the
            same conversation, built later, would duplicate) """
        for memories in evicted: memories.close()

        with self._lock:
            if len(self._conv_memories) <= _max_conversations_in_cache: return
            alive = set(key[:2] for key in self._lists)
            for conv_key in list(self._conv_memories):
                if len(self._conv_memories) <= _max_conversations_in_cache: break
                if conv_key not in alive: self._release(conv_key)

    def close(self):
        with self._lock:
            lists = list(self._lists.values())
            self._lists.clear()
        for memories in lists: memories.close()

        with self._lock:
            for conv_key in list(self._conv_memories): self._release(conv_key)

        for executor in self._executors.values(): executor.shutdown(wait = True)
        self._executors.clear()
        # last : the lists are closed, the applications still queued are no-ops
        if self._applier is not None:
            self._applier.shutdown(wait = True)
            self._applier = None


def build_memories(conv, session, config, *, directory = None, model = None, executor = None, applier = None,
                   shared = None):
    """
        Builds (without loading) the `MemoryList` of `session` for `config` (see the module
        docstring) : each enabled memory persists in `{directory}/{name}` — or, for a memory of
        scope `conversation`, in `{conv_dir}/memory/{name}` (in memory when `directory` is
        `None`). `executor = None` runs the background jobs inline ; `applier` : see `MemoryList`.

        `shared` : the cache `{name : (kwargs, memory)}` of the live `conversation`-scoped
        memories of `conv` (see `MemoryManager.shared_memories`) : a memory built with the same
        kwargs (given or resolved, see `Memory.get_config`) is **re-used** (it is not part of the list's `fresh` memories, hence not reloaded),
        a new one replaces it in the cache. `None` : every memory is built (e.g. a read-only
        reconstruction)
    """
    # the registry is filled by the package scan (imported here : the package imports this module)
    from . import get_memory_class

    memories, fresh = [], []
    for name, kwargs in memory_entries(config):
        cls     = get_memory_class(name)
        is_conv = cls.scope == CONVERSATION_SCOPE

        if is_conv and shared is not None and name in shared and _same_config(shared[name], kwargs):
            memories.append(shared[name][1])
            continue

        if not directory:
            path = None
        elif is_conv:
            path = get_memory_path(conv, name, scope = CONVERSATION_SCOPE)
        else:
            path = os.path.join(directory, name)

        memory = cls(conv, session, directory = path, ** kwargs)
        if is_conv and shared is not None:
            if name in shared:
                logger.info('The configuration of the memory `{}` of conversation {} changed : rebuilding it'.format(
                    name, conv.id
                ))
                _save_shared(shared[name][1])
            shared[name] = (copy.deepcopy(kwargs), memory)

        memories.append(memory)
        fresh.append(memory)

    return MemoryList(
        memories, conv = conv, session = session, directory = directory, model = model,
        executor = executor, applier = applier, config = config, fresh = fresh
    )

def memory_entries(config):
    """ `[(name, kwargs)]` : the memories enabled by the configuration `config` (its reserved entries and its disabled
        memories, `None` / `False`, skipped ; `True` : the default kwargs) """
    return [
        (name, kwargs if isinstance(kwargs, dict) else {}) for name, kwargs in config.items()
        if name not in RESERVED_KEYS and kwargs is not None and kwargs is not False
    ]

def resolve_config(config, conv):
    """
        The configuration `config` (its levels, see the module docstring) for the conversation `conv` : the agent's (the
        configuration without its levels), merged with the override of the kind of `conv` (`kinds`, `None` : undeclared,
        no override), then with the override of `conv` itself (`conversations`, by id) — `config` as is without level.
        Raises a `ValueError` for an invalid level or a level changing an option of the agent (`Memory.agent_options`,
        `memory_workers`)
    """
    if not isinstance(config, dict) or not any(key in config for key in LEVEL_KEYS): return config

    base    = {key : value for key, value in config.items() if key not in LEVEL_KEYS}
    kinds   = _level(config, KINDS_KEY)
    convs   = {str(conv_id) : value for conv_id, value in _level(config, CONVERSATIONS_KEY).items()}
    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown: raise ValueError('The `{}` of a memory configuration are among {}, got {}'.format(KINDS_KEY, KINDS, unknown))

    resolved = base
    for override in (kinds.get(getattr(conv, 'kind', None), None), convs.get(str(getattr(conv, 'id', None)), None)):
        if override: resolved = merge_config(resolved, override)
    if resolved is not base: check_agent_options(base, resolved)
    return resolved

def declared_config(config, conv):
    """ `config` (resolved for `conv`) whose enabled memories have their kwargs completed by what the agent of `conv`
        declared (`Memory.declared_kwargs`) — `config` itself is never mutated """
    from . import get_memory_class

    if not isinstance(config, dict): return config
    result = dict(config)
    for name, kwargs in memory_entries(config):
        declared = get_memory_class(name).declared_kwargs(kwargs, conv)
        if declared is not kwargs: result[name] = declared
    return result

def merge_config(base, override):
    """ `base` (a `dict`) overridden by `override` : a `dict` merged key by key, a `None` removing the key, any other
        value replacing it (copied) — `base` is never mutated """
    result = dict(base)
    for key, value in override.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, dict) and isinstance(result.get(key, None), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result

def check_agent_options(base, resolved):
    """ Raises a `ValueError` when `resolved` (a configuration overridden by a level) changes an option of the agent of
        `base` : `memory_workers`, or an option of `Memory.agent_options` of a memory enabled by both — an option within
        a sub-option the level switches off (`False`, e.g. `publish.gate : false` : the switch of the gate of a
        conversation) is not compared """
    from . import get_memory_class

    if resolved.get(WORKERS_KEY, None) != base.get(WORKERS_KEY, None):
        raise ValueError('`{}` is an option of the agent : a level never changes it'.format(WORKERS_KEY))
    agent = dict(memory_entries(base))
    for name, kwargs in memory_entries(resolved):
        if name not in agent: continue
        for path in get_memory_class(name).agent_options:
            if _switched_off(kwargs, path): continue
            if _option(agent[name], path) != _option(kwargs, path):
                raise ValueError('`{}.{}` is an option of the agent : a level never changes it'.format(name, path))

def _level(config, key):
    """ The overrides of the level `key` of `config` (`{name : override}`, `{}` : none) """
    level = config.get(key, None) or {}
    if not isinstance(level, dict) or not all(value is None or isinstance(value, dict) for value in level.values()):
        raise ValueError('`{}` is `{{name : configuration}}`, got {!r}'.format(key, level))
    if any(nested in value for value in level.values() if value for nested in LEVEL_KEYS):
        raise ValueError('A level of a memory configuration has no level of its own (`{}`)'.format(key))
    return level

def _option(kwargs, path):
    """ The value of the option `path` (`a.b` : nested) of the kwargs of a memory (`None` : not given) """
    value = kwargs
    for key in path.split('.'):
        if not isinstance(value, dict): return None
        value = value.get(key, None)
    return value

def _switched_off(kwargs, path):
    """ Whether a sub-option holding the option `path` (`a.b.c` : `a.b`, never `a` itself) is `False` in `kwargs` """
    keys = path.split('.')
    return any(_option(kwargs, '.'.join(keys[: k])) is False for k in range(2, len(keys)))

def _same_config(entry, kwargs):
    """ Whether a live `conversation`-scoped memory (`(given kwargs, memory)`) is the one `kwargs`
        ask for : its given kwargs, or its resolved ones (a list rebuilt from a `config.json`) """
    given, memory = entry
    return kwargs == given or kwargs == memory.get_config()

def _save_shared(memory):
    """ Persists a released `conversation`-scoped memory — only when its conversation is
        persisted itself (like `MemoryList.save`, nothing is written for a conversation that is
        not on disk) """
    if memory.directory and os.path.isdir(memory.conv.conv_dir): memory.save()

def _get_key(conv, session):
    return (conv.directory, str(conv.id), str(session.id))

def _get_conv_key(conv):
    return (conv.directory, str(conv.id))
