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

""" Tests for ``models.nlu.memory.memory_manager`` : the ``MemoryManager`` registry.

It resolves ``infer(memory = ...)`` to a ``MemoryList`` (empty when off), caches one list per
``(agent directory, conv_id, session_id)`` which follows its ``Session`` object (rebuilt from the
memories' storage when the session is reloaded or the configuration changes), and is notified of
the structural session closes — including the close of a session whose memories are not alive
anymore (eviction, process restart) but have data on disk (``{session_dir}/memory``, rebuilt with
the configuration the session persisted in ``config.json``).

The memories of these tests have no classifier (no LLM) and run inline (``_CONFIG``).
"""

import os
import time
import threading

from concurrent.futures import ThreadPoolExecutor

import pytest

from utils import load_data
from models.nlu.conversations import Conversation, Session, EXPLICIT, INACTIVITY
from models.nlu.memory import (
    CONVERSATION_SCOPE, DEFAULT_CONFIG, Memory, MemoryManager, MemoryList, SessionMemory,
    get_memory_dir, has_memory, load_config, build_memories
)
from models.nlu import memory as memory_package
from models.nlu.memory import memory_manager as mm
from models.nlu.memory.utils import SESSION

from ._helpers import T0, open_session, play_turn


# every memory of these tests runs without classifier (no LLM) and inline
_CONFIG = {'session_memory' : {'classifier' : False}, 'memory_workers' : 0}

@pytest.fixture
def manager():
    manager = MemoryManager(** _CONFIG)
    yield manager
    manager.close()

def _segments_records(conv, session):
    """ The recorded boundaries of the `session_memory` of `session` (its `boundaries` log) """
    return load_data(
        os.path.join(get_memory_dir(conv, session), 'session_memory', 'boundaries', 'data.jsonl'),
        default = []
    )

def _persist(conv, session):
    """ What `BaseLLM._finalize_turn` persists before the memories : the session """
    session.save(conv.get_session_dir(session.id))
    conv.save()


# --- resolve -----------------------------------------------------------------------

@pytest.mark.parametrize('memory', [None, False])
def test_resolve_off_is_an_empty_list(manager, memory):
    conv, session = open_session()
    memories = manager.resolve(memory, conv, session)

    assert isinstance(memories, MemoryList) and len(memories) == 0 and memories.session is session
    assert len(manager) == 0

def test_resolve_true_uses_the_defaults(manager):
    conv, session = open_session()
    memories = manager.resolve(True, conv, session)

    assert [m.name for m in memories] == ['session_memory'] and memories.session is session
    assert memories['session_memory'].classifier is None and memories.executor is None
    assert manager.resolve(True, conv, session) is memories

def test_default_configuration():
    assert MemoryManager().defaults == DEFAULT_CONFIG == {'session_memory' : {}}
    # a copy : the manager's defaults never alias the module constant
    assert MemoryManager().defaults is not DEFAULT_CONFIG

def test_resolve_dict_is_the_whole_configuration(manager):
    conv, session = open_session()
    memories = manager.resolve({'working_memory' : {'max_items' : 2}, 'memory_workers' : 0}, conv, session)

    # not merged with the defaults : only the listed memories
    assert [m.name for m in memories] == ['working_memory']
    assert memories['working_memory'].max_items == 2
    assert memories['working_memory'].classifier is not None

def test_resolve_memory_list_is_used_as_is(manager):
    conv, session = open_session()
    given = MemoryList([SessionMemory(conv, session)], conv = conv, session = session)
    assert manager.resolve(given, conv, session) is given
    assert len(manager) == 0

# --- levels (agent > kind > conversation) --------------------------------------------

_LEVELS = {
    'working_memory' : {'max_items' : 2, 'classifier' : False}, 'segments' : {'classifier' : False},
    'memory_workers' : 0,
    'kinds' : {'group' : {'segments' : None, 'working_memory' : {'max_items' : 3}}},
    'conversations' : {'room' : {'working_memory' : {'max_items' : 4}}, 42 : {'working_memory' : None}}
}

def test_the_levels_of_a_configuration():
    dm      = mm.resolve_config(_LEVELS, Conversation(id = 'c', kind = 'dm'))
    group   = mm.resolve_config(_LEVELS, Conversation(id = 'other', kind = 'group'))
    room    = mm.resolve_config(_LEVELS, Conversation(id = 'room', kind = 'group'))
    numeric = mm.resolve_config(_LEVELS, Conversation(id = '42'))

    agent = {k : v for k, v in _LEVELS.items() if k not in mm.LEVEL_KEYS}
    assert dm == agent and mm.resolve_config(_LEVELS, Conversation(id = 'c')) == agent
    # a kind, then a conversation (by id, a numeric key of the yaml included) : merged key by key, `None` removes
    assert group == {'working_memory' : {'max_items' : 3, 'classifier' : False}, 'memory_workers' : 0}
    assert room['working_memory'] == {'max_items' : 4, 'classifier' : False}
    assert 'working_memory' not in numeric and 'segments' in numeric
    # without level : the configuration itself
    assert mm.resolve_config(agent, Conversation(kind = 'group')) is agent

def test_the_lists_are_built_for_the_level_of_their_conversation(manager):
    conv, session = open_session('room', kind = 'group')
    memories = manager.resolve(_LEVELS, conv, session)
    assert [m.name for m in memories] == ['working_memory'] and memories['working_memory'].max_items == 4
    assert [cls.name for cls, _ in manager.configured(_LEVELS, conv)] == ['working_memory']
    assert manager.resolve(_LEVELS, conv, session) is memories

@pytest.mark.parametrize('level', [
    {'kinds' : {'room' : {}}},
    {'kinds' : {'group' : {'kinds' : {}}}},
    {'conversations' : ['c']},
    {'kinds' : {'group' : {'memory_workers' : 2}}},
    {'kinds' : {'group' : {'cards' : {'store' : 'agent'}}}},
    {'conversations' : {'c' : {'cards' : {'layers' : {}}}}},
    {'kinds' : {'group' : {'cards' : {'publish' : {'concurrency' : 'exclusive'}}}}},
    {'kinds' : {'group' : {'cards' : {'publish' : {'gate' : {'caps' : {}}}}}}},
    {'kinds' : {'group' : {'cards' : {'publish' : {'gate' : {'names' : 'announced'}}}}}}
])
def test_a_level_never_changes_the_agent(level):
    config = {'cards' : {'writer' : False}, 'memory_workers' : 0, ** level}
    with pytest.raises(ValueError):
        mm.resolve_config(config, Conversation(id = 'c', kind = 'group'))

def test_a_level_may_change_the_other_options_of_the_cards():
    config   = {'cards' : {'writer' : False}, 'kinds' : {'group' : {'cards' : {'groups' : True}}}}
    resolved = mm.resolve_config(config, Conversation(kind = 'group'))
    assert resolved['cards'] == {'writer' : False, 'groups' : True}
    # a memory removed in a room : the options of the agent are not compared
    assert 'cards' not in mm.resolve_config({** config, 'kinds' : {'group' : {'cards' : None}}}, Conversation(kind = 'group'))

def test_a_level_may_switch_the_gate_of_a_conversation_off():
    """ The switch of a conversation : its gate off (its lines stay private), the hard rules of the agent untouched """
    publish = {'publishers' : 'all', 'concurrency' : 'exclusive', 'gate' : {'caps' : {'private' : ['*x*']}, 'names' : 'announced'}}
    config  = {'cards' : {'writer' : False, 'publish' : publish}, 'conversations' : {'c' : {'cards' : {'publish' : {'gate' : False}}}}}
    resolved = mm.resolve_config(config, Conversation(id = 'c'))
    assert resolved['cards']['publish'] == {** publish, 'gate' : False}
    # the policy itself stays the agent's
    with pytest.raises(ValueError):
        mm.resolve_config({** config, 'conversations' : {'c' : {'cards' : {'publish' : False}}}}, Conversation(id = 'c'))

def test_merge_config_never_mutates_its_inputs():
    base, override = {'a' : {'b' : 1, 'c' : [1]}}, {'a' : {'c' : [2]}, 'd' : {'e' : 1}}
    merged = mm.merge_config(base, override)
    merged['d']['e'] = 2
    assert base == {'a' : {'b' : 1, 'c' : [1]}} and override == {'a' : {'c' : [2]}, 'd' : {'e' : 1}}
    assert merged == {'a' : {'b' : 1, 'c' : [2]}, 'd' : {'e' : 2}}

@pytest.mark.parametrize('memory', ['yes', 1, ['working_memory']])
def test_resolve_invalid_raises(manager, memory):
    conv, session = open_session()
    with pytest.raises(ValueError):
        manager.resolve(memory, conv, session)


# --- build -------------------------------------------------------------------------

def test_build_memories(tmp_path):
    conv, session = open_session()
    memories = build_memories(
        conv, session, {'working_memory' : True, 'segments' : {'max_turns' : 4}, 'session_memory' : False},
        directory = str(tmp_path)
    )

    assert [m.name for m in memories] == ['working_memory', 'segments']
    assert memories['segments'].segmenter.max_turns == 4
    assert memories['segments'].directory == os.path.join(str(tmp_path), 'segments')
    assert memories.executor is None and memories.directory == str(tmp_path)

def test_build_unknown_memory_raises():
    conv, session = open_session()
    with pytest.raises(ValueError):
        build_memories(conv, session, {'unknown_memory' : {}})

def test_build_overlapping_memories_raises():
    conv, session = open_session()
    with pytest.raises(ValueError):
        build_memories(conv, session, {'session_memory' : {}, 'working_memory' : {}})

def test_executors_are_shared_per_size():
    manager = MemoryManager()
    try:
        assert manager.get_executor(0) is None and manager.get_executor(None) is None
        assert manager.get_executor(2) is manager.get_executor(2)
        assert manager.get_executor(1) is not manager.get_executor(2)
    finally:
        manager.close()
    assert manager._executors == {}

def test_the_lists_with_an_executor_share_one_applier():
    manager = MemoryManager()
    config  = {'session_memory' : {'classifier' : False}, 'memory_workers' : 1}
    try:
        first   = manager.get(* open_session('c1'), config)
        second  = manager.get(* open_session('c2'), {** config, 'memory_workers' : 2})
        assert first.applier is not None and first.applier is second.applier
        # inline jobs : nothing to apply between two turns
        assert manager.get(* open_session('c3'), _CONFIG).applier is None
        applier = first.applier
    finally:
        manager.close()
    # shut down with the manager
    with pytest.raises(RuntimeError): applier.submit(lambda: None)

def test_the_model_reaches_the_memories():
    model    = object()
    manager  = MemoryManager(model = model, ** _CONFIG)
    conv, session = open_session()
    memories = manager.resolve(True, conv, session)
    assert memories.model is model and memories['session_memory'].model is model
    manager.close()


# --- get : cache -------------------------------------------------------------------

def test_get_is_cached_per_session(manager):
    conv, session = open_session()
    memories = manager.get(conv, session, _CONFIG)

    assert manager.get(conv, session, _CONFIG) is memories
    assert (None, conv.id, session.id) in manager and len(manager) == 1

    other, _ = conv.resolve_session(T0 + 3600, new_session = True)
    assert manager.get(conv, other, _CONFIG) is not memories and len(manager) == 2

def test_get_is_keyed_by_agent_directory(manager, tmp_path):
    first, session = open_session(directory = str(tmp_path / 'a1'))
    second, other  = open_session(directory = str(tmp_path / 'a2'))
    # same conversation and session ids, two agents : two lists
    assert session.id == other.id
    assert manager.get(first, session, _CONFIG) is not manager.get(second, other, _CONFIG)

def test_get_rebuilds_when_the_session_is_reloaded(manager, tmp_path, monkeypatch):
    conv, session = open_session(directory = str(tmp_path))
    memories = manager.get(conv, session, _CONFIG)
    play_turn(memories, 'a', T0)
    _persist(conv, session)

    closed = []
    monkeypatch.setattr(MemoryList, 'close', lambda self: closed.append(self))

    reloaded = Session.load(conv.get_session_dir(session.id))
    rebuilt  = manager.get(conv, reloaded, _CONFIG)

    assert rebuilt is not memories and rebuilt.session is reloaded and closed == [memories]
    # rebuilt from the session messages : the open segment is back
    assert len(rebuilt['session_memory'].segmenter) == 1

def test_get_rebuilds_when_the_configuration_changes(manager):
    conv, session = open_session()
    config   = {'session_memory' : {'classifier' : False, 'max_turns' : 4}, 'memory_workers' : 0}
    memories = manager.get(conv, session, config)

    assert manager.get(conv, session, dict(config)) is memories        # an equal configuration
    changed  = {** config, 'session_memory' : {'classifier' : False, 'max_turns' : 5}}
    assert manager.get(conv, session, changed) is not memories

def test_lru_eviction_closes_the_list(manager, monkeypatch):
    monkeypatch.setattr(mm, '_max_memories_in_cache', 1)
    closed = []
    monkeypatch.setattr(MemoryList, 'close', lambda self: closed.append(self.session.id))

    conv, first = open_session()
    manager.get(conv, first, _CONFIG)
    second, _ = conv.resolve_session(T0 + 3600, new_session = True)
    manager.get(conv, second, _CONFIG)

    assert closed == [first.id]
    assert (None, conv.id, first.id) not in manager and len(manager) == 1


# --- pop / close -------------------------------------------------------------------

def test_pop_a_session(manager):
    conv, first = open_session()
    memories = manager.get(conv, first, _CONFIG)
    second, _ = conv.resolve_session(T0 + 3600, new_session = True)
    manager.get(conv, second, _CONFIG)

    assert manager.pop(conv, first) == [memories] and len(manager) == 1
    assert manager.pop(conv, first) == []

def test_pop_every_session_of_a_conversation(manager):
    conv, first = open_session('c1')
    other, session = open_session('c2')
    manager.get(conv, first, _CONFIG)
    second, _ = conv.resolve_session(T0 + 3600, new_session = True)
    manager.get(conv, second, _CONFIG)
    kept = manager.get(other, session, _CONFIG)

    assert len(manager.pop(conv)) == 2
    assert len(manager) == 1 and manager.get(other, session, _CONFIG) is kept

def test_close_releases_everything(manager):
    conv, session = open_session()
    manager.get(conv, session, _CONFIG)
    manager.close()
    assert len(manager) == 0


# --- layout (the helpers : `utils/test_storage.py`) --------------------------------

def test_the_configuration_is_persisted(manager, tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    memories = manager.get(conv, session, _CONFIG)
    _persist(conv, session)
    play_turn(memories, 'a', T0)

    # the resolved configuration : the effective kwargs, defaults included
    config = load_config(conv, session)
    assert config == memories.get_config() and config['memory_workers'] == 0
    assert config['session_memory']['classifier'] is False and config['session_memory']['max_turns'] == 15

def test_the_persisted_configuration_rebuilds_the_same_memories(tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    config   = {'session_memory' : {'classifier' : False, 'min_turns' : 2}, 'summaries' : {'summarizer' : False}}
    memories = build_memories(conv, session, config)

    rebuilt  = build_memories(conv, session, memories.get_config())
    assert [m.get_config() for m in rebuilt] == [m.get_config() for m in memories]


# --- close_session -----------------------------------------------------------------

def test_close_session_of_live_memories(manager, tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    memories = manager.get(conv, session, _CONFIG)
    play_turn(memories, 'a', T0)

    conv.close_session(reason = EXPLICIT)
    _persist(conv, session)
    assert manager.close_session(conv, session) is memories

    assert (conv.directory, conv.id, session.id) not in manager
    assert [record['kind'] for record in _segments_records(conv, session)] == [SESSION]

def test_close_session_without_memory(manager, tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    conv.close_session()
    # the memory layer was never enabled for this session : nothing to do, nothing written
    assert manager.close_session(conv, session) is None
    assert not has_memory(conv, session)

def test_close_session_after_a_restart(tmp_path):
    # regression : the session is closed (inactivity) by the first turn after a restart, while
    # its memories are not alive anymore -> they are rebuilt from the disk, with the persisted
    # configuration, and the session boundary recorded
    conv, session = open_session(directory = str(tmp_path))
    memories = MemoryManager(** _CONFIG).get(conv, session, _CONFIG)
    _persist(conv, session)
    for i, text in enumerate(('a', 'b')): play_turn(memories, text, T0 + i)
    _persist(conv, session)

    # "restart" : a fresh manager whose defaults differ, the conversation reloaded, its session closed
    after    = MemoryManager(working_memory = {}, memory_workers = 0)
    conv2    = Conversation.load(str(tmp_path), conv.id)
    reloaded = conv2.close_session(reason = INACTIVITY)

    closed = after.close_session(conv2, reloaded)
    assert [m.name for m in closed] == ['session_memory']           # the session's configuration
    assert len(after) == 0

    records = _segments_records(conv2, reloaded)
    assert [(r['kind'], r['reason'], r['time']) for r in records] == [(SESSION, INACTIVITY, reloaded.end)]
    assert records[0]['turns'] == [str(m.id) for m in reloaded if m.role == 'user']

def test_close_session_without_persisted_configuration_uses_the_defaults(tmp_path):
    # a session persisted before the configuration was (legacy layout : the directory only)
    conv, session = open_session(directory = str(tmp_path))
    _persist(conv, session)
    os.makedirs(get_memory_dir(conv, session))
    conv.close_session()

    closed = MemoryManager(working_memory = {'classifier' : False}, memory_workers = 0).close_session(conv, session)
    assert [m.name for m in closed] == ['working_memory']

def test_close_session_from_the_disk_is_idempotent(tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    memories = MemoryManager(** _CONFIG).get(conv, session, _CONFIG)
    _persist(conv, session)
    play_turn(memories, 'a', T0)
    conv.close_session()
    _persist(conv, session)

    for _ in range(2): MemoryManager(** _CONFIG).close_session(conv, session)
    # the session boundary is recorded once : the reload finds no open segment the second time
    assert len(_segments_records(conv, session)) == 1

def test_close_session_of_evicted_memories(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, '_max_memories_in_cache', 1)
    manager = MemoryManager(** _CONFIG)

    conv, first = open_session('c1', directory = str(tmp_path))
    memories = manager.get(conv, first, _CONFIG)
    _persist(conv, first)
    play_turn(memories, 'a', T0)

    other, session = open_session('c2', directory = str(tmp_path))
    manager.get(other, session, _CONFIG)            # evicts (closes, hence saves) `first`'s memories
    assert (conv.directory, conv.id, first.id) not in manager

    conv.close_session()
    _persist(conv, first)
    assert manager.close_session(conv, first) is not None
    assert [r['kind'] for r in _segments_records(conv, first)] == [SESSION]
    manager.close()

@pytest.mark.timeout(20)
def test_close_session_applies_the_pending_results_first(manager):
    """ The results of the session's turns are applied *before* `session_close` : a late pin
        never outlives the cleared working memory """
    conv, session = open_session()
    executor = ThreadPoolExecutor(max_workers = 1)
    memories = manager.get(conv, session, _CONFIG)
    memories.executor = executor
    play_turn(memories, 'a', T0)

    seen, release = [], threading.Event()
    memory = memories['session_memory']
    memory.on_session_close = lambda session: seen.append(('close', memories.pending))
    memories.submit(memory, lambda: release.wait(timeout = 10) and 'late', lambda result: seen.append(result))
    assert memories.pending == 1 and seen == []

    release.set()
    conv.close_session()
    manager.close_session(conv, session)
    executor.shutdown()
    assert seen == ['late', ('close', 0)]

@pytest.mark.timeout(20)
def test_close_session_waits_for_the_jobs_launched_by_session_close(manager):
    """ Sequential close : a job submitted by `session_close` (e.g. the final summary) is applied
        before `close_session` returns — the next session never starts before it """
    conv, session = open_session()
    executor = ThreadPoolExecutor(max_workers = 1)
    memories = manager.get(conv, session, _CONFIG)
    memories.executor = executor
    play_turn(memories, 'a', T0)

    seen   = []
    memory = memories['session_memory']
    memory.on_session_close = lambda session: memories.submit(
        memory, lambda: time.sleep(0.05) or 'final', lambda result: seen.append(result)
    )

    conv.close_session()
    manager.close_session(conv, session)
    executor.shutdown()
    assert seen == ['final'] and memories.pending == 0

def test_default_workers():
    # a long job (a summary) must not delay the classifiers of the next turn
    assert mm.DEFAULT_WORKERS == 2


# --- conversation-scoped memories --------------------------------------------------

class _ConvCounter(Memory):
    """ A `conversation`-scoped memory : logs the turns of every session of the conversation """
    name    = '_conv_counter'
    scope   = CONVERSATION_SCOPE

    def __init__(self, conv, session, *, step = 1, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.step   = step
        self.log    = self.open_log('turns')
        self.loads  = 0
        self.opened = []

    def on_session_open(self, session):
        super().on_session_open(session)
        self.opened.append(session.id)

    def on_turn_end(self, turn):
        super().on_turn_end(turn)
        self.log.append([{'id' : str(turn.message.id), 'session' : turn.session.id}])

    def load(self):
        super().load()
        self.loads += 1

    def get_config(self):
        return {** super().get_config(), 'step' : self.step}

_CONV_CONFIG = {'_conv_counter' : {}, 'memory_workers' : 0}

@pytest.fixture
def conv_counter(monkeypatch):
    monkeypatch.setitem(memory_package._memories, _ConvCounter.name, _ConvCounter)
    return _ConvCounter

def _next_session(manager, conv, session, now):
    """ Closes `session` (structure, then memories) and opens the next session of `conv` """
    conv.close_session()
    if conv.directory: _persist(conv, session)
    manager.close_session(conv, session)
    return conv.resolve_session(now)[0]

def test_conversation_memory_is_shared_between_sessions(manager, conv_counter):
    conv, first = open_session()
    memories = manager.get(conv, first, _CONV_CONFIG)
    play_turn(memories, 'a', T0, is_new_session = True)
    memory   = memories['_conv_counter']

    second = _next_session(manager, conv, first, T0 + 3600)
    later  = manager.get(conv, second, _CONV_CONFIG)
    play_turn(later, 'b', T0 + 3600, is_new_session = True)

    # the same live instance (never reloaded), attached to the new list and session
    assert later['_conv_counter'] is memory and memory.loads == 1
    assert memory.memories is later and memory.session is second
    assert [r['session'] for r in memory.log] == [first.id, second.id]
    assert memory.opened == [first.id, second.id]

def test_conversation_memory_directory(manager, conv_counter, tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    memories = manager.get(conv, session, _CONV_CONFIG)
    _persist(conv, session)
    play_turn(memories, 'a', T0)

    memory = memories['_conv_counter']
    assert memory.directory == os.path.join(conv.conv_dir, 'memory', '_conv_counter')
    assert get_memory_dir(conv, scope = CONVERSATION_SCOPE) == os.path.join(conv.conv_dir, 'memory')
    assert os.path.isfile(os.path.join(memory.directory, 'turns', 'data.jsonl'))
    # the configuration of the list stays in the session (the marker of `has_memory`)
    assert load_config(conv, session) == {'_conv_counter' : {'step' : 1}, 'memory_workers' : 0}
    # `memory/` is not a session of the conversation
    assert Conversation.load(str(tmp_path), conv.id).session_ids == [session.id]

def test_in_memory_conversation_memory(manager, conv_counter):
    conv, session = open_session()
    memories = manager.get(conv, session, _CONV_CONFIG)
    assert memories['_conv_counter'].directory is None

def test_conversation_memory_is_rebuilt_when_its_kwargs_change(manager, conv_counter, tmp_path):
    conv, first = open_session(directory = str(tmp_path))
    memories = manager.get(conv, first, _CONV_CONFIG)
    _persist(conv, first)
    play_turn(memories, 'a', T0)
    memory = memories['_conv_counter']

    second  = _next_session(manager, conv, first, T0 + 3600)
    changed = {'_conv_counter' : {'step' : 2}, 'memory_workers' : 0}
    rebuilt = manager.get(conv, second, changed)['_conv_counter']

    # a new instance, loaded from the storage the previous one persisted
    assert rebuilt is not memory and rebuilt.step == 2 and rebuilt.loads == 1
    assert len(rebuilt.log) == 1
    assert manager.shared_memories(conv)['_conv_counter'][1] is rebuilt

def test_a_live_conversation_memory_is_reused_with_its_resolved_configuration(manager, conv_counter):
    """ A list rebuilt from a `config.json` (resolved kwargs) re-uses the live instance """
    conv, session = open_session()
    memory = manager.get(conv, session, _CONV_CONFIG)['_conv_counter']

    resolved = {'_conv_counter' : memory.get_config(), 'memory_workers' : 0}
    assert resolved != _CONV_CONFIG
    assert build_memories(conv, session, resolved, shared = manager.shared_memories(conv))['_conv_counter'] is memory

def test_build_without_cache_builds_every_memory(conv_counter):
    conv, session = open_session()
    first  = build_memories(conv, session, _CONV_CONFIG)['_conv_counter']
    second = build_memories(conv, session, _CONV_CONFIG)['_conv_counter']
    assert first is not second

def test_pop_releases_the_conversation_memories(manager, conv_counter, tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    memories = manager.get(conv, session, _CONV_CONFIG)
    memory   = memories['_conv_counter']

    manager.pop(conv, session)
    # a single session popped : the conversation memory stays alive
    assert manager.shared_memories(conv)['_conv_counter'][1] is memory

    manager.pop(conv)
    assert mm._get_conv_key(conv) not in manager._conv_memories

def test_eviction_skips_conversations_with_a_live_list(manager, conv_counter, monkeypatch):
    monkeypatch.setattr(mm, '_max_conversations_in_cache', 1)
    first, s1  = open_session('c1')
    second, s2 = open_session('c2')

    memory = manager.get(first, s1, _CONV_CONFIG)['_conv_counter']
    manager.get(second, s2, _CONV_CONFIG)
    # both lists are alive : nothing is evicted, whatever the bound
    assert mm._get_conv_key(first) in manager._conv_memories
    assert manager.get(first, s1, _CONV_CONFIG)['_conv_counter'] is memory

    manager.pop(first, s1)
    manager.get(second, s2, _CONV_CONFIG)
    assert mm._get_conv_key(first) not in manager._conv_memories

def test_close_releases_the_conversation_memories(conv_counter):
    manager = MemoryManager(** _CONFIG)
    conv, session = open_session()
    manager.get(conv, session, _CONV_CONFIG)
    manager.close()
    assert len(manager._conv_memories) == 0
