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

""" Tests for ``models.nlu.memory.memory_list.MemoryList`` — the memories of a turn as one object.

It dispatches the events (FIFO : an event emitted by a handler is dispatched after the current one,
to every memory), merges the selectors and the tools, observes the memories (``surface``), runs their background
jobs (the callbacks are applied under its lock, never during a turn : at the next ``emit`` or
``flush``, at the end of the turn, or between two turns by the ``applier`` — in submission order
per memory) and persists them (``config.json`` + each memory's directory, only
once the session itself is persisted). The classifiers are :class:`FakeClassifier` (no LLM) ; turns
are played with ``play_turn`` (the events in the order of ``BaseLLM``).
"""

import os
import logging
import threading

from functools import partial
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from utils import load_data
from models.nlu.conversations import Conversation
from models.nlu.tools import Tool
from models.nlu.memory import Memory, MemoryList, SegmentMemory, SessionMemory, WorkingMemory

from ._helpers import (
    T0, PIN, NEW_TOPIC, JOINT, SPLIT, FakeClassifier, open_session, make_memories, play_turn, user_turn
)


# --- construction ------------------------------------------------------------------

def test_empty_list_is_the_memory_layer_off():
    memories = MemoryList()
    turn     = user_turn(open_session()[1], 'hello', T0)

    memories.emit('turn_begin', turn)
    memories.emit('turn_end', turn)
    assert len(memories) == 0 and not memories
    assert memories.get_selectors(turn) == {} and memories.pending == 0
    assert memories.get_tools(turn) == []

def test_access_by_name():
    conv, session = open_session()
    memories = make_memories(conv, session, SPLIT)

    assert [m.name for m in memories] == ['working_memory', 'segments']
    assert isinstance(memories['working_memory'], WorkingMemory) and 'segments' in memories
    assert memories.get('session_memory') is None and memories.session_id == session.id
    assert all(memory.memories is memories for memory in memories)
    with pytest.raises(KeyError):
        memories['session_memory']

@pytest.mark.parametrize('first, second', [
    (SessionMemory, WorkingMemory), (SegmentMemory, SessionMemory), (WorkingMemory, WorkingMemory)
])
def test_overlapping_memories_are_rejected(first, second):
    conv, session = open_session()
    with pytest.raises(ValueError):
        MemoryList([first(conv, session), second(conv, session)], conv = conv, session = session)

def test_invalid_event_name():
    with pytest.raises(ValueError):
        MemoryList().emit('event')

def test_load_only_rebuilds_the_fresh_memories():
    """ A re-used memory (scope `conversation`, see `build_memories`) keeps its live state """
    conv, session = open_session()
    fresh, reused = WorkingMemory(conv, session), SegmentMemory(conv, session)
    loaded = []
    fresh.load  = lambda: loaded.append('fresh')
    reused.load = lambda: loaded.append('reused')

    MemoryList([fresh, reused], conv = conv, session = session, fresh = [fresh]).load()
    assert loaded == ['fresh']
    MemoryList([fresh, reused], conv = conv, session = session).load()
    assert loaded == ['fresh', 'fresh', 'reused']

def test_attach_follows_the_session():
    conv, first = open_session()
    memory = WorkingMemory(conv, first)
    second, _ = conv.resolve_session(T0 + 3600, new_session = True)

    memories = MemoryList([memory], conv = conv, session = second)
    assert memory.memories is memories and memory.session is second

def test_attach_follows_a_reloaded_conversation(tmp_path):
    """ A `conversation`-scoped memory outlives the `Conversation` object (LRU eviction of the
        `ConversationManager`) : it follows the reloaded one """
    conv, first = open_session(directory = str(tmp_path))
    first.save(conv.get_session_dir(first.id))
    conv.save()
    memory = WorkingMemory(conv, first)

    reloaded = Conversation.load(str(tmp_path), conv.id)
    session  = reloaded.get_session(first.id)
    MemoryList([memory], conv = reloaded, session = session)
    assert reloaded is not conv and memory.conv is reloaded and memory.session is session


# --- events ------------------------------------------------------------------------

class _Echo(Memory):
    """ Re-emits `ping` as `pong`, and records what it sees """
    def __init__(self, log, * args, ** kwargs):
        super().__init__(* args, ** kwargs)
        self.log    = log

    def on_ping(self, data):
        self.log.append((self.name, 'ping'))
        self.emit('pong', data)

    def on_pong(self, data):
        self.log.append((self.name, 'pong'))

# two distinct classes : two instances of the same memory would overlap
class _EchoA(_Echo): name = 'a'
class _EchoB(_Echo): name = 'b'

def test_events_emitted_by_a_handler_are_dispatched_after_the_current_one():
    conv, session = open_session()
    log = []
    memories = MemoryList(
        [_EchoA(log, conv, session), _EchoB(log, conv, session)], conv = conv, session = session
    )

    memories.emit('ping')
    # every memory sees `ping` before any `pong` (FIFO, no re-entrance), each `pong` reaches both
    assert log == [('a', 'ping'), ('b', 'ping'), ('a', 'pong'), ('b', 'pong'), ('a', 'pong'), ('b', 'pong')]


# --- selectors / surface -----------------------------------------------------------

def test_selectors_become_context_kwargs():
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT, values = {'my code is 4827' : PIN})

    first = play_turn(memories, 'hello', T0)
    assert first.selectors == {}                    # nothing pinned : the baseline path is untouched

    pinned = play_turn(memories, 'my code is 4827', T0 + 1)
    turn   = play_turn(memories, 'what was the code ?', T0 + 2)
    assert list(turn.selectors) == ['working_memory_selector']
    assert turn.selectors['working_memory_selector']['items'] == [pinned.message]

class _Selector(Memory):
    def get_selectors(self, turn):
        return {** super().get_selectors(turn), 'working_memory' : {'name' : 'last'}}

class _SelectorA(_Selector): name = 'a'
class _SelectorB(_Selector): name = 'b'

def test_duplicate_selectors_are_rejected():
    conv, session = open_session()
    memories = MemoryList(
        [_SelectorA(conv, session), _SelectorB(conv, session)], conv = conv, session = session
    )
    with pytest.raises(ValueError):
        memories.get_selectors(None)

class _Tools(Memory):
    tool_names = ()

    def get_tools(self, turn):
        return super().get_tools(turn) + [
            Tool(name = name, description = name, function = len) for name in self.tool_names
        ]

class _ToolsA(_Tools): name, tool_names = 'a', ('read', 'search')
class _ToolsB(_Tools): name, tool_names = 'b', ('agenda', )
class _ToolsC(_Tools): name, tool_names = 'c', ('read', )

def test_tools_are_merged_in_list_order():
    conv, session = open_session()
    memories = MemoryList([_ToolsA(conv, session), _ToolsB(conv, session)], conv = conv, session = session)
    assert [tool.name for tool in memories.get_tools(None)] == ['read', 'search', 'agenda']

def test_duplicate_tools_are_rejected():
    conv, session = open_session()
    memories = MemoryList([_ToolsA(conv, session), _ToolsC(conv, session)], conv = conv, session = session)
    with pytest.raises(ValueError):
        memories.get_tools(None)

def test_surface_keys_the_turn():
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT, values = {'a' : PIN})
    assert memories.surface()['message'] is None and memories.surface()['pin'] is None

    turn    = play_turn(memories, 'a', T0)
    surface = memories.surface()
    assert surface['session'] == session.id
    # the key everything else is expressed in : the user message of the turn
    assert surface['message'] == str(turn.message.id)
    assert surface['working_memory'] == [str(turn.message.id)]
    assert surface['segment'] == memories['session_memory'].segment_id and surface['segment_turns'] == 1
    assert surface['pin'] == {'message' : str(turn.message.id), 'value' : True, 'parsed' : True}
    assert surface['new_topic'] == {'message' : str(turn.message.id), 'value' : False, 'parsed' : True}

def test_surface_keys_the_turn_without_classifier():
    # `message` is derived from the session : it is there whatever the memories
    conv, session = open_session()
    memories = make_memories(conv, session, {'session_memory' : {'classifier' : False}})

    turn = play_turn(memories, 'a', T0)
    assert memories.surface()['message'] == str(turn.message.id) and 'pin' not in memories.surface()

    # a copy (resumed session) is not a turn
    session.add_copies([session[0]])
    assert memories.surface()['message'] == str(turn.message.id)


# --- background jobs ---------------------------------------------------------------

def test_inline_jobs_are_applied_within_the_event():
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT, values = {'a' : PIN})

    turn = play_turn(memories, 'a', T0)
    assert memories.pending == 0 and memories['session_memory'].items() == [turn.message]

def test_a_failed_classification_decides_nothing():
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT, values = {'a' : PIN}, fail_on = {'a'})

    play_turn(memories, 'a', T0)
    play_turn(memories, 'b', T0 + 1)
    memory = memories['session_memory']
    assert len(memory) == 0 and [r['message'] for r in memory.decisions] == [str(session[2].id)]

def _fail():
    raise RuntimeError('Job failure (test)')

@pytest.mark.timeout(20)
@pytest.mark.parametrize('workers', [0, 1])
def test_a_failed_job_calls_back_with_none(workers):
    """ The callback of a failed job receives `None` (the memory releases what it marked as
        pending), in submission order with the other results """
    conv, session = open_session()
    executor = ThreadPoolExecutor(max_workers = workers) if workers else None
    memories = MemoryList([_EchoA([], conv, session)], conv = conv, session = session, executor = executor)
    memory   = memories['a']

    received = []
    memories.submit(memory, _fail, received.append)
    memories.submit(memory, lambda: 'ok', received.append)
    memories.flush()
    if executor is not None: executor.shutdown()

    assert received == [None, 'ok'] and memories.pending == 0

def test_a_failed_job_without_list_calls_back_with_none():
    conv, session = open_session()
    received = []
    _EchoA([], conv, session).submit(_fail, received.append)
    assert received == [None]

class BlockingClassifier(FakeClassifier):
    """ A `FakeClassifier` whose calls block until `release` (the worker thread waits on it) """
    def __init__(self, * args, ** kwargs):
        super().__init__(* args, ** kwargs)
        self.event  = threading.Event()

    def __call__(self, * args, ** kwargs):
        assert self.event.wait(timeout = 10), 'the test never released the classifier'
        return super().__call__(* args, ** kwargs)

    def release(self):
        self.event.set()

@pytest.fixture
def executor():
    executor = ThreadPoolExecutor(max_workers = 2)
    yield executor
    executor.shutdown(wait = False)

def _blocking(memories, values):
    blocking = []
    for memory in memories:
        memory.classifier = BlockingClassifier(memory.question, values)
        blocking.append(memory.classifier)
    return blocking

@pytest.mark.timeout(20)
def test_async_results_are_applied_later_in_order(executor):
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT, executor = executor)
    classifier, = _blocking(memories, {'a' : PIN, 'b' : PIN})
    memory = memories['session_memory']
    try:
        first  = play_turn(memories, 'a', T0)
        second = play_turn(memories, 'b', T0 + 1)
        # the worker is blocked : nothing applied yet, and the next `turn_begin` did not wait
        assert memories.pending == 2 and len(memory) == 0

        classifier.release()
        memories.flush()
        assert memories.pending == 0
        # applied in submission order
        assert memory.items() == [first.message, second.message]
    finally:
        classifier.release()

@pytest.mark.timeout(20)
def test_ready_results_are_applied_at_the_next_event_without_waiting(executor):
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT, executor = executor)
    classifier, = _blocking(memories, {'a' : PIN})
    memory = memories['session_memory']
    try:
        turn = play_turn(memories, 'a', T0)
        # the worker is blocked : `turn_begin` returns immediately, nothing is applied
        memories.emit('turn_begin', None)
        assert memories.pending == 1 and len(memory) == 0

        classifier.release()
        future, _ = memories._jobs[memory][0]
        future.result()                 # the result is ready, but not applied yet
        assert memories.pending == 1 and len(memory) == 0

        memories.emit('turn_begin', None)
        assert memories.pending == 0 and memory.items() == [turn.message]
    finally:
        classifier.release()

@pytest.mark.timeout(20)
def test_a_slow_memory_never_delays_another(executor):
    conv, session = open_session()
    memories = make_memories(conv, session, SPLIT, executor = executor)
    pin, new_topic = _blocking(memories, {'a' : PIN})
    try:
        play_turn(memories, 'a', T0)
        new_topic.release()                         # the `pin` question is still running
        future, _ = memories._jobs[memories['segments']][0]
        future.result()

        memories.emit('turn_begin', None)
        assert memories['segments'].last_decision is not None
        assert memories['working_memory'].last_decision is None and memories.pending == 1
    finally:
        pin.release()
        new_topic.release()

class _Flusher(Memory):
    name = 'flusher'

    def on_ping(self, data):
        self.memories.flush()

def test_flush_from_a_handler_is_rejected():
    conv, session = open_session()
    memories = MemoryList([_Flusher(conv, session)], conv = conv, session = session)
    with pytest.raises(RuntimeError):
        memories.emit('ping')


# --- results between two turns -----------------------------------------------------

class _DoneExecutor:
    """ An executor running each job at its submission : its future is already done """
    def submit(self, fn):
        future = Future()
        try:
            future.set_result(fn())
        except Exception as error:
            future.set_exception(error)
        return future

class _Applier:
    """ An applier keeping the applications submitted to it : the test runs them (`run`) """
    def __init__(self):
        self.tasks  = []

    def submit(self, fn):
        self.tasks.append(fn)

    def run(self):
        tasks, self.tasks = self.tasks, []
        for task in tasks: task()

class _Saving(Memory):
    """ Counts its persistences """
    name = 'saving'

    def __init__(self, * args, ** kwargs):
        super().__init__(* args, ** kwargs)
        self.saves  = 0

    def save(self):
        super().save()
        self.saves += 1

def _deferred(tmp_path, applier = None, executor = None):
    """ A persisted list of a `_Saving` memory whose jobs are done at their submission """
    conv, session = open_session()
    memory = _Saving(conv, session)
    return memory, MemoryList(
        [memory], conv = conv, session = session, directory = str(tmp_path / 'memory'),
        executor = executor or _DoneExecutor(), applier = applier
    )

def test_the_results_finished_during_a_turn_are_applied_at_its_end(tmp_path):
    memory, memories = _deferred(tmp_path)
    received = []
    memories.begin_turn()
    memories.submit(memory, lambda: 'done', received.append)
    assert memories.in_turn and received == [] and memories.pending == 1

    memories.end_turn()
    assert not memories.in_turn and received == ['done'] and memories.pending == 0 and memory.saves == 1

def test_the_applier_applies_a_result_finished_between_two_turns(tmp_path):
    applier = _Applier()
    memory, memories = _deferred(tmp_path, applier)
    received = []
    memories.submit(memory, lambda: 'done', received.append)
    assert received == [] and len(applier.tasks) == 1

    applier.run()
    assert received == ['done'] and memories.pending == 0 and memory.saves == 1

def test_the_applier_never_applies_during_a_turn(tmp_path):
    applier = _Applier()
    memory, memories = _deferred(tmp_path, applier)
    received = []
    memories.begin_turn()
    memories.submit(memory, lambda: 'done', received.append)
    applier.run()
    assert received == [] and memories.pending == 1

    memories.end_turn()
    assert received == ['done']

def test_one_application_at_a_time_is_submitted(tmp_path):
    applier = _Applier()
    memory, memories = _deferred(tmp_path, applier)
    received = []
    for value in ('a', 'b'): memories.submit(memory, lambda value = value: value, received.append)
    assert len(applier.tasks) == 1

    applier.run()
    assert received == ['a', 'b'] and memory.saves == 1

def test_a_closed_list_applies_nothing_more(tmp_path):
    applier = _Applier()
    memory, memories = _deferred(tmp_path, applier)
    received = []
    memories.submit(memory, lambda: 'done', received.append)
    memories.close()                                # applies and persists
    saves = memory.saves
    applier.run()
    assert received == ['done'] and memory.saves == saves

    memories.submit(memory, lambda: 'late', received.append)
    assert applier.tasks == []

def test_a_failing_result_between_two_turns_is_logged(tmp_path, caplog):
    applier = _Applier()
    memory, memories = _deferred(tmp_path, applier)

    def fail(result): raise RuntimeError('Callback failure (test)')

    memories.submit(memory, lambda: 'done', fail)
    with caplog.at_level(logging.ERROR):
        applier.run()                               # never raises on the applier
    assert any(record.levelno == logging.ERROR and record.exc_info for record in caplog.records)

    received = []
    memories.submit(memory, lambda: 'next', received.append)
    applier.run()
    assert received == ['next']

def test_what_waits_for_the_end_of_the_turn():
    """ Applied once per turn, at the end of the last one in progress ; at once without a turn """
    memories, called = MemoryList(), []
    callback = partial(called.append, 1)
    memories.begin_turn()
    memories.begin_turn()
    memories.after_turn(callback)
    memories.after_turn(callback)
    memories.emit('test')
    memories.end_turn()
    assert called == []
    memories.end_turn()
    assert called == [1]
    memories.after_turn(callback)
    assert called == [1, 1]

@pytest.mark.timeout(20)
def test_a_chain_of_jobs_goes_on_between_two_turns(tmp_path, executor):
    """ A callback submitting a new job : the chain goes on without any event """
    applier = ThreadPoolExecutor(max_workers = 1)
    memory, memories = _deferred(tmp_path, applier, executor)
    done = threading.Event()

    def first(result):
        memories.submit(memory, lambda: 'second', lambda result: done.set())

    try:
        memories.begin_turn()
        memories.submit(memory, lambda: 'first', first)
        memories.end_turn()
        assert done.wait(timeout = 10)
        assert memories.pending == 0
    finally:
        applier.shutdown()


# --- persistence -------------------------------------------------------------------

def _persisted(tmp_path, config = JOINT, ** kwargs):
    conv, session = open_session(directory = str(tmp_path))
    session_dir   = conv.get_session_dir(session.id)
    os.makedirs(session_dir, exist_ok = True)          # the session is persisted
    return conv, session, make_memories(
        conv, session, config, directory = os.path.join(session_dir, 'memory'), ** kwargs
    )

def test_save_layout(tmp_path):
    conv, session, memories = _persisted(tmp_path, SPLIT, values = {'b' : NEW_TOPIC})
    for i, text in enumerate(('a', 'b')): play_turn(memories, text, T0 + i)

    assert sorted(os.listdir(memories.directory)) == ['config.json', 'segments', 'working_memory']
    # the resolved configuration (defaults included), not the given one
    config = load_data(os.path.join(memories.directory, 'config.json'))
    assert config == memories.get_config() and set(config) == set(SPLIT)
    assert config['segments']['max_turns'] == memories['segments'].segmenter.max_turns
    assert os.listdir(os.path.join(memories.directory, 'working_memory')) == ['decisions']
    # no closed segment yet : the `boundaries` log is empty, hence not written
    assert os.listdir(os.path.join(memories.directory, 'segments')) == ['decisions']
    assert len(load_data(os.path.join(memories.directory, 'segments', 'decisions', 'data.jsonl'))) == 2

def test_resolved_configuration():
    conv, session = open_session()
    memories = make_memories(conv, session, {'working_memory' : {'max_items' : 2}, 'memory_workers' : 0})

    assert memories.config == {'working_memory' : {'max_items' : 2}, 'memory_workers' : 0}
    assert memories.get_config() == {
        'working_memory' : memories['working_memory'].get_config(), 'memory_workers' : 0
    }
    assert memories.get_config()['working_memory']['max_items'] == 2
    assert MemoryList().get_config() == {}

def test_nothing_is_written_for_an_unpersisted_session(tmp_path):
    # a session opened by an aborted turn : its directory was never created
    conv, session = open_session(directory = str(tmp_path))
    directory = os.path.join(conv.get_session_dir(session.id), 'memory')
    memories  = make_memories(conv, session, JOINT, directory = directory)

    memories.emit('session_open', session)
    memories.emit('turn_begin', user_turn(session, 'a', T0))
    memories.save()
    assert not os.path.exists(conv.get_session_dir(session.id))

def test_in_memory_save_writes_nothing(tmp_path):
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT, values = {'a' : PIN})
    play_turn(memories, 'a', T0)
    memories.save()
    assert memories.directory is None and os.listdir(str(tmp_path)) == []

def test_load_rebuilds_without_calling_the_classifiers(tmp_path):
    config = {'session_memory' : {'min_turns' : 1, 'max_turns' : 3}}
    conv, session, memories = _persisted(tmp_path, config, values = {'t1' : PIN, 't3' : {'pin' : True, 'new_topic' : True}})
    for i in range(6): play_turn(memories, 't{}'.format(i), T0 + i)

    loaded = make_memories(conv, session, config, directory = memories.directory).load()
    assert loaded['session_memory'].classifier.calls == []
    assert loaded.surface() == memories.surface()
    assert loaded['session_memory'].items() == memories['session_memory'].items()
    assert loaded['session_memory'].boundaries == memories['session_memory'].boundaries


# --- shared query embedding ----------------------------------------------------------

class _CountingEmbedder:
    name = 'counting'

    def __init__(self):
        self.calls = []

    def embed(self, texts, ** kwargs):
        import numpy as np
        self.calls.append(list(texts))
        return np.ones((len(texts), 4), dtype = 'float32') * len(self.calls)

def test_query_embedding_is_shared_within_a_turn():
    conv, session = open_session()
    first, second = WorkingMemory(conv, session), SegmentMemory(conv, session)
    memories = MemoryList([first, second], conv = conv, session = session)
    embedder = _CountingEmbedder()

    a = first.embed_query(embedder, 'où habite Anna ?')
    b = second.embed_query(embedder, 'où habite Anna ?')
    assert a.shape == (1, 4) and (a == b).all() and len(embedder.calls) == 1

    # another text, or another embedder key, is another call
    first.embed_query(embedder, 'autre')
    first.embed_query(embedder, 'autre', key = 'other-model')
    assert len(embedder.calls) == 3

    # reset at every turn
    memories.emit('turn_begin', None)
    first.embed_query(embedder, 'où habite Anna ?')
    assert len(embedder.calls) == 4

def test_query_embedding_outside_of_a_list():
    memory = Memory(Conversation(), None)
    embedder = _CountingEmbedder()
    assert memory.embed_query(embedder, 'a').shape == (1, 4)
    memory.embed_query(embedder, 'a')
    assert len(embedder.calls) == 2

def test_a_hurried_flush_tells_the_jobs_in_progress(tmp_path, executor):
    """ `hurried` : someone waits for the jobs (the close of the session) — a long job may stop there """
    memory, memories = _deferred(tmp_path, _Applier(), executor)
    started, received = threading.Event(), []
    def job():
        started.set()
        for _ in range(500):
            if memories.hurried: return 'stopped'
            threading.Event().wait(0.01)
        return 'never told'

    memories.submit(memory, job, received.append)
    assert started.wait(timeout = 10) and not memories.hurried
    memories.flush(hurried = True)
    assert received == ['stopped'] and not memories.hurried
