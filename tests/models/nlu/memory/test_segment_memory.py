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

""" Tests for ``models.nlu.memory.segment_memory.SegmentMemory``.

The ``SegmentMemory`` wires the ``Segmenter`` to the memory events (``turn_end`` : turn + ``max_turns``
guard, then its ``new_topic`` question ; a ``new_topic`` decision : soft cut ; ``session_close`` :
hard cut), **records** the closed segments in its ``boundaries`` log and emits them (``segment_close``).
Its reconstruction (``load``) reads them back and never re-derives a cut from the configuration.
"""

import os

from utils import load_data
from models.nlu.conversations import EXPLICIT
from models.nlu.memory import MemoryList, SegmentMemory, Boundary, Memory
from models.nlu.memory.utils import SEGMENT, SESSION, TOPIC, MAX_TURNS

from ._helpers import T0, FakeClassifier, open_session, user_turn, decision


def _memory(conv, session, ** kwargs):
    """ A `SegmentMemory` without classifier (the decisions are applied by the tests) """
    kwargs.setdefault('min_turns', 0)
    kwargs.setdefault('max_turns', None)
    kwargs.setdefault('classifier', False)
    return SegmentMemory(conv, session, ** kwargs)

def _play(memory, n, *, start = 0):
    """ `n` turns (`t{i}` at `T0 + i`) ended in `memory`, returning their user messages """
    messages = []
    for i in range(start, start + n):
        turn = user_turn(memory.session, 't{}'.format(i), T0 + i)
        memory.on_event('turn_end', turn)
        messages.append(turn.message)
    return messages


# --- events ------------------------------------------------------------------------

def test_turn_end_registers_the_turn_with_the_segment_prefix():
    conv, session = open_session('c1')
    memory = _memory(conv, session)
    turn   = user_turn(session, 'hello', T0)

    memory.on_event('turn_end', turn)
    assert memory.segment_id == 'c1/{}/{}'.format(session.id, turn.message.id)
    assert len(memory.segmenter) == 1

def test_max_turns_guard_records_a_boundary():
    conv, session = open_session()
    memory   = _memory(conv, session, max_turns = 2)
    messages = _play(memory, 3)

    assert len(memory.boundaries) == 1 and len(memory.boundary_log) == 1
    boundary = memory.boundaries[0]
    assert (boundary.kind, boundary.reason, boundary.session) == (SEGMENT, MAX_TURNS, session.id)
    assert boundary.turns == [str(m.id) for m in messages[:2]]

def test_new_topic_decision_is_a_soft_cut():
    conv, session = open_session()
    memory   = _memory(conv, session, min_turns = 1)
    messages = _play(memory, 3)

    memory.apply_decision(decision(messages[1], new_topic = True))

    assert [b.reason for b in memory.boundaries] == [TOPIC]
    assert memory.boundaries[0].turns == [str(messages[0].id)]
    assert memory.segment_id.endswith(str(messages[1].id)) and len(memory.segmenter) == 2

def test_decision_without_new_topic_is_ignored():
    conv, session = open_session()
    memory   = _memory(conv, session)
    messages = _play(memory, 3)

    memory.apply_decision(decision(messages[1], new_topic = False))
    memory.apply_decision(decision(messages[2], pin = True))            # not its value
    assert memory.boundaries == [] and len(memory.segmenter) == 3

def test_new_topic_hysteresis_not_honored():
    conv, session = open_session()
    memory   = _memory(conv, session, min_turns = 3)
    messages = _play(memory, 3)

    memory.apply_decision(decision(messages[2], new_topic = True))
    assert memory.boundaries == [] and len(memory.boundary_log) == 0

def test_late_new_topic_after_a_hard_cut_is_ignored():
    """ No wait before the `max_turns` guard : a decision on a turn already closed has no effect """
    conv, session = open_session()
    memory   = _memory(conv, session, min_turns = 1, max_turns = 2)
    messages = _play(memory, 3)                                         # m0 m1 | m2

    memory.apply_decision(decision(messages[1], new_topic = True))
    assert [b.reason for b in memory.boundaries] == [MAX_TURNS]

def test_session_close_is_a_hard_cut():
    conv, session = open_session()
    memory = _memory(conv, session)
    _play(memory, 2)

    session.close(None, EXPLICIT)
    memory.on_event('session_close', session)

    boundary = memory.boundaries[-1]
    assert (boundary.kind, boundary.reason, boundary.time) == (SESSION, EXPLICIT, session.end)
    assert memory.segment_id is None and len(memory.segmenter) == 0

def test_session_close_without_open_segment_records_nothing():
    conv, session = open_session()
    memory = _memory(conv, session)
    session.close(None, EXPLICIT)
    memory.on_event('session_close', session)
    assert memory.boundaries == []

def test_turn_end_asks_the_new_topic_question_after_registering():
    conv, session = open_session()
    memory = _memory(conv, session, min_turns = 1, classifier = None)
    memory.classifier = FakeClassifier(memory.question, {'t2' : {'new_topic' : True}})

    messages = _play(memory, 3)
    assert len(memory.classifier.calls) == 3
    # the flagged turn was registered before its decision : the cut is positioned on it
    assert memory.boundaries[0].turns == [str(m.id) for m in messages[:2]]
    assert memory.surface()['new_topic'] == {'message' : str(messages[2].id), 'value' : True, 'parsed' : True}

class _Listener(Memory):
    name = 'listener'

    def __init__(self, * args, ** kwargs):
        super().__init__(* args, ** kwargs)
        self.closed = []

    def on_segment_close(self, boundary):
        self.closed.append(boundary)

def test_closed_segments_are_emitted():
    conv, session = open_session()
    memory   = _memory(conv, session, max_turns = 2)
    listener = _Listener(conv, session)
    memories = MemoryList([memory, listener], conv = conv, session = session)

    for i in range(3):
        memories.emit('turn_end', user_turn(session, 't{}'.format(i), T0 + i))
    session.close(None, EXPLICIT)
    memories.emit('session_close', session)

    assert listener.closed == memory.boundaries
    assert [b.kind for b in listener.closed] == [SEGMENT, SESSION]


# --- persistence / reconstruction --------------------------------------------------

def test_save_load_round_trip(tmp_path):
    directory     = str(tmp_path)
    conv, session = open_session()
    memory   = _memory(conv, session, directory = directory, min_turns = 1, max_turns = 3)
    messages = _play(memory, 5)                                         # m0 m1 m2 | m3 m4
    memory.apply_decision(decision(messages[4], new_topic = True))      # m3 | m4
    memory.save()

    assert len(load_data(os.path.join(directory, 'boundaries', 'data.jsonl'))) == 2

    loaded = _memory(conv, session, directory = directory, min_turns = 1, max_turns = 3)
    loaded.load()
    assert loaded.boundaries == memory.boundaries
    assert loaded.segment_id == memory.segment_id
    assert loaded.segmenter._turns == memory.segmenter._turns

def test_load_does_not_rederive_the_cuts_from_the_configuration(tmp_path):
    directory     = str(tmp_path)
    conv, session = open_session()
    memory = _memory(conv, session, directory = directory, max_turns = None)
    _play(memory, 5)
    memory.save()

    # a smaller `max_turns` does not reshape the past : the 5 turns stay in the open segment ...
    loaded = _memory(conv, session, directory = directory, max_turns = 2)
    loaded.load()
    assert loaded.boundaries == [] and len(loaded.segmenter) == 5
    # ... the guard only applies to the next turn
    _play(loaded, 1, start = 5)
    assert len(loaded.boundaries) == 1
    assert loaded.boundaries[0].turns == [str(m.id) for m in session if m.role == 'user'][:5]

def test_load_excludes_copies_and_closed_turns(tmp_path):
    conv, first = open_session()
    for i in range(2): first.add_message(text = 'old {}'.format(i), role = 'user', time = T0 + i)
    conv.close_session()

    resumed, _ = conv.resolve_session(T0 + 3600, session_id = first.id)
    memory = _memory(conv, resumed, directory = str(tmp_path), min_turns = 1)
    own    = _play(memory, 3, start = 10)
    memory.apply_decision(decision(own[1], new_topic = True))           # own[0] | own[1] own[2]
    memory.save()

    loaded = _memory(conv, resumed, directory = str(tmp_path), min_turns = 1)
    loaded.load()
    # the copies are not turns of the resumed session, the closed turn is in its segment
    assert loaded.segmenter.turns == [str(own[1].id), str(own[2].id)]
    assert loaded.segment_id == memory.segment_id

def test_load_after_the_session_boundary_has_no_open_segment(tmp_path):
    directory     = str(tmp_path)
    conv, session = open_session()
    memory = _memory(conv, session, directory = directory)
    _play(memory, 2)
    session.close(None, EXPLICIT)
    memory.on_event('session_close', session)
    memory.save()

    loaded = _memory(conv, session, directory = directory)
    loaded.load()
    assert loaded.segment_id is None and len(loaded.segmenter) == 0
    assert [b.kind for b in loaded.boundaries] == [SESSION]

def test_in_memory_save_is_a_no_op():
    conv, session = open_session()
    memory = _memory(conv, session, max_turns = 1)
    _play(memory, 2)
    memory.save()
    assert memory.boundary_log.data_file is None and len(memory.boundary_log) == 1


# --- surface / config --------------------------------------------------------------

def test_surface():
    conv, session = open_session()
    memory = _memory(conv, session, max_turns = 2)
    _play(memory, 3)
    assert memory.surface() == {
        'segment' : memory.segment_id, 'segment_turns' : 1, 'n_boundaries' : 1
    }

def test_get_config():
    conv, session = open_session()
    memory = SegmentMemory(conv, session, min_turns = 2, max_turns = 9)
    assert memory.get_config() == {
        'classifier' : memory.classifier.get_config(), 'min_turns' : 2, 'max_turns' : 9
    }
    assert _memory(conv, session, min_turns = 2, max_turns = 9).get_config() == {
        'classifier' : False, 'min_turns' : 2, 'max_turns' : 9
    }

def test_boundaries_are_boundary_instances(tmp_path):
    conv, session = open_session()
    memory = _memory(conv, session, directory = str(tmp_path), max_turns = 1)
    _play(memory, 2)
    memory.save()

    loaded = _memory(conv, session, directory = str(tmp_path))
    loaded.load()
    assert all(isinstance(b, Boundary) for b in loaded.boundaries)
