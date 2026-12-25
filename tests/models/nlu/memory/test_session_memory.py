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

""" Tests for ``models.nlu.memory.session_memory.SessionMemory`` — working memory + segments fed by a
single joint question per turn (the v0 write gate).

``SessionMemory`` is the cooperative combination of ``WorkingMemory`` and ``SegmentMemory`` : every
behavior is theirs, only the question differs and is asked **once**. The key property is the
equivalence with the split configuration (``working_memory`` + ``segments``) : with the same
decisions, the same pins and the same segments — in one call per turn instead of two. The
classifiers are :class:`FakeClassifier` (no LLM).
"""

import os

from utils import load_data
from models.nlu.conversations import INACTIVITY
from models.nlu.memory import SessionMemory, WorkingMemory, SegmentMemory
from models.nlu.memory.utils import SESSION, TOPIC

from ._helpers import (
    T0, PIN, NEW_TOPIC, BOTH, JOINT, open_session, make_memories, play_turn, close_session
)


# --- construction ------------------------------------------------------------------

def test_is_both_memories_with_a_joint_question():
    conv, session = open_session()
    memory = SessionMemory(conv, session)

    assert isinstance(memory, WorkingMemory) and isinstance(memory, SegmentMemory)
    assert memory.name == 'session_memory'
    assert memory.question.name == 'session' and memory.question.keys == ('pin', 'new_topic')
    assert memory.classifier.question is memory.question

def test_accepts_the_arguments_of_both():
    conv, session = open_session()
    memory = SessionMemory(
        conv, session, max_items = 3, include_answer = True, min_turns = 1, max_turns = 4,
        classifier = {'context_turns' : 5}
    )
    config = memory.get_config()

    assert (config['max_items'], config['include_answer']) == (3, True)
    assert (config['min_turns'], config['max_turns']) == (1, 4)
    assert config['classifier']['context_turns'] == 5

def test_surface_has_both_decisions():
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT, values = {'a' : BOTH})
    turn     = play_turn(memories, 'a', T0)

    surface = memories.surface()
    for key in ('pin', 'new_topic'):
        assert surface[key] == {'message' : str(turn.message.id), 'value' : True, 'parsed' : True}
    assert {'working_memory', 'segment', 'segment_turns', 'n_boundaries'} <= set(surface)


# --- one question, both effects ----------------------------------------------------

def test_one_call_per_turn_feeds_both():
    conv, session = open_session()
    memories = make_memories(
        conv, session, {'session_memory' : {'min_turns' : 1}}, values = {'b' : BOTH}
    )
    memory   = memories['session_memory']

    play_turn(memories, 'a', T0)
    turn = play_turn(memories, 'b', T0 + 1)

    assert len(memory.classifier.calls) == 2
    assert memory.items() == [turn.message]
    assert [b.reason for b in memory.boundaries] == [TOPIC]
    assert memory.segment_id.endswith(str(turn.message.id))

def test_pin_feeds_the_next_turn():
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT, values = {'my name is Pazu' : PIN})

    first  = play_turn(memories, 'my name is Pazu', T0)
    second = play_turn(memories, 'what is my name ?', T0 + 1)
    assert second.selectors['working_memory_selector']['items'] == [first.message]

def test_classifier_input():
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT)

    first  = play_turn(memories, 'first', T0, answer = 'one')
    second = play_turn(memories, 'second', T0 + 1, answer = 'two', lang = 'fr')

    call = memories['session_memory'].classifier.calls[-1]
    # the session messages *before* the turn, the user message, the answer, the turn's clock
    assert call['history'] == [first.message, session[1]]
    assert (call['message'], call['answer'], call['now'], call['lang']) == (second.message, 'two', T0 + 1, 'fr')

def test_session_close():
    conv, session = open_session()
    memories = make_memories(conv, session, JOINT, values = {'a' : PIN})
    memory   = memories['session_memory']
    play_turn(memories, 'a', T0)
    play_turn(memories, 'b', T0 + 1)

    close_session(conv, memories, reason = INACTIVITY)

    # the open segment is closed at the session end, with the session reason ...
    boundary = memory.boundaries[-1]
    assert (boundary.kind, boundary.reason, boundary.time) == (SESSION, INACTIVITY, session.end)
    # ... and the working memory is cleared
    assert len(memory) == 0


# --- equivalence with the split configuration --------------------------------------

_SCRIPT = {'t1' : PIN, 't3' : NEW_TOPIC, 't5' : BOTH, 't9' : NEW_TOPIC}

def _run(config):
    """ Plays the same 12 turns with `config`, returning what the memories did, by user text (the
        message ids are per session), and the number of classifier calls """
    conv, session = open_session()
    memories = make_memories(conv, session, config, values = _SCRIPT)
    for i in range(12): play_turn(memories, 't{}'.format(i), T0 + i)

    text  = lambda message_id: session.get_message(message_id).text
    pins  = [m.text for memory in memories if isinstance(memory, WorkingMemory) for m in memory.items()]
    calls = sum(len(memory.classifier.calls) for memory in memories)

    close_session(conv, memories)
    cuts  = [
        (b.kind, b.reason, [text(t) for t in b.turns])
        for memory in memories if isinstance(memory, SegmentMemory) for b in memory.boundaries
    ]
    return pins, cuts, calls

def test_same_decisions_same_memories_as_split():
    config = {'min_turns' : 2, 'max_turns' : 5}
    joint_pins, joint_cuts, joint_calls = _run({'session_memory' : config})
    split_pins, split_cuts, split_calls = _run({'working_memory' : {}, 'segments' : config})

    assert joint_pins == split_pins == ['t1', 't5']
    assert joint_cuts == split_cuts and len(joint_cuts) > 1
    # one question per turn instead of two
    assert (joint_calls, split_calls) == (12, 24)


# --- storage -----------------------------------------------------------------------

def test_storage_and_reload(tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    session_dir   = conv.get_session_dir(session.id)
    os.makedirs(session_dir)
    config   = {'session_memory' : {'min_turns' : 1, 'max_turns' : 3}}
    memories = make_memories(
        conv, session, config, values = {'t1' : PIN, 't2' : NEW_TOPIC},
        directory = os.path.join(session_dir, 'memory')
    )
    for i in range(5): play_turn(memories, 't{}'.format(i), T0 + i)

    directory = os.path.join(memories.directory, 'session_memory')
    assert sorted(os.listdir(directory)) == ['boundaries', 'decisions']
    # both values in a single record per turn (the former `gate.jsonl`)
    records = load_data(os.path.join(directory, 'decisions', 'data.jsonl'))
    assert len(records) == 5 and all(set(r['values']) == {'pin', 'new_topic'} for r in records)

    loaded = make_memories(conv, session, config, directory = memories.directory).load()
    assert loaded['session_memory'].classifier.calls == []
    assert loaded.surface() == memories.surface()
