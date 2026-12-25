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

""" Tests for ``models.nlu.memory.working_memory.WorkingMemory`` — the session scratchpad.

A bounded FIFO of pinned ``Message`` : pinned on a ``pin`` decision (optionally with the agent's answer),
rendered through a ``working_memory`` selector (none when empty so the baseline path is untouched),
cleared at the session close, and rebuilt from its own decisions (``load``).
"""

import os

from models.nlu.context import get_context
from models.nlu.conversations import EXPLICIT
from models.nlu.memory import WorkingMemory

from ._helpers import T0, FakeClassifier, FakeTokenizer, open_session, decision, user_turn


def _session_with_turns(n = 3):
    """ A session holding `n` turns (`q{i}` / `a{i}`), and its user messages """
    conv, session = open_session()
    users = []
    for i in range(n):
        users.append(session.add_message(text = 'q{}'.format(i), role = 'user', time = T0 + i))
        session.add_message(text = 'a{}'.format(i), role = 'assistant', time = T0 + i)
    return conv, session, users


# --- pin / clear -------------------------------------------------------------------

def test_pin_keeps_order_and_does_not_duplicate():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session)

    assert memory.pin(users[1]) is True
    assert memory.pin(users[0]) is True
    assert memory.pin(users[1]) is False            # already pinned : kept at its position

    assert memory.items() == [users[1], users[0]]
    assert memory.ids() == [str(users[1].id), str(users[0].id)]
    assert len(memory) == 2 and users[0] in memory and str(users[0].id) in memory
    assert users[2] not in memory

def test_items_is_a_copy():
    conv, session, users = _session_with_turns(1)
    memory = WorkingMemory(conv, session)
    memory.pin(users[0])
    memory.items().append('junk')
    assert len(memory) == 1

def test_max_items_evicts_the_oldest():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session, max_items = 2)
    for message in users: memory.pin(message)
    assert memory.items() == users[1:]

def test_max_items_none_is_unbounded():
    conv, session, users = _session_with_turns(5)
    memory = WorkingMemory(conv, session, max_items = None)
    for message in users: memory.pin(message)
    assert len(memory) == 5

def test_max_items_zero_keeps_nothing():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session, max_items = 0)
    for message in users: memory.pin(message)
    assert len(memory) == 0

def test_clear_returns_the_items():
    conv, session, users = _session_with_turns(2)
    memory = WorkingMemory(conv, session)
    for message in users: memory.pin(message)

    assert memory.clear() == users
    assert len(memory) == 0


# --- read face ---------------------------------------------------------------------

def test_empty_contributes_no_selector():
    conv, session, _ = _session_with_turns()
    assert WorkingMemory(conv, session).get_selectors(None) == {}

def test_selector():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session)
    memory.pin(users[0])
    memory.pin(users[2])

    assert memory.get_selectors(None) == {'working_memory' : {
        'name' : 'last', 'items' : [users[0], users[2]], 'max_items' : 2
    }}
    # a copy : the selector cannot mutate the scratchpad
    memory.get_selectors(None)['working_memory']['items'].clear()
    assert len(memory) == 2

def test_selector_max_length():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session, max_length = 0.25)
    memory.pin(users[0])
    assert memory.get_selectors(None)['working_memory']['max_length'] == 0.25

def test_selector_feeds_get_context():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session)
    memory.pin(users[2])
    memory.pin(users[0])

    context = get_context(
        conv, session, 'query', tokenizer = FakeTokenizer(),
        working_memory_selector = memory.get_selectors(None)['working_memory']
    )
    # the pinned messages, in pin order, as a separate `working_memory` block
    assert context['working_memory'] == [users[2], users[0]]


# --- write face --------------------------------------------------------------------

def test_pin_decision_pins_the_message():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session)

    memory.apply_decision(decision(users[1], pin = True))
    assert memory.items() == [users[1]]

def test_negative_or_unknown_decisions_are_ignored():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session)

    memory.apply_decision(decision(users[1], pin = False))
    memory.apply_decision(decision(users[2], new_topic = True))       # not its value
    memory.apply_decision(decision('not-in-session', pin = True))
    assert len(memory) == 0

def test_include_answer_pins_the_answer_too():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session, include_answer = True)

    memory.apply_decision(decision(users[1], pin = True))
    assert [m.text for m in memory.items()] == ['q1', 'a1']

def test_include_answer_without_answer_yet():
    conv, session, users = _session_with_turns(1)
    pending = session.add_message(text = 'q1', role = 'user', time = T0 + 5)
    memory  = WorkingMemory(conv, session, include_answer = True)

    memory.apply_decision(decision(pending, pin = True))
    assert memory.items() == [pending]

def test_include_answer_stops_at_the_next_user_message():
    conv, session = open_session()
    unanswered = session.add_message(text = 'q0', role = 'user', time = T0)
    session.add_message(text = 'q1', role = 'user', time = T0 + 1)
    session.add_message(text = 'a1', role = 'assistant', time = T0 + 1)

    memory = WorkingMemory(conv, session, include_answer = True)
    memory.apply_decision(decision(unanswered, pin = True))
    # `a1` answers `q1`, not `q0`
    assert memory.items() == [unanswered]

def test_turn_end_asks_the_pin_question():
    conv, session = open_session()
    memory = WorkingMemory(conv, session)
    memory.classifier = FakeClassifier(memory.question, {'my code is 4827' : {'pin' : True}})

    memory.on_event('turn_end', user_turn(session, 'hello', T0))
    turn = user_turn(session, 'my code is 4827', T0 + 1)
    memory.on_event('turn_end', turn)

    assert len(memory.classifier.calls) == 2
    assert memory.items() == [turn.message]
    assert memory.surface()['pin'] == {'message' : str(turn.message.id), 'value' : True, 'parsed' : True}

def test_on_session_close_clears():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session)
    memory.pin(users[0])

    session.close(None, EXPLICIT)
    memory.on_event('session_close', session)
    assert len(memory) == 0


# --- reconstruction ----------------------------------------------------------------

def test_load_repins_from_its_own_decisions(tmp_path):
    conv, session, users = _session_with_turns()
    directory = str(tmp_path / 'working_memory')

    memory = WorkingMemory(conv, session, directory = directory, max_items = 2)
    for d in (decision(users[2], pin = True), decision(users[1], pin = False), decision(users[0], pin = True)):
        memory._receive(d)
    memory.save()
    assert os.path.isfile(os.path.join(directory, 'decisions', 'data.jsonl'))

    reloaded = WorkingMemory(conv, session, directory = directory, max_items = 2)
    reloaded.classifier = FakeClassifier(reloaded.question)
    reloaded.pin(users[1])                          # stale state : replaced by the load
    reloaded.load()

    assert reloaded.items() == [users[2], users[0]]
    assert reloaded.classifier.calls == []          # never calls the LLM
    assert reloaded.last_decision.message == str(users[0].id)

def test_surface_and_config():
    conv, session, users = _session_with_turns()
    memory = WorkingMemory(conv, session, max_items = 4, max_length = 100, include_answer = True, classifier = False)
    memory.pin(users[0])

    assert memory.surface() == {'working_memory' : [str(users[0].id)]}
    assert memory.get_config() == {
        'classifier' : False, 'max_items' : 4, 'max_length' : 100, 'include_answer' : True
    }

    asking = WorkingMemory(conv, session)
    assert asking.surface() == {'pin' : None, 'working_memory' : []}
    assert asking.get_config()['classifier'] == asking.classifier.get_config()
