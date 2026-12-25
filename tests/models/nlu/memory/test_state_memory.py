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

""" Tests for ``models.nlu.memory.state_memory.StateMemory`` — the current state of the conversation.

The tracker is a :class:`FakeTracker` scripted by the user text of the turns (no LLM) ; the lists run
inline, so an update is applied right after its turn. Covered : the application of the updates (a new
value, a value written again, a cleared slot, an unknown slot), the `state` block and its ages, the
state across the sessions of the conversation, the reload without LLM, the failures, the surface and
the `get_context` integration. """

import os

from functools import partial


from models.nlu.context import get_context
from models.nlu.memory import Memory, MemoryList, StateMemory, build_memories, get_memory_class
from models.nlu.memory.utils import CONVERSATION_SCOPE, StateUpdate, history_before

from ._helpers import T0, FakeTokenizer, close_session, open_session, play_turn

_MINUTE = 60.

class FakeTracker:
    """ `StateTracker` stand-in : the changes of a turn are scripted by its user text (`changes = {text :
        {slot : value}}`, default : nothing changes), a text of `fail_on` fails (`None`). Records its calls """
    def __init__(self, changes = None, *, fail_on = ()):
        self.changes    = dict(changes or {})
        self.fail_on    = set(fail_on)
        self.calls  = []

    def job(self, turn, *, model, state, tz = None):
        return partial(
            self, history = history_before(turn.session, turn.message), message = turn.message, now = turn.now,
            state = {name : dict(entry) for name, entry in state.items()}, session = str(turn.session.id), tz = tz
        )

    def __call__(self, *, history, message, now, state, session, tz):
        self.calls.append({'message' : message, 'state' : state, 'now' : now, 'tz' : tz})
        if message.text in self.fail_on: return None
        return StateUpdate(
            message = str(message.id), changes = dict(self.changes.get(message.text, {})), time = now,
            session = session, raw = 'fake', model = 'fake-tracker'
        )

    def get_config(self):
        return {'fake' : True}

class _Recorder(Memory):
    """ Records the `state` events """
    name    = '_state_recorder'

    def __init__(self, conv, session, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.events = []

    def on_state(self, data):
        self.events.append(data)

def _build(conv, session, changes = None, *, directory = None, fail_on = (), ** kwargs):
    """ A `MemoryList` [state, recorder] (inline), the tracker faked """
    memory = StateMemory(conv, session, directory = os.path.join(directory, 'state') if directory else None, ** kwargs)
    memory.tracker = FakeTracker(changes, fail_on = fail_on)
    recorder = _Recorder(conv, session)
    memories = MemoryList([memory, recorder], conv = conv, session = session, directory = directory)
    return memories, memory, recorder

_SCRIPT = {
    'on se met dans le fauteuil'    : {'agent' : 'dans le fauteuil, ils regardent un film'},
    'je file manger'    : {'user' : 'parti manger'},
    'me revoilà'        : {'user' : None},
    'on passe à table'  : {'agent' : 'à table, ils dînent'}
}

# --- configuration -------------------------------------------------------------------

def test_registered_as_state():
    assert get_memory_class('state') is StateMemory and StateMemory.scope == CONVERSATION_SCOPE

def test_default_configuration():
    conv, session = open_session()
    memory = StateMemory(conv, session)
    config = memory.get_config()
    assert [slot['name'] for slot in config['slots']] == ['agent', 'user']
    assert config['tracker']['context_turns'] == 1
    assert StateMemory(conv, session, ** config).get_config() == config
    assert StateMemory(conv, session, tracker = False).get_config()['tracker'] is False

# --- write path ----------------------------------------------------------------------

def test_updates_are_applied():
    conv, session = open_session()
    memories, memory, recorder = _build(conv, session, _SCRIPT)

    first = play_turn(memories, 'on se met dans le fauteuil', T0)
    assert memory.state() == {'agent' : {
        'value' : 'dans le fauteuil, ils regardent un film', 't' : T0, 'message' : str(first.message.id)
    }}
    play_turn(memories, 'quel film ?', T0 + _MINUTE)
    play_turn(memories, 'je file manger', T0 + 2 * _MINUTE)
    assert list(memory.state()) == ['agent', 'user']
    play_turn(memories, 'me revoilà', T0 + 50 * _MINUTE)
    assert list(memory.state()) == ['agent'] and memory.state()['agent']['t'] == T0

    assert [event['changes'] for event in recorder.events] == [
        {'agent' : 'dans le fauteuil, ils regardent un film'}, {'user' : 'parti manger'}, {'user' : None}
    ]
    assert recorder.events[-1]['state'] == memory.state()
    # one record per turn, the empty ones included
    assert len(memory.updates) == 4

def test_a_value_written_again_keeps_its_age():
    conv, session = open_session()
    memories, memory, recorder = _build(conv, session, {'a' : {'agent' : 'au salon'}, 'b' : {'agent' : 'au salon'}})
    play_turn(memories, 'a', T0)
    play_turn(memories, 'b', T0 + 10 * _MINUTE)
    assert memory.state()['agent']['t'] == T0 and len(recorder.events) == 1

def test_clearing_an_empty_slot_or_an_unknown_slot_changes_nothing():
    conv, session = open_session()
    memories, memory, recorder = _build(conv, session, {'a' : {'user' : None, 'mood' : 'joyeuse'}})
    play_turn(memories, 'a', T0)
    assert memory.state() == {} and recorder.events == [] and memory.last_update.changes == {'user' : None, 'mood' : 'joyeuse'}

def test_the_tracker_sees_the_current_state_and_the_time_zone():
    conv, session = open_session(timezone = 'Europe/Brussels')
    memories, memory, _ = _build(conv, session, _SCRIPT)
    play_turn(memories, 'on se met dans le fauteuil', T0)
    play_turn(memories, 'je file manger', T0 + _MINUTE)

    calls = memory.tracker.calls
    assert calls[0]['state'] == {} and list(calls[1]['state']) == ['agent'] and calls[1]['tz'] == 'Europe/Brussels'

def test_a_failed_update_changes_nothing():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, _SCRIPT, fail_on = ['je file manger'])
    play_turn(memories, 'on se met dans le fauteuil', T0)
    play_turn(memories, 'je file manger', T0 + _MINUTE)
    assert list(memory.state()) == ['agent'] and len(memory.updates) == 1

def test_a_raising_job_changes_nothing():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)

    def raising(** kwargs): raise RuntimeError('tracker failure (test)')
    memory.tracker.job = lambda turn, ** kwargs: raising
    play_turn(memories, 'a', T0)
    assert memory.state() == {} and len(memory.updates) == 0

def test_without_tracker_nothing_is_asked():
    conv, session = open_session()
    memories = build_memories(conv, session, {'state' : {'tracker' : False}})
    play_turn(memories, 'on passe à table', T0)
    assert memories['state'].tracker is None and memories['state'].state() == {}

def test_an_update_is_recorded_once():
    conv, session = open_session()
    _, memory, _ = _build(conv, session)
    update = StateUpdate(message = 'm1', changes = {'agent' : 'x'}, time = T0)
    memory._receive(update)
    memory._receive(StateUpdate(message = 'm1', changes = {'agent' : 'y'}, time = T0))
    assert memory.state()['agent']['value'] == 'x' and len(memory.updates) == 1

# --- read path -----------------------------------------------------------------------

def test_no_block_while_the_state_is_empty():
    conv, session = open_session()
    memories, _, _ = _build(conv, session)
    turn = play_turn(memories, 'a', T0)
    assert 'state_selector' not in turn.selectors and 'state_selector' not in memories.get_selectors(turn)

def test_the_block_shows_each_slot_with_its_label_and_age():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, _SCRIPT)
    play_turn(memories, 'on se met dans le fauteuil', T0, agent = 'Totoro')
    play_turn(memories, 'je file manger', T0 + 10 * _MINUTE, agent = 'Totoro')
    turn = play_turn(memories, 'coucou', T0 + 57 * _MINUTE, agent = 'Totoro', lang = 'fr')

    selector = turn.selectors['state_selector']
    assert selector['name'] == 'last' and selector['max_items'] == 1
    lines = selector['items'][0]['text'].splitlines()
    assert len(lines) == 2
    assert lines[0].startswith('- Totoro (') and '57' in lines[0] and lines[0].endswith('ils regardent un film')
    # the label of the `user` slot is the name of the user, the age that of its own value
    assert lines[1].startswith('- Anna (') and '47' in lines[1] and lines[1].endswith('parti manger')

def test_an_old_value_is_still_shown():
    conv, session = open_session(timezone = 'UTC')
    memories, memory, _ = _build(conv, session, _SCRIPT)
    play_turn(memories, 'on se met dans le fauteuil', T0)
    turn = play_turn(memories, 'bonjour', T0 + 20 * 3600, lang = 'en')
    text = turn.selectors['state_selector']['items'][0]['text']
    assert text.startswith('- Assistant (yesterday at ') or text.startswith('- Assistant (today at ')

def test_get_context_integration():
    conv, session = open_session()
    memories, _, _ = _build(conv, session, _SCRIPT)
    play_turn(memories, 'on passe à table', T0)
    turn = play_turn(memories, 'miam', T0 + _MINUTE)
    context = get_context(conv, session, 'next', tokenizer = FakeTokenizer(), ** memories.get_selectors(turn))
    assert context['state'][0]['text'].endswith('à table, ils dînent')

# --- sessions, storage ---------------------------------------------------------------

def test_the_state_survives_the_sessions_of_the_conversation(tmp_path):
    """ The live instance follows the next session (as the `MemoryManager` re-uses it), and a fresh one
        reads it back from the conversation's storage """
    conv, session = open_session(directory = str(tmp_path))
    config = {'state' : {}}
    shared = {}
    memories = build_memories(conv, session, config, directory = str(tmp_path / 's1'), shared = shared)
    memories['state'].tracker = FakeTracker(_SCRIPT)
    play_turn(memories, 'je file manger', T0)
    close_session(conv, memories, now = T0 + _MINUTE)

    session2, _ = conv.resolve_session(T0 + 45 * _MINUTE)
    following = build_memories(conv, session2, config, directory = str(tmp_path / 's2'), shared = shared)
    assert following['state'] is memories['state']
    turn = play_turn(following, 'me voilà', T0 + 45 * _MINUTE, is_new_session = True)
    assert turn.selectors['state_selector']['items'][0]['text'].endswith('parti manger')

    fresh = build_memories(conv, session2, config, directory = str(tmp_path / 's3'))
    fresh.load()
    assert fresh['state'] is not memories['state'] and fresh['state'].state() == memories['state'].state()

def test_reload_without_llm(tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    memories, memory, _ = _build(conv, session, _SCRIPT, directory = str(tmp_path / 'memory'))
    play_turn(memories, 'on se met dans le fauteuil', T0)
    play_turn(memories, 'je file manger', T0 + _MINUTE)
    play_turn(memories, 'me revoilà', T0 + 2 * _MINUTE)

    _, reloaded, _ = _build(conv, session, directory = str(tmp_path / 'memory'))
    reloaded.load()
    assert reloaded.state() == memory.state() and reloaded.tracker.calls == []
    assert reloaded.last_update.message == memory.last_update.message

# --- observation ---------------------------------------------------------------------

def test_surface():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, _SCRIPT)
    assert memory.surface() == {'state' : {}, 'state_update' : None}

    turn = play_turn(memories, 'on passe à table', T0)
    assert memory.surface() == {
        'state' : {'agent' : {'value' : 'à table, ils dînent', 't' : T0}},
        'state_update' : {
            'message' : str(turn.message.id), 'changes' : {'agent' : 'à table, ils dînent'},
            'applied' : {'agent' : 'à table, ils dînent'}, 'parsed' : True
        }
    }

def test_surface_applied_changes():
    """ `applied` : what the update actually changed (a value written again, a cleared empty slot : nothing) """
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, {'a' : {'agent' : 'au salon'}, 'b' : {'agent' : 'au salon', 'user' : None}})
    play_turn(memories, 'a', T0)
    play_turn(memories, 'b', T0 + _MINUTE)
    update = memory.surface()['state_update']
    assert update['changes'] == {'agent' : 'au salon', 'user' : None} and update['applied'] == {}


# --- deployment ----------------------------------------------------------------------

def test_enabled_on_an_existing_conversation_it_starts_empty(tmp_path):
    """ Plug and play : enabled (a new configuration, after a restart) on a conversation that already has sessions,
        the memory starts with an empty state and never reads the past messages back. Only the next turns are tracked """
    from models.nlu.memory import MemoryManager

    def persist(conv, session):
        session.save(conv.get_session_dir(session.id))
        conv.save()

    before  = {'session_memory' : {'classifier' : False}, 'memory_workers' : 0}
    after   = {** before, 'state' : {}}

    conv, session = open_session(directory = str(tmp_path))
    manager = MemoryManager(** before)
    memories = manager.get(conv, session, before)
    for i, text in enumerate(('on se met dans le fauteuil', 'je file manger')):
        play_turn(memories, text, T0 + 60 * i)
        persist(conv, session)
    manager.close()

    # the restart with the state memory : the conversation keeps its messages, the state is empty
    manager  = MemoryManager(** after)
    memories = manager.get(conv, session, after)
    state    = memories['state']
    state.tracker = FakeTracker(_SCRIPT)
    assert state.state() == {} and len(state.updates) == 0 and state.tracker.calls == []
    assert 'state_selector' not in memories.get_selectors(play_turn(memories, 'coucou', T0 + 600))
    assert [str(call['message'].text) for call in state.tracker.calls] == ['coucou']

    turn = play_turn(memories, 'on passe à table', T0 + 660)
    assert list(state.state()) == ['agent'] and state.state()['agent']['message'] == str(turn.message.id)
    assert len(state.updates) == 2
    manager.close()
