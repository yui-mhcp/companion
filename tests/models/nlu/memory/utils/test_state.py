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

""" Tests for ``models.nlu.memory.utils.state`` — the slots of the current state, the ``StateTracker``
(prompt, parsing of its answer, failures) and the ``StateUpdate`` records. The model is a fake : no LLM. """

from types import SimpleNamespace

import pytest

from utils.text import format_text
from models.nlu.conversations import Message
from models.nlu.memory import DEFAULT_AGENT
from models.nlu.memory.utils import CLEAR, DEFAULT_SLOTS, StateSlot, StateTracker, StateUpdate, get_slots

from .._helpers import T0


class FakeModel:
    """ `BaseLLM` stand-in : `infer` records its call and answers `answers` in order (then `rien`) ; a query
        containing a text of `fail_on` raises """
    def __init__(self, answers = (), *, fail_on = ()):
        self.answers    = list(answers)
        self.fail_on    = set(fail_on)
        self.name   = 'fake-llm'
        self.lang   = 'fr'
        self.calls  = []

    def infer(self, text, ** kwargs):
        self.calls.append((text, kwargs))
        if any(fail in text for fail in self.fail_on): raise RuntimeError('LLM failure (test)')
        return {'predicted' : self.answers.pop(0) if self.answers else 'rien'}

def _msg(role, text, *, user = None, time = T0):
    return Message(role = role, content = text, user = user, time = time)

def _history(* texts):
    messages = []
    for i, text in enumerate(texts):
        messages += [_msg('user', text, time = T0 + i), _msg('assistant', 'answer to ' + text, time = T0 + i)]
    return messages

def _call(tracker, model, *, state = None, history = (), text = 'Je file manger', answer = 'Bon appétit !', ** kwargs):
    return tracker(
        model, history = list(history), message = _msg('user', text, user = 'Anna', time = T0 + 3600),
        answer = answer, state = state or {}, now = T0 + 3600, ** kwargs
    )

# --- slots ---------------------------------------------------------------------------

def test_default_slots():
    assert [slot.name for slot in get_slots()] == ['agent', 'user']
    assert get_slots(None) == DEFAULT_SLOTS

def test_slot_labels_and_descriptions_name_the_speakers():
    agent, user = DEFAULT_SLOTS
    assert user.get_label('fr', agent = 'Totoro', user = 'anna') == 'Anna' and agent.get_label('fr', agent = 'Totoro', user = 'x') == 'Totoro'
    for lang in ('fr', 'en'):
        for slot, name in ((agent, 'Totoro'), (user, 'Anna')):
            description = slot.get_description(lang, agent = 'Totoro', user = 'Anna')
            assert name in description and '{' not in description

@pytest.mark.parametrize('slots', [[], [{'name' : 'a', 'label' : 'A', 'description' : 'x'}] * 2])
def test_invalid_slots(slots):
    with pytest.raises(ValueError):
        get_slots(slots)

def test_invalid_slot_name():
    with pytest.raises(ValueError):
        StateSlot('2 words', label = 'x', description = 'y')

def test_slot_config_round_trip():
    slots = get_slots([slot.get_config() for slot in DEFAULT_SLOTS])
    assert slots == DEFAULT_SLOTS

# --- parsing -------------------------------------------------------------------------

@pytest.mark.parametrize('text, changes, parsed', [
    ('rien', {}, True),
    ('Rien.', {}, True),
    ('nothing', {}, True),
    ('agent : à table, ils dînent', {'agent' : 'à table, ils dînent'}, True),
    ('- `agent`: dans le fauteuil\nuser : -', {'agent' : 'dans le fauteuil', 'user' : None}, True),
    ('Agent : au balcon\nagent : ignorée', {'agent' : 'au balcon'}, True),
    ('mood : joyeuse\nagent : au salon', {'agent' : 'au salon'}, True),
    ('user :', {'user' : None}, True),
    ('Je pense que la scène change.', {}, False),
    ('', {}, False),
    (None, {}, False)
])
def test_parse(text, changes, parsed):
    assert StateTracker().parse(text) == (changes, parsed)

_LABELS = {'agent' : 'Totoro', 'user' : 'Anna'}

@pytest.mark.parametrize('text, changes', [
    ('Anna : au jardin', {'user' : 'au jardin'}),
    ('anna: -', {'user' : None}),
    ('- **Totoro** : au salon', {'agent' : 'au salon'}),
    ('totoro : au salon\nAnna : sortie', {'agent' : 'au salon', 'user' : 'sortie'}),
    ('« Anna » : au jardin', {'user' : 'au jardin'}),
    ('Anna (il y a 5 min) : dehors', {'user' : 'dehors'}),
    ('Anna est au jardin.', {}),
    ('user : au salon', {'user' : 'au salon'})
])
def test_parse_by_label(text, changes):
    """ A slot is named by its label (case and accents ignored, quotes and a copied age tolerated) or its name """
    assert StateTracker().parse(text, _LABELS)[0] == changes

def test_the_answer_names_the_slots_by_their_label():
    model  = FakeModel(['Anna : partie manger'])
    update = _call(StateTracker(), model, user = 'Anna')
    assert update.changes == {'user' : 'partie manger'} and update.parsed

def test_clear_value():
    assert StateTracker().parse('user : ' + CLEAR) == ({'user' : None}, True)

# --- rendering -----------------------------------------------------------------------

def test_render_messages():
    tracker  = StateTracker()
    messages = [_msg('user', 'Salut'), _msg('assistant', 'Coucou !'), _msg('user', 'Re', user = 'Anna'), _msg('system', 'x')]
    assert tracker.render_messages(messages, 'fr', agent = 'Totoro', user = None) == 'Utilisateur : Salut\nTotoro : Coucou !\nAnna : Re'
    assert tracker.render_messages(messages[:2], 'en', agent = 'Totoro', user = 'Pazu') == 'Pazu: Salut\nTotoro: Coucou !'

def test_render_state_with_ages_and_empty_slots():
    state = {'agent' : {'value' : 'dans le fauteuil', 't' : T0}}
    text  = StateTracker().render_state(state, T0 + 25 * 60, 'fr', agent = 'Totoro', user = 'Anna')
    lines = text.splitlines()
    # each slot by its label : the name of the user for `user`
    assert lines[0].startswith('- Totoro (') and 'dans le fauteuil' in lines[0] and '25' in lines[0]
    assert lines[1].startswith('- Anna') and 'dans le fauteuil' not in lines[1]

@pytest.mark.parametrize('context_turns, n', [(0, 0), (1, 2), (2, 4), (5, 6)])
def test_previous_turns(context_turns, n):
    history = _history('a', 'b', 'c')
    turns   = StateTracker(context_turns = context_turns).previous_turns(history)
    assert len(turns) == n and (not turns or turns[-1] is history[-1])

# --- the call ------------------------------------------------------------------------

def test_call_prompt_and_update():
    model   = FakeModel(['agent : à table, Totoro et Anna dînent'])
    tracker = StateTracker()
    update  = _call(tracker, model, history = _history('Coucou'), state = {'user' : {'value' : 'cuisine', 't' : T0}},
                    lang = 'fr', agent = 'Totoro', user = 'Anna', session = 's1')

    assert isinstance(update, StateUpdate)
    assert update.changes == {'agent' : 'à table, Totoro et Anna dînent'} and update.parsed
    assert update.time == T0 + 3600 and update.session == 's1'
    assert update.model == 'fake-llm' and update.prompt_version == tracker.prompt_version('fr')

    text, kwargs = model.calls[0]
    assert 'Anna : Je file manger' in text and 'Totoro : Bon appétit !' in text
    assert 'Totoro' in kwargs['system'] and '- Totoro' in kwargs['system'] and '- Anna' in kwargs['system']
    assert 'Coucou' in kwargs['state_history'] and 'cuisine' in kwargs['state_current']
    assert kwargs['state_agent'] == 'Totoro' and kwargs['state_user'] == 'Anna'
    assert kwargs['temperature'] == 0. and kwargs['memory'] is None and kwargs['max_new_tokens'] == 96

    query = format_text(kwargs['format'], text = text, ** {k : v for k, v in kwargs.items() if k.startswith('state_')})
    assert query.index('Je file manger') < query.index('cuisine')

def test_default_names():
    model = FakeModel(['rien'])
    _call(StateTracker(), model, text = 'Salut')
    text, kwargs = model.calls[0]
    assert DEFAULT_AGENT in kwargs['system'] and (DEFAULT_AGENT + ' : ') in text

def test_agent_name_overrides_the_turn():
    model = FakeModel(['rien'])
    _call(StateTracker(agent_name = 'Calcifer'), model, agent = 'Totoro')
    assert 'Calcifer' in model.calls[0][1]['system'] and 'Totoro' not in model.calls[0][1]['system']

def test_unparseable_answer_changes_nothing():
    update = _call(StateTracker(), FakeModel(['Je ne sais pas.']))
    assert update.changes == {} and not update.parsed and update.raw == 'Je ne sais pas.'

def test_failure_returns_none():
    assert _call(StateTracker(), FakeModel(fail_on = ['manger'])) is None
    model = SimpleNamespace(name = 'm', lang = 'fr', infer = lambda text, ** kwargs: {'predicted' : None})
    assert _call(StateTracker(), model) is None

def test_prompt_version_depends_on_the_slots_and_language():
    base    = StateTracker()
    other   = StateTracker([{'name' : 'agent', 'label' : 'Lieu', 'description' : 'le lieu'}])
    assert base.prompt_version('fr') == StateTracker().prompt_version('fr')
    assert base.prompt_version('fr') != base.prompt_version('en')
    assert base.prompt_version('fr') != other.prompt_version('fr')

def test_job_snapshots_the_turn_and_the_state():
    messages = _history('a')
    message  = _msg('user', 'b', user = 'Anna', time = T0 + 10)
    session  = SimpleNamespace(id = 's1', messages = messages + [message])
    turn     = SimpleNamespace(session = session, message = message, pred = 'ok', now = T0 + 10, tz = None,
                               kwargs = {'lang' : 'fr', 'agent' : 'Totoro'})
    state    = {'agent' : {'value' : 'au salon', 't' : T0}}
    model    = FakeModel(['rien'])
    job      = StateTracker().job(turn, model = model, state = state, tz = 'UTC')
    state['agent']['value'] = 'changed'

    update = job()
    _, kwargs = model.calls[0]
    assert update.session == 's1' and 'au salon' in kwargs['state_current'] and 'Anna' in kwargs['system']

def test_the_texts_of_the_prompt_can_be_replaced():
    system  = {'fr' : 'Cadre de {{ agent }} : {{ state_slots }}', 'en' : 'Frame of {{ agent }}: {{ state_slots }}'}
    query   = {'fr' : '{{ text }} | {{ state_current }} | {{ state_agent }}'}
    tracker = StateTracker(system = system, format = query)
    model   = FakeModel(['rien'])
    _call(tracker, model, lang = 'fr', agent = 'Totoro')

    _, kwargs = model.calls[0]
    assert kwargs['system'].startswith('Cadre de Totoro : - Totoro') and kwargs['format'] == query['fr']
    assert tracker.prompt_version('fr') != StateTracker().prompt_version('fr')
    assert tracker.get_config()['system'] == system and tracker.get_config()['format'] == query
    assert 'system' not in StateTracker().get_config()

def test_record_round_trip():
    update = StateUpdate(message = 'm1', changes = {'agent' : 'x', 'user' : None}, time = T0, raw = 'r')
    record = update.to_record()
    assert record['id'] == 'state:m1' and StateUpdate.from_record(record) == update

def test_config():
    assert StateTracker(context_turns = 2).get_config() == {
        'context_turns' : 2, 'max_new_tokens' : 96, 'model' : None, 'lang' : None, 'agent_name' : None
    }
