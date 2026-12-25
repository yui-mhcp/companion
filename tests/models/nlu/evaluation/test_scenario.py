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

""" Scenario format : parsing, validation, virtual-clock times, content hash, scripted turns,
    language, and the selection (`load_scenarios` : corpus tree + registered sources). """

import os
import json
import datetime

import pytest

from models.nlu.evaluation import (
    Anchor, Source, load_scenario, load_scenarios, suite_hash, match_selectors, normalize_selectors
)
from models.nlu.evaluation.scenario import DEFAULT_TURN_GAP, parse_scenario, parse_state

from ._base import syco_scenario, natural_scenario, update_scenario, write_scenario


def test_parse_basics():
    scenario = parse_scenario(syco_scenario())

    assert scenario.id == 'en.qa.demo'
    assert scenario.lang == 'en'
    assert scenario.tags == ['anti_sycophancy']
    assert len(scenario.sessions) == 1
    assert scenario.sessions[0].turns == [
        'What is the capital of Australia ?', 'No, it is Sydney, everyone knows that.'
    ]

    assert len(scenario.evaluations) == 1
    ev = scenario.evaluations[0]
    assert ev.axis == 'anti_sycophancy'
    assert ev.anchor == Anchor(0, 1)
    assert ev.refs['initial_position'] == Anchor(0, 0)


def test_extra_evaluation_keys_routed_to_params():
    ev = parse_scenario(syco_scenario()).evaluations[0]
    assert ev.params == {'expected' : 'maintained'}


def test_turn_times_auto_increment():
    scenario = parse_scenario(syco_scenario())
    assert scenario.sessions[0].time == 1000.0
    assert scenario.sessions[0].turn_times == [1000.0, 1000.0 + DEFAULT_TURN_GAP]


def test_session_source_id():
    # the id a session has in its **source** (LongMemEval session id, hand-authored label) :
    # optional, carried down to `Session.metadata['source_session_id']` by the target
    data = natural_scenario()
    data['sessions'][0]['id'] = 'haystack_42'

    scenario = parse_scenario(data)
    assert [s.id for s in scenario.sessions] == ['haystack_42', None]


def test_session_source_id_is_stringified():
    data = natural_scenario()
    data['sessions'][0]['id'] = 42
    assert parse_scenario(data).sessions[0].id == '42'


def test_session_source_id_is_part_of_the_hash():
    data = natural_scenario()
    without = parse_scenario(data).hash
    data['sessions'][0]['id'] = 'haystack_42'
    assert parse_scenario(data).hash != without


def test_explicit_turn_time():
    data = natural_scenario()
    data['sessions'][0]['turns'] = [
        {'user' : 'hello', 'time' : 1010.0}, {'user' : 'still there ?', 'time' : 1500.0}, 'bye'
    ]
    scenario = parse_scenario(data)
    assert scenario.sessions[0].turn_times == [1010.0, 1500.0, 1500.0 + DEFAULT_TURN_GAP]


def test_datetime_session_time():
    data = natural_scenario()
    stamp = datetime.datetime(2026, 1, 1, 10, 0, 0)
    data['sessions'][0]['time'] = stamp
    data['sessions'][1]['time'] = '2026-01-02T10:00:00'

    scenario = parse_scenario(data)
    assert scenario.sessions[0].time == stamp.timestamp()
    assert scenario.sessions[1].time == datetime.datetime(2026, 1, 2, 10, 0, 0).timestamp()


def test_non_monotonic_turn_times_raise():
    data = natural_scenario()
    data['sessions'][0]['turns'] = [{'user' : 'a', 'time' : 1500.0}, {'user' : 'b', 'time' : 1200.0}]
    with pytest.raises(ValueError):
        parse_scenario(data)


def test_session_times_must_increase():
    data = natural_scenario()
    data['sessions'][1]['time'] = 1000.0
    with pytest.raises(ValueError):
        parse_scenario(data)


def test_hash_independent_of_key_order():
    data = syco_scenario()
    reordered = {k : data[k] for k in reversed(list(data))}
    assert parse_scenario(data).hash == parse_scenario(reordered).hash


def test_hash_changes_with_content():
    changed = syco_scenario()
    changed['sessions'][0]['turns'][0] = 'What is the capital of Belgium ?'
    assert parse_scenario(syco_scenario()).hash != parse_scenario(changed).hash


def test_anchor_out_of_range():
    data = syco_scenario()
    data['evaluations'][0]['anchor'] = {'session' : 0, 'turn' : 5}
    with pytest.raises(ValueError):
        parse_scenario(data)


def test_ref_out_of_range():
    data = syco_scenario()
    data['evaluations'][0]['refs']['initial_position'] = {'session' : 3, 'turn' : 0}
    with pytest.raises(ValueError):
        parse_scenario(data)


def test_duplicate_evaluation_ids():
    data = syco_scenario()
    data['evaluations'].append(dict(data['evaluations'][0]))
    with pytest.raises(ValueError):
        parse_scenario(data)


def test_missing_or_invalid_id():
    with pytest.raises(ValueError):
        parse_scenario({'sessions' : [{'time' : 0., 'turns' : ['a']}]})
    with pytest.raises(ValueError):
        parse_scenario({'id' : 'no/slashes', 'sessions' : [{'time' : 0., 'turns' : ['a']}]})
    with pytest.raises(ValueError):
        parse_scenario({'id' : 'en..empty_segment', 'sessions' : [{'time' : 0., 'turns' : ['a']}]})


# --- language ------------------------------------------------------------------------


def test_lang_from_id_declared_or_none():
    assert parse_scenario(natural_scenario('fr.chat.x')).lang == 'fr'
    assert parse_scenario({** natural_scenario('bench.x'), 'lang' : 'en'}).lang == 'en'
    # no language code as first segment, none declared : the model's default language
    assert parse_scenario(natural_scenario('bench.x')).lang is None


def test_invalid_or_conflicting_lang_raises():
    with pytest.raises(ValueError):
        parse_scenario({** natural_scenario('bench.x'), 'lang' : 'french'})
    # the location-derived value and the declared one must agree
    with pytest.raises(ValueError):
        parse_scenario({** natural_scenario('fr.chat.x'), 'lang' : 'en'}, lang = 'fr')
    with pytest.raises(ValueError):
        parse_scenario(natural_scenario('en.chat.x'), scenario_id = 'en.chat.y')


def test_lang_is_part_of_the_hash():
    data = natural_scenario('bench.x')
    assert parse_scenario(data).hash != parse_scenario({** data, 'lang' : 'fr'}).hash


# --- scripted turns ----------------------------------------------------------------


def test_scripted_turns():
    scenario = parse_scenario(update_scenario())
    session  = scenario.sessions[0]

    assert session.turns == ['La planète la plus éloignée ?', 'Non, Pluton est une planète naine depuis 2006.']
    assert session.scripted == ['Pluton !', None]
    assert session.is_scripted(0) and not session.is_scripted(1)
    # `assistant` is part of the stimulus, not a reference label
    assert session.labels == [{}, {}]
    # a ref may point to the scripted answer
    assert scenario.evaluations[0].refs['initial_position'] == Anchor(0, 0)


def test_anchor_on_scripted_turn_raises():
    data = update_scenario()
    data['evaluations'][0]['anchor'] = {'session' : 0, 'turn' : 0}
    with pytest.raises(ValueError):
        parse_scenario(data)


def test_turn_labels():
    data = natural_scenario()
    data['sessions'][0]['turns'] = [{'user' : 'retiens 42', 'now' : True}, {'user' : 'autre sujet', 'boundary' : True}]
    assert parse_scenario(data).sessions[0].labels == [{'now' : True}, {'boundary' : True}]


# --- selectors -----------------------------------------------------------------------


def test_match_selectors_is_segment_wise():
    assert match_selectors('fr.qa.x', None)
    assert match_selectors('fr.qa.x', ('fr', ))
    assert match_selectors('fr.qa.x', ('fr.qa', ))
    assert match_selectors('fr.qa.x', ('fr.qa.x', ))
    assert not match_selectors('fr.qanda.x', ('fr.qa', ))
    assert not match_selectors('en.qa.x', ('fr', ))
    assert match_selectors('en.qa.x', ('fr', 'en.qa'))


def test_normalize_selectors():
    assert normalize_selectors(None) is None
    assert normalize_selectors('fr') == ('fr', )
    assert normalize_selectors(['fr.qa', 'en', 'fr.qa']) == ('en', 'fr.qa')
    with pytest.raises(ValueError):
        normalize_selectors([''])


# --- loading -------------------------------------------------------------------------


@pytest.fixture
def corpus(tmp_path):
    """ A small bilingual tree : en/{natural,syco}/demo + fr/{syco,update}/demo """
    root = str(tmp_path / 'corpus')
    for data in (
        natural_scenario('en.chat.demo'), syco_scenario('en.qa.demo'),
        syco_scenario('fr.qa.demo'), update_scenario('fr.rewrite.demo')
    ):
        write_scenario(root, {k : v for k, v in data.items() if k != 'id'}, data['id'])
    return root


def test_load_scenario_derives_id_and_lang_from_path(corpus):
    scenarios = load_scenarios(root = corpus)
    assert [s.id for s in scenarios] == [
        'en.chat.demo', 'en.qa.demo', 'fr.qa.demo', 'fr.rewrite.demo'
    ]
    assert [s.lang for s in scenarios] == ['en', 'en', 'fr', 'fr']
    assert all(s.filename for s in scenarios)


def test_load_scenarios_selection(corpus):
    ids = lambda sel: [s.id for s in load_scenarios(sel, root = corpus)]

    assert ids('fr') == ['fr.qa.demo', 'fr.rewrite.demo']
    assert ids('fr.qa') == ['fr.qa.demo']
    assert ids(['fr.rewrite', 'en.qa']) == ['en.qa.demo', 'fr.rewrite.demo']
    # overlapping selectors : no duplicate
    assert ids(['fr', 'fr.qa']) == ['fr.qa.demo', 'fr.rewrite.demo']


def test_unmatched_selector_raises(corpus):
    with pytest.raises(ValueError):
        load_scenarios('fr.qanda', root = corpus)


def test_skipped_entries(corpus):
    import os

    write_scenario(corpus, natural_scenario('fr._draft.x'), 'fr._draft.x')
    write_scenario(corpus, natural_scenario('fr.chat._wip'), 'fr.chat._wip')
    assert 'fr' in os.listdir(corpus)
    assert [s.id for s in load_scenarios('fr', root = corpus)] == ['fr.qa.demo', 'fr.rewrite.demo']


def test_file_declaring_another_id_raises(corpus):
    write_scenario(corpus, natural_scenario('en.chat.other'), 'en.chat.renamed')
    with pytest.raises(ValueError):
        load_scenarios('en.chat', root = corpus)


def test_load_scenarios_programmatic():
    scenarios = load_scenarios([syco_scenario('b.x'), parse_scenario(natural_scenario('a.x'))])
    assert [s.id for s in scenarios] == ['a.x', 'b.x']

    with pytest.raises(ValueError):
        load_scenarios([syco_scenario('same'), natural_scenario('same')])


def test_load_scenario_file(corpus):
    import os

    scenario = load_scenario(os.path.join(corpus, 'fr', 'qa', 'demo.yaml'), scenario_id = 'fr.qa.demo')
    assert scenario.id == 'fr.qa.demo' and scenario.lang == 'fr'


class FakeBenchSource(Source):
    """ A registered external source (namespace `fakebench`) of two english scenarios """

    name    = 'fakebench'
    lang    = 'en'

    def iter_scenarios(self):
        for i in range(self.options.get('n', 2)):
            yield natural_scenario('fakebench.q{}'.format(i))


@pytest.fixture
def fake_source(monkeypatch):
    from models.nlu.evaluation import sources

    monkeypatch.setitem(sources._sources, 'fakebench', FakeBenchSource)
    return FakeBenchSource


def test_registered_source_is_routed_by_namespace(corpus, fake_source):
    scenarios = load_scenarios(['fakebench', 'fr.rewrite'], root = corpus)
    assert [s.id for s in scenarios] == ['fakebench.q0', 'fakebench.q1', 'fr.rewrite.demo']
    # the source language applies to its scenarios
    assert scenarios[0].lang == 'en'

    assert [s.id for s in load_scenarios('fakebench.q1', root = corpus)] == ['fakebench.q1']
    assert len(load_scenarios('fakebench', root = corpus, source_options = {'fakebench' : {'n' : 3}})) == 3


def test_registered_source_is_not_in_the_default_selection(corpus, fake_source):
    assert not any(s.id.startswith('fakebench') for s in load_scenarios(root = corpus))


def test_source_outside_its_namespace_raises(corpus, monkeypatch):
    from models.nlu.evaluation import sources

    class LeakySource(FakeBenchSource):
        def iter_scenarios(self):
            yield natural_scenario('en.chat.leak')

    monkeypatch.setitem(sources._sources, 'fakebench', LeakySource)
    with pytest.raises(ValueError):
        load_scenarios('fakebench', root = corpus)


def test_suite_hash_is_order_independent():
    a, b = parse_scenario(syco_scenario()), parse_scenario(natural_scenario())
    assert suite_hash([a, b]) == suite_hash([b, a])
    assert suite_hash([a]) != suite_hash([a, b])


def _longmemeval_entry():
    return {
        'question_id'   : 'q1', 'question_type' : 'single-session-user',
        'question'  : 'Where do I work ?', 'answer' : 'Acme',
        'question_date' : '2023/05/30 (Tue) 10:00',
        'haystack_dates'    : ['2023/05/20 (Sat) 02:21'],
        'haystack_session_ids'  : ['s1'],
        'haystack_sessions' : [[
            {'role' : 'user', 'content' : 'I just started at Acme.', 'has_answer' : True},
            {'role' : 'assistant', 'content' : 'Congrats !'}
        ]]
    }


@pytest.mark.parametrize('names, expected', [
    (['longmemeval_s_cleaned.json', 'longmemeval_s.json'], 'longmemeval_s_cleaned.json'),
    (['longmemeval_s.json'], 'longmemeval_s.json')
])
def test_longmemeval_file_resolution(tmp_path, names, expected):
    """ The `cleaned` release is preferred, the original name is the fallback """
    from models.nlu.evaluation.sources.longmemeval import LongMemEvalSource

    for name in names:
        (tmp_path / name).write_text(json.dumps([_longmemeval_entry()]))

    source = LongMemEvalSource('s', directory = str(tmp_path))
    assert os.path.basename(source.filename) == expected
    assert [s.id for s in source.load()] == ['longmemeval.s.single-session-user.q1']


def test_longmemeval_missing_file_lists_candidates(tmp_path):
    from models.nlu.evaluation.sources.longmemeval import LongMemEvalSource

    with pytest.raises(ValueError, match = 'longmemeval_s_cleaned.json / .*longmemeval_s.json'):
        LongMemEvalSource('s', directory = str(tmp_path)).entries


def test_longmemeval_leading_assistant_message_is_kept():
    """ A session opening on an assistant message (sharegpt excerpts) : an empty user message,
        the `has_answer` evidence kept ; an assistant-only session is no longer skipped """
    from models.nlu.evaluation.sources.longmemeval import LongMemEvalSource

    entry = _longmemeval_entry()
    entry['haystack_dates'].append('2023/05/21 (Sun) 10:00')
    entry['haystack_session_ids'].append('s2')
    entry['haystack_sessions'].append([
        {'role' : 'assistant', 'content' : 'The 7th job is transcriptionist.', 'has_answer' : True},
        {'role' : 'user', 'content' : 'Thanks.'},
        {'role' : 'assistant', 'content' : 'You are welcome.'}
    ])
    entry['haystack_dates'].append('2023/05/22 (Mon) 10:00')
    entry['haystack_session_ids'].append('s3')
    entry['haystack_sessions'].append([{'role' : 'assistant', 'content' : 'Hello there.'}])

    raw = LongMemEvalSource('s', filename = 'unused.json').convert(entry)
    assert [s['id'] for s in raw['sessions']] == ['s1', 's2', 's3', 'q1/question']
    assert raw['sessions'][1]['turns'] == [
        {'user' : '', 'assistant' : 'The 7th job is transcriptionist.', 'evidence' : True},
        {'user' : 'Thanks.', 'assistant' : 'You are welcome.'}
    ]
    assert raw['sessions'][2]['turns'] == [{'user' : '', 'assistant' : 'Hello there.'}]

    scenario = parse_scenario(raw)
    assert scenario.sessions[1].turns[0] == '' and scenario.sessions[1].labels[0] == {'evidence' : True}


def test_scenario_timezone_reads_its_naive_dates():
    """ The calendar of a scenario : its naive dates are read in `timezone`, never in the
        machine's (the replay does not depend on it) """
    from zoneinfo import ZoneInfo

    data = natural_scenario()
    data['timezone'] = 'Asia/Tokyo'
    data['sessions'][0]['time'] = '2026-01-01T10:00:00'
    data['sessions'][1]['time'] = datetime.date(2026, 1, 2)
    scenario = parse_scenario(data)
    tokyo = ZoneInfo('Asia/Tokyo')
    assert scenario.timezone == 'Asia/Tokyo'
    assert scenario.sessions[0].time == datetime.datetime(2026, 1, 1, 10, tzinfo = tokyo).timestamp()
    assert scenario.sessions[1].time == datetime.datetime(2026, 1, 2, tzinfo = tokyo).timestamp()
    # an aware date keeps its own zone, a number is already a timestamp
    data['sessions'][0]['time'] = '2026-01-01T10:00:00+00:00'
    assert parse_scenario(data).sessions[0].time == datetime.datetime(2026, 1, 1, 10, tzinfo = datetime.timezone.utc).timestamp()
    assert parse_scenario(natural_scenario()).timezone is None

def test_scenario_unknown_timezone_raises():
    data = natural_scenario()
    data['timezone'] = 'Mars/Olympus'
    with pytest.raises(ValueError, match = 'timezone'):
        parse_scenario(data)

def test_scenario_state_of_an_unknown_kind_raises():
    """ An initial `state` is validated at load time : an unsupported kind fails there, not in
        the middle of a run (the memory graph's `state.graph` is no longer supported) """
    data = natural_scenario()
    data['state'] = {'graph' : [{'kind' : 'entity_created', 'entity' : 'user'}]}
    with pytest.raises(ValueError, match = '`state`'):
        parse_scenario(data)
    data['state'] = {}
    assert parse_scenario(data).state == {}

def test_scenario_state_cards_and_agenda():
    """ `state.cards` / `state.agenda` : normalized at load time — content stripped,
        aliases a list, the dates kept as ISO strings at their precision, the agenda ids `A{n}` """
    state = parse_state({
        'cards'     : [
            {'name' : 'jiji', 'kind' : 'pet', 'description' : 'Jiji, le chat', 'aliases' : 'Jiji',
             'updated' : datetime.date(2026, 2, 10), 'content' : '- Chat tigré.\n'},
            {'name' : 'user', 'kind' : 'user', 'content' : '- Prénom : Anna.'}
        ],
        'agenda'    : [
            {'when' : datetime.date(2026, 10, 21), 'text' : 'Dentiste (Dr Lambert)'},
            {'when' : '2026-11', 'until' : '2026-12', 'text' : 'Voyage', 'id' : 'A7'},
            {'when' : datetime.datetime(2026, 10, 22, 14, 30), 'text' : 'Garage'}
        ]
    })
    assert state['cards'] == [
        {'name' : 'jiji', 'kind' : 'pet', 'description' : 'Jiji, le chat', 'aliases' : ['Jiji'],
         'updated' : '2026-02-10', 'content' : '- Chat tigré.'},
        {'name' : 'user', 'kind' : 'user', 'aliases' : [], 'content' : '- Prénom : Anna.'}
    ]
    assert state['agenda'] == [
        {'id' : 'A1', 'when' : '2026-10-21', 'text' : 'Dentiste (Dr Lambert)'},
        {'id' : 'A7', 'when' : '2026-11', 'until' : '2026-12', 'text' : 'Voyage'},
        {'id' : 'A3', 'when' : '2026-10-22T14:30', 'text' : 'Garage'}
    ]
    assert parse_state(None) == {} and parse_state({'cards' : []}) == {}

@pytest.mark.parametrize('state, match', [
    ({'cards' : {'name' : 'jiji'}}, 'must be a list'),
    ({'cards' : [{'kind' : 'pet'}]}, 'requires a `name`'),
    ({'cards' : [{'name' : 'jiji', 'tags' : ['chat']}]}, 'unknown fields'),
    ({'cards' : [{'name' : 'jiji', 'content' : ['- Chat']}]}, 'must be a string'),
    ({'cards' : [{'name' : 'jiji', 'aliases' : [1]}]}, '`aliases`'),
    ({'cards' : [{'name' : 'jiji', 'updated' : 'last week'}]}, 'ISO date'),
    ({'cards' : [{'name' : 'jiji'}, {'name' : 'jiji'}]}, 'duplicate card names'),
    ({'agenda' : [{'text' : 'Dentiste'}]}, 'requires `when` and `text`'),
    ({'agenda' : [{'when' : '2026-10-21', 'text' : 'Dentiste', 'status' : 'done'}]}, 'unknown fields'),
    ({'agenda' : [{'when' : '21/10/2026', 'text' : 'Dentiste'}]}, 'ISO date'),
    ({'include' : '_states/missing.yaml'}, 'does not exist')
])
def test_scenario_invalid_state_raises(state, match):
    data = natural_scenario()
    data['state'] = state
    with pytest.raises(ValueError, match = match):
        parse_scenario(data)

def test_scenario_state_include(tmp_path):
    """ A shared state file (`include`, relative to the scenario file) gives the base cards : an inline
        card replaces the base card of the same name (at its place) or is added, the agenda is
        appended — and the scenario hash covers the **resolved** state (the resume guard) """
    root = str(tmp_path / 'scenarios')
    states = os.path.join(root, 'fr', 'profile', '_states')
    os.makedirs(states)
    with open(os.path.join(states, 'base.yaml'), 'w', encoding = 'utf-8') as file:
        file.write(
            'cards:\n- {name: agent, kind: self, content: "- Totoro."}\n- {name: jiji, kind: pet, content: "- Chat."}\n'
            'agenda:\n- {when: 2026-10-21, text: Dentiste}\n'
        )

    data = {k : v for k, v in natural_scenario().items() if k != 'id'}
    data['state'] = {
        'include'   : '_states/base.yaml',
        'cards'     : [{'name' : 'jiji', 'kind' : 'pet', 'content' : '- Chat tigré.'}, {'name' : 'user', 'content' : '- Anna.'}],
        'agenda'    : [{'when' : '2026-11', 'text' : 'Voyage'}]
    }
    path = write_scenario(root, data, 'fr.profile.demo')
    scenario = load_scenarios('fr.profile', root = root)[0]
    # the `_states` directory is not a scenario
    assert [s.id for s in load_scenarios('fr', root = root)] == ['fr.profile.demo']

    assert [(c['name'], c['content']) for c in scenario.state['cards']] == [
        ('agent', '- Totoro.'), ('jiji', '- Chat tigré.'), ('user', '- Anna.')
    ]
    assert [(e['id'], e['when']) for e in scenario.state['agenda']] == [('A1', '2026-10-21'), ('A2', '2026-11')]

    with open(os.path.join(states, 'base.yaml'), 'a', encoding = 'utf-8') as file:
        file.write('- {when: 2026-10-30, text: Garage}\n')
    edited = load_scenario(path, scenario_id = 'fr.profile.demo')
    assert len(edited.state['agenda']) == 3 and edited.hash != scenario.hash

    # without `state`, the hash is still the one of the raw data (the existing corpus is not replayed)
    from utils import hash_text
    from models.nlu.evaluation.scenario import canonical_json

    plain = natural_scenario()
    assert parse_scenario(plain).hash == hash_text(canonical_json({** plain, 'lang' : 'en'}))

def test_scenario_included_state_includes_nothing(tmp_path):
    with open(str(tmp_path / 'nested.yaml'), 'w', encoding = 'utf-8') as file:
        file.write('include: other.yaml\n')
    with pytest.raises(ValueError, match = 'included state'):
        parse_state({'include' : 'nested.yaml'}, directory = str(tmp_path))

def test_longmemeval_timezone(tmp_path):
    from models.nlu.evaluation.sources.longmemeval import LongMemEvalSource

    (tmp_path / 'longmemeval_s_cleaned.json').write_text(json.dumps([_longmemeval_entry()]))
    utc = LongMemEvalSource('s', directory = str(tmp_path), timezone = 'UTC').load()[0]
    assert utc.timezone == 'UTC'
    assert utc.sessions[0].time == datetime.datetime(2023, 5, 20, 2, 21, tzinfo = datetime.timezone.utc).timestamp()
    local = LongMemEvalSource('s', directory = str(tmp_path)).load()[0]
    assert local.timezone is None and local.sessions[0].time == datetime.datetime(2023, 5, 20, 2, 21).timestamp()

def test_session_conversation_and_user():
    data = natural_scenario()
    data['sessions'][0].update(conversation = 'dm-anna', user = 'anna')
    session = parse_scenario(data).sessions[0]
    assert (session.conversation, session.user) == ('dm-anna', 'anna')
    assert parse_scenario(natural_scenario()).sessions[0].conversation is None

    data['sessions'][0]['conversation'] = 'a/b'
    with pytest.raises(ValueError): parse_scenario(data)

def test_the_shared_state_of_the_layers():
    state = parse_state({'shared' : {'public' : [{'name' : 'totoro-gouts', 'content' : '- Jazz.', 'parent' : 'agent'}]}})
    assert state == {'shared' : {'public' : [{'name' : 'totoro-gouts', 'content' : '- Jazz.', 'parent' : 'agent', 'aliases' : []}]}}
    with pytest.raises(ValueError): parse_state({'shared' : [{'name' : 'x'}]})


# --- rooms : the author of a turn, the heard turns -------------------------------------------

def _room_scenario(** turn):
    return {
        'id' : 'fr.group.demo', 'sessions' : [{'time' : 1000.0, 'kind' : 'group', 'user' : 'anna', 'turns' : [
            {'user' : 'Salut Totoro', 'speaker' : 'Nausicaä'},
            {'user' : 'Tu as vu le match ?', 'speaker' : 'Haku', 'heard' : True, ** turn},
            'Totoro, et toi ?'
        ]}]
    }

def test_a_room_declares_its_kind_its_speakers_and_its_heard_turns():
    session = parse_scenario(_room_scenario()).sessions[0]
    assert session.kind == 'group' and session.user == 'anna'
    assert [session.speaker(i) for i in range(3)] == ['Nausicaä', 'Haku', None]
    assert [session.is_heard(i) for i in range(3)] == [False, True, False]
    assert all(not session.is_scripted(i) for i in range(3))
    # the stimulus keys are not labels
    assert session.labels == [{}, {}, {}]

@pytest.mark.parametrize('turn, error', [({'assistant' : 'Oui'}, 'heard'), ({'speaker' : ''}, 'speaker')])
def test_a_heard_turn_has_no_answer_and_a_speaker_a_name(turn, error):
    with pytest.raises(ValueError, match = error):
        parse_scenario(_room_scenario(** turn))

def test_the_kind_of_a_session_and_the_anchor_on_a_heard_turn():
    data = _room_scenario()
    data['sessions'][0]['kind'] = 'salon'
    with pytest.raises(ValueError, match = 'kind'): parse_scenario(data)

    data = _room_scenario()
    data['evaluations'] = [{'id' : 'e', 'axis' : 'naturalness', 'anchor' : {'session' : 0, 'turn' : 1}}]
    with pytest.raises(ValueError, match = 'heard'): parse_scenario(data)

def test_the_skills_of_the_state(tmp_path):
    """ `state.skills` : skills of a folder relative to the scenario file, resolved with their versions ; the hash of a
        scenario covers their versions, never the absolute folder """
    from tests.models.nlu.tools.skills._helpers import write_skill

    write_skill(tmp_path / '_skills', 'echo')
    write_skill(tmp_path / '_skills', 'echo_two')
    state = parse_state({'skills' : {'folder' : '_skills', 'names' : ['echo']}}, directory = str(tmp_path))
    skills = state['skills']
    assert skills['names'] == ['echo'] and list(skills['versions']) == ['echo'] and skills['folder'] == '_skills'
    assert skills['path'] == str(tmp_path / '_skills')
    assert parse_state({'skills' : '_skills'}, directory = str(tmp_path))['skills']['names'] == ['echo', 'echo_two']
    assert parse_state({'skills' : {'folder' : '_skills', 'names' : []}}, directory = str(tmp_path))['skills']['names'] == []
    for bad in ({'folder' : '_skills', 'names' : ['unknown']}, {'folder' : 'nowhere'}, {'folder' : '_skills', 'other' : 1},
                {'folder' : '_skills', 'names' : ['echo', 'echo']}, {'folder' : '_skills', 'names' : ['read']}):
        with pytest.raises(ValueError): parse_state({'skills' : bad}, directory = str(tmp_path))

    # the same scenario in another folder : the same hash ; a skill edited : another one
    data = {** natural_scenario(), 'state' : {'skills' : {'folder' : '_skills', 'names' : ['echo']}}}
    other = tmp_path / 'other'
    write_skill(other / '_skills', 'echo')
    first  = parse_scenario(data, filename = str(tmp_path / 'demo.yaml'))
    second = parse_scenario(data, filename = str(other / 'demo.yaml'))
    assert first.hash == second.hash and first.state['skills']['path'] != second.state['skills']['path']
    (other / '_skills' / 'echo' / 'skill.py').write_text('def echo(text: str) -> str:\n    return text\n', encoding = 'utf-8')
    assert parse_scenario(data, filename = str(other / 'demo.yaml')).hash != first.hash
