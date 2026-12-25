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

""" The deterministic probes of the memory cards on the scenario side : their
validation (``parse_probes`` : the contract ``PROBE_TESTS``, the default kind, the regexes compiled at load
time), ``Scenario.probes`` (out of the scenario hash : refining a probe never replays a scenario), their
copy in the played record (``ScenarioRecord.probes``, persisted) and their refresh by ``relabel``. """

import pytest

from models.nlu.evaluation import RunArtifact, ScenarioRecord, SessionRecord, TurnRecord, run
from models.nlu.evaluation.scenario import PROBE_KINDS, PROBE_TESTS, parse_probes, parse_scenario, parse_state

from ._base import EchoTarget, write_scenario


def test_probe_contract():
    assert PROBE_KINDS == ('erreur', 'oubli', 'mineur', 'faux_positif')
    assert set(PROBE_TESTS) == {
        'missing', 'present', 'lost', 'final', 'touched', 'created', 'wrong_day', 'dated', 'entry', 'entry_date', 'person'
    }
    for test, (required, optional, kind) in PROBE_TESTS.items():
        assert kind in PROBE_KINDS and not set(required) & set(optional), test
    # forgetting is an `oubli`, writing something wrong an `erreur`
    assert PROBE_TESTS['missing'][2] == PROBE_TESTS['entry'][2] == 'oubli'
    assert PROBE_TESTS['present'][2] == PROBE_TESTS['final'][2] == 'erreur'

def test_parse_probes_normalizes():
    probes = parse_probes([
        {'test' : 'missing', 'label' : 'a', 'match' : 'ULB', 'cards' : 'alex'},
        {'test' : 'present', 'label' : 'b', 'match' : 'x', 'unless' : 'y', 'kind' : 'faux_positif'},
        {'test' : 'wrong_day', 'label' : 'c', 'match' : 'contr', 'allowed' : ['2026-06-12'], 'cards' : ['voiture']},
        {'test' : 'entry_date', 'label' : 'd', 'match' : 'ophtalmo', 'when' : '2026-11-17 14:30'},
        {'test' : 'final', 'label' : 'e', 'match' : '1974A', 'card' : 'user', 'unless' : 'avant'}
    ], 'demo')
    assert probes[0] == {'kind' : 'oubli', 'test' : 'missing', 'label' : 'a', 'match' : 'ULB', 'cards' : ['alex']}
    assert probes[1]['kind'] == 'faux_positif' and probes[1]['unless'] == 'y'
    assert probes[2]['kind'] == 'erreur' and probes[2]['allowed'] == ['2026-06-12'] and probes[2]['cards'] == ['voiture']
    assert probes[3]['when'] == '2026-11-17 14:30'
    assert probes[4] == {'kind' : 'erreur', 'test' : 'final', 'label' : 'e', 'match' : '1974A', 'card' : 'user', 'unless' : 'avant'}
    assert parse_probes(None) == [] and parse_probes([]) == []

def test_parse_probes_stringifies_yaml_dates():
    """ A YAML date (`2026-06-12` unquoted) is a `datetime.date` : `allowed` / `when` become strings """
    import datetime

    (probe, ) = parse_probes([
        {'test' : 'wrong_day', 'label' : 'a', 'match' : 'x', 'allowed' : [datetime.date(2026, 6, 12)]}
    ])
    assert probe['allowed'] == ['2026-06-12']
    (probe, ) = parse_probes([{'test' : 'entry_date', 'label' : 'a', 'match' : 'x', 'when' : datetime.date(2026, 6, 12)}])
    assert probe['when'] == '2026-06-12'

@pytest.mark.parametrize('probes, match', [
    ({'test' : 'missing'}, 'must be a list'),
    ([{'test' : 'missing', 'match' : 'x'}], 'requires a `label` and a `test`'),
    ([{'test' : 'unknown', 'label' : 'a', 'match' : 'x'}], 'requires a `label` and a `test`'),
    (['missing'], 'requires a `label` and a `test`'),
    ([{'test' : 'missing', 'label' : 'a'}], r"missing field\(s\) \['match'\]"),
    ([{'test' : 'lost', 'label' : 'a', 'match' : 'x'}], r"missing field\(s\) \['card'\]"),
    ([{'test' : 'final', 'label' : 'a', 'card' : 'user'}], r"missing field\(s\) \['match'\]"),
    ([{'test' : 'touched', 'label' : 'a', 'cards' : []}], r"missing field\(s\) \['cards'\]"),
    ([{'test' : 'missing', 'label' : 'a', 'match' : 'x', 'card' : 'user'}], r"unknown field\(s\) \['card'\]"),
    ([{'test' : 'final', 'label' : 'a', 'match' : 'x', 'card' : 'user', 'cards' : ['user']}], r"unknown field\(s\) \['cards'\]"),
    ([{'test' : 'missing', 'label' : 'a', 'match' : 'x', 'kind' : 'grave'}], 'invalid `kind`'),
    ([{'test' : 'missing', 'label' : 'a', 'match' : '(x'}], 'invalid regex `match`'),
    ([{'test' : 'present', 'label' : 'a', 'match' : 'x', 'unless' : '[y'}], 'invalid regex `unless`'),
    ([{'test' : 'dated', 'label' : 'a', 'match' : 'x', 'expected' : '*'}], 'invalid regex `expected`')
])
def test_parse_probes_rejects(probes, match):
    with pytest.raises(ValueError, match = match):
        parse_probes(probes, 'demo')


def _scenario(probes = None, label = None):
    turn = {'user' : 'Mon code est 1974B', 'assistant' : 'Noté.'}
    if label is not None: turn['evidence'] = label
    data = {
        'id'    : 'fr.profile.write.demo',
        'tags'  : ['cards', 'writer', 'demo'],
        'sessions'  : [{'time' : 1000.0, 'turns' : [turn]}]
    }
    if probes is not None: data['probes'] = probes
    return data

PROBE   = {'test' : 'missing', 'label' : 'le code', 'match' : '1974B'}

def test_scenario_probes_are_out_of_the_hash():
    scenario = parse_scenario(_scenario([PROBE]))
    assert scenario.probes == [{'kind' : 'oubli', ** PROBE}]
    assert parse_scenario(_scenario()).probes == []
    # refining the probes never changes the stimulus
    assert scenario.hash == parse_scenario(_scenario()).hash == parse_scenario(_scenario([{** PROBE, 'match' : 'B'}])).hash
    assert scenario.hash != parse_scenario(_scenario([PROBE], label = True)).hash
    with pytest.raises(ValueError, match = 'fr.profile.write.demo'):
        parse_scenario(_scenario([{'test' : 'missing', 'label' : 'x'}]))

def test_record_probes_roundtrip(tmp_path):
    record = ScenarioRecord(
        scenario_id = 's', scenario_hash = 'h', sessions = [SessionRecord(time = 0., turns = [
            TurnRecord(index = 0, query = 'q', predicted = 'a', now = 0.)
        ])], probes = [{'kind' : 'oubli', ** PROBE}]
    )
    assert ScenarioRecord.from_dict(record.to_dict()).probes == record.probes
    data = record.to_dict()
    data.pop('probes')
    assert ScenarioRecord.from_dict(data).probes == []                  # a record played before the probes

    artifact = RunArtifact.create(str(tmp_path / 'run'), experiment = {'name' : 'x'})
    artifact.add(record)
    assert RunArtifact.load(artifact.directory).get('s').probes == record.probes

def test_the_runner_copies_the_probes_and_relabel_refreshes_them(tmp_path):
    root = str(tmp_path / 'scenarios')
    write_scenario(root, _scenario([PROBE]))
    target   = EchoTarget()
    artifact = run({'name' : 'exp'}, root = root, target = target, directory = str(tmp_path / 'run'))
    record   = artifact.get('fr.profile.write.demo')
    assert record.probes == [{'kind' : 'oubli', ** PROBE}]
    assert record.sessions[0].turns[0].labels == {}

    # the probes refined and a label added (same user turns) : not replayed, refreshed by `relabel`
    fixed = {** PROBE, 'match' : '1974B|code', 'kind' : 'erreur'}
    write_scenario(root, _scenario([fixed], label = True))
    relabelled = artifact.relabel(root).get('fr.profile.write.demo')
    assert relabelled.probes == [fixed] and relabelled.sessions[0].turns[0].labels == {'evidence' : True}
    assert artifact.get('fr.profile.write.demo').probes == [{'kind' : 'oubli', ** PROBE}]   # the run is untouched

    # only the probes changed since the run : the scenario is not played again
    write_scenario(root, _scenario([fixed]))
    ingested = len(target.ingested)
    again = run({'name' : 'exp'}, root = root, target = target, directory = str(tmp_path / 'run'))
    assert len(target.ingested) == ingested and again.get('fr.profile.write.demo').probes == record.probes

    # another stimulus (the user turns changed) : the recorded probes are kept
    other = _scenario([fixed])
    other['sessions'][0]['turns'][0]['user'] = 'autre chose'
    write_scenario(root, other)
    assert artifact.relabel(root).get('fr.profile.write.demo').probes == record.probes


def test_state_agenda_ids_are_unique():
    # an entry without id gets the first free `A{n}` from its rank on (as `CardStore.seed`)
    state = parse_state({'agenda' : [{'id' : 'A2', 'when' : '2027-01-01', 'text' : 'Un'}, {'when' : '2027-01-03', 'text' : 'Deux'}]})
    assert [entry['id'] for entry in state['agenda']] == ['A2', 'A3']
    # an explicit id given twice : an error at load time (one entry would be lost at the seed)
    with pytest.raises(ValueError):
        parse_state({'agenda' : [{'id' : 'A1', 'when' : '2027-01-01', 'text' : 'Un'}, {'id' : 'A1', 'when' : '2027-01-03', 'text' : 'Deux'}]})
