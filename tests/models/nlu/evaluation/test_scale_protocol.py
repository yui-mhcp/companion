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

""" The scale protocol : the duration estimate (`cost_profile` / `estimate`), the reproducibility of
the generated answers across repetitions, and the LongMemEval selection options (selection file,
stratified `limit`). """

import json

import pytest

from models.nlu.evaluation import (
    RunArtifact, RunGroup, ScenarioRecord, SessionRecord, TurnRecord, parse_scenario,
    cost_profile, estimate, reproducibility
)

from .test_scenario import _longmemeval_entry


def make_artifact(tmp_path, records, name = 'handmade'):
    artifact = RunArtifact.create(str(tmp_path / name), experiment = {'name' : 'x'}, target = {'type' : 'llm'})
    for record in records: artifact.add(record)
    return artifact

def turn(index, query, predicted, *, now, scripted = True, message = None, labels = None, ** surface):
    if message is not None: surface.setdefault('memory', {})['message'] = message
    return TurnRecord(
        index = index, query = query, predicted = predicted, now = now, surface = surface,
        labels = labels or {}, scripted = scripted
    )


##############################
#          Estimate          #
##############################

def test_cost_profile_and_estimate(tmp_path):
    # ingest : 0.1 s + 1 s / kchar ; generate : 0.5 s ; close : 2 s + 0.5 s / kchar
    sessions = [
        SessionRecord(time = 0., turns = [
            turn(0, 'u' * 500, 'a' * 500, now = 0., ingest_latency = 1.1),
            turn(1, 'u' * 1500, 'a' * 1500, now = 1., ingest_latency = 3.1),
        ], close_surface = {'close_latency' : 4.}),
        SessionRecord(time = 10., turns = [
            turn(0, 'q', None, now = 10., scripted = False, latency = 0.5),
        ], close_surface = {'close_latency' : 2.0005})
    ]
    artifact = make_artifact(tmp_path, [ScenarioRecord(scenario_id = 'x.a', scenario_hash = 'h', sessions = sessions)])
    profile  = cost_profile(artifact)
    assert profile['runs'] == ['handmade']
    assert profile['ingest']['a'] == pytest.approx(0.1) and profile['ingest']['b'] == pytest.approx(1.)
    assert profile['generate'] == {'a' : 0.5, 'b' : 0., 'n' : 1, 'mean' : 0.5, 'kchars' : 0.001}
    assert profile['close']['b'] == pytest.approx(0.5) and profile['close']['n'] == 2

    scenario = parse_scenario({
        'id' : 'en.x.b', 'sessions' : [
            {'time' : 0., 'turns' : [{'user' : 'u' * 1000, 'assistant' : 'a' * 1000}, 'question ?']}
        ],
        'evaluations' : []
    })
    result = estimate([scenario], profile, repeats = 2)
    # ingest 0.1 + 2 ; generate ~0.5 ; close 2 + 0.5 x ~2 kchars
    per = result['per_scenario']['en.x.b']
    assert per == pytest.approx(2.1 + 0.5 + 2 + 0.5 * 2.01, abs = 0.01)
    assert result['total'] == pytest.approx(2 * per) and result['n_scripted'] == 1 and result['n_generated'] == 1
    # a group counts as its repetitions, an empty profile costs nothing
    assert cost_profile(RunGroup([artifact, artifact]))['ingest']['n'] == 4
    assert estimate([scenario], cost_profile([]))['total'] == 0.


def _writer_record(scenario_id = 'x.a', * blocks, where = 'close'):
    """ A scripted turn and a session close ; the `cards` memory wrote a unit (`cards_write`) in the
        surface of the turn or of the close (`where`), `blocks` : the codes of its decision (snapshot) """
    surface = {'ingest_latency' : 1.}
    close   = {'close_latency' : 2.}
    write   = {'memory' : {'cards_write' : {'unit' : 'u1', 'operations' : {'write' : 1}}}}
    if where == 'turn':     surface.update(write)
    elif where == 'close':  close.update(write)
    if blocks:
        decision = {'unit' : 'u1', 'rounds' : [{'index' : i, 'code' : code} for i, code in enumerate(blocks)]}
        close.setdefault('memory', {})['cards_snapshot'] = {'journal' : [], 'decisions' : [decision], 'duplicates' : []}
    return ScenarioRecord(scenario_id = scenario_id, scenario_hash = 'h', sessions = [SessionRecord(
        time = 0., turns = [turn(0, 'u', 'a', now = 0., ** surface)], close_surface = close
    )])

def test_cost_profile_knows_whether_the_writer_ran(tmp_path):
    assert cost_profile(make_artifact(tmp_path, [_writer_record(where = 'close')], name = 'a'))['writer'] is True
    assert cost_profile(make_artifact(tmp_path, [_writer_record(where = 'turn')], name = 'b'))['writer'] is True
    assert cost_profile(make_artifact(tmp_path, [_writer_record(where = None)], name = 'c'))['writer'] is False
    # a `cards` memory without writer (`cards_write` : None) is no writer
    record = _writer_record(where = None)
    record.sessions[0].close_surface['memory'] = {'cards_write' : None}
    assert cost_profile(make_artifact(tmp_path, [record], name = 'd'))['writer'] is False
    group = RunGroup([make_artifact(tmp_path, [_writer_record(where = None)], name = 'e'), make_artifact(tmp_path, [_writer_record()], name = 'f')])
    assert cost_profile(group)['writer'] is True and cost_profile([])['writer'] is False

def test_estimate_adds_a_flat_cost_per_unit_without_writer_in_the_profile(tmp_path):
    scenario = parse_scenario({
        'id' : 'en.x.b', 'sessions' : [
            {'time' : 0., 'turns' : [{'user' : 'u', 'assistant' : 'a'}] * 12},
            {'time' : 10., 'turns' : [{'user' : 'u', 'assistant' : 'a'}] * 3}
        ]
    })
    profile = cost_profile(make_artifact(tmp_path, [_writer_record(where = None)], name = 'a'))
    base    = estimate([scenario], profile)
    assert base['n_units'] == 0

    # 12 turns -> 2 units of 10 turns, 3 turns -> 1 unit : 3 units of 5 s
    result = estimate([scenario], profile, unit_cost = 5., repeats = 2)
    assert result['n_units'] == 3
    assert result['total'] == pytest.approx(2 * (base['total'] + 15.))
    assert result['total_flat'] == pytest.approx(2 * (base['total_flat'] + 15.))
    assert result['per_scenario']['en.x.b'] == pytest.approx(base['per_scenario']['en.x.b'] + 15.)
    assert estimate([scenario], profile, unit_cost = 5., unit_turns = 3)['n_units'] == 5

    # the profile measured with the writer : its cost is already in the measured latencies
    with_writer = cost_profile(make_artifact(tmp_path, [_writer_record()], name = 'b'))
    assert estimate([scenario], with_writer, unit_cost = 5.) == estimate([scenario], with_writer)


##############################
#      Reproducibility       #
##############################

def _record(answers, scenario_id = 'en.x.a'):
    """ A scripted turn, then one generated turn per answer of `answers` """
    turns = [turn(0, 'I live in Paris', 'ok', now = 0.)] + [
        turn(i, 'question {} ?'.format(i), answer, now = float(i), scripted = False)
        for i, answer in enumerate(answers, start = 1)
    ]
    return ScenarioRecord(scenario_id = scenario_id, scenario_hash = 'h', sessions = [SessionRecord(time = 0., turns = turns)])

def test_reproducibility_of_the_answers(tmp_path):
    a = make_artifact(tmp_path, [_record(['a1', 'a2', 'a3'])], name = 'g')
    b = make_artifact(tmp_path, [_record(['a1', 'a2bis', 'a3'])], name = 'g__r1')
    report = reproducibility(RunGroup([a, b]))
    # the scripted turn is not compared
    assert report['n_repeats'] == 2 and report['answers'] == {'n' : 3, 'identical' : pytest.approx(2 / 3)}
    assert report['scenarios'][0]['first_divergence'] == 1
    assert report['scenarios'][0]['answers'] == {'n' : 3, 'same' : 2, 'lengths' : [3, 3]}

    same = reproducibility(RunGroup([a, make_artifact(tmp_path, [_record(['a1', 'a2', 'a3'])], name = 'g__r2')]))
    assert same['answers']['identical'] == 1. and same['scenarios'][0]['first_divergence'] is None
    assert reproducibility(RunGroup([a]))['answers'] == {'n' : 0, 'identical' : None}


def test_reproducibility_of_the_programs_of_the_writer(tmp_path):
    """ The blocks of the writer, unit by unit (`cards_snapshot.decisions[*].rounds[*].code`), compared
        by position : a unit is reproduced when all its blocks are """
    a = make_artifact(tmp_path, [_writer_record('x.a', 'plan(...)', '# rien'), _writer_record('x.b', 'write(...)')], name = 'g')
    b = make_artifact(tmp_path, [_writer_record('x.a', 'plan(...)', '# rien'), _writer_record('x.b', 'edit(...)')], name = 'g__r1')
    report = reproducibility(RunGroup([a, b]))
    assert report['programs'] == {'n' : 2, 'identical' : 0.5}
    by_id = {s['scenario_id'] : s for s in report['scenarios']}
    assert by_id['x.a']['programs'] == {'n' : 1, 'same' : 1, 'lengths' : [1, 1]}
    assert by_id['x.b']['programs'] == {'n' : 1, 'same' : 0, 'lengths' : [1, 1]}
    # no generated turn : no answer compared
    assert report['answers'] == {'n' : 0, 'identical' : None}

    # a review more in one repetition : the unit differs ; no snapshot : nothing compared
    c = make_artifact(tmp_path, [_writer_record('x.a', 'plan(...)', '# rien', '# encore')], name = 'h__r1')
    assert reproducibility(RunGroup([a, c]))['programs'] == {'n' : 1, 'identical' : 0.}
    d = make_artifact(tmp_path, [_writer_record('x.a', where = None)], name = 'i')
    e = make_artifact(tmp_path, [_writer_record('x.a', where = None)], name = 'i__r1')
    assert reproducibility(RunGroup([d, e]))['programs'] == {'n' : 0, 'identical' : None}
    assert reproducibility(RunGroup([a]))['programs'] == {'n' : 0, 'identical' : None}


##############################
#     LongMemEval options    #
##############################

def _entries():
    entries = []
    for question_type, n in (('knowledge-update', 3), ('temporal-reasoning', 3), ('single-session-user', 2)):
        for i in range(n):
            entry = _longmemeval_entry()
            entry.update({'question_id' : '{}_{}'.format(question_type[:2], i), 'question_type' : question_type})
            entries.append(entry)
    return entries

def test_longmemeval_selection_file_and_stratified_limit(tmp_path):
    from models.nlu.evaluation.sources.longmemeval import LongMemEvalSource

    (tmp_path / 'longmemeval_oracle.json').write_text(json.dumps(_entries()))
    (tmp_path / 'selection.yaml').write_text('variant: oracle\nids:\n- "kn_1"\n- "te_2"\n')

    source = LongMemEvalSource('oracle', directory = str(tmp_path), ids = str(tmp_path / 'selection.yaml'))
    assert [s.id for s in source.load()] == [
        'longmemeval.oracle.knowledge-update.kn_1', 'longmemeval.oracle.temporal-reasoning.te_2'
    ]

    stratified = LongMemEvalSource('oracle', directory = str(tmp_path), limit = {'knowledge-update' : 2, 'temporal-reasoning' : 1})
    ids = [s.id.rsplit('.', 1)[1] for s in stratified.load()]
    assert ids == ['kn_0', 'kn_1', 'te_0']

    seeded = lambda seed: [s.id for s in LongMemEvalSource(
        'oracle', directory = str(tmp_path), limit = {'knowledge-update' : 2}, seed = seed
    ).load()]
    assert seeded(0) == seeded(0) and len(seeded(0)) == 2

    with pytest.raises(ValueError, match = 'not found'):
        LongMemEvalSource('oracle', directory = str(tmp_path), ids = str(tmp_path / 'missing.yaml'))
