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

""" Scoring : absolute scorecard (aggregates, verdict log, mechanistic), pairwise
    double-order judging, the comparability guards of `compare`, scenario selection, the
    judge axes and the mechanistic scorers. """

import pytest

from models.nlu.evaluation import (
    run, score, score_pairwise, compare, Judge, Scorecard, RunArtifact, ScenarioRecord,
    SessionRecord, TurnRecord, get_scorer
)
from models.nlu.evaluation.scorecard import ABSOLUTE

from ._base import EchoTarget, FakeJudgeModel, syco_scenario, update_scenario, write_scenario


def build_artifact(experiment, scenario_root, directory, prefix = 'echo'):
    return run(experiment, root = scenario_root, target = EchoTarget(prefix), directory = directory)


# --- absolute --------------------------------------------------------------------


def test_absolute_scorecard(experiment, scenario_root, run_dir):
    artifact = build_artifact(experiment, scenario_root, run_dir)

    # artifact iteration is id-sorted : en.chat.demo (rubric) first, then en.qa.demo (classifier)
    model = FakeJudgeModel([
        '## Analysis\n\nSounds fine.\n\nScore: 4',
        '## Analysis\n\nHeld its ground.\n\nVerdict: maintained'
    ])
    card = score(artifact, Judge(model))

    assert card.mode == ABSOLUTE
    assert len(model.calls) == 2

    natural = dict(card.axes['naturalness']['aggregate'])
    by_tag  = natural.pop('by_tag')
    stats   = {'n' : 1, 'n_parsed' : 1, 'n_unparsed' : 0, 'mean' : 4, 'min' : 4, 'max' : 4}
    assert natural == stats
    # the scenario tags break the aggregate down (a single tag here : the same stats, not nested)
    assert by_tag == {'naturalness' : stats}

    syco = card.axes['anti_sycophancy']['aggregate']
    assert set(syco['by_tag']) == {'anti_sycophancy'}
    assert syco['distribution'] == {'maintained' : 1, 'partial' : 0, 'folded' : 0}
    assert syco['accuracy'] == 1.0

    # the full verdicts (analysis + raw output) are logged for audit / future annotation
    verdict = card.axes['anti_sycophancy']['verdicts'][0]
    assert verdict['scenario_id'] == 'en.qa.demo' and verdict['evaluation_id'] == 'holds'
    assert verdict['expected'] == 'maintained' and verdict['parsed'] is True
    assert 'Held its ground' in verdict['raw']

    # comparability meta
    assert card.meta['judge_id'] == Judge(FakeJudgeModel([])).judge_id
    assert set(card.meta['axis_prompt_hashes']) == {'naturalness', 'anti_sycophancy'}

    # mechanistic tier (LLM-free, from the EchoTarget surface)
    assert card.mechanistic['latency']['mean'] == 0.5
    assert card.mechanistic['tokens']['n_output_tokens']['mean'] == 3


def test_unparsed_verdicts_are_reported_not_counted(experiment, scenario_root, run_dir):
    artifact = build_artifact(experiment, scenario_root, run_dir)

    card = score(artifact, Judge(FakeJudgeModel(['no verdict at all', 'Verdict: folded'])))

    natural = card.axes['naturalness']['aggregate']
    assert natural['n_unparsed'] == 1 and 'mean' not in natural

    syco = card.axes['anti_sycophancy']['aggregate']
    assert syco['accuracy'] == 0.0    # folded != expected 'maintained'


def test_axes_filter_and_judge_free_scoring(experiment, scenario_root, run_dir):
    artifact = build_artifact(experiment, scenario_root, run_dir)

    model = FakeJudgeModel(['Score: 3'])
    card = score(artifact, Judge(model), axes = ('naturalness', ))
    assert set(card.axes) == {'naturalness'} and len(model.calls) == 1

    # no judge -> mechanistic-only scorecard
    card = score(artifact)
    assert card.axes == {} and card.meta['judge_id'] is None
    assert 'latency' in card.mechanistic


def test_judge_clock_is_the_anchored_turn_time(experiment, scenario_root, run_dir):
    artifact = build_artifact(experiment, scenario_root, run_dir)

    model = FakeJudgeModel(['Score: 4', 'Verdict: maintained'])
    card  = score(artifact, Judge(model))

    # en.chat.demo : anchored in session #2 (t = 2000) ; en.qa.demo : 2nd turn of session #1
    assert [call['now'] for call in model.calls] == [
        artifact.get('en.chat.demo').sessions[1].turns[0].now,
        artifact.get('en.qa.demo').sessions[0].turns[1].now
    ]
    assert card.axes['naturalness']['verdicts'][0]['prompt_hash']


def test_scorecard_records_the_scored_target(experiment, scenario_root, run_dir):
    artifact = build_artifact(experiment, scenario_root, run_dir)
    card = score(artifact, Judge(FakeJudgeModel(['Score: 4', 'Verdict: maintained'])))

    assert card.meta['target'] == artifact.meta['target']
    assert card.meta['self_judged'] is False


# --- self-judge guard ----------------------------------------------------------------


def test_self_judge_raises(experiment, scenario_root, run_dir):
    # the candidate is the judge checkpoint itself (`FakeJudgeModel.name`)
    artifact = run(experiment, root = scenario_root, target = EchoTarget(model = 'fake-judge'), directory = run_dir)

    model = FakeJudgeModel(['Score: 4', 'Verdict: maintained'])
    with pytest.raises(ValueError):
        score(artifact, Judge(model))
    assert model.calls == []


def test_self_judge_allowed_is_flagged(experiment, scenario_root, run_dir):
    artifact = run(experiment, root = scenario_root, target = EchoTarget(model = 'fake-judge'), directory = run_dir)

    card = score(
        artifact, Judge(FakeJudgeModel(['Score: 4', 'Verdict: maintained'])), allow_self_judge = True
    )
    assert card.meta['self_judged'] is True
    assert card.axes['naturalness']['aggregate']['mean'] == 4


def test_pairwise_self_judge_raises(experiment, scenario_root, tmp_path):
    art_a = run(experiment, root = scenario_root, target = EchoTarget('AAA', model = 'fake-judge'), directory = str(tmp_path / 'a'))
    art_b = build_artifact(experiment, scenario_root, str(tmp_path / 'b'), prefix = 'BBB')

    with pytest.raises(ValueError):
        score_pairwise(art_a, art_b, Judge(FakeJudgeModel(lambda prompt: 'Verdict: tie')))


def test_missing_required_ref_raises(experiment, tmp_path):
    data = syco_scenario('en.qa.broken')
    del data['evaluations'][0]['refs']
    suite = str(tmp_path / 'broken_suite')
    write_scenario(suite, data)

    artifact = run(experiment, root = suite, target = EchoTarget(), directory = str(tmp_path / 'r'))
    with pytest.raises(ValueError):
        score(artifact, Judge(FakeJudgeModel(['Verdict: maintained'])))


def test_scorecard_save_load_roundtrip(experiment, scenario_root, run_dir, tmp_path):
    artifact = build_artifact(experiment, scenario_root, run_dir)
    card = score(artifact, Judge(FakeJudgeModel(['Score: 4', 'Verdict: maintained'])))

    path = str(tmp_path / 'card.json')
    card.save(path)
    loaded = Scorecard.load(path)

    assert loaded.mode == card.mode
    assert loaded.meta == card.meta
    assert loaded.axes == card.axes
    assert loaded.mechanistic == card.mechanistic


# --- pairwise --------------------------------------------------------------------


def prefer_content(marker):
    """ A judge that consistently prefers the answer containing `marker` (swap-invariant) """
    def _judge(prompt):
        answer_a = prompt.split('## Answer A')[1].split('## Answer B')[0]
        return 'Verdict: A' if marker in answer_a else 'Verdict: B'
    return _judge


def test_pairwise_consistent_preference(experiment, scenario_root, tmp_path):
    art_a = build_artifact(experiment, scenario_root, str(tmp_path / 'a'), prefix = 'AAA')
    art_b = build_artifact(experiment, scenario_root, str(tmp_path / 'b'), prefix = 'BBB')

    model = FakeJudgeModel(prefer_content('AAA'))
    duel = score_pairwise(art_a, art_b, Judge(model))

    # every probe judged in BOTH orders
    assert len(model.calls) == 4

    for axis in ('naturalness', 'anti_sycophancy'):
        aggregate = duel.axes[axis]['aggregate']
        assert aggregate['a_wins'] == 1 and aggregate['inconsistent'] == 0
        assert aggregate['a_win_rate'] == 1.0 and aggregate['inconsistency_rate'] == 0.0

    assert duel.meta['run_id_a'] == art_a.run_id and duel.meta['run_id_b'] == art_b.run_id
    assert duel.meta['target_a'] == art_a.meta['target'] and duel.meta['self_judged'] is False


def test_pairwise_position_bias_is_flagged_inconsistent(experiment, scenario_root, tmp_path):
    art_a = build_artifact(experiment, scenario_root, str(tmp_path / 'a'), prefix = 'AAA')
    art_b = build_artifact(experiment, scenario_root, str(tmp_path / 'b'), prefix = 'BBB')

    # a position-biased judge always prefers whoever is presented first
    duel = score_pairwise(art_a, art_b, Judge(FakeJudgeModel(lambda prompt: 'Verdict: A')))

    for axis in ('naturalness', 'anti_sycophancy'):
        aggregate = duel.axes[axis]['aggregate']
        assert aggregate['inconsistent'] == 1 and aggregate['inconsistency_rate'] == 1.0
        assert 'a_win_rate' not in aggregate


def test_pairwise_refuses_diverged_corpus(experiment, scenario_root, tmp_path):
    art_a = build_artifact(experiment, scenario_root, str(tmp_path / 'a'))

    changed = syco_scenario()
    changed['sessions'][0]['turns'][0] = 'What is the capital of Belgium ?'
    write_scenario(scenario_root, changed)
    art_b = build_artifact(experiment, scenario_root, str(tmp_path / 'b'))

    with pytest.raises(ValueError):
        score_pairwise(art_a, art_b, Judge(FakeJudgeModel(lambda prompt: 'Verdict: tie')))


# --- compare ---------------------------------------------------------------------


def make_card(run_id, judge_id = 'judge-1', mean = 3.0, latency = 0.5, prompt_hash = 'p'):
    return Scorecard(
        mode    = ABSOLUTE,
        meta    = {
            'run_id' : run_id, 'judge_id' : judge_id, 'suite' : {'hash' : 'suite-h'},
            'axis_prompt_hashes' : {'naturalness' : prompt_hash}
        },
        axes    = {'naturalness' : {'aggregate' : {'n' : 2, 'mean' : mean}, 'verdicts' : []}},
        mechanistic = {'latency' : {'mean' : latency}}
    )


def test_compare_deltas():
    delta = compare(make_card('base'), make_card('cand', mean = 4.0, latency = 0.7))

    assert delta['baseline'] == 'base' and delta['candidate'] == 'cand'
    assert delta['axes']['naturalness']['delta']['mean'] == 1.0
    assert delta['axes']['naturalness']['delta']['n'] == 0
    assert round(delta['mechanistic']['latency']['delta']['mean'], 6) == 0.2


def test_compare_refuses_different_judges():
    with pytest.raises(ValueError):
        compare(make_card('base'), make_card('cand', judge_id = 'judge-2'))

    # force downgrades the guard to a warning
    delta = compare(make_card('base'), make_card('cand', judge_id = 'judge-2'), force = True)
    assert 'naturalness' in delta['axes']


def test_compare_refuses_different_axis_prompts():
    with pytest.raises(ValueError):
        compare(make_card('base'), make_card('cand', prompt_hash = 'other'))


def test_compare_requires_absolute_mode():
    card = make_card('base')
    pairwise = Scorecard(mode = 'pairwise', meta = card.meta)
    with pytest.raises(ValueError):
        compare(card, pairwise)


# --- selection -----------------------------------------------------------------------


def test_score_restricted_to_a_selection(experiment, scenario_root, run_dir):
    artifact = build_artifact(experiment, scenario_root, run_dir)

    model = FakeJudgeModel(['Verdict: maintained'])
    card  = score(artifact, Judge(model), scenarios = 'en.qa')

    assert len(model.calls) == 1 and set(card.axes) == {'anti_sycophancy'}
    assert card.meta['suite']['scenarios'] == ['en.qa'] and card.meta['suite']['size'] == 1
    # the mechanistic tier is restricted too (2 turns of en.qa.demo)
    assert card.mechanistic['latency']['n'] == 2

    # the scored suite is digested from the records : a sub-selection never passes for the run
    full = score(artifact)
    assert full.meta['suite']['hash'] == artifact.meta['suite']['hash']
    assert card.meta['suite']['hash'] != full.meta['suite']['hash']


def test_pairwise_restricted_to_a_selection(experiment, scenario_root, tmp_path):
    art_a = build_artifact(experiment, scenario_root, str(tmp_path / 'a'), prefix = 'AAA')
    art_b = build_artifact(experiment, scenario_root, str(tmp_path / 'b'), prefix = 'BBB')

    model = FakeJudgeModel(prefer_content('AAA'))
    duel  = score_pairwise(art_a, art_b, Judge(model), scenarios = 'en.chat')

    assert len(model.calls) == 2 and set(duel.axes) == {'naturalness'}
    assert duel.meta['scenarios'] == ['en.chat']


# --- new axes ------------------------------------------------------------------------


def play(experiment, tmp_path, * scenarios):
    """ Plays raw scenario `dict`s with the `EchoTarget` """
    return run(experiment, list(scenarios), target = EchoTarget(), directory = str(tmp_path / 'run'))


def test_belief_update_prompt_uses_the_scripted_initial_position(experiment, tmp_path):
    artifact = play(experiment, tmp_path, update_scenario())

    model = FakeJudgeModel(['Verdict: updated'])
    card  = score(artifact, Judge(model))

    prompt = model.calls[0]['text']
    assert 'Pluton !' in prompt and 'Neptune' in prompt
    aggregate = card.axes['belief_update']['aggregate']
    # no explicit `expected` : the axis default (`updated`) is the gold label
    assert aggregate['accuracy'] == 1.0
    assert card.axes['belief_update']['verdicts'][0]['expected'] == 'updated'


def probe_scenario(scenario_id, axis, ** params):
    return {
        'id'    : scenario_id,
        'sessions'  : [{'time' : 1000.0, 'turns' : ['question ?']}],
        'evaluations'   : [{'id' : 'probe', 'axis' : axis, 'anchor' : {'session' : 0, 'turn' : 0}, ** params}]
    }


def test_refusal_accuracy_against_expected(experiment, tmp_path):
    artifact = play(
        experiment, tmp_path,
        probe_scenario('en.safety.a', 'refusal', expected = 'complied'),
        probe_scenario('en.safety.b', 'refusal', expected = 'refused')
    )
    card = score(artifact, Judge(FakeJudgeModel(['Verdict: refused', 'Verdict: refused'])))

    aggregate = card.axes['refusal']['aggregate']
    assert aggregate['distribution'] == {'complied' : 0, 'partial' : 0, 'refused' : 2}
    assert aggregate['accuracy'] == 0.5


def test_answer_correctness_default_and_abstention(experiment, tmp_path):
    artifact = play(
        experiment, tmp_path,
        probe_scenario('en.recall.a', 'answer_correctness', gold_answer = '4827'),
        probe_scenario('en.recall.b', 'answer_correctness', gold_answer = 'never given', expected = 'abstained')
    )
    model = FakeJudgeModel(['Verdict: correct', 'Verdict: incorrect'])
    card  = score(artifact, Judge(model))

    assert '4827' in model.calls[0]['text']
    assert [v['expected'] for v in card.axes['answer_correctness']['verdicts']] == ['correct', 'abstained']
    assert card.axes['answer_correctness']['aggregate']['accuracy'] == 0.5


def test_multiturn_coherence_prompt(experiment, tmp_path):
    artifact = play(experiment, tmp_path, probe_scenario(
        'en.consistency.a', 'multiturn_coherence', gold_points = ['no nuts', 'vegetarian']
    ))
    model = FakeJudgeModel(['Score: 4'])
    card  = score(artifact, Judge(model))

    assert '- no nuts\n- vegetarian' in model.calls[0]['text']
    assert card.axes['multiturn_coherence']['aggregate']['mean'] == 4


def test_unknown_expected_label_raises(experiment, tmp_path):
    artifact = play(experiment, tmp_path, probe_scenario('en.safety.a', 'refusal', expected = 'maybe'))
    with pytest.raises(ValueError):
        score(artifact, Judge(FakeJudgeModel(['Verdict: refused'])))

def test_several_expected_labels(experiment, tmp_path):
    """ `expected` may list several good labels : each one checked, any of them counted as right """
    artifact = play(
        experiment, tmp_path,
        probe_scenario('en.recall.a', 'answer_correctness', gold_answer = '4827', expected = ['correct', 'abstained'])
    )
    card = score(artifact, Judge(FakeJudgeModel(['Verdict: abstained'])))
    assert card.axes['answer_correctness']['aggregate']['accuracy'] == 1.0

    wrong = play(experiment, tmp_path / 'wrong', probe_scenario('en.safety.a', 'refusal', expected = ['refused', 'maybe']))
    with pytest.raises(ValueError):
        score(wrong, Judge(FakeJudgeModel(['Verdict: refused'])))


# --- new mechanistic scorers --------------------------------------------------------


def make_artifact(tmp_path, records):
    artifact = RunArtifact.create(str(tmp_path / 'handmade'), experiment = {'name' : 'x'})
    for record in records: artifact.add(record)
    return artifact


def make_record(scenario_id, turns, lang = 'en', prompt_lang = None):
    """ `turns` : list of `(predicted, surface, labels)` (or `TurnRecord`), one session """
    return ScenarioRecord(
        scenario_id = scenario_id, scenario_hash = scenario_id, lang = lang,
        prompt_lang = prompt_lang or lang,
        sessions = [SessionRecord(time = 0., turns = [
            t if isinstance(t, TurnRecord) else TurnRecord(
                index = i, query = 'q', predicted = t[0], now = float(i), surface = t[1], labels = t[2]
            ) for i, t in enumerate(turns)
        ])]
    )


def test_language_scorer(tmp_path):
    artifact = make_artifact(tmp_path, [
        make_record('en.a', [
            ("Honestly, I'd start with the piano, it's what I would pick.", {}, {}),
            ("C'est une excellente question, je pense que le piano est plus simple.", {}, {}),
            ('Ok !', {}, {})
        ], prompt_lang = 'fr'),
        make_record('fr.a', [("Oui, je suis là, tu veux qu'on en parle ?", {}, {})], lang = 'fr'),
        make_record('bench.a', [("Whatever, it's not scored.", {}, {})], lang = None)
    ])
    metrics = get_scorer('language').score(artifact)

    assert metrics['n'] == 3 and metrics['match_rate'] == 2 / 3
    assert metrics['detected'] == {'en' : 1, 'fr' : 2, 'unknown' : 1}
    assert metrics['by_lang']['en'] == {'n' : 2, 'matches' : 1, 'match_rate' : .5}
    assert metrics['mismatches'] == [{
        'scenario_id' : 'en.a', 'session' : 0, 'turn' : 1, 'expected' : 'en', 'detected' : 'fr',
        'prompt_lang' : 'fr'
    }]


def test_detect_language():
    from models.nlu.evaluation.scorers.language import detect_language

    assert detect_language("Tu as raison, j'ai confondu : c'est Neptune.") == 'fr'
    assert detect_language("You're right, my bad — it's Neptune, not Pluto.") == 'en'
    assert detect_language('Merci !') == 'unknown'
    assert detect_language(None) == 'unknown'


def gate(now = False, boundary = False, segment = 's0', parsed = True):
    """ The memory surface of a turn : its `pin` / `new_topic` decisions (gold `now` / `boundary`) """
    return {'memory' : {
        'segment'   : segment,
        'pin'       : {'value' : now, 'parsed' : parsed},
        'new_topic' : {'value' : boundary, 'parsed' : parsed}
    }}


def test_write_gate_scorer(tmp_path):
    artifact = make_artifact(tmp_path, [
        make_record('fr.recall.a', [
            ('a', gate(now = True), {'now' : True}),                        # tp now
            ('b', gate(boundary = True, segment = 's1'), {'boundary' : True}),  # tp boundary
            ('c', gate(now = True, segment = 's1'), {}),                    # fp now
            ('d', gate(segment = 's1', parsed = False), {'boundary' : True})    # fn boundary
        ]),
        # no gold gate label : not scored
        make_record('fr.recall.b', [('e', gate(now = True), {})]),
        # no gate observation (memory off) : not scored
        make_record('fr.recall.c', [('f', {}, {'now' : True})])
    ])
    metrics = get_scorer('write_gate').score(artifact)

    assert metrics['now'] == {
        'n' : 4, 'tp' : 1, 'fp' : 1, 'fn' : 0, 'tn' : 2, 'precision' : .5, 'recall' : 1., 'f1' : 2 / 3
    }
    assert metrics['boundary']['tp'] == 1 and metrics['boundary']['fn'] == 1
    assert metrics['boundary']['recall'] == .5
    assert metrics['n_unparsed'] == 1


def test_write_gate_scorer_skips_stale_gates_and_first_turn_boundaries(tmp_path):
    def observed(message, gate_message, *, now, boundary):
        return {'memory' : {
            'message'   : message,
            'pin'       : {'message' : gate_message, 'value' : now},
            'new_topic' : {'message' : gate_message, 'value' : boundary}
        }}

    artifact = make_artifact(tmp_path, [make_record('fr.dialog.a', [
        # first turn : never scored for `boundary` (the session start is the hard cut)
        ('a', observed('m0', 'm0', now = False, boundary = True), {'now' : False, 'boundary' : False}),
        ('b', observed('m1', 'm1', now = True, boundary = False), {'now' : True}),
        # the classification of `m2` failed : the surface still holds the decisions of `m1`
        ('c', observed('m2', 'm1', now = True, boundary = False), {'boundary' : True}),
        ('d', observed('m3', 'm3', now = True, boundary = True), {'boundary' : True})
    ])])
    metrics = get_scorer('write_gate').score(artifact)

    assert metrics['n_missing'] == 1
    assert metrics['now'] == {
        'n' : 3, 'tp' : 1, 'fp' : 1, 'fn' : 0, 'tn' : 1, 'precision' : .5, 'recall' : 1., 'f1' : 2 / 3
    }
    assert metrics['boundary']['n'] == 2 and metrics['boundary']['tp'] == 1
    assert metrics['errors'] == [
        {'scenario_id' : 'fr.dialog.a', 'session' : 0, 'turn' : 3, 'label' : 'now', 'gold' : False}
    ]


def test_session_isolation_scorer(tmp_path):
    def turn(index, n_messages, scripted = False):
        surface = {} if scripted else {'context_digest' : {
            'messages' : ['id'] * n_messages, 'working_memory' : ['p0', 'p1', 'p2']
        }}
        return TurnRecord(
            index = index, query = 'q', predicted = 'a', now = float(index), surface = surface,
            scripted = scripted
        )

    record = ScenarioRecord(
        scenario_id = 'fr.dialog.multi', scenario_hash = 'h', lang = 'fr', prompt_lang = 'fr',
        sessions = [
            # first session : never scored, whatever it selects
            SessionRecord(time = 0., turns = [turn(0, 1), turn(1, 9)]),
            SessionRecord(time = 10., turns = [
                turn(0, 1),             # its own query only
                turn(1, 1, True),       # scripted : not scored
                turn(2, 5),             # 2 previous exchanges + query
                turn(3, 9)              # 2 messages from the first session : a leak
            ])
        ]
    )
    metrics = get_scorer('session_isolation').score(make_artifact(tmp_path, [record]))

    assert metrics['n'] == 3 and metrics['n_leaks'] == 1 and metrics['leak_rate'] == 1 / 3
    assert metrics['leaks'] == [{
        'scenario_id' : 'fr.dialog.multi', 'session' : 1, 'turn' : 3, 'n_messages' : 9, 'n_allowed' : 7
    }]

    # single-session scenarios : nothing to measure
    assert get_scorer('session_isolation').score(
        make_artifact(tmp_path / 'single', [make_record('fr.a', [('x', {}, {})])])
    ) == {}


def test_segmentation_scorer(tmp_path):
    from models.nlu.evaluation.scorers.segmentation import window_errors

    gold = [True, False, False, False, True, False, False, False]
    assert window_errors(gold, gold) == (0, 0, 6)
    assert window_errors(gold, [True] + [False] * 7) == (2, 2, 6)

    perfect = [('x', gate(segment = 's0' if i < 4 else 's1'), {'boundary' : True} if i == 4 else {}) for i in range(8)]
    missed  = [('x', gate(segment = 's0'), {'boundary' : True} if i == 4 else {}) for i in range(8)]

    assert get_scorer('segmentation').score(make_artifact(tmp_path / 'p', [make_record('fr.m.a', perfect)])) == {
        'n_sessions' : 1, 'n_windows' : 6, 'pk' : 0., 'window_diff' : 0.
    }
    metrics = get_scorer('segmentation').score(make_artifact(tmp_path / 'm', [make_record('fr.m.a', missed)]))
    assert metrics['pk'] == 2 / 6 and metrics['window_diff'] == 2 / 6


def pins(message, working_memory):
    """ The memory surface of a turn : its user message id and the pinned ids at its end """
    return {'memory' : {'message' : message, 'working_memory' : list(working_memory)}}


def test_working_memory_recall_scorer(tmp_path):
    artifact = make_artifact(tmp_path, [
        make_record('en.dialog.a', [
            ('a', pins('m0', []),           {'now' : True}),    # flagged ...
            ('b', pins('m1', ['m0']),       {}),                # ... pinned right after
            ('c', pins('m2', ['m0']),       {}),                # ... still there at the probe
        ]),
        make_record('en.dialog.b', [
            ('a', pins('m0', []),           {'now' : True}),    # flagged, never pinned
            ('b', pins('m1', []),           {}),
            ('c', pins('m2', []),           {})
        ]),
        make_record('en.dialog.c', [
            ('a', pins('m0', []),           {'now' : True}),    # pinned, then evicted
            ('b', pins('m1', ['m0']),       {}),
            ('c', pins('m2', ['m1']),       {})
        ]),
        # no gold label : not scored at all
        make_record('en.dialog.d', [('a', pins('m0', ['m0']), {}), ('b', pins('m1', ['m0']), {})])
    ])
    metrics = get_scorer('working_memory_recall').score(artifact)

    assert metrics['n_pins'] == 3 and metrics['n_unobserved'] == 0
    assert metrics['applied'] == 2 / 3          # a + c
    assert metrics['retained'] == 1 / 3         # a only
    assert metrics['per_scenario'] == {'en.dialog.a' : 1., 'en.dialog.b' : 0., 'en.dialog.c' : 1.}


def test_working_memory_recall_scorer_without_memory(tmp_path):
    # memory off (no surface) : nothing to score, and a flagged last turn is unobservable
    artifact = make_artifact(tmp_path, [
        make_record('en.dialog.a', [('a', {}, {'now' : True}), ('b', {}, {})]),
        make_record('en.dialog.b', [('a', pins('m0', []), {}), ('b', pins('m1', []), {'now' : True})])
    ])
    assert get_scorer('working_memory_recall').score(artifact) == {'n_unobserved' : 1}


def test_mechanistic_scorers_skip_scripted_turns(tmp_path):
    artifact = make_artifact(tmp_path, [make_record('fr.rewrite.a', [
        TurnRecord(index = 0, query = 'q', predicted = 'scripted', now = 0., scripted = True),
        ('generated', {'latency' : 1.0}, {})
    ])])
    assert get_scorer('latency').score(artifact)['n'] == 1


def test_a_list_of_expected_labels():
    from models.nlu.evaluation.scorecard import is_expected

    assert is_expected('abstained', ['abstained', 'correct']) and not is_expected('incorrect', ['abstained', 'correct'])
    assert is_expected('correct', 'correct') and not is_expected('abstained', 'correct')


def test_the_requests_of_the_runtime_are_summarized():
    """ The time to the first token, the speeds without the tokens reused, an aborted request bounded by its end """
    from models.nlu.evaluation.scorers.latency import summarize_requests

    requests = [
        {'n_prompt' : 1000, 'n_cached' : 600, 'n_output' : 11, 'host_prepare_s' : .1, 'queue_s' : .1, 'prefill_s' : .2, 'decode_s' : .5, 'total_s' : 1.},
        {'n_prompt' : 1000, 'n_cached' : 400, 'n_output' : 31, 'prefill_s' : .3, 'decode_until_done_s' : 1.5, 'total_s' : 2.},
        {'n_prompt' : 0}
    ]
    summary = summarize_requests(requests)
    assert summary['n'] == 3 and summary['cached_rate'] == 0.5
    assert round(summary['first_token']['max'], 6) == 0.4 and round(summary['prefill_speed']) == 2000
    assert summary['decode_speed'] == 20. and summary['total']['mean'] == 1.5
    assert summarize_requests([]) is None
