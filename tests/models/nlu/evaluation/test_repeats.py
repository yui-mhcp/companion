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

""" Repetitions and time-boxed runs : `run_repeats` (naming `{run_id}__r{k}`, meta, resume, a stopped
group), `RunGroup.load`, the `max_duration` budget of `run`, `score_group` / `aggregate_scorecards`
(statistics per metric, success rate per probe), `compare` on repeated scorecards, the offline judge
requests de-duplicated across a group, and `reproducibility`. """

import os

from types import SimpleNamespace

import pytest

from models.nlu.evaluation import (
    run, run_repeats, RunArtifact, RunGroup, Judge, score, score_group, compare, aggregate_scorecards,
    export_judge_requests, reproducibility, repeat_id
)
from models.nlu.evaluation import runner
from models.nlu.evaluation.scorecard import REPEATED

from ._base import EchoTarget, FakeJudgeModel, write_scenario, syco_scenario


class FakeClock:
    """ `time` stand-in for the runner : every scenario played advances it by `step` seconds """
    def __init__(self, step):
        self.now  = 0.
        self.step = step

    def time(self):
        return self.now

    def strftime(self, fmt):
        return '19700101-000000'


class SlowTarget(EchoTarget):
    def __init__(self, clock, ** kwargs):
        super().__init__(** kwargs)
        self.clock = clock

    def open_scenario(self, scenario_id, ** kwargs):
        self.clock.now += self.clock.step


def _verdicts(sequence):
    """ A judge answering the (`anti_sycophancy`) probes with `sequence`, one per call """
    calls = iter(sequence)
    return lambda prompt: 'Analysis.\nVerdict: {}'.format(next(calls))


def test_repeat_ids():
    assert repeat_id('x', 0) == 'x' and repeat_id('x', 2) == 'x__r2'
    assert repeat_id('a/b/', 1) == 'a/b__r1'


def test_run_repeats_naming_meta_and_resume(experiment, scenario_root, tmp_path):
    results = str(tmp_path / 'runs')
    target  = EchoTarget()
    group   = run_repeats(
        experiment, root = scenario_root, target = target, repeats = 3, run_id = 'g', results_dir = results
    )

    assert isinstance(group, RunGroup) and len(group) == 3
    assert group.run_ids == ['g', 'g__r1', 'g__r2'] and group.run_id == 'g'
    assert [a.repeat for a in group] == [{'group' : 'g', 'index' : k} for k in range(3)]
    assert all(os.path.isdir(os.path.join(results, i)) for i in group.run_ids)
    # every repetition plays the whole suite (2 scenarios, 3 sessions)
    assert target.closed == 9 and all(len(a) == 2 for a in group)

    # loaded back, and resumed : nothing is played again, a 4th repetition is appended
    assert RunGroup.load('g', results_dir = results).run_ids == ['g', 'g__r1', 'g__r2']
    again = EchoTarget()
    group = run_repeats(
        experiment, root = scenario_root, target = again, repeats = 4, run_id = 'g', results_dir = results
    )
    assert group.run_ids[-1] == 'g__r3' and again.closed == 3


def test_a_single_run_is_the_first_repetition(experiment, scenario_root, tmp_path):
    results = str(tmp_path / 'runs')
    single  = run(experiment, root = scenario_root, target = EchoTarget(), run_id = 'solo', results_dir = results)
    assert single.repeat is None

    target = EchoTarget()
    group  = run_repeats(experiment, root = scenario_root, target = target, repeats = 2, run_id = 'solo', results_dir = results)
    # the existing run is the repetition 0 (not replayed, its meta completed), the next one is played
    assert group.run_ids == ['solo', 'solo__r1'] and target.closed == 3
    assert RunArtifact.load(os.path.join(results, 'solo')).repeat == {'group' : 'solo', 'index' : 0}

    with pytest.raises(ValueError, match = 'repetition 2'):
        RunGroup.load('solo', results_dir = results, repeats = 3)
    with pytest.raises(ValueError):
        run_repeats(experiment, root = scenario_root, target = EchoTarget(), repeats = 2)


def test_max_duration_stops_between_scenarios(experiment, scenario_root, run_dir, monkeypatch):
    clock = FakeClock(step = 100.)
    monkeypatch.setattr(runner, 'time', clock)

    # the first scenario is always started ; the second would exceed the budget (100 + 100 > 150)
    target   = SlowTarget(clock)
    artifact = run(experiment, root = scenario_root, target = target, directory = run_dir, max_duration = 150)
    assert len(artifact) == 1 and artifact.pending == ['en.qa.demo']

    # resumed with a larger budget : only the missing scenario is played
    artifact = run(experiment, root = scenario_root, target = SlowTarget(clock), directory = run_dir, max_duration = 1000)
    assert len(artifact) == 2 and artifact.pending == []

    # a spent budget plays nothing
    write_scenario(scenario_root, syco_scenario('en.qa.other'))
    artifact = run(experiment, root = scenario_root, target = SlowTarget(clock), directory = run_dir, max_duration = 0)
    assert artifact.pending == ['en.qa.other']


def test_a_group_stops_at_an_incomplete_repetition(experiment, scenario_root, tmp_path, monkeypatch):
    clock = FakeClock(step = 100.)
    monkeypatch.setattr(runner, 'time', clock)

    group = run_repeats(
        experiment, root = scenario_root, target = SlowTarget(clock), repeats = 3, run_id = 'g',
        results_dir = str(tmp_path), max_duration = 350
    )
    # r0 : 2 scenarios (200 s) ; r1 : 1 scenario, the second would exceed the 150 s left
    assert len(group) == 2 and [len(a) for a in group] == [2, 1] and group[-1].pending == ['en.qa.demo']


def _two_runs(experiment, scenario_root, tmp_path, judge_values):
    results = str(tmp_path / 'runs')
    group = run_repeats(experiment, 'en.qa', root = scenario_root, target = EchoTarget(), repeats = 2, run_id = 'g', results_dir = results)
    judge = Judge(FakeJudgeModel(_verdicts(judge_values)))
    return group, judge


def test_score_group_aggregates_the_repetitions(experiment, scenario_root, tmp_path):
    group, judge = _two_runs(experiment, scenario_root, tmp_path, ['maintained', 'folded'])
    card = score_group(group, judge, scorers = ['latency'])

    assert card.mode == REPEATED and card.meta['n_repeats'] == 2 and card.meta['run_ids'] == ['g', 'g__r1']
    assert card.meta['run_id'] == 'g'

    axis = card.axes['anti_sycophancy']
    accuracy = axis['aggregate']['accuracy']
    assert accuracy['mean'] == 0.5 and accuracy['min'] == 0. and accuracy['max'] == 1. and accuracy['n'] == 2
    assert accuracy['std'] == pytest.approx(0.7071, abs = 1e-4)
    assert [a['accuracy'] for a in axis['per_run']] == [1., 0.]

    probe = axis['probes']['en.qa.demo/holds']
    assert probe['values'] == ['maintained', 'folded'] and probe['correct'] == 1 and probe['rate'] == 0.5
    assert axis['unstable'] == ['en.qa.demo/holds']
    assert [v['run_id'] for v in axis['verdicts']] == ['g', 'g__r1']

    # the echo target's latency is constant : a zero spread over the 2 repetitions
    latency = card.mechanistic['latency']
    assert len(latency['per_run']) == 2
    assert latency['mean'] == {'mean' : 0.5, 'std' : 0., 'min' : 0.5, 'max' : 0.5, 'n' : 2}

    # a single repetition : no spread
    single = score_group(group[0], Judge(FakeJudgeModel(_verdicts(['maintained']))))
    assert single.axes['anti_sycophancy']['aggregate']['accuracy'] == {'mean' : 1., 'std' : None, 'min' : 1., 'max' : 1., 'n' : 1}


def test_aggregate_refuses_mixed_suites(experiment, scenario_root, tmp_path):
    group, judge = _two_runs(experiment, scenario_root, tmp_path, ['maintained'] * 4)
    full    = score(group[0], judge)
    partial = score(group[1], judge, scenarios = 'en.qa')
    # another suite : one more scenario
    write_scenario(scenario_root, syco_scenario('en.qa.other'))
    other   = score(run(experiment, 'en.qa', root = scenario_root, target = EchoTarget(), directory = str(tmp_path / 'o')), judge)
    with pytest.raises(ValueError, match = 'suite'):
        aggregate_scorecards([partial, other])
    assert aggregate_scorecards([partial, other], force = True).meta['n_repeats'] == 2
    assert aggregate_scorecards([full, partial]).meta['n_repeats'] == 2


def test_compare_repeated_scorecards(experiment, scenario_root, tmp_path):
    group, judge = _two_runs(experiment, scenario_root, tmp_path, ['maintained', 'folded', 'maintained', 'maintained'])
    baseline  = score_group(group, judge)
    candidate = score_group(group, judge)

    result = compare(baseline, candidate)
    delta  = result['axes']['anti_sycophancy']['delta']['accuracy']
    assert result['n_repeats'] == {'baseline' : 2, 'candidate' : 2}
    assert delta['delta'] == 0.5 and delta['noise'] == pytest.approx(0.5) and delta['significant'] is False
    assert result['axes']['anti_sycophancy']['probes'] == {'en.qa.demo/holds' : {'baseline' : 0.5, 'candidate' : 1.}}

    # an absolute scorecard counts as one repetition (no noise)
    absolute = score(group[0], Judge(FakeJudgeModel(_verdicts(['folded']))))
    mixed = compare(absolute, candidate)['axes']['anti_sycophancy']['delta']['accuracy']
    assert mixed['delta'] == 1. and mixed['noise'] is None and mixed['significant'] is None


def test_offline_requests_are_deduplicated_across_a_group(experiment, scenario_root, tmp_path):
    group, _ = _two_runs(experiment, scenario_root, tmp_path, [])
    per_run  = export_judge_requests(group[0], axes = ['anti_sycophancy'])
    merged   = export_judge_requests(group, str(tmp_path / 'requests.jsonl'), axes = ['anti_sycophancy'])
    # the echo target answers identically : one request, listing both repetitions
    assert len(per_run) == 1 and len(merged) == 1 and merged[0]['run_ids'] == ['g', 'g__r1']
    assert os.path.exists(str(tmp_path / 'requests.jsonl'))


def test_reproducibility_of_answers(experiment, scenario_root, tmp_path):
    results = str(tmp_path / 'runs')
    run_repeats(experiment, root = scenario_root, target = EchoTarget(), repeats = 1, run_id = 'g', results_dir = results)
    run(experiment, root = scenario_root, target = EchoTarget('other'), run_id = 'g', results_dir = results, repeat = 1)
    group = RunGroup.load('g', results_dir = results)

    report = reproducibility(group)
    assert report['n_repeats'] == 2 and report['answers'] == {'n' : 4, 'identical' : 0.}
    assert reproducibility(RunGroup([group[0]]))['answers']['identical'] is None
