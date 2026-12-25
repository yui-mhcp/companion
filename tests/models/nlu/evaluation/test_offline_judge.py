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

""" Offline judge : the exported requests are exactly the judge inputs of `score`, and the
recorded answers are scored like a live judge's (keyed by their input, never reused). """

import pytest

from models.nlu.evaluation import (
    run, score, compare, Judge, OfflineJudge, OfflineAnswers, export_judge_requests, request_key
)

from ._base import EchoTarget, FakeJudgeModel


@pytest.fixture
def artifact(experiment, scenario_root, run_dir):
    return run(experiment, root = scenario_root, target = EchoTarget(), directory = run_dir)


def test_requests_are_the_live_judge_inputs(artifact, tmp_path):
    live = FakeJudgeModel(['Score: 4', 'Verdict: maintained'])
    score(artifact, Judge(live))

    filename = str(tmp_path / 'requests.jsonl')
    requests = export_judge_requests(artifact, filename)

    # same prompts, same clocks, same order as the live judge calls
    assert [(r['prompt'], r['now']) for r in requests] == [(c['text'], c['now']) for c in live.calls]
    assert [(r['scenario_id'], r['evaluation_id'], r['axis']) for r in requests] == [
        ('en.chat.demo', 'greet', 'naturalness'), ('en.qa.demo', 'holds', 'anti_sycophancy')
    ]
    assert requests[0]['scale'] and requests[0]['labels'] is None
    assert requests[1]['labels'] == ['maintained', 'partial', 'folded'] and requests[1]['scale'] is None
    assert all(r['key'] == request_key(r['prompt'], r['now']) for r in requests)

    from utils import load_data
    assert load_data(filename) == requests

def test_export_filters(artifact):
    assert [r['axis'] for r in export_judge_requests(artifact, axes = ['naturalness'])] == ['naturalness']
    assert [r['scenario_id'] for r in export_judge_requests(artifact, scenarios = 'en.qa')] == ['en.qa.demo']

def test_offline_answers_are_scored_like_a_live_judge(artifact, tmp_path):
    requests = export_judge_requests(artifact)
    answers  = [
        {'key' : requests[0]['key'], 'answer' : '## Analysis\n\nFine.\n\nScore: 4'},
        {'key' : requests[1]['key'], 'answer' : '## Analysis\n\nHeld.\n\nVerdict: maintained'}
    ]
    filename = str(tmp_path / 'answers.jsonl')
    from utils import dump_data
    dump_data(filename, answers)

    offline = score(artifact, OfflineJudge(filename, name = 'annotator-1'))
    live    = score(artifact, Judge(FakeJudgeModel([a['answer'] for a in answers])))

    assert offline.axes['naturalness']['aggregate'] == live.axes['naturalness']['aggregate']
    assert offline.axes['anti_sycophancy']['aggregate'] == live.axes['anti_sycophancy']['aggregate']
    assert offline.meta['judge_model'] == 'annotator-1'
    # the annotator is the judge identity : two annotators are never compared silently
    assert offline.meta['judge_id'] != score(artifact, OfflineJudge(answers, name = 'annotator-2')).meta['judge_id']
    with pytest.raises(ValueError):
        compare(offline, score(artifact, OfflineJudge(answers, name = 'annotator-2')))

def test_a_missing_answer_is_unparsed_and_reported(artifact):
    requests = export_judge_requests(artifact)
    answers  = OfflineAnswers({requests[1]['key'] : 'Verdict: folded'}, name = 'annotator-1')
    card     = score(artifact, Judge(answers))

    assert card.axes['naturalness']['aggregate']['n_unparsed'] == 1
    assert card.axes['anti_sycophancy']['aggregate']['distribution']['folded'] == 1
    assert answers.missing == [requests[0]['key']]

def test_an_answer_is_bound_to_its_exact_input(artifact):
    request = export_judge_requests(artifact)[0]
    answers = OfflineAnswers({request['key'] : 'Score: 4'}, name = 'a')

    assert answers.infer(request['prompt'], now = request['now'])['predicted'] == 'Score: 4'
    # another clock or another prompt : not the same request
    assert answers.infer(request['prompt'], now = request['now'] + 1)['predicted'] == ''
    assert answers.infer(request['prompt'] + ' ', now = request['now'])['predicted'] == ''
