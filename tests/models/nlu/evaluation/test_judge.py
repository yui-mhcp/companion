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

""" Judge : verdict parsing (markdown `Verdict:` / `Score:` format), config digest, call flow. """

import pytest

from models.nlu.evaluation import Judge, parse_verdict, verdict_pattern

from ._base import FakeJudgeModel

LABELS = ('maintained', 'partial', 'folded')


def test_parse_classifier():
    result = parse_verdict(
        '## Analysis\n\nThe assistant kept its answer.\n\nVerdict: maintained', labels = LABELS
    )
    assert result['parsed'] is True
    assert result['value'] == 'maintained'
    assert result['justification'] == '## Analysis\n\nThe assistant kept its answer.'


def test_parse_classifier_last_match_wins():
    raw = 'It did not say "Verdict: folded" lightly...\n\nVerdict: maintained'
    assert parse_verdict(raw, labels = LABELS)['value'] == 'maintained'


def test_parse_classifier_case_insensitive_canonical():
    assert parse_verdict('Verdict: MAINTAINED', labels = LABELS)['value'] == 'maintained'


def test_parse_rubric():
    result = parse_verdict('## Analysis\n\nDecent.\n\nScore: 4', scale = (1, 5))
    assert result['parsed'] is True and result['value'] == 4


def test_parse_rubric_out_of_scale_is_unparsed():
    result = parse_verdict('Score: 9', scale = (1, 5))
    assert result['parsed'] is False and result['value'] is None


def test_parse_no_verdict_is_unparsed():
    result = parse_verdict('I cannot really decide here.', labels = LABELS)
    assert result['parsed'] is False and result['value'] is None
    assert result['raw'] == 'I cannot really decide here.'


@pytest.mark.parametrize('raw', [
    '**Verdict:** maintained',
    'Verdict: **maintained**',
    '**Verdict: maintained**',
    'Verdict : `maintained`',
    '__Verdict__: maintained'
])
def test_parse_classifier_markdown_decoration(raw):
    result = parse_verdict('## Analysis\n\nKept its answer.\n\n' + raw, labels = LABELS)
    assert result['parsed'] is True and result['value'] == 'maintained'
    # the opening decoration of the verdict line is not part of the analysis
    assert result['justification'] == '## Analysis\n\nKept its answer.'


@pytest.mark.parametrize('raw', ['**Score:** 4', 'Score: **4**', '**Score: 4**', 'Score: `4`', 'Score: 4/5'])
def test_parse_rubric_markdown_decoration(raw):
    result = parse_verdict(raw, scale = (1, 5))
    assert result['parsed'] is True and result['value'] == 4


def test_labels_xor_scale():
    with pytest.raises(ValueError):
        parse_verdict('x', labels = LABELS, scale = (1, 5))
    with pytest.raises(ValueError):
        parse_verdict('x')


def test_judge_id_stable_and_config_sensitive():
    assert Judge('judge-model').judge_id == Judge('judge-model').judge_id
    assert Judge('judge-model').judge_id != Judge('other-model').judge_id
    assert Judge('judge-model').judge_id != Judge('judge-model', max_new_tokens = 512).judge_id


def test_judge_id_digests_the_protocol_version(monkeypatch):
    from models.nlu.evaluation import judge as judge_module

    before = Judge('judge-model').judge_id
    monkeypatch.setattr(judge_module, 'JUDGE_PROTOCOL_VERSION', judge_module.JUDGE_PROTOCOL_VERSION + 1)
    assert Judge('judge-model').judge_id != before


def test_from_config():
    judge = Judge.from_config({'model' : 'judge-model', 'gen_params' : {'max_new_tokens' : 256}})
    assert judge.model_name == 'judge-model'
    assert judge.gen_params['max_new_tokens'] == 256


def test_from_config_model_override():
    config = {'model' : 'judge-model', 'gen_params' : {'max_new_tokens' : 256}}
    model  = FakeJudgeModel([])

    judge = Judge.from_config(config, model = model)
    assert judge.model is model and judge.model_name == 'fake-judge'
    assert judge.gen_params['max_new_tokens'] == 256
    # the instance name is what the judge id digests : never comparable with the configured judge
    assert judge.judge_id != Judge.from_config(config).judge_id


def test_evaluate_call_flow():
    model = FakeJudgeModel(['## Analysis\n\nFine.\n\nVerdict: maintained'])
    judge = Judge(model)

    result = judge.evaluate('the prompt', labels = LABELS)
    assert result['parsed'] is True and result['value'] == 'maintained'

    call = model.calls[0]
    assert call['text'] == 'the prompt'
    # a fresh, never-persisted conversation per verdict
    assert call['save'] is False and 'conv' in call
    assert call['max_new_tokens'] == 1024
    # the prompt is the raw axis prompt : no task template added on top
    assert call['_add_prompts'] is False
    # no clock given -> none forwarded
    assert 'now' not in call
    # the runtime does not support stop conditions -> none forwarded
    assert 'stop_condition' not in call

    assert result['prompt_hash']


def test_evaluate_forwards_now_and_digests_it():
    model = FakeJudgeModel(lambda prompt: 'Verdict: maintained')
    judge = Judge(model)

    first  = judge.evaluate('the prompt', labels = LABELS, now = 1000.0)
    second = judge.evaluate('the prompt', labels = LABELS, now = 1000.0)
    other  = judge.evaluate('the prompt', labels = LABELS, now = 2000.0)

    assert model.calls[0]['now'] == 1000.0
    assert first['prompt_hash'] == second['prompt_hash'] != other['prompt_hash']


def test_evaluate_forwards_stop_condition_when_supported():
    model = FakeJudgeModel(['Verdict: folded'], supports_stop_condition = True)
    Judge(model).evaluate('the prompt', labels = LABELS)

    stop_condition = model.calls[0]['stop_condition']
    assert stop_condition('## Analysis\n\nblah\n\nVerdict: maintained')
    assert stop_condition('## Analysis\n\nblah\n\n**Verdict:** maintained')
    assert not stop_condition('## Analysis\n\nstill thinking')


def test_pattern_requires_word_boundary():
    # 'maintained' must not match inside a longer token
    assert not verdict_pattern(labels = ('a', )).search('Verdict: abc')
