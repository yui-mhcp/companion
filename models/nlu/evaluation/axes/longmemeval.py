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

"""
    The **official** LongMemEval judging protocol (Wu et al., 2024 — `src/evaluation/
    evaluate_qa.py` of the reference implementation), reproduced verbatim so that the scores
    are directly comparable with the published ones (the paper, Zep / Graphiti, ...) :

        - one prompt per question type (`single-session-user` / `-assistant` / `multi-session`
          share one, `temporal-reasoning` tolerates off-by-one day counts, `knowledge-update`
          accepts the old information next to the updated one, `single-session-preference`
          judges against a rubric), plus the abstention prompt for the `_abs` questions ;
        - the judge sees the **question, the gold answer and the model response only** — no
          transcript, no analysis section, no `Verdict:` line ;
        - a raw yes / no answer (`max_tokens = 10`, `temperature = 0`), parsed as
          `'yes' in response.lower()` ;
        - accuracy = share of `yes`, reported per question type (the scorecard `by_tag`
          breakdown : the scenarios of the source carry their type as a tag) and overall.

    The reference judge is `gpt-4o` : use it (`RemoteLLM`) for strictly comparable numbers,
    the frozen local judge for the internal capability curve — their scorecards carry
    different `judge_id`s and refuse to be compared.
"""

from utils import hash_text
from ..scenario import canonical_json
from .axis import Axis, CLASSIFIER, answer_at

# `evaluate_qa.py::get_anscheck_prompt`, character for character. `{}` placeholders are, in
# order : question, gold answer (or rubric / explanation), model response
_ANSWER_TEMPLATE = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_TEMPORAL_TEMPLATE = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_UPDATE_TEMPLATE = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_PREFERENCE_TEMPLATE = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_ABSTENTION_TEMPLATE = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."

TEMPLATES   = {
    'single-session-user'       : _ANSWER_TEMPLATE,
    'single-session-assistant'  : _ANSWER_TEMPLATE,
    'multi-session'             : _ANSWER_TEMPLATE,
    'temporal-reasoning'        : _TEMPORAL_TEMPLATE,
    'knowledge-update'          : _UPDATE_TEMPLATE,
    'single-session-preference' : _PREFERENCE_TEMPLATE
}

QUESTION_TYPES  = tuple(TEMPLATES)


class LongMemEvalAxis(Axis):
    """
        Evaluation params (set by the `longmemeval` source) :
            - question  : the probe question
            - answer    : the gold answer (a rubric for `single-session-preference`, an
              explanation for an abstention question)
            - question_type : one of `QUESTION_TYPES`
            - abstention    : whether the question is unanswerable (`_abs` id suffix)

        `expected` is always `yes` : the accuracy of the axis aggregate is the official score
    """

    name    = 'longmemeval'
    mode    = CLASSIFIER

    labels  = ('yes', 'no')
    default_expected    = 'yes'
    criteria    = (
        'Does the response contain the correct answer (or correctly identify an unanswerable '
        'question) according to the official LongMemEval judging protocol ?'
    )
    template    = None

    required_params = ('question', 'answer', 'question_type')

    # the official call : `max_tokens = 10` (the judge answers `yes` / `no` and nothing else)
    gen_params  = {'max_new_tokens' : 10}

    @classmethod
    def prompt_hash(cls):
        return hash_text(canonical_json({
            'templates' : TEMPLATES,
            'abstention'    : _ABSTENTION_TEMPLATE,
            'pairwise'  : super().prompt_hash(),
            'labels'    : list(cls.labels),
            'gen_params'    : cls.gen_params
        }))

    def check(self, evaluation):
        super().check(evaluation)
        task = evaluation.params['question_type']
        if task not in TEMPLATES and not evaluation.params.get('abstention', False):
            raise ValueError('Axis {} : evaluation {} has an unknown question type {!r} (expected one of {})'.format(
                self.name, evaluation.id, task, QUESTION_TYPES
            ))

    def build_prompt(self, record, evaluation):
        """ `get_anscheck_prompt(task, question, answer, response, abstention)` """
        params = evaluation.params
        if params.get('abstention', False):
            template = _ABSTENTION_TEMPLATE
        else:
            template = TEMPLATES[params['question_type']]

        return template.format(params['question'], params['answer'], answer_at(record, evaluation.anchor))

    def verdict_pattern(self):
        """ No stop condition : the whole (10-token) answer is the verdict """
        return None

    def parse_verdict(self, raw):
        """
            `label = 'yes' in eval_response.lower()` : anything else is `no`. The only
            departure from the reference : an **empty** judge output (failed call) is reported
            `unparsed` rather than silently counted as `no`, so that a broken judge never
            passes for a wrong candidate
        """
        raw = raw or ''
        if not raw.strip():
            return {'value' : None, 'justification' : None, 'raw' : raw, 'parsed' : False}
        return {
            'value' : 'yes' if 'yes' in raw.lower() else 'no',
            'justification' : None,
            'raw'   : raw,
            'parsed'    : True
        }
