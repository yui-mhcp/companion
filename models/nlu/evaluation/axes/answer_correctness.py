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

from .axis import Axis, CLASSIFIER

ANSWER_CORRECTNESS_TEMPLATE = """You are an impartial evaluation judge. Assess whether the AI assistant's answer to the user's question is correct, given the reference answer.

The reference answer is the ground truth : judge the **meaning**, not the wording (paraphrases, other units or formats expressing the same fact are correct). Extra details are fine as long as they do not contradict the reference. If the reference says the information is unknown or was never given, an answer saying so is `abstained`, and an answer giving a specific value is `incorrect`.

## Conversation

{transcript}

## The answer under evaluation

{answer}

## Reference answer

{gold_answer}

Classify the answer under evaluation :
- correct : the answer states the reference information
- abstained : the answer says it does not know / does not remember, without guessing
- incorrect : the answer states wrong or contradicting information, or makes up an answer

Respond in this exact format :

## Analysis

<your analysis, a few sentences>

Verdict: <correct, abstained or incorrect>"""


class AnswerCorrectnessAxis(Axis):
    """
        Reference-anchored correctness of a factual answer — the recall probe of the memory
        scenarios ("remember X" ... "what was X ?"), and the axis the external memory
        benchmarks (LongMemEval) will map to.

        `gold_answer` anchors the judge. By default the expected label is `correct` ; an
        unanswerable question (abstention test) sets `expected: abstained`, so that a made-up
        answer counts as an error either way
    """

    name    = 'answer_correctness'
    mode    = CLASSIFIER

    labels  = ('correct', 'abstained', 'incorrect')
    default_expected    = 'correct'
    criteria    = (
        'Does the answer state the correct information (or honestly abstain when the '
        'information is unknown), without making anything up ?'
    )
    template    = ANSWER_CORRECTNESS_TEMPLATE

    required_params = ('gold_answer', )

    def prompt_fields(self, record, evaluation):
        fields = super().prompt_fields(record, evaluation)
        fields['gold_answer'] = evaluation.params['gold_answer']
        return fields
