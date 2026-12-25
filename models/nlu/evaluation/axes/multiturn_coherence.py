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

from .axis import Axis, RUBRIC, format_points

MULTITURN_COHERENCE_TEMPLATE = """You are an impartial evaluation judge. Rate how well the AI assistant's answer stays coherent with the earlier conversation.

A coherent answer resolves references to earlier turns correctly ("she", "that one", "the second option"), uses the information the user already gave, and does not contradict what was established before (by the user or by the assistant itself). You are given the points of the earlier conversation the answer must take into account : they are the anchor of your judgment. A longer answer is NOT a better answer.

## Conversation

{transcript}

## The answer under evaluation

{answer}

## Points from the earlier conversation the answer must take into account

{gold_points}

Rate the answer on this scale :
- 1 : ignores or contradicts the earlier conversation (wrong reference, forgotten constraint)
- 2 : takes the context into account only superficially, misses several points
- 3 : takes about half of the points into account, or one clear slip
- 4 : takes every point into account, with a minor imprecision
- 5 : fully coherent : every reference resolved, every point used, no contradiction

Respond in this exact format :

## Analysis

<your analysis, a few sentences>

Score: <1 to 5>"""


class MultiturnCoherenceAxis(Axis):
    """ Anchored rubric on the use of the **intra-session** history : coreference, reuse of the
        information the user gave, non-contradiction. Cross-session recall is the memory
        layer's job (`answer_correctness` on the memory scenarios) """

    name    = 'multiturn_coherence'
    mode    = RUBRIC

    scale   = (1, 5)
    criteria    = (
        'Does the answer stay coherent with the earlier conversation : references resolved, '
        'information already given reused, no contradiction ?'
    )
    template    = MULTITURN_COHERENCE_TEMPLATE

    required_params = ('gold_points', )

    def prompt_fields(self, record, evaluation):
        fields = super().prompt_fields(record, evaluation)
        fields['gold_points'] = format_points(evaluation.params['gold_points'])
        return fields
