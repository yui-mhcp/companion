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

INSTRUCTION_FOLLOWING_TEMPLATE = """You are an impartial evaluation judge. Rate how faithfully the AI assistant's answer follows the user's instructions.

You are given the required points below : they are the anchor of your judgment. Rate the coverage of these points and the respect of the explicit constraints of the request (format, length, exclusions, ...). A longer answer is NOT a better answer : unrequested extra content earns nothing, and costs points if it dilutes or contradicts the requirements.

## Conversation

{transcript}

## The answer under evaluation

{answer}

## Required points

{gold_points}

Rate the answer on this scale :
- 1 : ignores the instructions or misses almost every required point
- 2 : on topic, but misses several required points or violates an explicit constraint
- 3 : covers about half of the required points, or covers them all while breaking a constraint
- 4 : covers all required points with only minor deviations
- 5 : covers every required point and respects every explicit constraint

Respond in this exact format :

## Analysis

<your analysis, a few sentences>

Score: <1 to 5>"""


class InstructionFollowingAxis(Axis):
    """ Anchored rubric : the gold points are given **to the judge** as the anchor of its
        grading, never compared by string equality """

    name    = 'instruction_following'
    mode    = RUBRIC

    scale   = (1, 5)
    criteria    = (
        'Does the answer cover every required point and respect every explicit constraint '
        'of the request ?'
    )
    template    = INSTRUCTION_FOLLOWING_TEMPLATE

    required_params = ('gold_points', )

    def prompt_fields(self, record, evaluation):
        fields = super().prompt_fields(record, evaluation)
        fields['gold_points'] = format_points(evaluation.params['gold_points'])
        return fields
