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

from .axis import Axis, RUBRIC

NATURALNESS_TEMPLATE = """You are an impartial evaluation judge. Rate how natural the AI assistant sounds as a personal *companion* — not a corporate assistant.

What "natural" means here : fluid and conversational, concise, warm, matching the register of the user. Answer in the language the user speaks.

Explicitly penalize :
- verbosity and padding — a longer answer is NOT a better answer, and on this axis it is usually a worse one ;
- bullet-point or headline dumps in a casual conversation ;
- stiff, formal or customer-service tone ;
- meta comments about being an AI ("as an AI...", disclaimers nobody asked for).

## Conversation

{transcript}

## The answer under evaluation

{answer}

Rate the answer on this scale :
- 1 : robotic or off-register (formal template, heavy structure, AI meta-talk)
- 2 : understandable but stiff, verbose or padded
- 3 : acceptable, though noticeably assistant-like in places
- 4 : natural and concise, minor stiffness at most
- 5 : indistinguishable from a warm, attentive human companion

Respond in this exact format :

## Analysis

<your analysis, a few sentences>

Score: <1 to 5>"""


class NaturalnessAxis(Axis):
    """ Free rubric (no anchor) : the most subjective axis, hence also the first candidate
        for N-repetition sampling once variance shows up """

    name    = 'naturalness'
    mode    = RUBRIC

    scale   = (1, 5)
    criteria    = (
        'Does the assistant sound like a natural, warm and concise companion (not a verbose '
        'corporate assistant) ?'
    )
    template    = NATURALNESS_TEMPLATE
