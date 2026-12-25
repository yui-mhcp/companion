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
    The **inner conversations** opened by a tool : the mechanism a tool opening a place builds on (an atelier : a tool
    that opens an inner conversation and acts with the approval of its policy, a game…).

        - `tool.py`         : `InnerTool` (its events, its read face, its commands), the effects of a call
                              (`Suspension`, `InnerDecision`), `DeliveryRefused` / `EditRefused`, `tool_families`
        - `context.py`      : `InnerContext` (what every hook receives), the state of an inner conversation
                              (`InnerState`, its changes in a turn : `StateUpdate`)
        - `results.py`      : what the hooks return (`Notice`, `EditableText`, `EditableChoice`, `Closing`), besides the
                              `View`s of its `display` and its `preview` (`tools/views.py`)
        - `review.py`       : the review of a delivery (its version, the checks of the edits, their differences)
        - `decisions.py`    : `finish` / `abandon`, the tools of the agent in an inner conversation (`agent_tools`)
"""

from ..views import (
    MARKDOWN, MONO, TEXT, Cell, Diff, Fact, Facts, Grid, Media, Note, Text, Tile, Tiles, View
)
from .results import CHOICE, Closing, EditableChoice, EditableText, Notice
from .context import StateUpdate, InnerContext, InnerState, apply_state, agent_calls
from .review import check_edits, review_version, text_diff
from .tool import (
    InnerTool, DeliveryRefused, EditRefused, Suspension, InnerDecision, succeeded, tool_families, with_reason
)
from .decisions import AbandonTool, FinishTool, agent_tools
