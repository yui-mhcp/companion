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
    The **spaces** of the cards : what a conversation sees of the cards of its agent when it has a store of its own
    (`store : conversation`) and the agent shares layers between its conversations (`layers`) :
        - `layer.py`    : `Layer` (a shared layer : its access, its roots), `LayerSet` (the stores of the layers of an
          agent, its occupant, its policy)
        - `merge.py`    : the merge of a store with the layers, the split of a merged card into its part of the store,
          the overrides (`hide`, `show`) on the lines of the layers
        - `space.py`    : `CardSpace`, the store of the conversation merged with the layers, behind the interface of a
          `CardStore`
        - `publish.py`  : the moves of lines between a conversation and the layers (`publish`, `unpublish`, `retract`,
          `withdraw`), a description of a card of a layer replaced (`describe`), an admin's writes of a layer, the journal
          of the layers
"""

from .layer import ANNOUNCED, OPEN, Layer, LayerSet, PolicyMismatch, build_layers, check_layers
from .merge import HIDE, SHOW, CardView, MergedState, layer_of, line_of, merge, merge_card, split
from .space import CardSpace
from .publish import (
    ADD, REMOVE, REPLACE, SHARE_UNIT, Move, describe, edit_layer, layer_events, line_origins, publish, publisher,
    retract, unpublish, withdraw, withdrawable
)
