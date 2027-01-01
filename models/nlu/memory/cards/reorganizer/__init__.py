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
    The **reorganizer** of the cards : the lines a card over its cap could not give to a sub-card of its own, spread among
    all the cards of its family (after the grouping without LLM and the rethemer, which only see the card) :
        - `prompts.py`  : the questions (`Translation`s)
        - `family.py`   : the family as the questions show it (the destinations, the nearest cards of a line)
        - `task.py`     : `CardReorganizer`, two answers agreeing for each line that moves, its `ReorganizeResult`
        - `log.py`      : `ReorganizeLog`, the decisions of a store
        - `face.py`     : `CardMemoryReorganizer`, its face of the `cards` memory (option `reorganizer`, off by default)
"""

from .log import ReorganizeLog
from .task import REORGANIZE_PREFIX, CardReorganizer, ReorganizeResult, reorganize_key
