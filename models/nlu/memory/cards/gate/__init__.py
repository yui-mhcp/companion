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
    The **gate** of the shared layers : what a conversation publishes of the lines of the roots of the layers, deciding
    their visibility, never their content :
        - `filter.py`   : the deterministic first stage (the cap of each line and card)
        - `lineage.py`  : which line a line of the conversation replaced
        - `context.py`  : the queue of the gate (the cards to ask, the lines to decide, the changes to confirm)
        - `questions.py`: `GateQuestions`, the single-letter questions of the gate
        - `effects.py`  : the effects of its records on the stores, the summary of its surface
        - `prompts.py`  : its texts (fr + en)
        - `log.py`      : `GateLog`, its decisions in the folder of the conversation
        - `face.py`     : `CardMemoryGate`, the face of the `cards` memory
"""

from .filter import card_cap, compile_caps, line_cap, private_terms
from .log import GateLog, description_digest, line_key
from .lineage import lineage, previous
from .context import CardItem, LineItem, card_level, gate_queue
from .questions import GateContext, GateQuestions
from .prompts import get_prompts
from ..placement import EXCLUSIVE, PARALLEL, publish_options
from .face import CardMemoryGate
