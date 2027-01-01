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
    The **inner conversations** of the agent, on the side of the memory cards (the inner conversations themselves :
    `conversations/inner.py`) :
        - `families.py` : the families of cards the tools opening an inner conversation declare to the agent (its
                          registry)
        - `prompts.py`  : the texts of the writing pass of an inner conversation (the prompt task `cards_inner`)
        - `render.py`   : the entry of the index standing for a family, its listing
        - `face.py`     : `CardMemoryInner`, the face of the `cards` memory (the families of the inner conversations,
          the cards of an inner conversation in the store of its parent, its writing pass)
"""

from .families import FAMILIES_FILE, declare_families, declared_families, release_families
from .prompts import INNER_TASK
from .face import FAMILY_PREFIX, INNER_PASS, CardMemoryInner, family_of_spec, inner_root, inner_root_of
