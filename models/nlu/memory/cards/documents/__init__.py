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
    The **documents** of the agent, on the side of the memory cards (the library itself is generic :
    `memory/library/`) — each document read into its cards, the root `doc-<slug>` and its sub-cards, by a writing pass :
        - `units.py`    : the units of a document (`DocumentUnit`, its passages `P1…` as evidence), the ids `doc:{sha}/{k}`
        - `planning.py` : the plan of the reading of a document (its root, its units, whether it is read into cards)
        - `prompts.py`  : the texts of the pass (fr + en)
        - `writer.py`   : `DocumentWriter`, the pass (its scope per document, its context, `DocToolkit`)
        - `reading.py`  : `DocumentReading`, the state of the pass for an agent (plans, decisions, slots)
        - `lookup.py`   : the documents named by the agent
        - `render.py`   : what the agent reads (the listing, `open`, `search`, the mention of an attachment)
        - `tools.py`    : the tools of the agent (`open`, `search`)
        - `face.py`     : `CardMemoryDocuments`, the face of the `cards` memory
"""

from .units import PassageRef, document_units, parse_unit_id, split_units, unit_bounds, unit_id
from .writer import DOCUMENTS_PASS, DOCUMENT_KIND, DocToolkit, DocumentWriter, owner_title, root_description, short_title, title_prefix
from .reading import CARDS, EMPTY, SEARCH, DocumentReading
from . import render
