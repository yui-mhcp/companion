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
    The **library** of the documents of an agent — generic : it knows nothing of the memory cards, and serves
    alone (a search in the documents, without reading cards) :
        - `files.py`    : the tree `{directory}/documents/` (the walk, the copy of an attachment, the hash)
        - `parsing.py`  : the analysis of a document (`DocumentText` : its passages, and its pages and outline
          when they exist, its title, its language, the bibliography ending it)
        - `catalog.py`  : the catalog (`Catalog`, `Entry`) : an append-only journal of the arrivals, versions,
          openings and removals, with their provenance ; the tolerant resolution of a name or a pattern
        - `passages.py` : the passages index (`PassageIndex`, a `VectorDatabase`) for the search
        - `library.py`  : `DocumentLibrary`, all of them for an agent (`DocumentLibrary.open(directory)`, shared
          by its conversations, under its lock)
"""

from .parsing import DOCUMENT_EXTENSIONS, Passage, DocumentText, build_document, parse_file, detect_language, document_title
from .catalog import ADD, OPEN, REMOVE, UPLOAD, DISK, Entry, Catalog
from .files import DOCUMENTS_DIR, tree_root, file_sha, is_document, walk
from .passages import PassageIndex
from .library import LIBRARY_DIR, DocumentLibrary
