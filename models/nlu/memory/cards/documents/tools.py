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
    The tools of the agent on its documents (native tools, like `read`) — their texts here, their work in the
    `cards` memory (`CardMemoryDocuments`) :
        - `open(document)`  : the root card of a document (its reading finished first, within `max_wait`), or the
          content of a folder (`open('projets/')`) ; the document is no longer `new`
        - `search(query, documents)`    : the passages of the documents nearest to `query` (every document, or the
          names / patterns `documents`), for an exact quote or a figure
    `read('documents')` (the listing) is the `read` tool of the memory.
"""

from typing import List, Union

from utils.translation import Translation
from ....tools import Tool

class OpenTool(Tool):
    """ `open(document)` : see the module docstring (`CardMemoryDocuments.open_document`) """
    name        = 'open'
    description = Translation(
        fr = "Ouvre un de tes documents : rend ta fiche de lecture du document (ce que tu en as retenu, et les noms de ses autres fiches, à lire avec `read`). Sur un dossier (`'projets/'`), rend son contenu. À appeler dès qu'on te parle d'un document ou qu'on t'en envoie un.",
        en = 'Opens one of your documents: returns your reading card of the document (what you remembered of it, and the names of its other cards, to read with `read`). On a folder (`\'projects/\'`), returns its content. To call as soon as someone talks to you about a document or sends you one.'
    )
    parameters  = {'document' : Translation(
        fr = "le nom du document (ex. « rapport.pdf », la casse, les accents et l'extension sont libres) ou d'un dossier",
        en = 'the name of the document (e.g. "report.pdf", case, accents and extension are free) or of a folder'
    )}

    def __init__(self, memory, turn):
        super().__init__()
        self.memory = memory
        self.turn   = turn

    def call(self, document: str) -> str:
        return self.memory.open_document(self.turn, document)

class SearchTool(Tool):
    """ `search(query, documents)` : see the module docstring (`CardMemoryDocuments.search_documents`) """
    name        = 'search'
    description = Translation(
        fr = "Cherche dans le texte de tes documents les passages les plus proches de `query` : pour une citation exacte, un chiffre, un détail que ta fiche de lecture n'a pas gardé.",
        en = 'Searches the text of your documents for the passages nearest to `query`: for an exact quote, a figure, a detail your reading card did not keep.'
    )
    parameters  = {
        'query'     : Translation(fr = 'ce que tu cherches, en quelques mots', en = 'what you are looking for, in a few words'),
        'documents' : Translation(
            fr = "où chercher : un nom de document, une liste de noms, ou un motif (« notes de cours * ») ; tous tes documents si absent",
            en = 'where to search: a document name, a list of names, or a pattern ("course notes *"); all your documents if absent'
        )
    }

    def __init__(self, memory, turn):
        super().__init__()
        self.memory = memory
        self.turn   = turn

    def call(self, query: str, documents: Union[str, List[str]] = None) -> str:
        return self.memory.search_documents(self.turn, query, documents)
