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
    `documents` : the documents of the agent — a **reserved name**, like the agenda : its entry of the index and
    `read('documents')` (the listing of the documents) are rendered by the code from the library of the agent,
    never written by a writer (`write` / `edit` rejected). See `cards/documents/face.py`.
"""

from utils.translation import Translation
from .base import SpecialCard
from ..card import DOCUMENTS, CardError

class DocumentsCard(SpecialCard):
    name    = DOCUMENTS
    messages    = {
        'reserved'  : Translation(
            fr = "`documents` est la liste des documents, tenue par le code : choisis un autre nom",
            en = '`documents` is the list of the documents, held by the code: choose another name'
        )
    }

    def check(self, op, turns, toolkit):
        raise CardError('reserved', self.messages['reserved'])
