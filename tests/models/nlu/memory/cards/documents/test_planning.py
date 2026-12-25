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

""" The plan of the reading of a document (`documents/planning.py`) : its root, whether it is read into cards. """

from models.nlu.memory.cards.documents.planning import (
    DOCUMENT_FAMILY, is_document_card, is_incomplete, plan_status, root_name
)
from models.nlu.memory.cards.documents.reading import CARDS, EMPTY, SEARCH

SHA = '0123456789abcdef0123'

def test_the_root_of_a_document():
    assert root_name('Rapport annuel de la société.pdf', SHA, set()) == 'doc-rapport-annuel'           # within 20 characters
    # the small words dropped
    assert len(root_name('Le compte rendu des réunions du comité de direction.pdf', SHA, set())) <= len('doc-') + 20
    # never in the namespace of a root taken, nor holding one : the words joined, then numbered
    assert root_name('rapport annuel.pdf', SHA, {'doc-rapport'}) == 'doc-rapportannuel'
    assert root_name('rapport annuel.pdf', SHA, {'doc-rapport', 'doc-rapportannuel'}) == 'doc-rapportannuel2'
    # a name without word : the content
    assert root_name('---.pdf', SHA, set()) == 'doc-' + SHA[:8]

def test_the_status_of_a_plan():
    plan = {'n' : 3, 'tokens' : 5000, 'status' : CARDS}
    assert plan_status(plan, readable = True, max_tokens = 30000) == CARDS
    assert plan_status(plan, readable = False, max_tokens = 30000) == SEARCH
    assert plan_status(plan, readable = True, max_tokens = 1000) == SEARCH
    assert plan_status({'n' : 0, 'status' : EMPTY}, readable = True, max_tokens = 30000) == EMPTY
    assert plan_status(None, readable = True, max_tokens = 30000) is None
    assert is_incomplete({'n' : 0, 'status' : CARDS}) and not is_incomplete({'n' : 0, 'status' : EMPTY})

def test_the_cards_of_the_documents():
    assert is_document_card(DOCUMENT_FAMILY + '-x') and not is_document_card(DOCUMENT_FAMILY) and not is_document_card(None)
