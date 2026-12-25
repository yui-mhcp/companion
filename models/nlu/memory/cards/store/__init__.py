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
    The **storage** of the memory cards (pure code, no LLM) :
        - `store.py`    : `CardStore`, the journal of the versions of the cards, their commit and their index
        - `apply.py`    : the application of a commit to a state, shared by every store of cards
        - `index.py`    : `CardIndex`, the embeddings of the lines and the lexical link
        - `grouping.py` : the tree of cards, the grouping of the themes of a card into sub-cards at the commit
        - `views.py`    : the views of a long card (its lines nearest to a query, within a budget)
"""
