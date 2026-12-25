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

""" The prefetch of the read face (`reader/prefetch.py`) : the selection of the lines, the cards announced, what a
turn prefetched. """

from types import SimpleNamespace

from models.nlu.memory.cards.reader.prefetch import announce, prefetched, select_lines

def test_select_lines():
    candidates = [
        (0.70, 'nausicaa', 0, '- Vit à Rennes.'), (0.65, 'user', 3, '- Sœur : Nausicaä, vit à Rennes.'), (0.60, 'nausicaa', 1, '- A un chat.'),
        (0.58, 'travel', 2, '- Vit à Rennes.'), (0.55, 'nausicaa', 2, '- Pharmacienne.'), (0.40, 'marc', 0, '- Collègue.')
    ]
    # the threshold, a line written the same way as a kept one (another card) skipped, the cap per card, in all
    assert [c[1 : 3] for c in select_lines(candidates, threshold = 0.45)] == [('nausicaa', 0), ('user', 3), ('nausicaa', 1), ('nausicaa', 2)]
    assert [c[1 : 3] for c in select_lines(candidates, threshold = 0.45, per_card = 2)] == [('nausicaa', 0), ('user', 3), ('nausicaa', 1)]
    assert [c[1 : 3] for c in select_lines(candidates, max_lines = 2)] == [('nausicaa', 0), ('user', 3)]
    assert len(select_lines(candidates)) == 5 and select_lines([], threshold = 0.45) == []

def test_select_lines_margin():
    """ The margin is relative per card : a card enters within `margin` of the best line, its other lines
        only need the threshold """
    candidates = [
        (0.70, 'nausicaa', 0, '- Vit à Rennes.'), (0.65, 'user', 3, '- Sœur : Nausicaä.'), (0.60, 'nausicaa', 1, '- A un chat.'),
        (0.55, 'nausicaa', 2, '- Pharmacienne.'), (0.50, 'marc', 0, '- Collègue.')
    ]
    assert [c[1 : 3] for c in select_lines(candidates, threshold = 0.45, margin = 0.04)] == [('nausicaa', 0), ('nausicaa', 1), ('nausicaa', 2)]
    assert [c[1] for c in select_lines(candidates, threshold = 0.45, margin = 0.08)] == ['nausicaa', 'user', 'nausicaa', 'nausicaa']
    assert len(select_lines(candidates, threshold = 0.45, margin = None)) == 5
    assert select_lines([], margin = 0.08) == []

def test_announce_keeps_the_cards_near_the_best_line():
    scores = {'a' : 0.70, 'b' : 0.60, 'c' : 0.40}
    assert announce(scores, 0.72, threshold = 0.45, margin = 0.08) == [(0.70, 'a')]
    assert announce(scores, None, threshold = 0.45, margin = 0.2) == [(0.70, 'a'), (0.60, 'b')]
    assert announce(scores, None, threshold = 0.45, margin = 0.2, limit = 1) == [(0.70, 'a')]
    assert announce({}, 0.5, threshold = 0.45, margin = 0.08) == []

def test_prefetched_reads_the_cards_block_of_the_turn():
    items = [{'title' : 'nausicaa', 'version' : 3, 'lines' : [0, 2], 'complete' : False}, 'not an item', {'title' : None}]
    turn  = SimpleNamespace(context = {'cards' : items})
    assert prefetched(turn) == {'nausicaa' : items[0]}
    assert prefetched(SimpleNamespace(context = None)) == {} and prefetched(SimpleNamespace()) == {}
