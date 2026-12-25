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

""" The views of a long card (`cards/views.py`) : the whole card within its budget, its first and last lines without
query, its best scored lines with one (in card order), the pointers to its children kept, the most recent ones, the
lines without score first, the lines skipped ; the scores read from the index of the store """

from models.nlu.memory.cards import CardStore, card_view, line_scores, pointer_lines
from models.nlu.memory.cards.store.views import cap_lines

from .._helpers import KeywordEmbedder, PROMPTS, card, indexed, state

LINES = ['l{}'.format(i) + 'x' * 8 for i in range(10)]     # 10 characters per line

def test_a_card_within_its_budget_is_whole():
    assert card_view(LINES, 1000, len) == list(range(10)) and card_view(LINES, None, len, scores = {}) == list(range(10))

def test_without_query_the_first_and_the_last_lines():
    assert card_view(LINES, 40, len) == [0, 1, 8, 9]
    head, tail, hidden = cap_lines(LINES, 40, len)
    assert (head, tail, hidden) == (LINES[: 2], LINES[8 :], 6)

def test_the_best_scored_lines_in_card_order():
    scores = {i : float(i % 3 == 0) + i / 100 for i in range(10)}      # 9, 6, 3, 0 then the others
    assert card_view(LINES, 30, len, scores = scores) == [3, 6, 9]
    # a pointer kept first, then the most recent lines, then the scores
    assert card_view(LINES, 30, len, scores = scores, keep = [1]) == [1, 6, 9]
    assert card_view(LINES, 30, len, scores = scores, recent = 2) == [6, 8, 9]
    # a line without score (written since the last embedding) is among the newest : first
    del scores[4]
    assert card_view(LINES, 30, len, scores = scores) == [4, 6, 9]

def test_a_line_that_does_not_fit_leaves_room_for_a_shorter_one():
    lines  = ['a' * 30, 'b' * 5, 'c' * 5]
    assert card_view(lines, 12, len, scores = {0 : 1., 1 : .5, 2 : .1}) == [1, 2]

def test_the_skipped_lines_are_never_kept():
    scores = {i : 1. - i / 10 for i in range(10)}
    assert card_view(LINES, 30, len, scores = scores, skip = [0, 1]) == [2, 3, 4]
    assert card_view(LINES, 30, len, scores = scores, skip = [0, 1], keep = [9]) == [2, 3, 9]
    assert card_view(LINES, 30, len, skip = range(9)) == [9]

def test_the_scores_of_the_lines_of_a_card():
    store = CardStore(None)
    store.seed([{'name' : 'velo', 'content' : '- Un velo bleu.\n- Un jardin.\n- Un chat.'}])
    embedder = indexed(store)
    scores = line_scores(store, store.get('velo'), embedder.embed(['mon velo']))
    assert set(scores) == {0, 1, 2} and max(scores, key = scores.get) == 0
    assert line_scores(store, store.get('velo'), None) == {} and line_scores(None, store.get('velo'), [[1.]]) == {}

def test_the_pointers_of_a_card():
    current = state(
        card('user', '- Prénom : anna. #user', '- Musique : fiche user-musique. #user', '- Voir nausicaa. #user'),
        card('user-musique', '- Satie. #user-musique', parent = 'user'), card('nausicaa', '- Soeur.')
    )
    assert pointer_lines(current.cards['user'], current, PROMPTS) == [1]
    assert pointer_lines(current.cards['nausicaa'], current, PROMPTS) == [] and pointer_lines(current.cards['user'], None) == []

def test_cap_lines_keeps_the_first_and_the_last_lines():
    lines = ['a' * 10] * 10
    assert cap_lines(lines, 1000, len) == (lines, [], 0)
    head, tail, hidden = cap_lines(['{}{}'.format(i, 'x' * 9) for i in range(10)], 40, len)
    assert [l[0] for l in head] == ['0', '1'] and [l[0] for l in tail] == ['8', '9'] and hidden == 6
    head, tail, hidden = cap_lines(['x' * 50, 'y' * 8, 'z' * 5], 20, len)      # at least one first line
    assert head == ['x' * 50] and tail == ['z' * 5] and hidden == 1
