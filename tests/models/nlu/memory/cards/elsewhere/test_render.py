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

""" What the agent reads of the cards of another conversation (`cards/elsewhere/render.py`) : where a source is, the
group of the index, a read restricted to the family of a borrowed root, its pointers prefixed (never the words of its
lines). """

from models.nlu.memory.cards.elsewhere import render
from models.nlu.memory.cards.reader import render as reader_render

from .._helpers import card, state

SOURCE  = {'prefix' : 'nausicaa', 'conv' : 'nausicaa', 'kind' : 'group', 'handle' : 'stats', 'description' : 'révisions',
           'names' : ['Nausicaä', 'Haku'], 'more' : 2, 'roots' : ['nous']}

def _state():
    return state(
        card('nous', '- On est nous-mêmes ici.', '- Voir nous-moments.', description = 'Totoro et le salon'),
        card('nous-moments', '- La soirée jeux.', parent = 'nous', aliases = ['souvenirs']),
        card('haku', '- Aime le jazz.')
    )

def test_where_a_source_is():
    texts = render.get_texts('fr')
    text  = render.source_text(SOURCE, texts)
    assert texts['room'] in text and 'Nausicaä, Haku' in text and '2' in text and 'révisions' in text
    assert texts['handle'].format(handle = 'stats') in text
    assert texts['handle'].format(handle = 'stats') not in render.source_text(SOURCE, texts, handle = False)
    bare  = render.source_text({'kind' : 'dm', 'names' : [], 'more' : 0, 'description' : None}, texts)
    assert bare == texts['dm']
    assert render.prefixed(SOURCE, 'nous') == 'nausicaa:nous'

def test_the_index_lists_the_borrowed_roots_only():
    texts = render.get_texts('en')
    entry = render.index_entry([(SOURCE, _state())], texts)
    assert entry.startswith(texts['intro']) and 'nausicaa:nous' in entry and 'Totoro et le salon' in entry
    # the handle is already the prefix of the name
    assert texts['handle'].format(handle = 'stats') not in entry
    assert 'haku' not in entry and 'nous-moments' not in entry
    assert render.index_entry([], texts) is None

def test_a_read_is_restricted_to_the_family_of_a_borrowed_root():
    texts, reader_texts = render.get_texts('fr'), reader_render.get_texts('fr')
    assert render.readable_names(_state(), ['nous']) == ['nous', 'nous-moments']

    card_, text = render.read_source(_state(), SOURCE, 'nous', texts, reader_texts)
    assert card_.name == 'nous' and 'nausicaa:nous-moments' in text
    # the words of a line are never prefixed, only the name of a child in a pointer
    assert 'nous-mêmes' in text and 'nausicaa:nous-mêmes' not in text
    # by an alias, a normalized form ; never a card out of the family
    assert render.read_source(_state(), SOURCE, 'souvenirs', texts, reader_texts)[0].name == 'nous-moments'
    assert render.read_source(_state(), SOURCE, 'Nous Moments', texts, reader_texts)[0].name == 'nous-moments'
    missing, text = render.read_source(_state(), SOURCE, 'haku', texts, reader_texts)
    assert missing is None and 'jazz' not in text and 'nausicaa:nous-moments' in text

def test_a_long_card_is_read_by_its_view():
    texts, reader_texts = render.get_texts('fr'), reader_render.get_texts('fr')
    long  = state(card('nous', * ['- Ligne {}.'.format(i) for i in range(40)]))
    count = lambda text: len(text.split())
    _, text = render.read_source(long, SOURCE, 'nous', texts, reader_texts, budget = 20, count = count)
    assert '- Ligne 0.' in text and '- Ligne 39.' in text and '- Ligne 20.' not in text

def test_a_pointer_to_a_deeper_card_is_prefixed_too():
    """ A pointer of a borrowed root to a grandchild (lines routed to it) : its name prefixed, like a child's """
    current = state(
        card('nous', '- Voir nous-moments.', '- Voir aussi nous-moments-jeux.', description = 'Totoro et le salon'),
        card('nous-moments', '- La soirée jeux.', parent = 'nous'),
        card('nous-moments-jeux', '- Le quiz.', parent = 'nous-moments')
    )
    _, text = render.read_source(current, SOURCE, 'nous', render.get_texts('fr'), reader_render.get_texts('fr'))
    assert 'nausicaa:nous-moments-jeux' in text and 'nausicaa:nous-moments.' in text
