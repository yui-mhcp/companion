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

""" The compact rendering of the sub-cards (`cards/compact.py`) : the plain descriptions, the pointers folded into one
line (rendered by `read` and its views, measured by the caps), the index naming the plain sub-cards together """

import pytest

from models.nlu.memory.cards import USER, Grouping, display_names
from models.nlu.memory.cards.compact import (
    ALL, COMPACT, NONE, PLAIN, compact_lines, compact_pointers, is_plain, pointed_card, resolve_compact
)
from models.nlu.memory.cards.elsewhere import render as elsewhere
from models.nlu.memory.cards.reader import render
from models.nlu.memory.cards.reader.render import FrozenSections, freeze, read_card
from models.nlu.memory.cards.render import index_within
from models.nlu.memory.cards.writer.prompts import POINTER

from ._helpers import card, state

FR      = render.get_texts('fr')
NAMES   = display_names('Totoro', 'Anna')

def _pointer(topic, name, owner = 'nous', lang = 'fr'):
    return '{} #{}'.format(POINTER[lang].format(topic = topic, name = name), owner)

def _tree(* more):
    return state(
        card(
            'nous', '- Le début. #nous', _pointer('Jeux', 'nous-jeux'), _pointer('Rituels', 'nous-rituels'), '- Le milieu. #nous',
            _pointer('Méthode', 'nous-methode', lang = 'en'), _pointer('Voyages', 'nous-voyages'), '- La fin. #nous', * more,
            description = 'notre relation'
        ),
        card('nous-jeux', '- x.', parent = 'nous', description = 'nous : jeux'),
        card('nous-rituels', '- x.', parent = 'nous', description = 'nous : rituels'),
        card('nous-methode', '- x.', parent = 'nous', description = 'nous : méthode'),
        card('nous-voyages', '- x.', parent = 'nous', description = 'Le Japon en 2027')
    )

@pytest.mark.parametrize('name, description, plain', [
    ('user-films', 'Anna : films', True), ('user-films', 'Anna: films', True), ('user-films', 'Films', True),
    ('user-films', '', True), ('user-methode-travail', 'Anna : méthode travail', True),
    ('user-films', 'Anna : films de Ghibli', False), ('user-films', 'Ses films préférés', False)
])
def test_a_plain_description_only_repeats_the_name(name, description, plain):
    assert is_plain(card(name, description = description, parent = USER)) is plain

def test_a_pointer_has_the_exact_form_of_the_grouping():
    assert pointed_card(_pointer('Jeux', 'nous-jeux'), 'nous') == 'nous-jeux'
    assert pointed_card(_pointer('Jeux', 'nous-jeux', lang = 'en'), 'nous') == 'nous-jeux'
    assert pointed_card(_pointer('Nos soirées', 'nous-jeux'), 'nous') is None
    assert pointed_card('- On adore les quiz, voir nous-jeux. #nous', 'nous') is None

def test_the_pointers_to_the_plain_children_become_one_line():
    current  = _tree('- On adore les quiz, voir nous-jeux. #nous')
    lines    = current.cards['nous'].lines
    pointers = compact_pointers(current.cards['nous'], current, 'fr')
    assert (pointers.first, pointers.folded) == (1, {2, 4}) and len(pointers.lines) == len(lines)
    # the line of the sub-cards at the place of the first pointer, a described child and any other line as they are
    assert pointers.rendered[1].endswith(' nous-jeux, nous-rituels, nous-methode')
    assert [line for i, line in enumerate(pointers.rendered) if i != 1] == [lines[i] for i in (0, 3, 5, 6, 7)]

def test_the_modes():
    assert resolve_compact(None) == resolve_compact(False) == COMPACT == {'index' : NONE, 'pointers' : NONE}
    assert resolve_compact('plain') == {'index' : PLAIN, 'pointers' : PLAIN}
    assert resolve_compact({'pointers' : 'all'}) == {'index' : NONE, 'pointers' : ALL}
    for wrong in (True, 'some', {'index' : 'some'}, {'cards' : 'all'}):
        with pytest.raises(ValueError): resolve_compact(wrong)

def test_every_pointer_becomes_one_line_in_the_mode_all():
    current = _tree('- On adore les quiz, voir nous-jeux. #nous')
    card_   = current.cards['nous']
    lines   = compact_lines(card_, current, 'fr', mode = ALL)
    # a described child too, a line telling something else as it is
    assert lines[1].endswith(' nous-jeux, nous-rituels, nous-methode, nous-voyages') and len(lines) == len(card_.lines) - 3
    assert card_.lines[-1] in lines
    assert compact_lines(card_, current, 'fr', mode = NONE) == card_.lines

def test_nothing_to_compact():
    current = _tree()
    assert compact_pointers(current.cards['nous-jeux'], current) is None and compact_pointers(current.cards['nous'], None) is None
    # a grandchild is not a direct child, a single pointer is as short
    deeper  = state(
        card('nous', _pointer('Jeux', 'nous-jeux'), _pointer('Jeux quiz', 'nous-jeux-quiz')),
        card('nous-jeux', '- x.', parent = 'nous'), card('nous-jeux-quiz', '- x.', parent = 'nous-jeux')
    )
    assert compact_lines(deeper.cards['nous'], deeper) == deeper.cards['nous'].lines
    # a pinned card : its pointers are not rendered
    pinned  = state(
        card(USER, _pointer('Films', 'user-films', USER), _pointer('Jeux', 'user-jeux', USER)),
        card('user-films', '- x.', parent = USER), card('user-jeux', '- x.', parent = USER)
    )
    assert compact_pointers(pinned.cards[USER], pinned) is None

def test_read_renders_the_compact_pointers():
    current = _tree()
    kwargs  = {'frozen' : FrozenSections(), 'names' : NAMES, 'lang' : 'fr'}
    plain   = read_card(current, 'nous', FR, ** kwargs)[2]
    text    = read_card(current, 'nous', FR, compact = PLAIN, ** kwargs)[2]
    assert len(plain.split('\n')) - len(text.split('\n')) == 2 and '#nous' not in text
    assert 'nous-jeux, nous-rituels, nous-methode' in text and 'fiche nous-voyages' in text
    # a view : the folded lines are not counted as hidden
    text    = read_card(current, 'nous', FR, compact = PLAIN, view = lambda card: ([0, 1], 0), ** kwargs)[2]
    assert text.split('\n')[-1] == FR['view_hidden'].format(n = 3)
    text    = read_card(current, 'nous', FR, compact = PLAIN, view = lambda card: ([0, 1, 3, 5], 1), ** kwargs)[2]
    assert text.split('\n')[-1] == FR['view_prefetched'].format(n = 1) and 'La fin' not in text

def test_the_cards_of_another_conversation_are_compacted_then_prefixed():
    source  = {'prefix' : 'salon', 'conv' : 'salon', 'kind' : 'group', 'roots' : ['nous']}
    for budget in (None, 30):
        _, text = elsewhere.read_source(
            _tree(), source, 'nous', elsewhere.get_texts('fr'), FR, lang = 'fr', compact = PLAIN, budget = budget,
            count = lambda text: len(text.split())
        )
        assert 'salon:nous-jeux, salon:nous-rituels, salon:nous-methode' in text

def test_a_card_is_measured_as_rendered():
    current = _tree()
    count   = lambda text: len(text.split('\n'))
    grouping = Grouping(count = count, cap = lambda card: 5, compact = compact_lines)
    assert grouping.size(current.cards['nous'], current) == 5 and not grouping.over_cap(current.cards['nous'], current)
    assert Grouping(count = count, cap = lambda card: 5).over_cap(current.cards['nous'], current)

def test_the_index_names_the_plain_children_together():
    current = state(
        card(USER, '- Pharmacienne.', description = 'Anna'),
        card('user-films', '- x.', parent = USER, description = 'Anna : films', updated = 3.),
        card('user-musique', '- x.', parent = USER, description = 'Anna : musique', updated = 2.),
        card('user-travail', '- x.', parent = USER, description = 'La pharmacie', updated = 1.),
        card('velo', '- x.', description = 'Vélo')
    )
    text, entries, omitted = render.render_memory_index(current, FR, names = NAMES, compact = PLAIN)
    assert text == '[Anna]\n- user-films, user-musique\n- user-travail — La pharmacie\n\n[topic]\n- velo — Vélo'
    assert (entries, omitted) == (4, {})
    assert '— Anna : films' in render.render_memory_index(current, FR, names = NAMES)[0]
    # every sub-card named, a root keeps its entry
    assert render.render_memory_index(current, FR, names = NAMES, compact = ALL)[0] == \
        '[Anna]\n- user-films, user-musique, user-travail\n\n[topic]\n- velo — Vélo'
    # the listing of the sub-cards
    listing = render.render_children(current, current.cards[USER], FR, compact = PLAIN).split('\n')
    assert listing[-2 :] == ['- user-films, user-musique', '- user-travail — La pharmacie']
    # the template is told
    assert freeze(current, FR, names = NAMES, compact = PLAIN).items['memory_index']['compact']
    assert 'compact' not in freeze(current, FR, names = NAMES).items['memory_index']

def test_a_name_costs_its_name_only():
    cards = [card(name, parent = 'x', description = name) for name in ('aa', 'bb', 'cc')]
    cost  = lambda ** kwargs: index_within(cards, 22, len, key = lambda c: c.name, ** kwargs)
    # `[topic]` and the blank line (8), `- aa` (4), then `, bb` (4)
    assert [c.name for c in cost(plain = is_plain)[0]] == ['aa', 'bb', 'cc'] and cost()[1] == 2
