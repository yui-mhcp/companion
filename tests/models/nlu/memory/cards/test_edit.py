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

""" The tolerant passage replacement of `edit` (`tools/edit.py` : `apply_edit`, `find_passage`,
`dropped_lines`), the theme of a line kept by a replacement, and the application of an `edit` operation
(`Edit.apply` : a passage moved to a sub-card of the family) """

import pytest

from models.nlu.memory.cards import CardError, Operation
from models.nlu.memory.cards.tools.edit import (
    APPEND, EXACT, NORMALIZED, FUZZY, Edit, apply_edit, dropped_lines, find_passage
)

from ._helpers import card, state

CONTENT = '- Habite à Paris.\n- Travaille chez Sonaca.\n- Aime le thé.'
SOURCE  = {'unit' : 'u1', 'messages' : []}

##############################
#    Passage replacement     #
##############################

def test_exact_replacement():
    edit = apply_edit(CONTENT, '- Habite à Paris.', '- Habite à Bruxelles (avant : Paris).')
    assert edit.how == EXACT and edit.content.startswith('- Habite à Bruxelles (avant : Paris).\n- Travaille')

def test_append_and_erase():
    edit = apply_edit(CONTENT, None, '- Joue au tennis.')
    assert edit.how == APPEND and edit.content.endswith('- Aime le thé.\n- Joue au tennis.') and not edit.deleted
    edit = apply_edit(CONTENT, '- Travaille chez Sonaca.', '')
    assert edit.deleted and edit.content == '- Habite à Paris.\n- Aime le thé.'

def test_normalized_match_keeps_the_bullet():
    edit = apply_edit(CONTENT, 'habite a paris', 'Habite à Lyon.')
    assert edit.how == NORMALIZED and edit.content.startswith('- Habite à Lyon.\n')

def test_fuzzy_match_needs_a_single_candidate():
    start, stop, how, ratio = find_passage(CONTENT, '- Travaille chez Sonacca.')
    assert how == FUZZY and ratio >= 0.9 and CONTENT[start : stop] == '- Travaille chez Sonaca.'
    twins = '- Va au club le lundi.\n- Va au club le mardi.'
    assert find_passage(twins, '- Va au club le mercredi.')[0] is None

def test_no_match_gives_the_best_candidate():
    edit = apply_edit(CONTENT, '- Habite à Marseille depuis toujours.', 'x')
    assert not edit.matched and edit.content is None and edit.passage.startswith('- Habite à Paris.')

def test_dropped_lines():
    assert dropped_lines('- A quitté Paris.\n- Aime le thé.', '- A quitté Paris en 2026.') == ['- Aime le thé.']
    edit = apply_edit(CONTENT, '- Habite à Paris.\n- Travaille chez Sonaca.', '- Habite à Lyon.')
    assert edit.dropped == ['- Travaille chez Sonaca.']

##############################
#          Themes            #
##############################

THEMED = '- Habite à Rennes. #logement\n- Aime le thé. #gouts'

def test_the_theme_is_ignored_by_the_match():
    edit = apply_edit(THEMED, 'habite a rennes', '- Habite à Lyon. #logement')
    assert edit.how == NORMALIZED and edit.content.split('\n')[0] == '- Habite à Lyon. #logement'

def test_a_theme_left_after_an_exact_match_is_absorbed():
    """ `old` copied without the theme of its line : the theme is replaced with it, never left dangling """
    edit = apply_edit(THEMED, '- Habite à Rennes.', '- Habite à Lyon. #logement')
    assert edit.how == EXACT and edit.content.split('\n')[0] == '- Habite à Lyon. #logement'

def test_new_lines_inherit_the_theme_of_the_passage():
    edit = apply_edit(THEMED, '- Habite à Rennes. #logement', '- Habite à Lyon.\n- Partira à Lisbonne. #voyages')
    assert edit.content.split('\n')[: 2] == ['- Habite à Lyon. #logement', '- Partira à Lisbonne. #voyages']
    # an appended line has no passage : no theme
    assert apply_edit(THEMED, None, '- Joue du piano.').content.endswith('\n- Joue du piano.')

##############################
#     The `edit` operation   #
##############################

def _edit(name, old, new, description = None):
    return Operation(op = 'edit', target = name, data = {'name' : name, 'old' : old, 'new' : new, 'description' : description})

def test_apply_an_edit():
    current = state(card('user', '- Habite à Paris.', description = 'anna'))
    changed, edit = Edit.apply(current, _edit('user', '- Habite à Paris.', '- Habite à Lyon.', description = ' anna : ville '), t = 5., source = SOURCE)
    assert current.cards['user'] is changed and changed.version == 2 and changed.updated == 5.
    assert (changed.content, changed.description, edit.how) == ('- Habite à Lyon.', 'anna : ville', EXACT)

def test_a_passage_moved_to_a_sub_card_is_replaced_there():
    current = state(
        card('user', '- Pianiste.', description = 'anna'),
        card('user-musique', '- Aime Max Richter. #user-musique', parent = 'user', description = 'anna : musique')
    )
    changed, _ = Edit.apply(current, _edit('user', '- Aime Max Richter.', '- Aime Max Richter et Satie.', description = 'x'), t = 5., source = SOURCE)
    assert changed.name == 'user-musique' and changed.lines == ['- Aime Max Richter et Satie. #user-musique']
    assert changed.description == 'anna : musique' and current.cards['user'].version == 1   # the description is the named card's

def test_a_passage_moved_to_a_descendant_is_replaced_there():
    """ A sub-card searched in its own descendants (the tree of cards) """
    current = state(
        card('user', '- Pianiste.'),
        card('user-musique', '- Satie. #user-musique', parent = 'user'),
        card('user-musique-piano', '- Joue le mardi. #user-musique-piano', parent = 'user-musique')
    )
    changed, _ = Edit.apply(current, _edit('user-musique', '- Joue le mardi.', '- Joue le jeudi.'), t = 5., source = SOURCE)
    assert changed.name == 'user-musique-piano' and changed.lines == ['- Joue le jeudi. #user-musique-piano']
    changed, _ = Edit.apply(current, _edit('user', '- Joue le jeudi.', '- Joue le vendredi.'), t = 6., source = SOURCE)
    assert changed.name == 'user-musique-piano'

def test_an_edit_that_cannot_apply():
    current = state(card('user', '- Habite à Paris.'))
    with pytest.raises(CardError) as error:
        Edit.apply(current, _edit('user', '- Habite à Marseille.', '- x.'), t = 5., source = SOURCE)
    assert error.value.code == 'no_match' and error.value.details['best_candidate'] == '- Habite à Paris.'
    with pytest.raises(CardError) as error:
        Edit.apply(current, _edit('nausicaa', None, '- x.'), t = 5., source = SOURCE)
    assert error.value.code == 'unknown_card'
    # a default card of the writer (not in the state yet) is edited from its `base`
    base = state(card('nausicaa', version = 0))
    assert Edit.apply(current, _edit('nausicaa', None, '- Soeur.'), t = 5., source = SOURCE, base = base)[0].version == 1
