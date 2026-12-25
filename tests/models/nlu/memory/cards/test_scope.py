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

""" `CardScope` : what a writing pass sees and writes — the main scope (every card out of the hidden families, the
agenda included) and the scope of a pass owning a family (its family only) : the `owned` rejections and their
messages, the root of a name, the anchors / index / selectable / linkable cards of a state, the snapshot of the pass
(the hidden families removed, the special cards and the root of its family created at their first need), its
variables, its description, and the scopes of the passes of a memory (`CardScope.of`). """

import pytest

from models.nlu.memory.cards import AGENDA, AGENT, USER, CardError, CardFamily, CardScope, OWNED, get_prompts
from models.nlu.memory.cards.scope import MESSAGES

from ._helpers import LENS_TEMPLATE, PROMPTS, card, seeded_store, state, text

FAMILY  = CardFamily('lens-x', kind = 'relation', description = 'la famille de test')
OTHER   = CardFamily('autre')
MAIN_SCOPE  = CardScope(hidden = [FAMILY, OTHER])
LENS_SCOPE  = CardScope(family = FAMILY, hidden = [OTHER])

STATE   = state(
    card(AGENT, '- Aime la pluie.'), card(USER, '- Infirmiere.'), card('velo', '- Bleu.'), card('lens-x', '- Un moment.'),
    card('lens-x-films', '- Un film.', parent = 'lens-x'), card('lens-x-velo', '- Un velo.', parent = 'lens-x')
)

def _names(cards):
    return [c.name for c in cards]

def test_visible_and_writable():
    assert CardScope().is_main and MAIN_SCOPE.is_main and not LENS_SCOPE.is_main
    assert MAIN_SCOPE.writable('velo') and MAIN_SCOPE.writable(AGENT) and MAIN_SCOPE.writable(AGENDA)
    assert not MAIN_SCOPE.visible('lens-x-films') and not MAIN_SCOPE.writable('lens-x') and not MAIN_SCOPE.writable('autre')
    assert LENS_SCOPE.writable('lens-x') and LENS_SCOPE.writable('lens-x-photos')
    assert not LENS_SCOPE.writable('velo') and not LENS_SCOPE.writable(AGENDA) and not LENS_SCOPE.writable(USER)
    # the main pass sees the family of a lens it does not hide (a single pass : nothing hidden)
    assert CardScope().writable('lens-x') and LENS_SCOPE.visible('velo') and not LENS_SCOPE.visible('autre-x')

def test_the_owned_rejections():
    assert LENS_SCOPE.error('lens-x-films') is None and MAIN_SCOPE.error('velo') is None
    error = LENS_SCOPE.error('velo', lang = 'fr')
    assert error.code == OWNED and error.message == text(MESSAGES['outside'], name = 'velo', root = 'lens-x')
    error = MAIN_SCOPE.error('lens-x', lang = 'en')
    assert error.code == OWNED and error.message == text(MESSAGES['foreign'], 'en', name = 'lens-x')
    # the displayed names
    error = LENS_SCOPE.error(AGENT, display = lambda name: 'totoro' if name == AGENT else name, lang = 'fr')
    assert error.message == text(MESSAGES['outside'], name = 'totoro', root = 'lens-x')
    with pytest.raises(CardError) as raised: LENS_SCOPE.check('velo')
    assert raised.value.code == OWNED

def test_the_root_of_a_name():
    assert LENS_SCOPE.root('lens-x-photos', STATE) == 'lens-x' and LENS_SCOPE.root('lens-x', STATE) == 'lens-x'
    assert MAIN_SCOPE.root('user-piano', STATE) == USER and MAIN_SCOPE.root('totoro-tenues', STATE, 'totoro') == AGENT
    assert MAIN_SCOPE.root('velo', STATE) == 'velo'

def test_the_parent_of_a_card():
    """ Its own for an existing card, the longest existing name of which it is in the namespace for a new one, a card
        of the owned family at least """
    assert MAIN_SCOPE.parent('user-piano', STATE) == USER and LENS_SCOPE.parent('lens-x-films-a', STATE) == 'lens-x-films'
    assert MAIN_SCOPE.parent('velo-pieces', STATE) == 'velo' and MAIN_SCOPE.parent('marc', STATE) is None
    assert LENS_SCOPE.parent('lens-x-photos', STATE) == 'lens-x' and LENS_SCOPE.parent('lens-x', STATE) is None

def test_the_cards_of_a_state():
    main = CardScope()      # the families not hidden : the cards of a single pass
    assert main.anchors(STATE) == [AGENT, USER] and LENS_SCOPE.anchors(STATE) == ['lens-x']
    assert _names(main.index_cards(STATE)) == ['velo', 'lens-x', 'lens-x-films', 'lens-x-velo']
    assert _names(LENS_SCOPE.index_cards(STATE)) == ['lens-x', 'lens-x-films', 'lens-x-velo']
    assert _names(LENS_SCOPE.selectable(STATE)) == ['lens-x-films', 'lens-x-velo'] == _names(LENS_SCOPE.linkable(STATE))
    never = CardScope(family = CardFamily('lens-x', name_bonus = 0))
    assert never.linkable(STATE) == [] and _names(never.selectable(STATE)) == ['lens-x-films', 'lens-x-velo']
    assert LENS_SCOPE.anchors(state(card('velo'))) == []

def test_the_snapshot_of_a_pass():
    store = seeded_store((AGENT, 'Totoro'), ('velo', 'le velo bleu'), ('lens-x-films', 'les films'), ('autre', 'autre'))
    main  = MAIN_SCOPE.snapshot(store, 'anna', PROMPTS)
    assert set(main.cards) == {AGENT, USER, 'velo'} and main.cards[USER].version == 0       # `user` created empty
    prompts = get_prompts('fr', agent = 'Totoro', template = LENS_TEMPLATE)
    lens  = LENS_SCOPE.snapshot(store, 'anna', prompts)
    assert set(lens.cards) == {AGENT, USER, 'velo', 'lens-x-films', 'lens-x'} and lens.cards['lens-x'].version == 0
    assert lens.cards['lens-x'].description == LENS_TEMPLATE['family_description']['fr'].format(user = 'anna', agent = 'Totoro')
    assert list(lens.cards)[-1] == 'lens-x' and 'lens-x' not in store.state.cards      # the store is never modified

def test_the_variables_and_the_description():
    assert MAIN_SCOPE.variables(PROMPTS) == {} and MAIN_SCOPE.describe() == {}
    assert LENS_SCOPE.variables(PROMPTS) == {'writer_family' : 'lens-x'}
    assert LENS_SCOPE.describe()['family'] == ['lens-x', 'relation']

def test_the_scopes_of_the_passes_of_a_memory():
    families = {'x' : FAMILY, 'y' : OTHER}
    assert CardScope.of(families) == CardScope(hidden = [FAMILY, OTHER])
    assert CardScope.of(families, 'x') == CardScope(family = FAMILY, hidden = [OTHER])
    assert CardScope.of({}) == CardScope()
