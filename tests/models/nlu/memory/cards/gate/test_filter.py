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

""" The deterministic filter of the gate (`cards/gate/filter.py`) : the terms of a conversation (its people, its cards
of a person, the aliases of `user`, never the agent), the patterns of `caps` (words, segments of a slug, `*`, a cap per
layer) and the caps of a line (an address : private, a pattern : its cap, a name : `names`, the lowest of them) and of a
card (its name, its description). """

import pytest

from models.nlu.memory.cards import Layer
from models.nlu.memory.cards.gate import card_cap, compile_caps, line_cap, private_terms
from models.nlu.memory.cards.gate.filter import DOMAIN, EMAIL, NAME, PATTERN, URL, lowest

LAYERS = [Layer('public'), Layer('protected', access = 'announced')]

from .._helpers import card, state

def test_the_terms_of_a_conversation():
    current = state(
        card('user', '- Pharmacienne.', aliases = ['Lili']), card('nausicaa-martin', '- Soeur.', kind = 'person', aliases = ['Nausicaä']),
        card('jardin', '- Tomates.'), card('agent', '- Aime le thé.')
    )
    assert private_terms(current, people = ['Anna', 'discord:42'], agent = 'Totoro') == ['anna', 'discord 42', 'lili', 'nausicaa', 'nausicaa martin']
    assert 'totoro' not in private_terms(state(card('totoro', kind = 'person')), agent = 'Totoro')

def test_the_caps_of_a_line():
    terms = ['anna', 'nausicaa']
    assert line_cap("- Aime l'automne. #totoro", terms = terms) == ('open', None)
    assert line_cap('- Aime parler avec Anna le soir. #totoro', terms = terms) == (None, NAME)
    assert line_cap('- Aime parler avec Anna le soir. #totoro', terms = terms, names = 'announced') == ('announced', NAME)
    assert line_cap('- Aime la pâtisserie (aliceberg). #totoro', terms = terms) == ('open', None)
    assert line_cap('- Aime le site https://exemple.org. #totoro', terms = terms, names = 'announced') == (None, URL)
    assert line_cap('- Écrit à totoro@exemple.org. #totoro', terms = terms) == (None, EMAIL)
    assert line_cap('- Aime le nom de domaine totoro.example.org. #totoro', terms = terms) == (None, DOMAIN)
    assert line_cap('- Aime les fruits, etc. et les légumes. #totoro', terms = terms) == ('open', None)

def test_the_patterns_of_caps():
    caps = compile_caps({'private' : ['*fantasm*', 'jean pierre'], 'protected' : ['pazu']}, LAYERS)
    assert line_cap('- Ses fantasmes du soir. #totoro', caps = caps, names = 'announced') == (None, PATTERN)
    assert line_cap('- Lit Jean-Pierre Vernant. #totoro', caps = caps) == (None, PATTERN)
    # the theme of a line : a card waiting for it
    assert line_cap('- Un jeu. #totoro-fantasmes-jeu', caps = caps) == (None, PATTERN)
    assert line_cap('- Aime les quenelles. #totoro', caps = caps) == ('open', None)
    # a pattern under a layer : at most its access
    assert line_cap('- Parle de Pazu. #totoro', caps = caps) == ('announced', PATTERN)

def test_the_lowest_cap_wins():
    caps = compile_caps({'protected' : ['pazu'], 'private' : ['tenue*']}, LAYERS)
    assert line_cap('- La tenue choisie par Pazu. #totoro', caps = caps) == (None, PATTERN)
    # a name capped private by `names` is lower than a pattern capped announced
    assert line_cap('- Parle de Pazu avec Anna. #totoro', terms = ['anna'], caps = caps) == (None, NAME)
    assert line_cap('- Parle de Pazu avec Anna. #totoro', terms = ['anna'], caps = caps, names = 'announced') == ('announced', PATTERN)

def test_the_option_caps():
    assert compile_caps({}, LAYERS) == () and compile_caps(None) == ()
    for caps in ({'secret' : ['x']}, {'private' : 'pazu'}, {'private' : ['*']}, ['pazu']):
        with pytest.raises(ValueError): compile_caps(caps, LAYERS)
    assert [cap for cap, _ in compile_caps({'protected' : ['a'], 'private' : ['b']}, [('protected', 'announced')])] == [None, 'announced']

def test_the_caps_of_a_card():
    caps = compile_caps({'private' : ['*intim*'], 'protected' : ['*amour*']}, LAYERS)
    assert card_cap('totoro-gouts', 'Totoro : goûts', terms = ['anna'], caps = caps) == ('open', None)
    assert card_cap('totoro-moments-intimes', 'Totoro : moments', caps = caps) == (None, PATTERN)
    assert card_cap('totoro-relations', 'Ses moments intimes', caps = caps) == (None, PATTERN)
    assert card_cap('totoro-amours', '', caps = caps) == ('announced', PATTERN)
    assert card_cap('totoro-anna', '', terms = ['anna'], names = 'announced') == ('announced', NAME)
    assert card_cap('totoro-amis', 'Avec Anna', terms = ['anna']) == (None, NAME)
    assert lowest('open', 'announced') == 'announced' and lowest('announced', None) is None
