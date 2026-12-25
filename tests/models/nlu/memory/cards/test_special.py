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

""" The special cards (`cards/special/`) : the registry (the pinned ones in order), the name of the identity
card as the model reads and writes it, the displayed names of the pinned cards, the family of a card, the
readable cards and the default cards created at their first need """

import pytest

from models.nlu.memory.cards import (
    AGENDA, AGENT, DOCUMENTS, USER, agent_card_name, display_names, get_special, pinned_names, readable_cards, special_cards
)
from models.nlu.memory.cards.special import family_root, parent_for

from ._helpers import PROMPTS, card, state

def test_the_registry():
    assert pinned_names() == [AGENT, USER]
    assert [special.name for special in special_cards()] == [AGENT, USER, AGENDA, DOCUMENTS]
    assert get_special('nausicaa') is None and get_special(None) is None and get_special(AGENDA).name == AGENDA

@pytest.mark.parametrize('agent, name', [
    ('Totoro', 'totoro'), ('Élise Martin', 'elise-martin'), (None, AGENT), ('', AGENT), ('User', AGENT), ('Agenda', AGENT),
    ('!!', AGENT)
])
def test_agent_card_name(agent, name):
    assert agent_card_name(agent) == name

def test_display_names():
    assert display_names('Totoro', 'Anna') == {AGENT : 'totoro', USER : 'Anna'}
    assert display_names() == {AGENT : AGENT}

def test_family_root():
    current = state(card('user'), card('user-piano', parent = 'user'), card('nausicaa'))
    assert family_root('user-piano', current) == 'user' and family_root('nausicaa', current) == 'nausicaa'
    # a new card in the namespace of a pinned one joins its family (the identity card under its displayed name)
    assert family_root('user-musique', current) == 'user' and family_root('totoro-tenues', current, 'totoro') == AGENT
    # a new card in the namespace of any existing card joins its tree
    assert family_root('nausicaa-travail', current) == 'nausicaa' and family_root('marc', current) == 'marc'

def test_parent_for():
    current = state(card('user'), card('user-projet', parent = 'user'), card('nausicaa'), card(AGENDA), card(AGENT))
    assert parent_for('user-projet-tenues', current) == 'user-projet' and parent_for('user-musique', current) == 'user'
    assert parent_for('nausicaa-travail', current) == 'nausicaa' and parent_for('marc', current) is None
    assert parent_for('totoro-tenues', current, 'totoro') == AGENT and parent_for('agenda-x', current) is None
    # a pinned card created at its first need
    assert parent_for('user-x', state(card('nausicaa'))) == 'user'

def test_readable_cards():
    current = state(card(AGENT), card(USER), card(AGENDA), card('nausicaa'), card('user-piano', parent = USER))
    assert [c.name for c in readable_cards(current)] == ['nausicaa', 'user-piano']

def test_the_default_cards():
    user  = get_special(USER).default('anna', PROMPTS)
    agent = get_special(AGENT).default('anna', PROMPTS)
    assert (user.name, user.kind, user.version) == (USER, PROMPTS.user_card['kind'], 0)
    assert user.description == PROMPTS.user_card['description'].format(user = 'anna')
    assert agent.description == PROMPTS.agent_card_data['description'].format(agent = 'Totoro') and not agent.lines
    assert get_special(AGENDA).default('anna', PROMPTS) is None
