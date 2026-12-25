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

""" The members of a room and their cards of a person (`people.py`) : the card of a member (bound, named by their name,
carrying it as an alias, else a new name never taken nor reserved), the participants of a unit, and the binding of the
commit (a card bound once, a new name of its member added to its aliases, a card of another member never touched) """

from models.nlu.conversations import HEARD, Message
from models.nlu.memory.utils import Unit
from models.nlu.memory.cards.people import bind, bound_card, card_for, participants

from ._helpers import T, TZ, card, state

def room_unit(* messages, unit_id = 'c/s/m1'):
    """ A unit of a room : `messages` are `(author, user_id, text)` (`author = None` : the agent), `(…, 'heard')` heard """
    built = []
    for i, message in enumerate(messages):
        author, user_id, text = message[: 3]
        metadata = {HEARD : True} if len(message) > 3 and message[3] == 'heard' else {}
        built.append(Message(
            role = 'assistant' if author is None else 'user', content = text, user = author, user_id = user_id,
            time = T + i, id = 'm{}'.format(i + 1), metadata = metadata
        ))
    return Unit(id = unit_id, conv = 'c', session = 's', messages = built, lang = 'fr', tz = TZ, kind = 'group')

def test_the_card_of_a_member():
    s = state(
        card('nausicaa', '- Infirmière.', kind = 'person', person = 'u1'),
        card('haku', '- Kiné.', kind = 'person'),
        card('porco', '- Dessinateur.', kind = 'person', aliases = ['Marco']),
        card('ines', '- Un projet.', kind = 'topic')
    )
    assert bound_card(s, 'u1') == 'nausicaa'
    assert card_for(s, 'u1', 'Nausicaä la grande') == 'nausicaa'          # bound : whatever the name
    assert card_for(s, 'u2', 'Haku') == 'haku'                            # unbound card of a person named by the slug
    assert card_for(s, 'u3', 'Marco') == 'porco'                          # an alias
    assert card_for(s, 'u4', 'Nausicaä') == 'nausicaa2'                   # `nausicaa` is bound to another member : never `nausicaa-2`
    assert card_for(s, 'u5', 'Inès') == 'ines2'                           # `ines` is not a card of a person
    assert card_for(s, 'u6', 'Totoro', reserved = ['totoro', 'salon']) == 'totoro2'
    assert card_for(s, 'u7', 'Salon', reserved = ['salon']) == 'salon2'
    assert card_for(s, 'u8', '🎲') == 'u8'                      # no slug of the name : the key
    assert card_for(s, 'u9', 'Mei', taken = ['mei']) == 'mei2'

def test_the_participants_of_a_unit():
    unit_ = room_unit(
        ('Haku', 'u2', 'Salut'), ('Nausicaä', 'u1', 'Coucou', 'heard'), (None, None, 'Bonjour'), ('Haku', 'u2', 'Ça va ?'),
        ('Mei', 'u3', 'Moi aussi'), ('Mei', None, 'Sans compte')
    )
    s = state(card('nausicaa', '- Infirmière.', kind = 'person', person = 'u1'))
    found = participants(unit_, s)
    assert [(p.key, p.name, p.card, p.exists) for p in found] == [
        ('u2', 'Haku', 'haku', False), ('u1', 'Nausicaä', 'nausicaa', True), ('u3', 'Mei', 'mei', False), ('Mei', 'Mei', 'mei2', False)
    ]
    assert [turn.speaker for turn in unit_.turns()] == ['u2', 'u1', None, 'u2', 'u3', 'Mei']

def test_the_binding_of_the_commit():
    s = state(
        card('nausicaa', '- Infirmière.', kind = 'person'),
        card('haku', '- Kiné.', kind = 'person', person = 'u2'),
        card('porco', '- Dessinateur.', kind = 'person', person = 'u3', aliases = ['Marco']),
        card('projet', '- Un projet.', kind = 'project')
    )
    source = {'unit' : 'c/s/m1', 'messages' : []}
    changed = {c.name : c for c in bind(s, [
        ['u1', 'Nausicaä', 'nausicaa'],     # unbound card of a person : bound (its name is its slug : no alias)
        ['u2', 'Haku', 'haku'],             # already bound, same name : unchanged
        ['u3', 'Rosso', 'porco'],           # bound, a new name : an alias
        ['u4', 'Haku', 'haku'],             # bound to another member : never touched
        ['u5', 'Projet', 'projet'],         # not a card of a person
        ['u6', 'Mei', 'mei']                # no card : nothing to bind
    ], t = T, source = source)}
    assert set(changed) == {'nausicaa', 'porco'}
    assert changed['nausicaa'].person == 'u1' and changed['nausicaa'].aliases == [] and changed['nausicaa'].version == 2
    assert changed['porco'].person == 'u3' and changed['porco'].aliases == ['Marco', 'Rosso']
    assert changed['nausicaa'].content == '- Infirmière.'
    assert 'person' in changed['nausicaa'].state() and 'person' not in card('x', '- a').state()
