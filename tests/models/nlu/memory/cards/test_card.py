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

""" The data model of the cards (`cards/card.py`) : the versions (`Versioned` : `new`, `next`, `copy`, the
projection of a journal record), `Card`, `AgendaEntry`, `CardState` and `Operation` """

import pytest

from models.nlu.memory.cards import CANCELLED, OK, REJECTED, AgendaEntry, Card, CardError, CardState, Operation
from models.nlu.memory.cards.card import call_key

SOURCE = {'unit' : 'u1', 'messages' : ['m1']}

##############################
#          Versions          #
##############################

def test_new_and_next_versions():
    card = Card.new(t = 10., source = SOURCE, name = 'nausicaa', content = '- Vit à Rennes.')
    assert (card.version, card.created, card.updated, card.sources) == (1, 10., 10., [SOURCE])

    other = {'unit' : 'u2', 'messages' : []}
    nxt   = card.next(t = 20., source = other, content = '- Vit à Lyon.')
    assert (nxt.version, nxt.created, nxt.updated, nxt.sources) == (2, 10., 20., [SOURCE, other])
    assert nxt.content == '- Vit à Lyon.' and card.content == '- Vit à Rennes.' and card.sources == [SOURCE]
    # a default card (never committed) gets its creation time at its first version
    assert Card('user').next(t = 30., source = SOURCE).created == 30.

def test_copy_never_shares_a_list():
    card = Card('nausicaa', aliases = ['Nausicaä'], sources = [SOURCE])
    copy = card.copy(description = 'Nausicaä')
    copy.aliases.append('Lili')
    copy.sources.append(SOURCE)
    assert card.aliases == ['Nausicaä'] and card.sources == [SOURCE] and copy.description == 'Nausicaä'
    # an attribute out of the fields (e.g. a cache) never reaches the copy
    card.__dict__['_cache'] = ['x']
    assert card.copy().aliases == ['Nausicaä'] and '_cache' not in card.copy().__dict__

def test_the_projection_of_journal_records():
    first  = {'state' : {'kind' : 'person', 'description' : 'Nausicaä', 'aliases' : [], 'content' : '- A.'}, 'version' : 1, 't' : 5., 'unit' : 'u1', 'messages' : ['m1']}
    second = {'state' : {** first['state'], 'content' : '- B.', 'status' : 'active'}, 'version' : 2, 't' : 8., 'unit' : 'u2', 'messages' : None}
    v1 = Card.from_journal(None, first, name = 'nausicaa')
    v2 = Card.from_journal(v1, second, name = 'nausicaa')       # a key of the state that is no field is ignored
    assert (v1.version, v1.created, v1.updated) == (1, 5., 5.)
    assert (v2.content, v2.version, v2.created, v2.updated) == ('- B.', 2, 5., 8.)
    assert v2.sources == [{'unit' : 'u1', 'messages' : ['m1']}, {'unit' : 'u2', 'messages' : []}]

    entry = AgendaEntry.from_journal(None, {'state' : {'when' : '2027-01-01', 'text' : 'Garage'}, 'version' : 1, 't' : 1.}, id = 'A1')
    assert (entry.id, entry.when, entry.status, entry.created) == ('A1', '2027-01-01', 'planned', 1.)

##############################
#      Cards and state       #
##############################

def test_card():
    card = Card('user-piano', content = '- Joue du piano.\n\n  \n- Depuis 2020.', parent = 'user')
    assert card.lines == ['- Joue du piano.', '- Depuis 2020.']
    assert card.state() == {'kind' : 'topic', 'description' : '', 'aliases' : [], 'content' : card.content, 'parent' : 'user'}
    assert 'parent' not in Card('nausicaa').state() and 'themes' not in Card('nausicaa').state()
    themed = card.copy(themes = {'user-piano-concerts' : 'Ses concerts'})
    assert themed.state()['themes'] == {'user-piano-concerts' : 'Ses concerts'}
    # a copy owns its dicts (a state is never mutated through another version)
    other = themed.copy()
    other.themes['x'] = 'y'
    assert 'x' not in themed.themes

def test_the_tree_of_a_state():
    current = CardState(cards = {c.name : c for c in [
        Card('user'), Card('user-projet', parent = 'user'), Card('user-projet-tenues', parent = 'user-projet'),
        Card('user-piano', parent = 'user'), Card('nausicaa')
    ]})
    assert [c.name for c in current.children('user')] == ['user-projet', 'user-piano']
    assert [c.name for c in current.family('user')] == ['user-projet', 'user-projet-tenues', 'user-piano']
    assert current.root_of('user-projet-tenues') == 'user' and current.root_of('nausicaa') == 'nausicaa' and current.root_of('x') == 'x'
    assert [current.depth(n) for n in ('user', 'user-projet', 'user-projet-tenues')] == [0, 1, 2]

def test_agenda_entry():
    entry = AgendaEntry('A1', '2027-01-15', 'Dentiste')
    assert entry.is_planned and not entry.copy(status = CANCELLED).is_planned
    assert entry.state() == {'when' : '2027-01-15', 'until' : None, 'text' : 'Dentiste', 'status' : 'planned'}

def test_card_state():
    root, sub = Card('user', version = 3), Card('user-piano', parent = 'user', version = 1)
    state = CardState(cards = {'user' : root, 'user-piano' : sub, 'nausicaa' : Card('nausicaa')}, agenda = {
        'A1' : AgendaEntry('A1', '2027-01-01', 'Un'), 'A3' : AgendaEntry('A3', '2027-01-03', 'Trois', status = CANCELLED)
    })
    assert state.family('user') == [sub] and state.family('nausicaa') == []
    assert [entry.id for entry in state.planned()] == ['A1']
    assert state.next_entry_id() == 'A4'                     # after every id, cancelled ones included
    assert state.versions() == {'user' : 3, 'user-piano' : 1, 'nausicaa' : 0}

    copy = state.copy()
    copy.cards['marc'] = Card('marc')
    assert 'marc' not in state.cards and copy.cards['user'] is root

##############################
#         Operations         #
##############################

def test_the_identity_of_a_call():
    op = Operation(op = 'edit', target = 'user', args = {'old' : None, 'new' : '- x.'}, evidence = ['T1'])
    assert op.key == call_key('edit', 'user', {'new' : '- x.', 'old' : None})
    # the evidence is not part of the identity
    assert Operation(op = 'edit', target = 'user', args = {'old' : None, 'new' : '- x.'}, evidence = ['T3']).key == op.key

def test_a_rejected_operation():
    op = Operation(op = 'edit', target = 'user', args = {'old' : 'x'}, rank = 4)
    assert op.accepted and op.status == OK
    op.reject(CardError('no_match', 'not found', best_candidate = '- y.'))
    assert (op.status, op.error, op.message, op.rank) == (REJECTED, 'no_match', 'not found', None)
    assert op.args == {'old' : 'x', 'best_candidate' : '- y.'} and not op.accepted

def test_an_operation_record():
    op = Operation(op = 'plan', target = 'A2', args = {'text' : 'Dentiste'}, data = {'when' : '2027-01-01'}, rank = 0)
    record = op.to_record()
    assert Operation.from_record({** record, 'unknown' : 1}) == op
    with pytest.raises(TypeError): Operation.from_record({'target' : 'A2'})
