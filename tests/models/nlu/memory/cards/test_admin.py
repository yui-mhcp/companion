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

""" The administration of the cards of an agent (`cards/admin.py`) : the reads of a conversation (its lines shared
in the layers, the level of its cards at its gate, the layers a card may be shared in, its pointers) and the share of a
line by an admin — moved into a layer, decided by the admin in the log of the gate of its conversation (never proposed
again, never replayed), a line of a layer moved into another one, a decision waiting for its confirmation answered, the
line of a layer the conversation still hides replaced, and its refusals. """

import pickle

import pytest

from models.nlu.conversations import Conversation
from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.gate import GateLog, description_digest, line_key
from models.nlu.memory.cards.admin import ShareRefused, agent_spaces, conversation_cards, identity_journal, share_line
from models.nlu.memory.cards.space import HIDE, SHOW, CardSpace, Layer, LayerSet

LAYERS  = [Layer('public'), Layer('protected', access = 'announced')]
AGENT   = 'Totoro'

@pytest.fixture
def agent(tmp_path):
    directory = str(tmp_path / 'agent')
    LayerSet.open(directory).declare(LAYERS)
    yield directory
    LayerSet.release(directory)
    for conv in ('a', 'b'):
        conv_dir = Conversation(id = conv, directory = directory).conv_dir
        GateLog.release_store(CardStore.open(conv_dir))
        CardStore.release(conv_dir)

def _space(directory, conv = 'a'):
    own = CardStore.open(Conversation(id = conv, directory = directory).conv_dir)
    return CardSpace(own, LayerSet.open(directory).stores(LAYERS))

def _own(space, name, content, ** fields):
    space.own.put([{'name' : name, 'content' : content, ** fields}], unit = 'w:{}'.format(len(space.own.journal)), t = 10.)
    space.own.save()

def _decide(space, line, layer = None, ** fields):
    """ A decision of the gate of the conversation on `line` (a record `pass`) """
    GateLog.open(space.own).append({
        'id' : 'gate:{}'.format(len(GateLog.open(space.own))), 'unit' : 'gate:{}'.format(len(GateLog.open(space.own))),
        'kind' : 'pass', 'session' : '1', 't' : 15.,
        'decisions' : [{'key' : line_key(line), 'card' : 'agent', 'line' : line, 'layer' : layer, 'stage' : 'llm', ** fields}]
    })

def _card(directory, name, conv = 'a'):
    return next(card for card in conversation_cards(directory, conv, agent = AGENT)['cards'] if card['name'] == name)

def test_a_private_line_shared_by_the_admin(agent):
    a, b = _space(agent), _space(agent, 'b')
    _own(a, 'agent', '- Aime le thé.\n- Aime Anna.', kind = 'identity')
    _decide(a, '- Aime Anna.', None)

    result = share_line(agent, 'public', conv = 'a', card = 'agent', line = '- Aime Anna.', agent = AGENT, reason = 'ok', t = 20.)
    assert result == {'conv' : 'a', 'card' : 'agent', 'line' : '- Aime Anna.', 'layer' : 'public', 'key' : 'public:S1', 'previous' : 'private'}
    assert a.own.get('agent').lines == ['- Aime le thé.'] and b.get('agent').lines == ['- Aime Anna.']

    log    = GateLog.open(a.own)
    record = log.records()[-1]
    assert record['kind'] == 'admin' and record['reason'] == 'ok'
    assert [(d['stage'], d['layer'], d['previous'], d['moved']) for d in record['decisions']] == [('admin', 'public', 'private', None)]
    # decided by the admin : the gate never proposes the line again
    assert log.statuses()[line_key('- Aime Anna.')] == 'public' and line_key('- Aime Anna.') in log.decided()[0]

    journal = identity_journal(agent)
    assert [(e['op'], e['source']['kind'], e['source']['conv'], e['source']['decision']['stage']) for e in journal] == [
        ('add', 'share', 'a', 'admin')
    ]
    # the line is listed with the card of its conversation
    assert _card(agent, 'agent')['shared'] == [{'line' : '- Aime Anna.', 'key' : 'public:S1', 'layer' : 'public', 'version' : 1, 'pointer' : False}]

def test_a_line_shared_into_an_announced_layer_stays_in_its_conversation(agent):
    a = _space(agent)
    _own(a, 'agent', '- Un avis politique.', kind = 'identity')
    result = share_line(agent, 'protected', conv = 'a', card = 'agent', line = '- Un avis politique.', agent = AGENT, t = 20.)
    assert result['previous'] is None
    assert a.own.get('agent').overrides == {'protected:S1' : [SHOW, 1]} and a.get('agent').lines == ['- Un avis politique.']

def test_a_line_of_a_layer_moved_into_another_one(agent):
    a, b = _space(agent), _space(agent, 'b')
    _own(a, 'agent', '- Aime le jazz.', kind = 'identity')
    first = share_line(agent, 'public', conv = 'a', card = 'agent', line = '- Aime le jazz.', agent = AGENT, t = 20.)
    moved = share_line(agent, 'protected', key = first['key'], agent = AGENT, t = 30.)

    assert moved['conv'] == 'a' and moved['previous'] == 'public' and moved['key'] == 'protected:S1'
    public, protected = (store for _, store in a.layers)
    assert public.get('agent').lines == [] and protected.get('agent').lines == ['- Aime le jazz.']
    assert a.own.get('agent').lines == [] and a.own.get('agent').overrides == {'protected:S1' : [SHOW, 1]}
    assert b.get('agent').lines == [] and b.announced.cards['agent'].lines == ['- Aime le jazz.']
    record = GateLog.open(a.own).records()[-1]
    assert record['decisions'][0]['moved'] == first['key'] and GateLog.open(a.own).statuses()[line_key('- Aime le jazz.')] == 'protected'
    assert [(e['layer'], e['op'], e['source']['kind']) for e in identity_journal(agent)] == [
        ('public', 'add', 'share'), ('public', 'remove', 'share'), ('protected', 'add', 'share')
    ]

def test_a_share_replaces_the_line_of_a_layer_the_conversation_hides(agent):
    """ A line succeeding a shared line the conversation still hides (the `replaces` of its decision waiting for its
        confirmation) replaces it : its id kept, the hide resolved """
    a = _space(agent)
    a.seed_layer('public', [{'name' : 'agent', 'kind' : 'identity', 'description' : 'Totoro', 'content' : "- Aime l'été."}], t = 1.)
    _own(a, 'agent', "- Aime l'hiver.", kind = 'identity', overrides = {'public:S1' : [HIDE, 1]})
    _decide(a, "- Aime l'hiver.", 'protected', previous = 'public', replaces = 'public:S1', confirm = 'pending')
    result = share_line(agent, 'public', conv = 'a', card = 'agent', line = "- Aime l'hiver.", agent = AGENT, t = 20.)

    public = a.layers[0][1]
    assert result['key'] == 'public:S1' and public.get('agent').ids == {"- Aime l'hiver." : ['S1', 2]}
    assert result['previous'] == 'public' and a.own.get('agent').overrides == {}

def test_a_decision_waiting_for_its_confirmation_is_answered(agent):
    a = _space(agent)
    _own(a, 'agent', '- Aime Anna.', kind = 'identity')
    _decide(a, '- Aime Anna.', 'protected', previous = 'public', confirm = 'pending')
    log = GateLog.open(a.own)
    assert [d['line'] for d in log.pending()] == ['- Aime Anna.']

    result = share_line(agent, 'public', conv = 'a', card = 'agent', line = '- Aime Anna.', agent = AGENT, t = 20.)
    assert result['previous'] == 'public' and log.pending() == []
    assert log.confirmations() == {line_key('- Aime Anna.') : False}
    assert log.statuses()[line_key('- Aime Anna.')] == 'public'

def test_the_refusals_of_a_share(agent):
    a = _space(agent)
    a.seed_layer('public', [{'name' : 'agent', 'kind' : 'identity', 'description' : 'Totoro', 'content' : '- Une ligne du seed.'}], t = 1.)
    _own(a, 'agent', '- Ses goûts : voir totoro-gouts.', kind = 'identity')
    _own(a, 'totoro-gouts', '- Aime le jazz.', parent = 'agent')
    _own(a, 'user', '- Pharmacienne.')

    def code(layer, ** kwargs):
        with pytest.raises(ShareRefused) as error: share_line(agent, layer, agent = AGENT, t = 20., ** kwargs)
        return error.value.code

    assert code('secret', conv = 'a', card = 'totoro-gouts', line = '- Aime le jazz.') == 'not_shareable'
    assert code('public', conv = 'a', card = 'user', line = '- Pharmacienne.') == 'not_shareable'
    assert code('public', conv = 'a', card = 'agent', line = '- Ses goûts : voir totoro-gouts.') == 'not_shareable'
    assert code('public', key = 'public:S1') == 'not_shareable'
    assert code('protected', key = 'public:S1') == 'not_retractable'
    # a line which is not where it is said to be
    assert share_line(agent, 'public', conv = 'a', card = 'agent', line = '- Absente.', agent = AGENT) is None
    assert share_line(agent, 'public', conv = 'z', card = 'agent', line = '- Aime le jazz.', agent = AGENT) is None
    assert share_line(agent, 'protected', key = 'public:S9', agent = AGENT) is None
    # nothing moved
    assert a.own.get('totoro-gouts').lines == ['- Aime le jazz.'] and not GateLog.open(a.own).records()

def test_a_refusal_crosses_the_process_of_a_served_model():
    error = pickle.loads(pickle.dumps(ShareRefused('not_shareable', 'a pointer')))
    assert isinstance(error, ValueError) and (error.code, error.message) == ('not_shareable', 'a pointer')

def test_the_cards_of_a_conversation_for_the_admin(agent):
    """ Each card with the layers it may be shared in, its level at the gate, its pointers, the reason of a cap """
    a = _space(agent)
    _own(a, 'agent', '- Aime le thé.\n- Ses goûts : voir totoro-gouts.', kind = 'identity')
    _own(a, 'totoro-gouts', '- Aime le jazz.\n- Aime Anna.', parent = 'agent', description = 'Totoro : gouts')
    _own(a, 'user', '- Pharmacienne.')
    _decide(a, '- Aime Anna.', None, reason = 'name')

    agent_card = _card(agent, 'agent')
    assert agent_card['shareable'] == ['public', 'protected'] and agent_card['level'] == 'open'
    assert agent_card['pointers'] == ['- Ses goûts : voir totoro-gouts.'] and agent_card['shared'] == []
    gouts = _card(agent, 'totoro-gouts')
    assert gouts['level'] is None and gouts['parent'] == 'agent'
    assert gouts['gate']['- Aime Anna.'] == {'status' : 'private', 'stage' : 'llm', 'layer' : None, 'reason' : 'name'}
    assert _card(agent, 'user')['shareable'] == [] and conversation_cards(agent, 'a', agent = AGENT)['agent_card'] == 'totoro'

    # the level decided for the card : sealed
    GateLog.open(a.own).append({
        'id' : 'gate:c', 'unit' : 'gate:c', 'kind' : 'cards', 'session' : '1', 't' : 16.,
        'cards' : [{'name' : 'totoro-gouts', 'digest' : description_digest('Totoro : gouts'), 'layer' : None, 'stage' : 'llm'}]
    })
    assert _card(agent, 'totoro-gouts')['level'] == 'private'

def test_the_spaces_give_the_layers_a_card_may_be_shared_in(agent):
    a = _space(agent)
    _own(a, 'agent', '- Aime le thé.', kind = 'identity')
    share_line(agent, 'public', conv = 'a', card = 'agent', line = '- Aime le thé.', agent = AGENT, t = 20.)
    spaces = agent_spaces(agent, cards = False, agent = AGENT)
    public = next(layer for layer in spaces['layers'] if layer['name'] == 'public')
    card,  = public['cards']
    assert card['shareable'] == ['public', 'protected'] and card['pointers'] == [] and card['origins'] == {'- Aime le thé.' : 'a'}
    assert spaces['agent_card'] == 'totoro'
