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

""" The moves of lines between a conversation and the layers (`cards/space/publish.py`) : a publication moves a line
(never copies it), keeps the id of the line it replaces (its `hide` resolved), leaves a `show` for an announced layer,
records only the reference of the conversation ; `unpublish`, `retract` and `withdraw` (the line back, intact, in its
conversation), `describe`, the write of an admin, the journal of a layer, a move completed after an interruption. """

import os

import pytest

from models.nlu.conversations import Conversation
from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.card import Operation
from models.nlu.memory.cards.store.grouping import Grouping
from models.nlu.memory.cards.space import (
    ADD, HIDE, REMOVE, REPLACE, SHARE_UNIT, SHOW, CardSpace, Layer, LayerSet, Move, describe, edit_layer, layer_events,
    line_origins, publish, publisher, retract, unpublish, withdraw, withdrawable
)

from .._helpers import PROMPTS

LAYERS  = [Layer('public'), Layer('protected', access = 'announced')]
AGENT   = {'name' : 'agent', 'kind' : 'identity', 'description' : 'Totoro', 'content' : "- Aime l'automne. #totoro"}

@pytest.fixture
def agent(tmp_path):
    directory = str(tmp_path / 'agent')
    yield directory
    LayerSet.release(directory)
    for conv in ('a', 'b'): CardStore.release(Conversation(id = conv, directory = directory).conv_dir)

def _space(directory, conv = 'a'):
    own = CardStore.open(Conversation(id = conv, directory = directory).conv_dir)
    return CardSpace(own, LayerSet.open(directory).stores(LAYERS))

def _own(space, name, content, ** fields):
    space.own.put([{'name' : name, 'content' : content, ** fields}], unit = 'w:{}'.format(len(space.own.journal)), t = 10.)

def test_a_publication_moves_the_line(agent):
    a, b = _space(agent), _space(agent, 'b')
    _own(a, 'agent', '- Aime le thé. #totoro\n- Aime Anna. #totoro', kind = 'identity')
    published = publish(a, [Move('agent', '- Aime le thé. #totoro', 'public')], unit = 'gate:1', t = 20., conv_id = 'a')

    assert published == {'public:S1' : '- Aime le thé. #totoro'}
    assert a.own.get('agent').lines == ['- Aime Anna. #totoro']
    assert a.get('agent').lines == ['- Aime le thé. #totoro', '- Aime Anna. #totoro']
    assert b.get('agent').lines == ['- Aime le thé. #totoro']
    record = a.layers[0][1].records()[-1]
    assert record['origin'] == {'conv' : 'a', 'unit' : 'gate:1'} and record['reason'] is None

def test_a_replacement_from_another_card_of_the_layer(agent):
    """ The line replaced is in another card of the layer (moved since) : removed from it, the new line in its card """
    a = _space(agent)
    a.seed_layer('public', [AGENT, {'name' : 'totoro-gouts', 'parent' : 'agent', 'content' : '- Aime le jazz. #totoro-gouts'}], t = 1.)
    key = 'public:S2'
    _own(a, 'agent', "- Aime le blues. #totoro", kind = 'identity', overrides = {key : [HIDE, 1]})
    publish(a, [Move('agent', '- Aime le blues. #totoro', 'public', replaces = key)], unit = 'gate:1', t = 20., conv_id = 'a')
    public = a.layers[0][1]
    assert public.get('totoro-gouts').lines == [] and '- Aime le blues. #totoro' in public.get('agent').lines

def test_a_publication_replaces_the_line_it_overrode(agent):
    a = _space(agent)
    a.seed_layer('public', [AGENT], t = 1.)
    _own(a, 'agent', "- Aime l'hiver. #totoro", kind = 'identity', overrides = {'public:S1' : [HIDE, 1]})
    assert a.get('agent').lines == ["- Aime l'hiver. #totoro"]

    publish(a, [Move('agent', "- Aime l'hiver. #totoro", 'public', replaces = 'public:S1')], unit = 'gate:1', t = 20., conv_id = 'a')
    layer = a.layers[0][1]
    assert layer.get('agent').ids == {"- Aime l'hiver. #totoro" : ['S1', 2]}
    assert a.own.get('agent').lines == [] and a.own.get('agent').overrides == {}
    assert [event['op'] for event in layer_events(layer, 'public')] == [ADD, REPLACE]

def test_a_publication_into_an_announced_layer_stays_in_its_conversation(agent):
    a, b = _space(agent), _space(agent, 'b')
    _own(a, 'agent', '- Un avis politique. #totoro', kind = 'identity')
    publish(a, [Move('agent', '- Un avis politique. #totoro', 'protected')], unit = 'gate:1', t = 20., conv_id = 'a')
    assert a.own.get('agent').overrides == {'protected:S1' : [SHOW, 1]}
    assert a.get('agent').lines == ['- Un avis politique. #totoro']
    assert b.get('agent') is None and b.announced.cards['agent'].lines == ['- Un avis politique. #totoro']

def test_a_line_out_of_the_roots_or_unknown_is_refused(agent):
    a = _space(agent)
    _own(a, 'user', '- Pharmacienne.')
    with pytest.raises(ValueError): publish(a, [Move('user', '- Pharmacienne.', 'public')], unit = 'g', t = 1., conv_id = 'a')
    with pytest.raises(ValueError): publish(a, [Move('agent', '- Absente.', 'public')], unit = 'g', t = 1., conv_id = 'a')

def test_unpublish_resolves_a_hide_without_replacement(agent):
    a = _space(agent)
    a.seed_layer('public', [AGENT], t = 1.)
    _own(a, 'agent', '', kind = 'identity', overrides = {'public:S1' : [HIDE, 1]})
    assert unpublish(a, 'public:S1', unit = 'gate:2', t = 20., conv_id = 'a') == "- Aime l'automne. #totoro"
    assert a.layers[0][1].get('agent').lines == [] and a.own.get('agent').overrides == {}
    assert [event['op'] for event in layer_events(a.layers[0][1], 'public')] == [ADD, REMOVE]

def test_retract_moves_the_line_back_intact(agent):
    a, b = _space(agent), _space(agent, 'b')
    _own(a, 'agent', '- Aime le thé. #totoro', kind = 'identity')
    publish(a, [Move('agent', '- Aime le thé. #totoro', 'public')], unit = 'gate:1', t = 20., conv_id = 'a')
    assert retract(agent, 'public:S1', unit = 'retract:1', t = 30., reason = 'une fuite') == ('a', 'agent', '- Aime le thé. #totoro')
    assert a.own.get('agent').lines == ['- Aime le thé. #totoro']
    assert b.get('agent').lines == [] and a.get('agent').lines == ['- Aime le thé. #totoro']
    from models.nlu.memory.cards.gate import GateLog, line_key
    assert line_key('- Aime le thé. #totoro') in GateLog.open(a.own).decided()[0]
    with pytest.raises(ValueError):
        a.seed_layer('public', [{'name' : 'agent-x', 'parent' : 'agent', 'content' : '- Seed.'}], t = 1.)
        retract(agent, 'public:S2', unit = 'retract:2', t = 40.)

def test_a_retract_decides_the_line_private_before_moving_it(agent, monkeypatch):
    """ A retract interrupted after its decision (the store of the conversation failing) leaves the line decided private :
        the gate never proposes it again, a retract done again completes the move """
    from models.nlu.memory.cards.gate import GateLog, line_key

    a = _space(agent)
    _own(a, 'agent', '- Aime le thé. #totoro', kind = 'identity')
    publish(a, [Move('agent', '- Aime le thé. #totoro', 'public')], unit = 'gate:1', t = 20., conv_id = 'a')

    def failing(* args, ** kwargs): raise OSError('disk full')
    monkeypatch.setattr(a.own, 'put', failing)
    with pytest.raises(OSError): retract(agent, 'public:S1', unit = 'retract:1', t = 30.)
    assert line_key('- Aime le thé. #totoro') in GateLog.open(a.own).decided()[0]

    monkeypatch.undo()
    assert retract(agent, 'public:S1', unit = 'retract:2', t = 40.) == ('a', 'agent', '- Aime le thé. #totoro')
    assert a.own.get('agent').lines == ['- Aime le thé. #totoro']

def test_the_origins_of_the_lines_of_a_layer(agent):
    """ `line_origins` : the conversation that gave each current line its id (`None` : a seed), a replacement by another
        conversation counted for it — the same answer as `publisher`, line by line """
    a, b = _space(agent), _space(agent, 'b')
    a.seed_layer('public', [AGENT], t = 1.)
    _own(a, 'agent', '- Aime le thé. #totoro', kind = 'identity')
    publish(a, [Move('agent', '- Aime le thé. #totoro', 'public')], unit = 'gate:1', t = 20., conv_id = 'a')
    _own(b, 'agent', "- Aime l'hiver. #totoro", kind = 'identity', overrides = {'public:S1' : [HIDE, 1]})
    publish(b, [Move('agent', "- Aime l'hiver. #totoro", 'public', replaces = 'public:S1')], unit = 'gate:2', t = 30., conv_id = 'b')

    layer   = a.layers[0][1]
    origins = line_origins(layer, 'public')
    assert origins == {'public:S1' : 'b', 'public:S2' : 'a'}
    assert all(publisher(layer, key) == conv for key, conv in origins.items())

def test_the_gate_withdraws_a_line(agent):
    """ `withdraw` : a line back, intact, in the conversation that published it (decided private there), the line of a
        seed never withdrawn, a line no longer in its layer ignored """
    a, b = _space(agent), _space(agent, 'b')
    a.seed_layer('public', [AGENT], t = 1.)
    _own(a, 'agent', '- Aime le thé. #totoro', kind = 'identity')
    publish(a, [Move('agent', '- Aime le thé. #totoro', 'public')], unit = 'gate:1', t = 20., conv_id = 'a')
    assert (publisher(a.layers[0][1], 'public:S2'), publisher(a.layers[0][1], 'public:S1')) == ('a', None)

    # withdrawn by the gate of another conversation : back in the conversation of origin
    assert withdraw(b, 'public:S1', unit = 'gate:b~S1', t = 30., conv_id = 'b', directory = agent) is None
    assert withdraw(b, 'public:S2', unit = 'gate:b~S2', t = 30., conv_id = 'b', directory = agent) == ('a', 'agent', '- Aime le thé. #totoro')
    assert a.layers[0][1].get('agent').lines == ["- Aime l'automne. #totoro"] and a.own.get('agent').lines == ['- Aime le thé. #totoro']
    from models.nlu.memory.cards.gate import GateLog, line_key
    assert line_key('- Aime le thé. #totoro') in GateLog.open(a.own).decided()[0]
    assert withdraw(b, 'public:S2', unit = 'gate:b~S2', t = 40., conv_id = 'b', directory = agent) is None

def test_the_gate_never_withdraws_a_line_shared_by_the_admin(agent):
    """ `withdrawable` : the lines a gate published — never a seed's, nor an admin's share (its unit `SHARE_UNIT`), until a
        gate replaces it (its id kept, its text the gate's) """
    a = _space(agent)
    a.seed_layer('public', [AGENT], t = 1.)
    _own(a, 'agent', '- Aime le thé. #totoro\n- Aime la mer. #totoro', kind = 'identity')
    publish(a, [Move('agent', '- Aime le thé. #totoro', 'public')], unit = 'gate:1', t = 20., conv_id = 'a')
    publish(a, [Move('agent', '- Aime la mer. #totoro', 'public')], unit = SHARE_UNIT + 'k@30', t = 30., conv_id = 'a')
    store = a.layers[0][1]
    assert publisher(store, 'public:S3') == 'a' and withdrawable(store, 'public') == {'public:S2'}
    assert withdraw(a, 'public:S3', unit = 'gate:a~S3', t = 40., conv_id = 'a', directory = agent) is None
    assert '- Aime la mer. #totoro' in store.get('agent').lines

    # rewritten by the conversation, then replaced by its gate : a text of the gate, withdrawable again
    _own(a, 'agent', '- Adore la mer. #totoro', overrides = {'public:S3' : [HIDE, 1]})
    publish(a, [Move('agent', '- Adore la mer. #totoro', 'public', replaces = 'public:S3')], unit = 'gate:2', t = 50., conv_id = 'a')
    assert withdrawable(store, 'public') == {'public:S2', 'public:S3'}

def test_describe_a_card_of_a_layer(agent):
    """ `describe` : the description of a card of a layer replaced (its lines kept), idempotent """
    a = _space(agent)
    a.seed_layer('public', [AGENT], t = 1.)
    records = describe(a, [('public', 'agent', 'Totoro, son identite')], unit = 'gate:1~describe', t = 20., conv_id = 'a')
    store   = a.layers[0][1]
    assert len(records) == 1 and records[0]['origin'] == {'conv' : 'a', 'unit' : 'gate:1~describe'}
    assert store.get('agent').description == 'Totoro, son identite' and store.get('agent').lines == ["- Aime l'automne. #totoro"]
    assert describe(a, [('public', 'agent', 'Totoro, son identite')], unit = 'gate:1~describe', t = 20., conv_id = 'a') == []

def test_an_interrupted_move_is_completed(agent):
    """ The layer committed, not the store of the conversation (a crash) : the same move again completes it """
    a = _space(agent)
    _own(a, 'agent', '- Aime le thé. #totoro', kind = 'identity')
    move = Move('agent', '- Aime le thé. #totoro', 'public')
    a.layers[0][1].put([{'name' : 'agent', 'content' : move.line, 'kind' : 'identity'}], unit = 'gate:1', t = 20.,
                       origin = {'conv' : 'a', 'unit' : 'gate:1'})
    publish(a, [move], unit = 'gate:1', t = 20., conv_id = 'a')
    assert a.own.get('agent').lines == [] and a.layers[0][1].get('agent').lines == [move.line]
    assert len([r for r in a.layers[0][1].records() if r['unit'] == 'gate:1']) == 1

def test_the_write_of_an_admin_keeps_the_ids(agent):
    store = LayerSet.open(agent).store('public')
    edit_layer(store, 'agent', new = "- Aime l'automne. #totoro", unit = 'admin:1', t = 1., kind = 'identity', description = 'Totoro')
    edit_layer(store, 'agent', old = "- Aime l'automne. #totoro", new = "- Aime l'automne et l'hiver. #totoro", unit = 'admin:2', t = 2.)
    assert store.get('agent').ids == {"- Aime l'automne et l'hiver. #totoro" : ['S1', 2]}
    edit_layer(store, 'agent', old = "- Aime l'automne et l'hiver. #totoro", unit = 'admin:3', t = 3.)
    assert [(e['op'], e['key']) for e in layer_events(store, 'public')] == [(ADD, 'public:S1'), (REPLACE, 'public:S1'), (REMOVE, 'public:S1')]
    assert os.path.basename(os.path.dirname(store.path)) == 'layers'

def test_a_line_rethemed_then_grouped_is_still_the_one_published(agent):
    """ Its key, its origin (it may be withdrawn, retracted) and the journal of its layer : a theme is no change """
    a = _space(agent)
    lines = ["- Aime l'automne {}. #totoro".format(i) for i in range(3)]
    _own(a, 'agent', '\n'.join(lines), kind = 'identity')
    keys  = set(publish(a, [Move('agent', line, 'public') for line in lines], unit = 'gate:1', t = 20., conv_id = 'a'))
    layer = a.layers[0][1]
    theme = Operation(op = 'theme', target = 'agent', rank = 0, data = {
        'name' : 'agent', 'lines' : [[line.split(' #')[0], 'totoro-automne'] for line in lines], 'themes' : {}
    })
    rules = Grouping(count = lambda text: len(text.split()), cap = lambda card: 1, min_lines = 3)
    layer.commit([theme], unit = 'theme:1', t = 30., base = layer.state, prompts = PROMPTS, shown = {}, grouping = rules)
    moved = layer.get('totoro-automne')
    assert {'public:' + line_id for line_id, _ in moved.ids.values()} == keys and a.get('totoro-automne').lines == moved.lines
    assert [event['op'] for event in layer_events(layer, 'public') if 'fiche' not in str(event)] == [ADD] * 3
    assert {line_origins(layer, 'public')[key] for key in keys} == {'a'} and keys <= set(withdrawable(layer, 'public'))
    assert withdraw(a, sorted(keys)[0], unit = 'gate:2', t = 40., conv_id = 'a', directory = agent, reason = 'seal')
    assert len(layer.get('totoro-automne').lines) == 2 and len(a.get('totoro-automne').lines) == 3
