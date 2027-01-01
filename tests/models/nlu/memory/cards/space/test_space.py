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

""" `CardSpace` : the store of a conversation merged with the shared layers — the view (byte-identical without layer
card), a commit journaled in the store of the conversation only (a new line, a layer line kept, removed or edited : the
local `hide`), the correction that prevails over a new version of the layer (`put` of an admin : the ids, the
`outdated` overrides), the grouping that moves the lines of the conversation only, the index of every store, the seeds
of a layer (its roots) ; the line ids of a store of a layer (`CardStore(line_ids = True)`). """

import pytest

from models.nlu.memory.cards import CardState, CardStore, Grouping, Operation
from models.nlu.memory.cards.space import HIDE, CardSpace, Layer

from .._helpers import PROMPTS, KeywordEmbedder, indexed

PUBLIC  = Layer('public')

def _op(op, target, rank, ** data):
    return Operation(op = op, target = target, data = data, rank = rank, messages = ['m1'], evidence = ['T1'])

def _write(name, content, rank = 0, ** kwargs):
    return _op('write', name, rank, name = name, description = kwargs.get('description', name), content = content,
               kind = kwargs.get('kind', 'topic'), aliases = [], parent = kwargs.get('parent', None))

def _edit(name, old, new, rank = 0):
    return _op('edit', name, rank, name = name, old = old, new = new, description = None)

def _commit(space, operations, unit, t = 100., ** kwargs):
    return space.commit(operations, unit = unit, t = t, base = space.state, prompts = PROMPTS, ** kwargs)

def _space(* public_cards, own_cards = ()):
    layer = CardStore(None, line_ids = True)
    if public_cards: layer.seed(list(public_cards), t = 1.)
    own   = CardStore(None)
    if own_cards: own.seed(list(own_cards), t = 1.)
    return CardSpace(own, [(PUBLIC, layer)]), own, layer

AGENT = {'name' : 'agent', 'kind' : 'identity', 'description' : 'Totoro', 'content' : "- Aime l'automne. #totoro\n- Porte une robe. #totoro"}

##############################
#            View            #
##############################

def test_without_layer_card_the_view_is_the_own_state():
    space, own, _ = _space(own_cards = [{'name' : 'user', 'content' : '- A.'}])
    assert space.state is own.state and space.get('user') is own.get('user')

def test_the_view_merges_the_layer():
    space, own, layer = _space(AGENT, own_cards = [{'name' : 'agent', 'content' : '- Aime le thé. #totoro'}])
    assert space.get('agent').lines == ["- Aime l'automne. #totoro", '- Porte une robe. #totoro', '- Aime le thé. #totoro']
    assert space.get('agent').version == 2 and space.origin('agent', '- Porte une robe. #totoro') == 'public'
    assert space.origin('agent', '- Aime le thé. #totoro') is None

##############################
#           Commit           #
##############################

def test_a_commit_writes_the_own_store_only():
    space, own, layer = _space(AGENT)
    journal = len(layer.journal)
    assert _commit(space, [_edit('agent', '- Porte une robe. #totoro', '- Porte une robe verte. #totoro')], 'u1') == ([], [])
    assert len(layer.journal) == journal and layer.get('agent').content == AGENT['content']
    agent = own.get('agent')
    assert agent.lines == ['- Porte une robe verte. #totoro'] and agent.overrides == {'public:S2' : [HIDE, 1]}
    assert space.get('agent').lines == ["- Aime l'automne. #totoro", '- Porte une robe verte. #totoro']
    assert own.is_consolidated('u1') and space.is_consolidated('u1')

def test_a_kept_layer_line_stays_in_the_layer():
    """ A `write` of the whole card keeping a line of the layer word for word : the line stays in the layer """
    space, own, _ = _space(AGENT)
    shown = space.state.versions()
    _commit(space, [_write('agent', "- Aime l'automne. #totoro\n- Lit Proust. #totoro", kind = 'identity')], 'u1', shown = shown)
    assert own.get('agent').lines == ['- Lit Proust. #totoro'] and own.get('agent').overrides == {'public:S2' : [HIDE, 1]}

def test_a_new_card_and_the_agenda_go_to_the_own_store():
    space, own, layer = _space(AGENT)
    _commit(space, [_write('nausicaa', '- Soeur.')], 'u1')
    assert own.get('nausicaa').content == '- Soeur.' and layer.get('nausicaa') is None and space.get('nausicaa') is own.get('nausicaa')

def test_the_correction_prevails_over_a_new_version_of_the_layer():
    """ An admin changes a line the conversation corrected : the line keeps its id (a `put` replacing it), the `hide`
    still masks it, the override is observed as `outdated` """
    space, own, layer = _space(AGENT)
    _commit(space, [_edit('agent', "- Aime l'automne. #totoro", "- Aime l'hiver. #totoro")], 'u1')
    layer.put([{'name' : 'agent', 'content' : "- Aime l'automne et le printemps. #totoro\n- Porte une robe. #totoro"}],
              unit = 'admin:1', t = 200., renames = {'agent' : {"- Aime l'automne et le printemps. #totoro" : "- Aime l'automne. #totoro"}})
    assert layer.get('agent').ids["- Aime l'automne et le printemps. #totoro"] == ['S1', 2]
    assert space.get('agent').lines == ['- Porte une robe. #totoro', "- Aime l'hiver. #totoro"]
    assert space.outdated() == [('public:S1', 1, 2)]

def test_a_line_edited_alone_keeps_its_id():
    layer = CardStore(None, line_ids = True)
    layer.seed([AGENT], t = 1.)
    layer.put([{'name' : 'agent', 'content' : "- Aime l'automne, sans hésiter. #totoro\n- Porte une robe. #totoro"}], unit = 'a', t = 2.)
    assert layer.get('agent').ids == {"- Aime l'automne, sans hésiter. #totoro" : ['S1', 2], '- Porte une robe. #totoro' : ['S2', 1]}
    layer.put([{'name' : 'agent', 'content' : '- Porte une robe. #totoro\n- Lit. #totoro\n- Court. #totoro'}], unit = 'b', t = 3.)
    assert layer.get('agent').ids == {'- Porte une robe. #totoro' : ['S2', 1], '- Lit. #totoro' : ['S3', 1], '- Court. #totoro' : ['S4', 1]}
    assert layer.put([{'name' : 'agent', 'content' : '- Autre.'}], unit = 'b', t = 4.) == []     # idempotent

def test_the_grouping_moves_the_own_lines_only():
    """ Over its cap, the card groups its themes : the lines of the conversation move, those of the layer stay """
    musique = ["- Aime Satie. #totoro-musique", "- Aime Bach. #totoro-musique"]
    space, own, layer = _space({** AGENT, 'content' : AGENT['content'] + '\n' + '\n'.join(musique)})
    grouping = Grouping(count = lambda text: len(text.split('\n')), cap = lambda card: 4, min_lines = 2)
    _commit(space, [_edit('agent', None, "- Aime Pärt. #totoro-musique\n- Aime Glass. #totoro-musique")], 'u1', grouping = grouping)
    assert layer.get('totoro-musique') is None and set(musique) <= set(space.get('agent').lines)
    assert own.get('totoro-musique').lines == ['- Aime Pärt. #totoro-musique', '- Aime Glass. #totoro-musique']
    assert own.get('totoro-musique').parent == 'agent'

def test_a_layer_card_written_by_the_conversation_merges_by_name():
    space, own, layer = _space(AGENT)
    _commit(space, [_write('totoro-gouts', '- Aime le jazz.', parent = 'agent')], 'u1')
    assert own.get('totoro-gouts') is not None and space.get('totoro-gouts').lines == ['- Aime le jazz.']

##############################
#      Index / seed / misc   #
##############################

def test_the_index_of_every_store():
    space, own, layer = _space(
        {'name' : 'jardin', 'content' : '- Le jardin de Totoro.', 'kind' : 'topic'},
        own_cards = [{'name' : 'velo', 'content' : '- Un vélo bleu.'}]
    )
    embedder = KeywordEmbedder()
    lines    = space.claim_missing('fake')
    space.add_vectors(lines, embedder.embed([text for _, _, text in lines]), 'fake')
    assert len(own.index) == 1 and len(layer.index) == 1
    query = embedder.embed(['mon jardin'])
    assert space.search(query, k = 1)[0][0] == 'jardin'
    assert set(space.line_scores(query, list(space.state.cards.values()))) == {'jardin', 'velo'}
    assert space.missing('fake', list(space.state.cards.values())) == []

def test_a_layer_seed_stays_in_its_roots():
    space, _, layer = _space()
    space.seed_layer('public', [AGENT, {'name' : 'totoro-gouts', 'parent' : 'agent', 'content' : '- Jazz.'}], t = 1.)
    assert layer.get('totoro-gouts').ids == {'- Jazz.' : ['S3', 1]}
    with pytest.raises(ValueError): space.seed_layer('public', [{'name' : 'user', 'content' : '- A.'}])
    with pytest.raises(ValueError): Layer('public', roots = ['user'])
    with pytest.raises(ValueError): Layer('public', access = 'secret')

def test_the_unit_changes_are_merged_with_the_layers():
    space, own, _ = _space(AGENT)
    _commit(space, [_edit('agent', None, '- Lit. #totoro')], 'u1')
    (before, after), = space.unit_changes('u1')
    assert before.lines == ["- Aime l'automne. #totoro", '- Porte une robe. #totoro']
    assert after.lines == ["- Aime l'automne. #totoro", '- Porte une robe. #totoro', '- Lit. #totoro']

def test_the_view_follows_every_state_of_its_layers():
    """ The view is never the one of a released state, whose address a new state may take """
    layer = CardStore(None, line_ids = True)
    space = CardSpace(CardStore(None), [(Layer('public'), layer)])
    for i in range(200):
        layer.put([{'name' : 'agent', 'content' : '- Ligne {}. #totoro'.format(i)}], unit = 'u{}'.format(i), t = float(i))
        layer.put([{'name' : 'agent', 'content' : '- Ligne {} bis. #totoro'.format(i)}], unit = 'v{}'.format(i), t = float(i))
        assert space.get('agent').lines == ['- Ligne {} bis. #totoro'.format(i)]
