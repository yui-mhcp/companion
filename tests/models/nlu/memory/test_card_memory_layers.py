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

""" The shared layers of the ``cards`` memory (option ``layers``, a store per conversation) : empty layers render the
prompts of a memory without them (byte-identical), a seeded layer is read by every conversation of the agent, the
writer of a conversation never writes a layer (its correction of a shared line stays in its store, observed as
outdated once the layer changes it), the layers of a store of the agent are refused. """

import os

from types import SimpleNamespace

import pytest

from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.space import HIDE, LayerSet, edit_layer
from models.nlu.memory.library import DocumentLibrary

from ._helpers import REVIEW, T0, card_memories, close_session, play_turn, program
from .cards._helpers import LENS_TEMPLATE

LAYERS  = {'public' : {'access' : 'open', 'roots' : ['agent']}}
AGENT   = {'name' : 'agent', 'kind' : 'identity', 'description' : 'Totoro', 'content' : "- Aime l'automne. #totoro\n- Porte une robe. #totoro"}

def _turn(memories):
    return SimpleNamespace(session = memories.session, kwargs = {'user' : 'anna', 'agent' : 'Totoro'}, now = T0)

def _release(directory, * convs):
    LayerSet.release(directory)
    for conv in convs:
        CardStore.release(conv.conv_dir)
        DocumentLibrary.release(conv.conv_dir)

def test_empty_layers_render_the_same_prompts(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    seed  = {'cards' : [{** AGENT, 'name' : 'agent'}, {'name' : 'nausicaa', 'description' : 'Nausicaa', 'content' : '- Soeur.'}]}
    plain = card_memories(tool_llm, conv_id = 'a', directory = directory, store = 'conversation', seed = seed)
    layered = card_memories(tool_llm, conv_id = 'b', directory = directory, store = 'conversation', seed = seed, layers = LAYERS)
    try:
        assert layered['cards'].store.state.cards == plain['cards'].store.state.cards
        assert layered['cards'].frozen(_turn(layered)).items == plain['cards'].frozen(_turn(plain)).items
    finally:
        _release(directory, plain.conv, layered.conv)

def test_a_seeded_layer_is_read_by_every_conversation(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    seed = {'shared' : {'public' : [AGENT]}}
    a = card_memories(tool_llm, conv_id = 'a', directory = directory, store = 'conversation', layers = LAYERS, seed = seed)
    b = card_memories(tool_llm, conv_id = 'b', directory = directory, store = 'conversation', layers = LAYERS)
    try:
        for memories in (a, b):
            assert memories['cards'].store.get('agent').lines == ["- Aime l'automne. #totoro", '- Porte une robe. #totoro']
            assert "Aime l'automne" in memories['cards'].frozen(_turn(memories)).items['pinned_cards']['text']
        assert a['cards'].store.layers[0][1] is b['cards'].store.layers[0][1]
        assert a['cards'].store.layers[0][1].path == os.path.join(os.path.abspath(directory), 'memory', 'layers', 'public')
    finally:
        _release(directory, a.conv, b.conv)

def test_the_writer_never_writes_a_layer(tool_llm, tmp_path):
    """ The writer of `a` corrects a line of the identity : a `hide` in the store of `a`, the layer unchanged, `b` reads
    the line of the layer """
    directory = str(tmp_path / 'agent')
    seed = {'shared' : {'public' : [AGENT]}}
    a = card_memories(tool_llm, conv_id = 'a', directory = directory, store = 'conversation', layers = LAYERS, seed = seed,
                      writer = {'max_turns' : 2})
    b = card_memories(tool_llm, conv_id = 'b', directory = directory, store = 'conversation', layers = LAYERS)
    try:
        tool_llm.model.calls.clear()
        tool_llm.model.reply_text = [program(
            'edit("totoro", old="- Porte une robe.", new="- Porte une robe verte.", evidence=[T2], reason="Elle le dit.")'
        ), REVIEW]
        play_turn(a, 'Tu portes quoi ?', T0, agent = 'Totoro')
        play_turn(a, 'Ah oui', T0 + 60, agent = 'Totoro')
        close_session(a.conv, a, now = T0 + 120)

        layer = a['cards'].store.layers[0][1]
        assert layer.get('agent').content == AGENT['content']
        own = a['cards'].store.own.get('agent')
        assert own.lines == ['- Porte une robe verte. #totoro'] and own.overrides == {'public:S2' : [HIDE, 1]}
        assert a['cards'].store.get('agent').lines == ["- Aime l'automne. #totoro", '- Porte une robe verte. #totoro']
        assert b['cards'].store.get('agent').lines == ["- Aime l'automne. #totoro", '- Porte une robe. #totoro']

        # the provenance of the lines rendered to the writer and to the agent (the audit of the leaks)
        decision = list(a['cards'].decisions)[0]
        assert {origin for origin, _ in decision['rendered']} == {'public', None}
        play_turn(b, 'Bonjour', T0 + 200, agent = 'Totoro')
        assert [origin for origin, _ in b.surface()['cards_rendered']['pinned_cards']] == ['public', 'public']

        # an admin changes the corrected line : the correction of `a` prevails, observed as outdated
        assert a.surface()['cards_outdated'] == [] and b.surface()['cards_outdated'] == []
        edit_layer(layer, 'agent', old = '- Porte une robe. #totoro', new = '- Porte une robe rouge. #totoro', unit = 'admin', t = T0 + 300)
        assert a.surface()['cards_outdated'] == ['public:S2'] and 'Porte une robe verte' in a['cards'].store.get('agent').content
    finally:
        _release(directory, a.conv, b.conv)

def test_layers_need_a_store_of_the_conversation(tool_llm):
    with pytest.raises(ValueError): card_memories(tool_llm, store = 'agent', layers = LAYERS)
    with pytest.raises(ValueError): card_memories(tool_llm, store = 'conversation', seed = {'shared' : {'public' : [AGENT]}})

def test_a_layer_never_holds_a_family_of_a_pass(tool_llm):
    with pytest.raises(ValueError, match = 'family'):
        card_memories(tool_llm, store = 'conversation', layers = {'public' : {'roots' : ['nous']}},
                      lenses = {'feelings' : {'template' : LENS_TEMPLATE, 'family' : {'name' : 'nous'}}})

##############################
#        Announced lines     #
##############################

ANNOUNCED_LAYERS = {'public' : {'access' : 'open'}, 'protected' : {'access' : 'announced'}}
PROTECTED = {'name' : 'agent', 'kind' : 'identity', 'description' : 'Totoro', 'content' : '- Un avis tranché sur le potager du quartier. #totoro'}

def _announced(tool_llm, directory, ** kwargs):
    from ._helpers import FakeEmbedder
    seed = {'shared' : {'public' : [AGENT], 'protected' : [PROTECTED]}}
    return card_memories(tool_llm, conv_id = 'a', directory = directory, store = 'conversation', layers = ANNOUNCED_LAYERS,
                         seed = seed, embedder = FakeEmbedder(), writer = False,
                         prefetch = {'threshold' : 0.05, 'margin' : None}, ** kwargs)

def test_an_announced_line_is_announced_never_shown(tool_llm, tmp_path):
    """ A line of an `announced` layer : never in the pinned card nor in the view ; the prefetch announces its card
    (no line) ; `read` reads it with its card, framed as personal memories """
    from .test_card_memory_prefetch import query_turn
    directory = str(tmp_path / 'agent')
    memories  = _announced(tool_llm, directory)
    cards     = memories['cards']
    try:
        assert cards.store.get('agent').lines == AGENT['content'].split('\n')
        assert 'potager' not in cards.frozen(_turn(memories)).items['pinned_cards']['text']

        turn  = query_turn(memories, 'Que penses-tu du potager du quartier ?', T0)
        items = turn.selectors['cards_selector']['items']
        announced = [item for item in items if item.get('announced', False)]
        assert [item['title'] for item in announced] == ['agent'] and 'potager' not in announced[0]['text']
        assert all('potager' not in item['text'] for item in items)

        text = cards.read_card(turn, 'agent')
        assert 'potager' in text and text.endswith(cards._texts['discreet'])
        # the provenance of the lines read : the announced one is logged with its layer
        assert [layer for layer, _ in cards.rendered.blocks['read']] == ['public'] * len(cards.store.get('agent').lines) + ['protected']
    finally:
        _release(directory, memories.conv)

def test_a_shown_line_is_read_whole_in_its_conversation(tool_llm, tmp_path):
    """ A line of the conversation published into the `announced` layer : in the view of its conversation (a `show`
    override), announced only in another one """
    from models.nlu.memory.cards.space import Move, publish
    directory = str(tmp_path / 'agent')
    a = _announced(tool_llm, directory)
    b = card_memories(tool_llm, conv_id = 'b', directory = directory, store = 'conversation', layers = ANNOUNCED_LAYERS)
    try:
        line = '- A peur d\'une vie publique. #totoro'
        a['cards'].store.own.put([{'name' : 'agent', 'content' : line, 'kind' : 'identity'}], unit = 'w', t = T0)
        publish(a['cards'].store, [Move('agent', line, 'protected')], unit = 'gate:1', t = T0, conv_id = 'a')
        announced = a['cards'].store.announced.cards.get('agent', None)
        assert line in a['cards'].store.get('agent').lines and (announced is None or line not in announced.lines)
        assert line not in b['cards'].store.get('agent').lines and line in b['cards'].store.announced.cards['agent'].lines
    finally:
        _release(directory, a.conv, b.conv)

def test_the_provenance_of_each_turn_is_logged_with_its_keys(tool_llm, tmp_path):
    """ With layers : the layer and the key of each line rendered in a turn, persisted in the folder of the store of the
        conversation (never the texts of its lines) — nothing without layers """
    from models.nlu.memory.cards.observation import RENDER_DIR
    from models.nlu.memory.utils import get_memory_log

    directory = str(tmp_path / 'agent')
    seed = {'shared' : {'public' : [AGENT]}}
    a = card_memories(tool_llm, conv_id = 'a', directory = directory, memory_dir = os.path.join(directory, 'a'),
                      store = 'conversation', layers = LAYERS, seed = seed)
    plain = card_memories(tool_llm, conv_id = 'p', directory = directory, memory_dir = os.path.join(directory, 'p'),
                          store = 'conversation')
    try:
        for memories in (a, plain): os.makedirs(memories.directory, exist_ok = True)
        play_turn(a, 'Bonjour', T0, agent = 'Totoro')
        play_turn(plain, 'Bonjour', T0, agent = 'Totoro')
        records = list(get_memory_log(os.path.join(a['cards'].store.own.path, RENDER_DIR)))
        assert len(records) == 1 and records[0]['session'] == str(a.session.id)
        pinned = records[0]['rendered']['pinned_cards']
        assert pinned and all(layer == 'public' for layer, _ in pinned)
        assert "Aime l'automne" not in str(records[0])
        assert plain['cards'].render_log is None
    finally:
        _release(directory, a.conv, plain.conv)
