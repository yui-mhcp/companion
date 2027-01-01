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

""" The ``cards`` memory, read face : the frozen sections (``pinned_cards`` / ``memory_index``, rendered again at a
session open, at a ``summary`` event, and every ``refresh_turns`` turns since the last rendering), the ``read`` tool
(offered while the index has entries ; found / already in context / unknown) and, end to end on the fake runtime, a
native ``read`` call through ``BaseLLM.infer`` (the sections in the system prompt, the tool schema, its result). """

import pytest

from utils.text import format_text
from utils.translation import get_translation
from models.nlu.conversations import Conversation
from models.nlu.memory.cards import AGENT, Operation, get_prompts, reader
from models.nlu.memory.cards.reader import face
from models.nlu.memory.cards.reader.face import ReadTool
from models.nlu.prompts.templates import en, fr

from ._helpers import T0, call_xml, card_memories, play_turn

SEED = {'cards' : [
    {'name' : AGENT, 'kind' : 'agent', 'description' : 'Totoro, la compagne IA', 'content' : '- Aime le thé.'},
    {'name' : 'user', 'kind' : 'user', 'description' : "l'utilisatrice", 'content' : '- Pharmacienne.'},
    {'name' : 'nausicaa', 'kind' : 'person', 'description' : 'Nausicaä, la sœur', 'content' : '- Vit à Rennes.', 'aliases' : ['Nausicaä']}
]}
FR = reader.get_texts('fr')

def _memories(model, ** cards):
    return card_memories(model, seed = SEED, ** {'writer' : False, ** cards})

def _index(turn):
    return turn.selectors['memory_index_selector']['items'][0]

def _add_card(cards, name, t):
    """ A card committed by another unit (e.g. another conversation of the agent) """
    op = Operation(op = 'write', target = name, rank = 0, data = {
        'name' : name, 'description' : name, 'content' : '- x.', 'kind' : 'topic', 'aliases' : []
    })
    cards.store.commit([op], unit = 'u-{}'.format(name), t = t, base = cards.store.state, prompts = get_prompts('fr'))

##############################
#      Frozen sections       #
##############################

def test_sections_are_frozen_until_the_next_session(tool_llm):
    memories = _memories(tool_llm)
    cards    = memories['cards']
    first    = play_turn(memories, 'bonjour', T0, lang = 'fr')
    index    = _index(first)
    assert index['text'] == reader.render_memory_index(cards.store.state, FR)[0] and index['read']
    pinned   = first.selectors['pinned_cards_selector']['items'][0]
    assert pinned['priority'] and pinned['text'].startswith('### agent ')          # no agent named : its store name

    _add_card(cards, 'velo', T0 + 30)
    second = play_turn(memories, 'et toi ?', T0 + 60, lang = 'fr')
    assert _index(second) is index                                     # byte-identical : not rendered again

    memories.emit('session_open', memories.session)
    third = play_turn(memories, 'nouvelle session', T0 + 120, lang = 'fr')
    assert '- velo — velo' in _index(third)['text']
    surface = memories.surface()['cards_index']
    assert {k : surface[k] for k in ('entries', 'omitted', 'refreshes')} == {'entries' : 2, 'omitted' : 0, 'refreshes' : 2}

def test_sections_are_refreshed_every_refresh_turns(tool_llm):
    memories = _memories(tool_llm, refresh_turns = 2)
    play_turn(memories, 'un', T0)
    _add_card(memories['cards'], 'velo', T0 + 10)
    play_turn(memories, 'deux', T0 + 20)
    assert 'velo' in _index(play_turn(memories, 'trois', T0 + 40))['text']       # 2 turns since the rendering

@pytest.mark.parametrize('refresh_turns', [None, 2])
def test_sections_follow_the_summaries(tool_llm, refresh_turns):
    """ A `summary` event (a memory of summaries in the list) refreshes the sections ; a long stretch without
        fold (e.g. a long segment) is still refreshed by `refresh_turns` """
    memories = _memories(tool_llm, refresh_turns = refresh_turns, memories = {'summaries' : {}})
    play_turn(memories, 'un', T0)
    _add_card(memories['cards'], 'velo', T0 + 10)
    assert 'velo' not in _index(play_turn(memories, 'deux', T0 + 20))['text']

    if refresh_turns is None: memories.emit('summary', {'id' : 's1'})
    assert 'velo' in _index(play_turn(memories, 'trois', T0 + 40))['text']

def test_a_summary_after_the_start_of_a_turn_still_refreshes_its_sections(tool_llm):
    """ A `summary` dispatched after `turn_begin` (its job finished meanwhile) : the sections of the turn are
        rendered at their first use, after it """
    memories = _memories(tool_llm, refresh_turns = None, memories = {'summaries' : {}})
    cards    = memories['cards']
    play_turn(memories, 'un', T0)
    _add_card(cards, 'velo', T0 + 10)
    turn = play_turn(memories, 'deux', T0 + 20)
    cards.on_turn_begin(turn)
    cards.on_summary({'id' : 's1'})
    assert 'velo' in cards.get_selectors(turn)['memory_index']['items'][0]['text']

def test_no_readable_card_no_index_and_no_tool(tool_llm):
    memories = card_memories(tool_llm, seed = {'cards' : SEED['cards'][:2]}, writer = False)
    turn = play_turn(memories, 'bonjour', T0)
    assert 'memory_index_selector' not in turn.selectors and 'pinned_cards_selector' in turn.selectors
    assert memories.get_tools(turn) == []

    # an empty agent : the prompt is the baseline one
    memories = card_memories(tool_llm, writer = False)
    turn = play_turn(memories, 'bonjour', T0)
    assert turn.selectors == {} and memories.get_tools(turn) == []

##############################
#        `read` tool         #
##############################

def test_read_tool_outcomes(tool_llm):
    memories = _memories(tool_llm)
    cards    = memories['cards']
    turn     = play_turn(memories, 'bonjour', T0, lang = 'fr')
    (tool, ) = memories.get_tools(turn)
    assert tool.name == 'read' and list(tool.signature.parameters) == ['name']
    for lang in ('fr', 'en'):
        assert tool.to_json(lang)['function']['description'] == get_translation(ReadTool.description, lang)

    assert tool(name = 'Nausicaä') == reader.render_read(cards.store.get('nausicaa'), FR, lang = 'fr', tz = cards.tz)
    assert tool(name = 'user') == FR['in_context'].format(name = 'user')
    assert tool(name = 'anna') == FR['in_context'].format(name = 'anna')        # the user name
    assert tool(name = 'leah').startswith(FR['unknown'].format(name = 'leah'))
    assert memories.surface()['cards_reads'] == [
        {'name' : 'Nausicaä', 'card' : 'nausicaa', 'outcome' : 'found'}, {'name' : 'user', 'card' : None, 'outcome' : 'in_context'},
        {'name' : 'anna', 'card' : None, 'outcome' : 'in_context'}, {'name' : 'leah', 'card' : None, 'outcome' : 'unknown'}
    ]

    play_turn(memories, 'suite', T0 + 60)
    assert memories.surface()['cards_reads'] == []                      # reset at each turn

def test_a_long_card_is_read_by_its_view(tool_llm):
    """ Beyond `read_tokens` (one token per character with the fake tokenizer), its first and last lines without
        embedder ; within, the whole card """
    lines = ['- Ligne numero {} de la fiche de Nausicaa.'.format(i) for i in range(12)]
    seed  = {'cards' : SEED['cards'][: 2] + [{** SEED['cards'][2], 'content' : '\n'.join(lines)}]}
    memories = card_memories(tool_llm, seed = seed, writer = False, views = {'read_tokens' : 200})
    turn     = play_turn(memories, 'bonjour', T0, lang = 'fr')
    (tool, ) = memories.get_tools(turn)
    text = tool(name = 'nausicaa')
    assert lines[0] in text and lines[-1] in text and lines[6] not in text and FR['view_hidden'].split('{')[0] in text
    memories = card_memories(tool_llm, seed = seed, writer = False, views = {'read_tokens' : None})
    turn     = play_turn(memories, 'bonjour', T0, lang = 'fr')
    (tool, ) = memories.get_tools(turn)
    assert all(line in tool(name = 'nausicaa') for line in lines)

def test_a_view_shows_the_compact_pointers_whatever_was_prefetched(tool_llm, monkeypatch):
    """ The pointers of a card compacted (`compact`) : their line in its view, even when the pointer to one of the
        sub-cards is already in the context, the lines prefetched not repeated """
    topics  = ('jeux', 'films', 'velo')
    lines   = ['- Voyages : fiche nausicaa-{}.'.format(t).replace('Voyages', t.capitalize()) for t in topics] + \
        ['- Ligne numero {} de la fiche de Nausicaa.'.format(i) for i in range(12)]
    seed    = {'cards' : SEED['cards'][: 2] + [{** SEED['cards'][2], 'content' : '\n'.join(lines)}] + [
        {'name' : 'nausicaa-' + t, 'description' : 'Nausicaä : ' + t, 'content' : '- x.', 'parent' : 'nausicaa'} for t in topics
    ]}
    memories = card_memories(tool_llm, seed = seed, writer = False, views = {'read_tokens' : 250}, compact = 'plain')
    turn     = play_turn(memories, 'bonjour', T0, lang = 'fr')
    version  = memories['cards'].store.state.cards['nausicaa'].version
    monkeypatch.setattr(face, 'prefetched', lambda turn: {'nausicaa' : {'lines' : [1, 3], 'version' : version}})
    (tool, ) = memories.get_tools(turn)
    text     = tool(name = 'nausicaa')
    assert 'nausicaa-jeux, nausicaa-films, nausicaa-velo' in text and 'fiche nausicaa-films' not in text
    assert lines[3] not in text and lines[-1] in text
    # a line of the sub-cards and 12 lines : those neither shown nor prefetched are counted
    shown = sum(line in text for line in lines[3 :])
    assert FR['view_hidden'].format(n = 11 - shown) in text
    assert 'compact' in _index(turn)

def test_read_tool_can_be_disabled(tool_llm):
    memories = _memories(tool_llm, read_tool = False)
    turn = play_turn(memories, 'bonjour', T0)
    assert memories.get_tools(turn) == [] and not _index(turn)['read']
    assert memories['cards'].get_config()['read_tool'] is False

##############################
#   End to end (`infer`)     #
##############################

def _infer(model, text, lang = 'fr', ** cards):
    memory = {'cards' : {'writer' : False, 'seed' : SEED, ** cards}, 'memory_workers' : 0}
    return model.infer(text, conv = Conversation(id = 'c'), now = T0, save = False, memory = memory, lang = lang, agent = 'Totoro')

def test_native_read_through_infer(tool_llm):
    tool_llm.model.reply_text = [call_xml('read', name = 'nausicaa'), 'Elle vit a Rennes.']     # an ascii tokenizer
    # no prefetch : « Nausicaä » would be linked by name, and `read` would only get a reminder
    out = _infer(tool_llm, 'Que devient Nausicaä ?', prefetch = False)

    assert out['tool_mode'] == 'native' and out['predicted'] == 'Elle vit a Rennes.'
    (call, ) = out['tool_rounds'][0]['calls']
    nausicaa = reader.render_read(out['memories']['cards'].store.get('nausicaa'), FR, lang = 'fr', tz = out['memories']['cards'].tz)
    assert call['name'] == 'read' and call['output'] == nausicaa

    # the prompt (of the last pass) : the tool schema first, the sections of the memory, the result
    prompt = out['prompt']
    assert prompt.startswith('<tools>{"type": "function", "function": {"name": "read"')
    assert '- nausicaa — Nausicaä, la sœur' in prompt and '### totoro — ' in prompt              # the agent of the turn
    assert prompt.index('### totoro — ') < prompt.index('- nausicaa — Nausicaä, la sœur') < prompt.index('<tool>' + nausicaa)
    assert out['memories'].surface()['cards_reads'] == [{'name' : 'nausicaa', 'card' : 'nausicaa', 'outcome' : 'found'}]

@pytest.mark.parametrize('lang, templates', [('fr', fr), ('en', en)])
@pytest.mark.parametrize('read_tool', [True, False])
def test_the_index_section_follows_the_read_tool(tool_llm, lang, templates, read_tool):
    """ The section of the index is rendered by the template of the agent, its instruction to call `read`
        only while the tool is offered """
    prompt  = _infer(tool_llm, 'Bonjour !', lang = lang, read_tool = read_tool)['prompt']
    render  = lambda read: format_text(
        templates.prompts_default['memory_index_format'], memory_index = [{'text' : '[person]\n- nausicaa — Nausicaä, la sœur', 'read' : read}]
    )
    assert render(True) != render(False)
    assert render(read_tool) in prompt and render(not read_tool) not in prompt
    assert ('<tools>' in prompt) == read_tool
