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

""" The ``cards`` memory, the pinned cards : capped (option ``pinned_max_tokens`` : the first and the last lines, a
marker telling how many are hidden — ``read`` then gives the whole card, and is offered even without index ;
``None`` : no cap), always dated, and said by the template of the agent to prevail over a contradicting memory.
The identity card is rendered under the slug of the agent of the turn (``agent``), the user's under its name. """

import pytest

from utils.text import format_text
from models.nlu.conversations import Conversation
from models.nlu.memory.cards import AGENT, PINNED_MAX_TOKENS, reader
from models.nlu.memory.cards.reader.render import cap_lines
from models.nlu.prompts.templates import en, fr

from ._helpers import T0, card_memories, play_turn

LINES = ['- Ligne {:02d} : un fait assez long sur anna.'.format(i) for i in range(1, 21)]
SEED  = {'cards' : [
    {'name' : AGENT, 'kind' : 'agent', 'description' : 'Totoro, la compagne IA', 'content' : '- Aime le thé.'},
    {'name' : 'user', 'kind' : 'user', 'description' : "l'utilisatrice", 'content' : '\n'.join(LINES), 'updated' : '2026-03-22'}
]}
FR = reader.get_texts('fr')

def _memories(model, ** cards):
    return card_memories(model, seed = SEED, writer = False, ** cards)

def _pinned(turn):
    return turn.selectors['pinned_cards_selector']['items'][0]

def _header(name, description):
    return FR['pinned'].format(name = name, description = description) + FR['pinned_updated'].split('{')[0]

def test_an_uncapped_rendering(tool_llm):
    memories = _memories(tool_llm, pinned_max_tokens = None)
    item = _pinned(play_turn(memories, 'bonjour', T0, lang = 'fr', agent = 'Totoro'))
    assert item['priority'] is True and item['text'].endswith('\n'.join(LINES))      # every line
    assert item['text'].startswith(_header('totoro', 'Totoro, la compagne IA')) and _header('user', "l'utilisatrice") in item['text']
    # the next rendering : the user card under the name of the user (of the last user message)
    memories.emit('session_open', memories.session)
    assert _header('anna', "l'utilisatrice") in _pinned(play_turn(memories, 'encore', T0 + 60, lang = 'fr'))['text']
    assert 'pinned_truncated' not in memories.surface()['cards_index']
    assert memories['cards'].get_config()['pinned_max_tokens'] is None

    # without the name of the agent : the name of the store
    item = _pinned(play_turn(_memories(tool_llm, pinned_max_tokens = None), 'bonjour', T0, lang = 'fr'))
    assert item['text'].startswith(_header(AGENT, 'Totoro, la compagne IA'))

def test_the_default_caps(tool_llm):
    memories = _memories(tool_llm)
    assert memories['cards'].get_config()['pinned_max_tokens'] == PINNED_MAX_TOKENS == {AGENT : 800, 'user' : 600}
    assert _pinned(play_turn(memories, 'bonjour', T0, lang = 'fr'))['priority'] is True

def test_a_capped_pinned_card(tool_llm):
    memories = _memories(tool_llm, pinned_max_tokens = {'user' : 300})
    turn = play_turn(memories, 'bonjour', T0, lang = 'fr', agent = 'Totoro')
    text = _pinned(turn)['text']
    head, tail, hidden = cap_lines(LINES, 300, memories['cards'].token_counter().count_text)
    assert hidden and head and tail
    assert text.endswith('\n'.join(head + [FR['more_lines'].format(n = hidden, name = 'user')] + tail))
    assert '- Aime le thé.' in text                                     # the identity card under its (absent) cap
    assert memories.surface()['cards_index']['pinned_truncated'] == {'user' : hidden}
    assert memories['cards'].get_config()['pinned_max_tokens'] == {'user' : 300}

    # no readable card : `read` is still offered, and gives the whole card (by its name or the user's)
    assert 'memory_index_selector' not in turn.selectors
    (tool, ) = memories.get_tools(turn)
    whole = reader.render_read(memories['cards'].store.get('user'), FR, lang = 'fr', tz = memories['cards'].tz)
    assert tool(name = 'user') == tool(name = 'anna') == whole
    assert tool(name = 'totoro') == FR['in_context'].format(name = 'totoro')     # not capped
    assert [read['outcome'] for read in memories.surface()['cards_reads']] == ['found', 'found', 'in_context']

def test_a_capped_card_without_read_tool(tool_llm):
    memories = _memories(tool_llm, pinned_max_tokens = 300, read_tool = False)
    turn = play_turn(memories, 'bonjour', T0, lang = 'fr')
    hidden = memories.surface()['cards_index']['pinned_truncated']['user']
    assert FR['more_lines_no_read'].format(n = hidden) + '\n' in _pinned(turn)['text']
    assert memories.get_tools(turn) == []

@pytest.mark.parametrize('lang, templates', [('fr', fr), ('en', en)])
def test_the_template_says_the_pinned_cards_prevail(tool_llm, lang, templates):
    memory = {'cards' : {'writer' : False, 'seed' : SEED, 'pinned_max_tokens' : None}, 'memory_workers' : 0}
    prompt = tool_llm.infer('Bonjour !', conv = Conversation(id = 'c'), now = T0, save = False, memory = memory, lang = lang)['prompt']
    render = lambda priority: format_text(
        templates.prompts_default['pinned_cards_format'], pinned_cards = [{'text' : LINES[-1], 'priority' : priority}]
    )
    # the sentence of the priority follows the cards
    sentence = render(True)[len(render(False)) :]
    assert sentence.strip() and LINES[-1] + sentence in prompt
