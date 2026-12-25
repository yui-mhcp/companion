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

""" The ``cards`` memory, the agenda : the ``agenda`` block of the last message (the planned entries of the calendar
days ``[today - past, today + horizon]``, rendered at every turn from ``turn.now`` in the time zone of the
conversation), its surface (``cards_agenda``), ``read('agenda')``, the ``agenda`` line of the index, a moved /
cancelled entry ; the slots of the ``builder`` and the rendering of the ``agenda`` / ``cards`` blocks by the
templates of the agent (before the episodic memories), and the baseline prompt when the memory is off. """

import pytest

from utils.text import format_text
from models.nlu.context.builder import _default_selectors
from models.nlu.conversations import Conversation
from models.nlu.memory.cards import AGENT, Operation, get_prompts, reader
from models.nlu.dates import relative_time
from models.nlu.prompts.templates import en, fr

from ._helpers import T0, card_memories, play_turn

TZ  = 'Europe/Paris'
DAY = 24 * 3600.
FR  = reader.get_texts('fr')

# T0 = vendredi 15 janvier 2027, 09:00 à Paris
AGENDA  = [
    {'when' : '2027-01-15T14:30', 'text' : 'Dentiste'},
    {'when' : '2027-01-18', 'text' : 'Garage'},
    {'when' : '2027-02-10', 'text' : 'Concert'}
]
CARDS   = [
    {'name' : AGENT, 'kind' : 'agent', 'description' : 'Totoro, la compagne IA', 'content' : '- Aime le thé.'},
    {'name' : 'nausicaa', 'kind' : 'person', 'description' : 'Nausicaä, la sœur', 'content' : '- Vit à Rennes.', 'aliases' : ['Nausicaä']}
]

def _memories(model, *, cards = CARDS, entries = AGENDA, ** kwargs):
    return card_memories(model, seed = {'cards' : cards, 'agenda' : entries}, timezone = TZ, writer = False, ** kwargs)

def _block(memories, ids, now, texts = FR, lang = 'fr'):
    """ The `agenda` block of the entries `ids` at `now` """
    agenda = memories['cards'].store.state.agenda
    return reader.render_agenda_block([agenda[i] for i in ids], now, texts, lang = lang, tz = TZ)

def _item(turn):
    return turn.selectors['agenda_selector']['items'][0]

def _commit(cards, op, target, t, ** data):
    op = Operation(op = op, target = target, data = data, rank = 0, messages = ['m1'], evidence = ['T1'])
    cards.store.commit([op], unit = 'u-{}'.format(t), t = t, base = cards.store.state, prompts = get_prompts('fr'))

##############################
#      The agenda block      #
##############################

def test_agenda_block_of_the_turn(tool_llm):
    memories = _memories(tool_llm)
    turn = play_turn(memories, 'bonjour', T0, lang = 'fr')
    assert turn.selectors['agenda_selector']['name'] == 'last'
    assert _item(turn) == {'text' : _block(memories, ['A1', 'A2'], T0), 'today' : 'vendredi 15 janvier 2027', 'entries' : ['A1', 'A2']}
    assert FR['today'] in _item(turn)['text']                              # the dentist is today
    assert memories.surface()['cards_agenda'] == ['A1', 'A2']

    # in English
    turn = play_turn(memories, 'hello', T0 + 60, lang = 'en')
    assert _item(turn)['today'] == 'Friday 15 January 2027'
    assert _item(turn)['text'] == _block(memories, ['A1', 'A2'], T0 + 60, reader.get_texts('en'), 'en')

def test_agenda_block_follows_the_time_of_the_turn(tool_llm):
    """ Everything comes from `turn.now` (an injected time, never the clock) """
    memories = _memories(tool_llm)
    turn = play_turn(memories, 'plus tard', T0 + 3 * DAY, lang = 'fr')      # lundi 18
    assert _item(turn)['entries'] == ['A2'] and _item(turn)['today'] == 'lundi 18 janvier 2027'
    assert _item(turn)['text'] == _block(memories, ['A2'], T0 + 3 * DAY)

    turn = play_turn(memories, 'le lendemain', T0 + 4 * DAY, lang = 'fr')
    assert '({})'.format(FR['yesterday']) in _item(turn)['text']

    # nothing close to `now` : no block, an empty surface
    turn = play_turn(memories, 'bien plus tard', T0 + 10 * DAY, lang = 'fr')
    assert 'agenda_selector' not in turn.selectors and memories.surface()['cards_agenda'] == []

def test_the_time_zone_of_the_conversation_is_the_calendar(tool_llm):
    """ 23:30 UTC on the 14th is the 15th in Paris : the appointment of the 15th is « today » """
    memories = _memories(tool_llm)
    turn = play_turn(memories, 'tard', T0 - 8.5 * 3600, lang = 'fr')       # 2027-01-14 23:30 UTC
    assert _item(turn)['today'] == 'vendredi 15 janvier 2027' and '({}) — Dentiste'.format(FR['today']) in _item(turn)['text']

def test_agenda_window_is_configurable(tool_llm):
    memories = _memories(tool_llm, agenda = {'horizon' : 30})
    assert _item(play_turn(memories, 'bonjour', T0, lang = 'fr'))['entries'] == ['A1', 'A2', 'A3']
    assert memories['cards'].get_config()['agenda'] == {'horizon' : 30, 'past' : 1}
    assert _memories(tool_llm)['cards'].get_config()['agenda'] == {'horizon' : 7, 'past' : 1}

def test_agenda_can_be_disabled(tool_llm):
    """ `agenda = False` : no block, but the entries stay readable with `read('agenda')` """
    memories = _memories(tool_llm, agenda = False)
    turn = play_turn(memories, 'bonjour', T0, lang = 'fr')
    assert 'agenda_selector' not in turn.selectors and memories.surface()['cards_agenda'] == []
    assert memories['cards'].get_config()['agenda'] is False
    (tool, ) = memories.get_tools(turn)
    assert 'Concert' in tool(name = 'agenda')

##############################
#   `read` / index / changes #
##############################

def test_read_agenda(tool_llm):
    memories = _memories(tool_llm)
    turn = play_turn(memories, 'bonjour', T0, lang = 'fr')
    (tool, ) = memories.get_tools(turn)

    expected = reader.render_agenda_read(memories['cards'].store.state, T0, FR, lang = 'fr', tz = TZ)
    assert tool(name = 'agenda') == tool(name = 'Agenda') == expected and 'Concert' in expected    # beyond the horizon
    assert memories.surface()['cards_reads'] == [
        {'name' : 'agenda', 'card' : 'agenda', 'outcome' : 'found'}, {'name' : 'Agenda', 'card' : 'agenda', 'outcome' : 'found'}
    ]

def test_the_index_has_the_agenda_line(tool_llm):
    memories = _memories(tool_llm)
    turn = play_turn(memories, 'bonjour', T0, lang = 'fr')
    assert turn.selectors['memory_index_selector']['items'][0]['text'].endswith('[agenda]\n' + FR['agenda_line'].format(n = 3))
    assert memories.surface()['cards_index']['entries'] == 1

def test_an_agenda_alone_gives_an_index_and_the_read_tool(tool_llm):
    """ No readable card (the pinned one only) but entries to come : the index (the agenda line) and
        `read` are offered """
    memories = _memories(tool_llm, cards = CARDS[:1])
    turn = play_turn(memories, 'bonjour', T0, lang = 'fr')
    assert turn.selectors['memory_index_selector']['items'][0]['text'] == '[agenda]\n' + FR['agenda_line'].format(n = 3)
    assert [tool.name for tool in memories.get_tools(turn)] == ['read']

    # nothing to come : no index, no tool (the prompt of an agent without card)
    memories = _memories(tool_llm, cards = CARDS[:1], entries = [{'when' : '2026-12-01', 'text' : 'passé'}])
    turn = play_turn(memories, 'bonjour', T0, lang = 'fr')
    assert 'memory_index_selector' not in turn.selectors and 'agenda_selector' not in turn.selectors
    assert memories.get_tools(turn) == []

def test_a_moved_entry_appears_at_its_new_date_only_and_a_cancelled_one_never(tool_llm):
    memories = _memories(tool_llm)
    cards    = memories['cards']
    _commit(cards, 'reschedule', 'A1', T0 - 60, entry = 'A1', when = '2027-01-19 10:00', until = None)
    _commit(cards, 'cancel', 'A2', T0 - 30, entry = 'A2')

    turn = play_turn(memories, 'bonjour', T0, lang = 'fr')
    assert _item(turn)['entries'] == ['A1'] and _item(turn)['text'] == _block(memories, ['A1'], T0)
    assert '19 janvier 2027' in _item(turn)['text']

    (tool, ) = memories.get_tools(turn)
    assert 'Garage' not in tool(name = 'agenda')
    assert FR['agenda_line'].format(n = 2) in turn.selectors['memory_index_selector']['items'][0]['text']

##############################
#   Builder and templates    #
##############################

def test_builder_slots():
    """ The `agenda` block then the prefetched `cards`, after the summaries, before the episodic memory """
    keys = list(_default_selectors)
    assert keys[keys.index('summaries') :] == ['summaries', 'agenda', 'cards', 'episodic']
    assert _default_selectors['agenda'] is None and _default_selectors['cards'] is None

AGENDA_ITEM = {'text' : '- un événement daté', 'today' : 'vendredi 15 janvier 2027'}
CARD_ITEM   = {'title' : 'nausicaa', 'text' : '### nausicaa (person) — Nausicaä, la sœur\n- Vit à Rennes.'}
EPISODIC    = [{'id' : 'm1', 'kind' : 'summary', 'score' : 0.9, 't_start' : T0, 'text' : 'Un souvenir.', 'messages' : ['m1']}]

def _render(templates, ** context):
    """ The last message : the blocks of the turn in their default order (`last_message_order`), then the query """
    from models.nlu.prompts.prompt_formatter import _default_last_message_order, build_message_sections

    formats  = {key[: -7] : value for key, value in templates.prompts_default.items() if key.endswith('_format') and value}
    kwargs   = {'now' : T0 + 2 * DAY, 'timestamp_to_str' : lambda t: 'DATE', 'relative_time' : relative_time, ** context}
    sections = build_message_sections(_default_last_message_order, formats, kwargs)
    return format_text(formats['last_message'], text = 'question', last_message_sections = sections, ** kwargs)

@pytest.mark.parametrize('templates', [fr, en])
def test_template_renders_the_agenda_and_the_cards_before_the_episodic_memories(templates):
    text = _render(templates, agenda = [AGENDA_ITEM], cards = [CARD_ITEM], episodic = EPISODIC)
    order = [AGENDA_ITEM['today'], AGENDA_ITEM['text'], CARD_ITEM['text'], EPISODIC[0]['text']]
    assert [text.index(part) for part in order] == sorted(text.index(part) for part in order)
    assert text.endswith('\n\nquestion')

@pytest.mark.parametrize('templates', [fr, en])
def test_template_without_agenda_nor_cards_is_unchanged(templates):
    assert _render(templates, agenda = [], cards = [], episodic = EPISODIC) == _render(templates, episodic = EPISODIC)
    assert _render(templates) == 'question'

##############################
#   End to end (`infer`)     #
##############################

def _infer(model, text, memory = None, ** kwargs):
    model.model.calls, model.model.reply_text = [], 'Ok.'
    conv = Conversation(id = 'c', timezone = TZ)
    return model.infer(text, conv = conv, now = T0, save = False, memory = memory, lang = 'fr', ** kwargs)['prompt']

def test_infer_renders_the_agenda_then_the_prefetched_cards(tool_llm):
    memory = {'cards' : {'writer' : False, 'seed' : {'cards' : CARDS, 'agenda' : AGENDA}}, 'memory_workers' : 0}
    prompt = _infer(tool_llm, 'Que devient Nausicaä ?', memory)
    garage = '- lundi 18 janvier 2027 ({}) — Garage'.format(FR['in_days'].format(n = 3))
    assert prompt.index('vendredi 15 janvier 2027') < prompt.index(garage) < prompt.index('### nausicaa (person)') < prompt.rindex('Que devient Nausicaä ?')

def test_memory_off_keeps_the_baseline_prompt(tool_llm):
    """ A prompt without the `cards` memory holds neither block ; an empty `cards` memory gives the
        baseline prompt byte for byte ; a seeded one without agenda nor prefetch has no block either """
    baseline = _infer(tool_llm, 'Bonjour !')
    assert _infer(tool_llm, 'Bonjour !', {'cards' : {'writer' : False}, 'memory_workers' : 0}) == baseline

    memory = {'cards' : {'writer' : False, 'seed' : {'cards' : CARDS, 'agenda' : AGENDA}, 'agenda' : False, 'prefetch' : False}, 'memory_workers' : 0}
    prompt = _infer(tool_llm, 'Bonjour !', memory)
    assert 'Dentiste' not in prompt and '### nausicaa (person)' not in prompt
