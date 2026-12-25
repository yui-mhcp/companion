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

""" The read face of the cards (`cards/render.py`, pure code) : the pinned cards (capped, the lines they
show), the memory index (readable cards by kind, whole entries of the most recently updated ones, the
`agenda` line), the frozen sections, the `read` tool (a card, an extract, a reminder, the agenda, the close
names) and the `agenda` block """

import pytest

from models.nlu.memory.cards import AGENDA, AGENT, USER, AgendaEntry, CardState, display_names
from models.nlu.memory.cards.reader import render
from models.nlu.memory.cards.reader.render import FrozenSections, freeze, read_card

from .._helpers import card, state

FR      = render.get_texts('fr')
EN      = render.get_texts('en')
TZ      = 'Europe/Paris'
NOW     = 1_800_000_000.0           # vendredi 15 janvier 2027, 09:00 à Paris
NAMES   = display_names('Totoro', 'Anna')

STATE = state(
    card(AGENT, '- Aime le thé.', kind = 'agent', description = 'Totoro, la compagne IA'),
    card(USER, '- Pharmacienne.', kind = 'user', description = "anna, l'utilisatrice"),
    card('nausicaa', '- Vit à Rennes.', kind = 'person', description = 'Nausicaä, la sœur', updated = 300.),
    card('pain-maison', kind = 'topic', description = 'Le pain au levain', aliases = ['levain'], updated = 100.),
    card('porco', kind = 'person', description = 'Porco, un collègue', updated = 200.)
)

def lines_count(text):
    """ A token per line (a blank line : 1) """
    return len(text.split('\n'))

def test_texts_fall_back_on_english():
    assert render.get_texts('de') is render.READER['en'] and FR is render.READER['fr']
    assert set(FR) == set(EN)

##############################
#       Pinned cards         #
##############################

def test_pinned_cards_in_order_under_their_displayed_names():
    text, visible = render.render_pinned(STATE, FR, names = NAMES)
    assert text == '\n\n'.join([
        FR['pinned'].format(name = 'totoro', description = 'Totoro, la compagne IA') + '\n- Aime le thé.',
        FR['pinned'].format(name = 'Anna', description = "anna, l'utilisatrice") + '\n- Pharmacienne.'
    ])
    assert visible == {AGENT : ['- Aime le thé.'], USER : ['- Pharmacienne.']}
    # an empty pinned card is not rendered ; no content at all : no section
    assert render.render_pinned(state(card(USER, description = 'anna')), FR, names = NAMES) == (None, {})

def test_pinned_cards_are_dated_capped_and_never_show_a_theme():
    lines   = ['- Ligne {}. #user'.format(i) for i in range(10)]
    current = state(card(USER, * lines, kind = 'user', description = 'anna', updated = 300.))
    text, visible = render.render_pinned(current, FR, names = {}, max_tokens = {USER : 4}, count = lines_count)
    assert text.split('\n')[0].startswith(FR['pinned'].format(name = USER, description = 'anna') + FR['pinned_updated'].split('{')[0])
    assert visible == {USER : lines[: 2] + lines[-2 :]} and '#user' not in text
    assert FR['more_lines'].format(n = 6, name = USER) in text
    assert render.render_pinned(current, FR, names = {}, max_tokens = {AGENT : 4}, count = len)[1] == {USER : lines}

def test_the_pointers_of_a_pinned_card_are_not_rendered_nor_capped():
    """ The pointers to the children are listed by the index : out of the pinned section and of its cap, but among
        the lines shown (never prefetched, never a reason to `read` the card) """
    pointer = '- Travail : fiche user-travail. #user'
    lines   = ['- Ligne 0. #user', pointer, '- Ligne 1. #user', '- Ligne 2. #user']
    current = state(
        card(USER, * lines, kind = 'user', description = 'anna'),
        card('user-travail', '- Pharmacienne.', parent = USER, description = 'son travail')
    )
    text, visible = render.render_pinned(current, FR, names = {}, max_tokens = {USER : 4}, count = lines_count)
    assert 'user-travail' not in text and FR['more_lines'].split('{')[0] not in text
    assert sorted(visible[USER]) == sorted(lines)
    frozen = freeze(current, FR, names = {}, count = lines_count, pinned_max_tokens = {USER : 4})
    assert frozen.hidden == {} and frozen.eligible(current.cards[USER]) == set()
    # a card of pointers only : no block, its pointers still shown by the index
    only = state(card(USER, pointer, description = 'anna'), current.cards['user-travail'])
    assert render.render_pinned(only, FR, names = {}) == (None, {USER : [pointer]})

##############################
#        Memory index        #
##############################

def test_memory_index_lists_the_children_of_a_pinned_card_under_its_displayed_name():
    current = state(
        card(AGENT, '- Aime le thé.', kind = 'agent', description = 'Totoro'),
        card(USER, '- Pharmacienne.', kind = 'user', description = 'anna'),
        card('totoro-gouts', '- x.', parent = AGENT, description = 'ses goûts'),
        card('user-travail', '- x.', parent = USER, description = 'son travail'),
        card('nausicaa', '- x.', kind = 'person', description = 'Nausicaä')
    )
    text, entries, _ = render.render_memory_index(current, FR, names = NAMES)
    assert text == '[totoro]\n- totoro-gouts — ses goûts\n\n[Anna]\n- user-travail — son travail\n\n[person]\n- nausicaa — Nausicaä'
    assert entries == 3
    # without displayed names : the names in the store
    assert render.render_memory_index(current, FR)[0].startswith('[agent]\n- totoro-gouts')

def test_memory_index_lists_the_readable_cards_by_kind():
    text, entries, omitted = render.render_memory_index(STATE, FR)
    assert text == '[person]\n- nausicaa — Nausicaä, la sœur\n- porco — Porco, un collègue\n\n[topic]\n- pain-maison — Le pain au levain'
    assert (entries, omitted) == (3, {})
    assert render.render_memory_index(state(STATE.cards[AGENT]), FR) == (None, 0, {})

TREE = state(
    card(AGENT, '- Aime le thé.', kind = 'agent', description = 'Totoro'),
    card(USER, '- Pharmacienne.', '- Travail : fiche user-travail.', '- Piano : fiche user-piano.', kind = 'user', description = 'anna'),
    card('user-travail', '- x.', parent = USER, description = 'son travail', updated = 300.),
    card('user-piano', '- x.', parent = USER, description = 'le piano', updated = 100.),
    card('nausicaa', '- x.', '- Travail : fiche nausicaa-travail.', kind = 'person', description = 'Nausicaä', updated = 50.),
    card('nausicaa-travail', '- x.', parent = 'nausicaa', kind = 'person', description = 'son travail', updated = 200.)
)

def test_memory_index_keeps_every_root_then_the_most_recently_updated_children():
    # the root `nausicaa` first (`[person]`, its entry, the blank line : 3), then user-travail (300 : `[Anna]` + entry + blank),
    # nausicaa-travail (200, `[person]`) 1 : 7 ; user-piano (100) would add 1
    text, entries, omitted = render.render_memory_index(TREE, FR, names = NAMES, max_tokens = 7, count = lines_count)
    assert entries == 3 and omitted == {USER : ['user-piano']}
    assert text.split('\n')[-1] == FR['more_children'].format(n = 1, parents = FR['child_count'].format(name = 'Anna', n = 1))
    text, entries, omitted = render.render_memory_index(TREE, FR, names = NAMES, max_tokens = 3, count = lines_count, read = False)
    assert entries == 1 and omitted == {USER : ['user-piano', 'user-travail'], 'nausicaa' : ['nausicaa-travail']}
    # the pinned cards first in the closing line, then the other parents by name
    assert text == '[person]\n- nausicaa — Nausicaä\n\n' + FR['more_children_no_read'].format(n = 3, parents = ', '.join([
        FR['child_count'].format(name = 'Anna', n = 2), FR['child_count'].format(name = 'nausicaa', n = 1)
    ]))
    # a root is kept beyond the budget
    assert render.render_memory_index(TREE, FR, names = NAMES, max_tokens = 0, count = lines_count)[1] == 1
    # within the budget : the rendering without budget
    assert render.render_memory_index(TREE, FR, names = NAMES, max_tokens = 100, count = lines_count) == \
        render.render_memory_index(TREE, FR, names = NAMES)

def test_memory_index_with_the_agenda_line():
    agenda = {'A1' : AgendaEntry('A1', '2027-01-15T14:30', 'Dentiste'), 'A2' : AgendaEntry('A2', '2027-01-01', 'Passé')}
    nausicaa    = state(STATE.cards['nausicaa'], agenda = agenda.values())
    text, entries, omitted = render.render_memory_index(nausicaa, FR, now = NOW, tz = TZ)
    assert text == '[person]\n- nausicaa — Nausicaä, la sœur\n\n[agenda]\n' + FR['agenda_line'].format(n = 1)
    assert (entries, omitted) == (1, {})                                # the agenda line is not a card
    # the agenda alone ; nothing to come any more ; no `now`
    only = CardState(agenda = agenda)
    assert render.render_memory_index(only, FR, now = NOW, tz = TZ) == ('[agenda]\n' + FR['agenda_line'].format(n = 1), 0, {})
    assert render.render_memory_index(only, FR, now = NOW + 86400., tz = TZ) == (None, 0, {})
    assert render.render_memory_index(only, FR) == (None, 0, {})

##############################
#      Frozen sections       #
##############################

def test_frozen_sections():
    frozen = freeze(STATE, FR, names = NAMES, count = lines_count, now = NOW, tz = TZ)
    assert frozen.pinned == render.render_pinned(STATE, FR, names = NAMES)[0]
    assert frozen.index == render.render_memory_index(STATE, FR)[0] and (frozen.entries, frozen.omitted) == (3, 0)
    assert frozen.items['pinned_cards'] == {'text' : frozen.pinned, 'priority' : True}
    assert frozen.items['memory_index'] == {'text' : frozen.index, 'read' : True}
    assert frozen.offers_read and frozen.hidden == {}

    # the lines out of the sections : every line of a readable card, the hidden lines of a capped pinned card
    lines  = ['- Ligne {}.'.format(i) for i in range(6)]
    capped = state(card(USER, * lines, description = 'anna'), STATE.cards['nausicaa'])
    frozen = freeze(capped, FR, names = {}, count = lines_count, pinned_max_tokens = 4)
    assert frozen.hidden == {USER : 2} and frozen.eligible(capped.cards[USER]) == {2, 3}
    assert frozen.eligible(capped.cards['nausicaa']) == {0}

def test_read_is_offered_while_the_index_has_entries_or_a_card_is_capped():
    assert not FrozenSections().offers_read and FrozenSections(index = 'x').offers_read
    assert FrozenSections(hidden = {USER : 2}).offers_read and not FrozenSections(index = 'x', read = False).offers_read
    assert FrozenSections().items == {'pinned_cards' : None, 'memory_index' : None}

##############################
#        `read` tool         #
##############################

def _read(name, frozen = None, current = STATE, ** kwargs):
    frozen = frozen or freeze(current, FR, names = NAMES)
    return read_card(current, name, FR, frozen = frozen, names = NAMES, lang = 'fr', ** kwargs)

def test_read_a_card():
    outcome, name, text = _read('Nausicaä')
    assert (outcome, name) == (render.FOUND, 'nausicaa') and text == render.render_read(STATE.cards['nausicaa'], FR, lang = 'fr')
    # a card whose whole content is already prefetched : a reminder ; an extract : the card
    assert _read('nausicaa', prefetched = {'nausicaa' : True}) == (render.IN_CONTEXT, 'nausicaa', FR['in_context_prefetched'].format(name = 'nausicaa'))
    assert _read('nausicaa', prefetched = {'nausicaa' : False})[0] == render.FOUND

def test_read_a_card_by_its_view():
    """ A card longer than the budget of `read` : its view (`view(card) -> (indices, n_skipped)`), the lines not shown
        told, those already in the context too """
    current = state(card('nausicaa', '- Soeur.', '- Vit à Rennes.', '- Pharmacienne.', '- Aime Satie.', description = 'Nausicaä'))
    frozen  = freeze(current, FR, names = NAMES)
    outcome, name, text = read_card(current, 'nausicaa', FR, frozen = frozen, names = NAMES, lang = 'fr', view = lambda card: ([1, 2], 1))
    lines = text.split('\n')
    assert (outcome, name) == (render.FOUND, 'nausicaa') and lines[-4 :] == [
        '- Vit à Rennes.', '- Pharmacienne.', FR['view_hidden'].format(n = 1), FR['view_prefetched'].format(n = 1)
    ]
    # every line not shown already in the context : no marker of hidden lines
    text = render.render_view(current.cards['nausicaa'], FR, [0, 1], skipped = 2, lang = 'fr')
    assert text.split('\n')[-1] == FR['view_prefetched'].format(n = 2) and FR['view_hidden'].format(n = 0) not in text
    # a view of every line : the card
    assert read_card(current, 'nausicaa', FR, frozen = frozen, names = NAMES, lang = 'fr', view = lambda card: None)[2] == \
        render.render_read(current.cards['nausicaa'], FR, lang = 'fr')

def test_the_index_lists_the_roots_and_their_children():
    current = state(
        card('nausicaa', '- x.', description = 'Nausicaä'), card('nausicaa-travail', '- x.', parent = 'nausicaa', description = 'son travail'),
        card('nausicaa-travail-collegues', '- x.', parent = 'nausicaa-travail', description = 'ses collègues')
    )
    text, entries, _ = render.render_memory_index(current, FR)
    assert entries == 2 and 'nausicaa-travail — son travail' in text and 'collegues' not in text
    # a grandchild is still read by its name
    assert read_card(current, 'nausicaa-travail-collegues', FR, frozen = freeze(current, FR, names = NAMES), names = NAMES)[0] == render.FOUND

def test_read_a_pinned_card():
    # whole in the frozen section : a reminder, under its name in the store or its displayed one
    assert _read('Anna') == (render.IN_CONTEXT, None, FR['in_context'].format(name = 'Anna'))
    assert _read('totoro')[0] == _read(AGENT)[0] == render.IN_CONTEXT
    # a line out of the frozen section (written since its rendering) : the card
    frozen = freeze(STATE, FR, names = NAMES)
    later  = state(* [c for n, c in STATE.cards.items() if n != USER], STATE.cards[USER].copy(content = '- Pharmacienne.\n- Nouveau.'))
    assert _read('anna', frozen = frozen, current = later)[: 2] == (render.FOUND, USER)

def test_read_a_pinned_card_whose_children_the_index_omits():
    """ Its pointers are not rendered : its sub-cards are listed (`CHILDREN`), never a reminder """
    frozen = freeze(TREE, FR, names = NAMES, count = lines_count, index_max_tokens = 7)
    assert frozen.omitted == 1 and frozen.omitted_children == {USER : ['user-piano']}
    outcome, name, text = read_card(TREE, 'Anna', FR, frozen = frozen, names = NAMES, lang = 'fr')
    assert (outcome, name) == (render.CHILDREN, USER)
    assert text.split('\n')[1 :] == [FR['children'], '- user-piano — le piano', '- user-travail — son travail']
    # the identity : none of its children omitted, a reminder
    assert read_card(TREE, 'totoro', FR, frozen = frozen, names = NAMES, lang = 'fr')[0] == render.IN_CONTEXT
    # every child listed : a reminder
    whole = freeze(TREE, FR, names = NAMES, count = lines_count)
    assert read_card(TREE, 'Anna', FR, frozen = whole, names = NAMES, lang = 'fr')[0] == render.IN_CONTEXT

def test_read_the_agenda_or_an_unknown_card():
    agenda  = state(* STATE.cards.values(), agenda = [AgendaEntry('A1', '2027-01-20', 'Garage')])
    outcome, name, text = _read(AGENDA, current = agenda, now = NOW, tz = TZ)
    assert (outcome, name) == (render.FOUND, AGENDA) and text == render.render_agenda_read(agenda, NOW, FR, lang = 'fr', tz = TZ)

    close = ', '.join(render.close_names(STATE, 'leah'))
    assert _read('leah') == (render.UNKNOWN, None, FR['unknown'].format(name = 'leah') + FR['close'].format(names = close))
    assert _read('zzz')[2] == FR['unknown'].format(name = 'zzz') + FR['no_close']

def test_render_read():
    pain = STATE.cards['pain-maison'].copy(content = '- Levain de seigle. #pain-maison', updated = 1_800_000_000.)
    assert render.render_read(pain, FR, lang = 'fr', tz = 'UTC').split('\n') == [
        FR['card'].format(name = 'pain-maison', kind = 'topic', description = 'Le pain au levain'),
        FR['aliases'].format(aliases = 'levain'), FR['updated'].format(date = '15 janvier 2027'), '- Levain de seigle.'
    ]
    assert render.render_read(STATE.cards['porco'], FR, lang = 'fr').endswith(FR['empty_card'])

def test_render_read_an_extract():
    nausicaa = card('nausicaa', '- Vit à Rennes.', '- Pharmacienne.', '- A un chat.', kind = 'person', description = 'Nausicaä, la sœur')
    assert render.render_read(nausicaa, FR, lines = [2, 0], lang = 'fr').split('\n')[1 :] == [
        '- Vit à Rennes.', '- A un chat.', FR['more_lines'].format(n = 1, name = 'nausicaa')
    ]
    assert render.render_read(nausicaa, FR, lines = [1], read = False, lang = 'fr').endswith(FR['more_lines_no_read'].format(n = 2))
    assert render.render_read(nausicaa, FR, lines = [0, 1, 2], lang = 'fr') == render.render_read(nausicaa, FR, lang = 'fr')
    # a pinned card under its displayed name
    assert render.render_read(STATE.cards[USER], FR, lines = [0], name = 'Anna', lang = 'fr').startswith('### Anna ')

def test_resolve_a_requested_name():
    assert render.resolve(STATE, 'nausicaa').name == 'nausicaa' and render.resolve(STATE, 'Nausicaä').name == 'nausicaa'
    assert render.resolve(STATE, 'pain maison').name == 'pain-maison' and render.resolve(STATE, 'Levain').name == 'pain-maison'
    # the pinned and the special cards are not readable
    assert render.resolve(STATE, USER) is None and render.resolve(STATE, 'haku') is None
    assert render.resolve(state(card(AGENDA)), AGENDA) is None

def test_close_names():
    assert render.close_names(STATE, 'nausikaa')[0] == 'nausicaa'
    assert render.close_names(STATE, 'pain-maisons') == ['pain-maison']
    assert render.close_names(STATE, 'zzz') == []

##############################
#       Agenda block         #
##############################

def _block(* entries, now = NOW, texts = FR, lang = 'fr', tz = TZ):
    return render.render_agenda_block(list(entries), now, texts, lang = lang, tz = tz)

@pytest.mark.parametrize('when, until, relative', [
    ('2027-01-15T14:30', None, 'today'), ('2027-01-16', None, 'tomorrow'), ('2027-01-14', None, 'yesterday'),
    ('2027-01-15', '2027-01-20', 'today'), ('2027-01-12', '2027-01-15', 'ongoing')
])
def test_the_relative_day_of_an_entry(when, until, relative):
    for texts, lang in ((FR, 'fr'), (EN, 'en')):
        assert '({}) — x'.format(texts[relative]) in _block(AgendaEntry('A', when, 'x', until = until), texts = texts, lang = lang)

def test_the_relative_day_counts_the_calendar_days():
    assert _block(AgendaEntry('A', '2027-01-20', 'x')).endswith('({}) — x'.format(FR['in_days'].format(n = 5)))
    assert _block(AgendaEntry('A', '2027-01-13', 'x')).endswith('({}) — x'.format(FR['days_ago'].format(n = 2)))
    # a month or a year : no relative day
    assert _block(AgendaEntry('A', '2027-01', 'x'), AgendaEntry('B', '2027', 'y')) == '- janvier 2027 — x\n- 2027 — y'
    # 23:30 UTC on the 14th is already the 15th in Paris : the day of `now` in the time zone of the agent
    late = NOW - 8.5 * 3600
    assert _block(AgendaEntry('A', '2027-01-23', 'x'), now = late).endswith(FR['in_days'].format(n = 8) + ') — x')
    assert _block(AgendaEntry('A', '2027-01-23', 'x'), now = late, tz = 'UTC').endswith(FR['in_days'].format(n = 9) + ') — x')

def test_read_the_whole_agenda():
    entries = [AgendaEntry('A1', '2027-02-10', 'Concert'), AgendaEntry('A2', '2027-01-01', 'Passé')]
    current = CardState(agenda = {entry.id : entry for entry in entries})
    assert render.render_agenda_read(current, NOW, FR, lang = 'fr', tz = TZ) == _block(entries[0])
    assert render.render_agenda_read(CardState(), NOW, EN, lang = 'en', tz = TZ) == EN['agenda_empty']
