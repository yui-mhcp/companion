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

""" The rendering of the cards for the writer (`cards/render.py`) : the index (grouped by kind, a token
budget of whole entries), a card (its header under its displayed name, aliases, update day), a card as a
line diff (within a context), the agenda """

from models.nlu.memory.cards import AGENT, CANCELLED
from models.nlu.memory.cards.render import (
    index_lines, index_within, render_agenda, render_card, render_card_diff, render_entry, render_index
)

from ._helpers import PROMPTS, TZ, card, entry

CARDS = [
    card('nausicaa', '- Soeur.', kind = 'person', description = 'Nausicaä', updated = 3.),
    card('porco', kind = 'person', description = 'Porco', updated = 2.),
    card('velo', kind = 'object', description = 'Le vélo', updated = 1.)
]

def test_index_lines_by_kind():
    assert index_lines(CARDS) == ['[object]', '- velo — Le vélo', '', '[person]', '- nausicaa — Nausicaä', '- porco — Porco']
    assert render_index([], PROMPTS) == PROMPTS.message('no_index')
    assert 'velo' not in render_index(CARDS, PROMPTS, exclude = ['velo'])

def test_index_within_keeps_whole_entries():
    count = lambda text: 1                   # a token per line
    # by priority : the header of a new kind (and its blank line) counted with its first entry
    kept, omitted = index_within(CARDS, 4, count, key = lambda c: -c.updated)
    assert [c.name for c in kept] == ['nausicaa', 'porco'] and omitted == 1
    assert index_within(CARDS, None, count, key = lambda c: c.name) == (sorted(CARDS, key = lambda c: c.name), 0)
    assert index_within(CARDS, 1, count, key = lambda c: c.name) == ([], 3)

def test_index_within_always_keeps_the_kept_entries():
    count = lambda text: 1
    # `velo` kept first (3 : its header, the blank line, its entry), then the others in order while they fit
    kept, omitted = index_within(CARDS, 5, count, key = lambda c: -c.updated, keep = lambda c: c.name == 'velo')
    assert [c.name for c in kept] == ['velo'] and omitted == 2
    kept, omitted = index_within(CARDS, 6, count, key = lambda c: -c.updated, keep = lambda c: c.name == 'velo')
    assert [c.name for c in kept] == ['velo', 'nausicaa'] and omitted == 1
    # beyond the budget : still kept
    assert [c.name for c in index_within(CARDS, 0, count, key = lambda c: c.name, keep = lambda c: True)[0]] == ['nausicaa', 'porco', 'velo']

def test_render_card():
    nausicaa  = CARDS[0].copy(aliases = ['Nausicaä'], updated = 1_791_000_000.)
    text = render_card(nausicaa, PROMPTS, tz = TZ).split('\n')
    assert text[0] == PROMPTS.message('card', name = 'nausicaa', kind = 'person', description = 'Nausicaä')
    assert text[1 :] == [
        PROMPTS.message('aliases', aliases = 'Nausicaä'), PROMPTS.message('updated', date = '2026-10-03'), '- Soeur.'
    ]
    assert render_card(nausicaa, PROMPTS, with_date = False).split('\n')[2] == '- Soeur.'
    assert render_card(CARDS[1], PROMPTS).endswith('\n' + PROMPTS.message('empty_card'))
    # the identity card under its displayed name
    assert render_card(card(AGENT, kind = 'agent', description = 'Totoro'), PROMPTS).startswith('### totoro ')

def test_the_diff_keeps_the_changes_within_their_context():
    lines  = ['- Ligne {}.'.format(i) for i in range(1, 9)]
    before = card('user', * lines, kind = 'user', description = 'anna')
    after  = before.copy(content = '\n'.join(lines[: 4] + ['- Nouvelle.'] + lines[4 :]), version = 2)
    hidden = lambda n: PROMPTS.message('unchanged_lines', n = n)

    full = render_card_diff(before, after, PROMPTS)
    assert full.count('\n  - Ligne') == 8 and '+ - Nouvelle.' in full
    assert render_card_diff(before, after, PROMPTS, context = 1).split('\n')[1 :] == [
        hidden(3), '  - Ligne 4.', '+ - Nouvelle.', '  - Ligne 5.', hidden(3)
    ]
    # a single hidden line is shown rather than its marker ; a new card is entire
    after = before.copy(content = '\n'.join(lines[: 2] + ['- Nouvelle.'] + lines[2 : 4]), version = 2)
    assert hidden(1) not in render_card_diff(before.copy(content = '\n'.join(lines[: 4])), after, PROMPTS, context = 1)
    assert render_card_diff(None, after, PROMPTS, context = 1).count('\n+ ') == 5

def test_the_diff_shows_the_old_description():
    before = card('nausicaa', '- Soeur.', description = 'Nausicaä')
    after  = before.copy(description = 'Nausicaä, pharmacienne')
    assert render_card_diff(before, after, PROMPTS).split('\n')[1] == PROMPTS.message('old_description', description = 'Nausicaä')

def test_render_agenda():
    dentist = entry('A2', '2026-10-08 09:00', 'Dentiste')
    assert render_entry(dentist, PROMPTS, tz = TZ) == 'jeudi 8 octobre 2026{} — Dentiste'.format(
        PROMPTS.messages['at_time'].format(time = '09:00')
    )
    agenda = render_agenda([dentist, entry('A3', '2026-11', 'Garage', status = CANCELLED)], PROMPTS, tz = TZ)
    assert agenda == '- [A2] ' + render_entry(dentist, PROMPTS, tz = TZ)
    assert render_agenda([], PROMPTS) == PROMPTS.message('no_agenda')
