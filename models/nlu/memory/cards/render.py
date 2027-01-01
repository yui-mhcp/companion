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

"""
    The rendering of the cards for the writer (pure code, the texts being those of `writer/prompts.py`) :
    the index (`render_index`), a card (`render_card`, `render_card_diff`) and the agenda
    (`render_agenda`). The dates are rendered in the calendar `tz` of the agent. The lines of an index
    (`index_lines`) and its budget (`index_within` : whole entries, by priority) are shared with the read
    face (`reader/render.py`). The identity card is rendered under its displayed name (`prompts.display`).
"""

import difflib

from ..utils import dates
from .agenda import format_entry_date

def index_lines(cards, *, group = None, plain = None):
    """ The lines of an index : one per card (`- name — description`), grouped by kind (`[kind]`,
        then by name), a blank line between two groups. `group` : `card -> (rank, label)`, the group of a
        card (its header `[label]`, the groups in `rank` order) instead of its kind. `plain` : `card -> bool`, the cards
        named together on the first line of their group (`names_line`, `None` : none, see `compact.py`) """
    group  = group or _kind_group
    groups = {}
    for card in sorted(cards, key = lambda c: (group(c), c.name)): groups.setdefault(group(card), []).append(card)

    lines = []
    for label, members in groups.items():
        if lines: lines.append('')
        lines.append(_group_line(label))
        lines.extend(entry_lines(members, plain = plain))
    return lines

def entry_lines(cards, *, plain = None):
    """ The entries of `cards`, in their order : the `plain` ones named together first (`card -> bool`, `None` : none) """
    named = [card for card in cards if plain is not None and plain(card)]
    lines = [names_line(named)] if named else []
    return lines + [entry_line(card) for card in cards if card not in named]

def index_within(cards, max_tokens, count, *, key, group = None, keep = None, plain = None):
    """
        `(kept, n_omitted)` : the entries of an index (`index_lines`) within `max_tokens` tokens (`count` :
        `text -> int`) — first the entries `keep` (`card -> bool`) always kept, whatever their cost, then the others
        taken **whole** in the order of `key` (the first ones first) until one does not fit — the header of a new
        group (and the blank line before it) counted with its first entry ; `max_tokens = None` : all of them.
        `group` / `plain` : as in `index_lines` (a card named after others costs its name only)
    """
    cards = sorted(cards, key = key)
    if max_tokens is None: return cards, 0

    group = group or _kind_group
    kept, groups, named, used = [], set(), set(), 0
    def cost(card):
        label = group(card)
        header = count(_group_line(label)) + 1 if label not in groups else 0
        if plain is None or not plain(card): return count(entry_line(card)) + header
        return count(', ' + card.name if label in named else names_line([card])) + header
    def add(card, cost):
        nonlocal used
        kept.append(card)
        groups.add(group(card))
        if plain is not None and plain(card): named.add(group(card))
        used += cost

    forced = [card for card in cards if keep is not None and keep(card)]
    for card in forced: add(card, cost(card))
    for card in cards:
        if keep is not None and keep(card): continue
        card_cost = cost(card)
        if used + card_cost > max_tokens: break
        add(card, card_cost)
    return kept, len(cards) - len(kept)

def entry_line(card):
    """ The entry of `card` in an index : `- name — description` """
    return '- {} — {}'.format(card.name, card.description)

def names_line(cards):
    """ The entry of `cards` named together in an index : `- name, name` """
    return '- {}'.format(', '.join(card.name for card in cards))

def render_index(cards, prompts, *, exclude = ()):
    """ The index of `cards` (`index_lines`) ; the `exclude` ones (the pinned cards, always shown in
        full) are not listed """
    lines = index_lines(c for c in cards if c.name not in exclude)
    return '\n'.join(lines) if lines else prompts.message('no_index')

def render_card(card, prompts, *, tz = None, with_date = True, view = None, pointers = ()):
    """ `### name (kind) — description`, its aliases and update day (`with_date`), then its lines — only the lines
        `view` (indices, see `views.card_view`) and a marker telling how many are not shown, when given : its
        `pointers` (indices) not shown told apart (`prompts.hidden_pointers`) """
    lines = [_header(card, prompts)]
    if card.aliases: lines.append(prompts.message('aliases', aliases = ', '.join(card.aliases)))
    if card.updated is not None and with_date:
        lines.append(prompts.message('updated', date = dates.format_iso(card.updated, 'day', tz = tz)))
    if view is not None and len(view) < len(card.lines):
        lines.extend(card.lines[i] for i in sorted(view))
        shown  = set(view)
        hidden = sum(1 for i in set(pointers) if i not in shown)
        others = len(card.lines) - len(shown) - hidden
        if others: lines.append(prompts.message('hidden_lines', n = others))
        if hidden: lines.append(prompts.hidden_pointers.format(n = hidden))
    else:
        lines.extend(card.lines or [prompts.message('empty_card')])
    return '\n'.join(lines)

def render_card_diff(before, after, prompts, *, context = None):
    """
        A card as a line diff : its header (the old description below it when it changed), then its
        lines — `+ ` added, `- ` removed, `  ` unchanged ; `before = None` : a new card, every line
        added. `context` : the unchanged lines kept around each change, the others replaced by a
        marker (`unchanged_lines`, its count) ; `None` = every line (a full-context diff)
    """
    header = [_header(after, prompts)]
    if before is not None and before.description != after.description:
        header.append(prompts.message('old_description', description = before.description))
    if after.aliases: header.append(prompts.message('aliases', aliases = ', '.join(after.aliases)))

    old, new = (before.lines if before is not None else []), after.lines
    lines   = []
    opcodes = difflib.SequenceMatcher(None, old, new, autojunk = False).get_opcodes()
    for index, (op, i1, i2, j1, j2) in enumerate(opcodes):
        if op == 'equal':
            run = old[i1 : i2]
            # the lines kept after the previous change (`head`), then before the next one (`tail`)
            head = context if context is not None and index > 0 else 0
            tail = context if context is not None and index < len(opcodes) - 1 else 0
            if context is not None and len(run) > head + tail + 1:
                lines.extend('  ' + line for line in run[: head])
                lines.append(prompts.message('unchanged_lines', n = len(run) - head - tail))
                lines.extend('  ' + line for line in run[len(run) - tail :])
            else:
                lines.extend('  ' + line for line in run)
            continue
        lines.extend('- ' + line for line in old[i1 : i2])
        lines.extend('+ ' + line for line in new[j1 : j2])
    return '\n'.join(header + (lines or [prompts.message('empty_card')]))

def render_entry(entry, prompts, *, tz = None):
    """ `when (→ until) — text` : an entry of the agenda without its id """
    return '{} — {}'.format(format_entry_date(entry, prompts.lang, at_time = prompts.messages['at_time'], tz = tz), entry.text)

def render_agenda(entries, prompts, *, tz = None, hidden = 0, hidden_text = None):
    """ One line per planned entry, `- [A2] jeudi 11 juin 2026 à 14:00 — text` ; `hidden` : the number of the planned
        entries left out, told by a closing line (`hidden_text`, formatted with `n`) """
    lines = [
        '- [{}] {}'.format(entry.id, render_entry(entry, prompts, tz = tz)) for entry in entries if entry.is_planned
    ]
    if hidden and hidden_text: lines.append(hidden_text.format(n = hidden))
    return '\n'.join(lines) or prompts.message('no_agenda')

def _header(card, prompts):
    return prompts.message('card', name = prompts.display(card.name), kind = card.kind, description = card.description)

def _kind_group(card):
    return (0, card.kind)

def _group_line(group):
    return '[{}]'.format(group[1])
