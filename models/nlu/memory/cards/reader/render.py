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
    The **read face** of the cards, for the agent — pure code, the texts in French and English
    (`READER`) ; the framing of the sections is in the agent's templates (`pinned_cards_format`,
    `memory_index_format`, `models/nlu/prompts/templates`) :
        - `freeze` : the **frozen sections** of the system prompt (`FrozenSections`) —
            - `render_pinned`   : the pinned cards (`agent` under the slug of the agent's name, then `user`
                                  under the name of the user, see `special.display_names`), with their
                                  update day, and capped (`max_tokens` : the first and the last lines, a
                                  marker line between them telling how many are hidden and how to read
                                  the whole card) ; with the lines it shows. Their pointers to their children
                                  are not rendered : the index lists the children
            - `render_memory_index` : one line per readable root or child of a root (`- name — description`), the
                                  children of a pinned card under its displayed name (`[totoro]`, `[Anna]`), the
                                  others grouped by kind ; every root, then the whole entries of the children
                                  within `max_tokens` (the most recently updated ones, `render.index_within`), the
                                  children omitted counted under the name of their parent
        - `read_card` : the result of the `read(name)` tool — the card (`render_read` : its aliases, its
          update day, its lines — a card longer than a budget by its view, `render_view` : its lines nearest
          to the conversation, those already in the context not repeated), resolved by its name or an alias
          written differently (`resolve` : case, accents, dashes), a reminder when it is already in the
          context, the sub-cards of a pinned card whose children the index omits (`render_children`), or the
          close names
        - `render_read` : a card, or an extract of its lines (the prefetch, see `prefetch.py`)
        - `render_agenda_block` / `render_agenda_read` : the planned entries close to `now` (the `agenda`
          block of the last message), every entry not over yet (`read('agenda')`)
    In a `compact` mode (`compact.py`), sub-cards are named together : one line per group of the index, one line of the card
    pointing to them.
    The readable cards are those that are neither pinned nor special (the agenda has its own block).
    The **themes** of the lines are vocabulary of the writer : never rendered to the agent
    (`strip_theme`), but the lines a rendering returns (`FrozenSections.visible`) are those of the card,
    themes included — what `FrozenSections.eligible` compares to `card.lines`. The dates are rendered in
    the calendar `tz` of the agent : `now` is the time of the turn (`turn.now`).
"""

import difflib

from dataclasses import dataclass, field

from ...utils import dates
from ..agenda import format_entry_date, upcoming, entry_bounds
from ..card import AGENDA, AGENT
from ..compact import NONE, compact_pointers, named_together
from ..store.index import surface_forms
from ..render import entry_lines, index_lines, index_within
from ..special import pinned_names, readable_cards
from ..themes import normalize, strip_theme
from ..store.views import cap_lines, pointer_lines

READER  = {
    'fr' : {
        'card'      : '### {name} ({kind}) — {description}',
        'pinned'    : '### {name} — {description}',
        'pinned_updated'    : ' (mise à jour : {date})',
        'more_lines'    : "… {n} autres lignes (`read('{name}')` pour la fiche entière)",
        'more_lines_no_read'    : '… {n} autres lignes',
        'view_hidden'   : '… {n} autres lignes, moins proches de la conversation.',
        'view_prefetched'   : '({n} lignes déjà dans ton contexte, non répétées ici.)',
        'aliases'   : 'Aussi appelé : {aliases}',
        'updated'   : 'Mise à jour : {date}',
        'empty_card'    : '(fiche vide)',
        'more_children' : "… et {n} autres sous-fiches, listées en lisant leur fiche avec `read` : {parents}.",
        'more_children_no_read' : '… et {n} autres sous-fiches : {parents}.',
        'child_count'   : '{name} ({n})',
        'children'      : 'Ses autres lignes sont déjà dans ton contexte. Ses sous-fiches :',
        'in_context'    : "La fiche {name!r} est déjà dans ton contexte (tes fiches permanentes) : pas besoin de la lire.",
        'in_context_prefetched' : "La fiche {name!r} est déjà dans ton contexte (dans les fiches de ta mémoire jointes au dernier message) : pas besoin de la lire.",
        'unknown'   : 'Aucune fiche {name!r} dans ta mémoire.',
        'close'     : ' Fiches proches : {names}.',
        'no_close'  : " Les fiches existantes sont listées dans l'index de ta mémoire.",
        # the announced lines (a layer `announced`) : the announcement of the prefetch, the frame of `read`
        'announced' : "Tu as des souvenirs plus personnels sur {name} : `read('{name}')` pour les lire, seulement si c'est approprié ici.",
        'discreet'  : '(Souvenirs personnels : tu peux en parler si on te le demande, sans les mettre en avant.)',
        # the agenda (the line of the index, the block of the last message, `read('agenda')`)
        'agenda_line'   : '- agenda — {n} événement(s) à venir : rendez-vous, échéances, projets datés',
        'agenda_empty'  : "Aucun événement à venir dans l'agenda.",
        'at_time'   : ' à {time}',
        'today'     : "AUJOURD'HUI",
        'tomorrow'  : 'demain',
        'yesterday' : 'hier',
        'in_days'   : 'dans {n} jours',
        'days_ago'  : 'il y a {n} jours',
        'ongoing'   : 'en cours',
    },
    'en' : {
        'card'      : '### {name} ({kind}) — {description}',
        'pinned'    : '### {name} — {description}',
        'pinned_updated'    : ' (updated: {date})',
        'more_lines'    : "… {n} more lines (`read('{name}')` for the whole card)",
        'more_lines_no_read'    : '… {n} more lines',
        'view_hidden'   : '… {n} more lines, less related to the conversation.',
        'view_prefetched'   : '({n} lines already in your context, not repeated here.)',
        'aliases'   : 'Also called: {aliases}',
        'updated'   : 'Updated: {date}',
        'empty_card'    : '(empty card)',
        'more_children' : '… and {n} more sub-cards, listed by reading their card with `read`: {parents}.',
        'more_children_no_read' : '… and {n} more sub-cards: {parents}.',
        'child_count'   : '{name} ({n})',
        'children'      : 'Its other lines are already in your context. Its sub-cards:',
        'in_context'    : 'The card {name!r} is already in your context (your permanent cards): no need to read it.',
        'in_context_prefetched' : 'The card {name!r} is already in your context (in the cards of your memory attached to the last message): no need to read it.',
        'unknown'   : 'No card {name!r} in your memory.',
        'close'     : ' Close cards: {names}.',
        'no_close'  : ' The existing cards are listed in the index of your memory.',
        'announced' : "You have more personal memories about {name}: `read('{name}')` to read them, only if it fits here.",
        'discreet'  : '(Personal memories: you may talk about them when asked, without putting them forward.)',
        'agenda_line'   : '- agenda — {n} upcoming event(s): appointments, deadlines, dated plans',
        'agenda_empty'  : 'No upcoming event in the agenda.',
        'at_time'   : ' at {time}',
        'today'     : 'TODAY',
        'tomorrow'  : 'tomorrow',
        'yesterday' : 'yesterday',
        'in_days'   : 'in {n} days',
        'days_ago'  : '{n} days ago',
        'ongoing'   : 'ongoing',
    }
}

# the outcome of a `read` call (`CardMemory.surface` : `cards_reads`)
FOUND       = 'found'
IN_CONTEXT  = 'in_context'
CHILDREN    = 'children'        # the sub-cards of a pinned card, some of them omitted by the index
UNKNOWN     = 'unknown'

def get_texts(lang = None):
    """ The texts of the read face in `lang` (English when unknown) """
    return READER.get(lang, READER['en'])

##############################
#      Frozen sections       #
##############################

@dataclass
class FrozenSections:
    """
        The frozen sections of the system prompt, byte-identical between two renderings (`freeze`) :
            - pinned / index    : the texts of `pinned_cards` / `memory_index` (`None` : no section)
            - visible   : `{name : the lines shown}` of the rendered pinned cards
            - hidden    : `{name : n}` the lines hidden by the cap of a pinned card
            - entries / omitted : the entries of the index, and the number of those omitted by its budget
            - omitted_children  : `{parent : [names]}` the children omitted by the budget of the index
            - read      : whether the agent may call `read`
            - compact   : the compact mode of the index (`compact.py`)
            - items     : `{section : its single item}` (`None` : no section), the same objects until the
              next rendering
    """
    pinned  : str   = None
    index   : str   = None
    visible : dict  = field(default_factory = dict)
    hidden  : dict  = field(default_factory = dict)
    entries : int   = 0
    omitted : int   = 0
    omitted_children    : dict  = field(default_factory = dict)
    read    : bool  = True
    compact : str   = NONE
    items   : dict  = field(init = False, repr = False)

    def __post_init__(self):
        self.items = {
            'pinned_cards'  : {'text' : self.pinned, 'priority' : True} if self.pinned else None,
            'memory_index'  : {
                'text' : self.index, 'read' : self.read, ** ({'compact' : True} if self.compact != NONE else {})
            } if self.index else None
        }

    @property
    def offers_read(self):
        """ Whether `read` is offered : while the index has entries or a pinned card is capped (the tools
            are rendered at the top of the system prompt : they change only with the sections) """
        return self.read and (self.index is not None or bool(self.hidden))

    def eligible(self, card):
        """ The indices of the lines of `card` out of these sections : all of them, but the lines of a
            pinned card shown by `pinned` (the lines of a capped or since written pinned card) """
        visible = set(self.visible.get(card.name, ()))
        return {i for i, line in enumerate(card.lines) if line not in visible}

def freeze(state, texts, *, names, read = True, count = None, pinned_max_tokens = None, index_max_tokens = None,
           now = None, lang = 'en', tz = None, extras = (), compact = NONE):
    """ The `FrozenSections` of `state` : the pinned cards (displayed under `names`, see
        `special.display_names`, capped by `pinned_max_tokens`), then the index (within
        `index_max_tokens`), measured by `count` (`text -> int`) ; `extras` : the entries rendered by a face
        (`[(group, line)]`, see `render_memory_index`) ; `compact` : see `render_memory_index` """
    pinned, visible = render_pinned(
        state, texts, names = names, max_tokens = pinned_max_tokens, count = count if pinned_max_tokens else None,
        read = read, lang = lang, tz = tz
    )
    index, entries, omitted = render_memory_index(
        state, texts, names = names, max_tokens = index_max_tokens, count = count, read = read, now = now, tz = tz,
        extras = extras, compact = compact
    )
    hidden = {
        name : len(state.cards[name].lines) - len(lines) for name, lines in visible.items()
        if len(lines) < len(state.cards[name].lines)
    }
    return FrozenSections(
        pinned, index, visible, hidden, entries = entries, omitted = sum(len(names) for names in omitted.values()),
        omitted_children = omitted, read = read, compact = compact
    )

def render_pinned(state, texts, *, names, max_tokens = None, count = None, read = True, lang = 'en', tz = None):
    """
        `(text, visible)` : the pinned cards under their displayed `names` (`{name : displayed}`), with
        the update day of each card in its header — `text` is `None` when none has content — and
        `{name : the lines shown}` of the rendered ones (all of them, or the first and the last ones of a
        capped card). The pointers of a card to its children are never rendered nor counted by its cap (the
        index lists the children), but they are among its lines shown : the context has them.
            - max_tokens    : the cap of a card's lines (an `int`, or `{name : int}`), counted by `count`
                              (`text -> int`) ; beyond, `cap_lines`
            - read      : whether the marker of a capped card points to `read`
    """
    blocks, visible = [], {}
    for name in pinned_names():
        card = state.cards.get(name, None)
        if card is None or not card.lines: continue
        pointers = [card.lines[i] for i in pointer_lines(card, state)]
        if len(pointers) == len(card.lines):
            visible[name] = list(pointers)
            continue
        header = texts['pinned'].format(name = names.get(name, name), description = card.description)
        if card.updated is not None:
            header += texts['pinned_updated'].format(date = dates.format_human(card.updated, 'day', lang, tz = tz))

        lines = shown = [line for line in card.lines if line not in pointers]
        cap   = max_tokens.get(name, None) if isinstance(max_tokens, dict) else max_tokens
        if cap is not None and count is not None:
            head, tail, hidden = cap_lines(lines, cap, count)
            if hidden:
                shown = head + tail
                marker_name = names.get(AGENT, name) if name == AGENT else name
                lines = head + [_more_lines(texts, hidden, marker_name, read)] + tail
        visible[name] = list(shown) + pointers
        blocks.append('\n'.join([header] + [strip_theme(line) for line in lines]))
    return '\n\n'.join(blocks) or None, visible

def render_memory_index(state, texts, *, names = None, max_tokens = None, count = None, read = True, now = None, tz = None,
                        extras = (), compact = NONE):
    """
        `(text, n_entries, omitted)` : one line per readable root or child of a root (a deeper card is named by the
        pointers of its parent) — the children of a pinned card first, under its displayed name (`names` :
        `{name : displayed}`, `[totoro]`, then `[Anna]`), the others grouped by kind (`[kind]`), then by name. Within
        `max_tokens` tokens (`count` : `text -> int`) : **every root**, then the whole entries of the children, the
        most recently updated first ; the children omitted are counted under the name of their parent in a closing line
        (a `read` of their parent lists them) — `omitted` = `{parent : [the names of its children omitted]}`. With
        `now`, a group `[agenda]` gives the number of entries to come (when there is one), then the `extras`
        (`[(group, line)]` : the entries rendered by a face, e.g. `[documents]`). `(None, 0, {})` without readable
        card, entry to come nor extra entry. `compact` : the mode (`compact.py`) naming sub-cards
        together, on the first line of their group (the roots keep their entry)
    """
    cards  = [card for card in readable_cards(state) if state.depth(card.name) <= 1]
    coming = len(upcoming(state.agenda.values(), now, tz = tz)) if now is not None else 0
    extras = [(group, line) for group, line in extras or () if line]
    if not cards and not coming and not extras: return None, 0, {}

    lines, kept, omitted = [], [], {}
    if cards:
        group = _index_group(state, names or {})
        plain = named_together(compact)
        kept, _ = index_within(
            cards, max_tokens if count is not None else None, count, key = lambda card: (-(card.updated or 0.), card.name),
            group = group, keep = lambda card: card.parent is None, plain = plain
        )
        names_kept = {card.name for card in kept}
        for card in sorted(cards, key = lambda card: card.name):
            if card.name not in names_kept: omitted.setdefault(card.parent, []).append(card.name)
        lines = index_lines(kept, group = group, plain = plain)
        if omitted:
            if lines: lines.append('')
            lines.append(_more_children(texts, omitted, names or {}, read))
    if coming:
        if lines: lines.append('')
        lines.extend(['[{}]'.format(AGENDA), texts['agenda_line'].format(n = coming)])
    for group, line in extras:
        if lines: lines.append('')
        lines.extend(['[{}]'.format(group), line])
    return '\n'.join(lines), len(kept), omitted

def _more_children(texts, omitted, names, read):
    """ The closing line of an index whose budget omits children : their number, then each parent (its displayed name,
        the pinned cards first) with the number of its children omitted """
    pinned  = pinned_names()
    parents = sorted(omitted, key = lambda parent: (pinned.index(parent) if parent in pinned else len(pinned), parent))
    return texts['more_children' if read else 'more_children_no_read'].format(
        n = sum(len(children) for children in omitted.values()), parents = ', '.join(
            texts['child_count'].format(name = names.get(parent, parent), n = len(omitted[parent])) for parent in parents
        )
    )

def _index_group(state, names):
    """ The group of an entry of the index : `(rank, label)` — the children of a pinned card under its displayed name,
        in the order of the pinned cards, then the other cards by kind """
    pinned = pinned_names()
    def group(card):
        root = state.root_of(card.name)
        if root in pinned and root != card.name: return (pinned.index(root), names.get(root, root))
        return (len(pinned), card.kind)
    return group

##############################
#        `read` tool         #
##############################

def read_card(state, name, texts, *, frozen, names, prefetched = None, now = None, lang = 'en', tz = None, view = None,
              compact = NONE):
    """
        The `read(name)` tool : `(outcome, card, text)` — `card` : the name in the store of the card read
        (`agenda`, `None`). In order : a pinned card with lines out of the `frozen` sections (named by its
        name in the store or its displayed one, `names`) or a readable card (`resolve`) — a reminder when
        it is whole in the context (`prefetched` : `{name : complete}` of the prefetch), else the card (by its
        view : `view(card) -> (indices, n_skipped) | None`, `None` : whole) —, `read('agenda')` (every entry to
        come), a pinned card shown whole — its sub-cards (`CHILDREN`) when the index omits some of them
        (`frozen.omitted_children`), else a reminder —, else the close names. `compact` : the mode of the pointers (`compact.py`), the
        listing of the sub-cards being in the mode of the index (`frozen.compact`)
    """
    name   = str(name).strip()
    key    = normalize(name)
    pinned = {normalize(n) : n for n in pinned_names()}
    pinned.update({normalize(display) : n for n, display in names.items()})

    card = state.cards.get(pinned.get(key, None), None)
    if card is None or not frozen.eligible(card): card = resolve(state, name)

    if card is not None and (prefetched or {}).get(card.name, False):
        return IN_CONTEXT, card.name, texts['in_context_prefetched'].format(name = name)
    if card is not None:
        shown    = view(card) if view is not None else None
        pointers = compact_pointers(card, state, lang, mode = compact)
        if shown is not None:
            return FOUND, card.name, render_view(
                card, texts, shown[0], skipped = shown[1], name = names.get(card.name, None), lang = lang, tz = tz,
                pointers = pointers
            )
        return FOUND, card.name, render_read(card, texts, lang = lang, tz = tz, pointers = pointers)
    if key == AGENDA and now is not None:
        return FOUND, AGENDA, render_agenda_read(state, now, texts, lang = lang, tz = tz)
    if key in pinned and frozen.omitted_children.get(pinned[key], None):
        parent = state.cards.get(pinned[key], None)
        if parent is not None:
            return CHILDREN, parent.name, render_children(
                state, parent, texts, name = names.get(parent.name, None), compact = frozen.compact
            )
    if key in pinned:
        return IN_CONTEXT, None, texts['in_context'].format(name = name)
    close = close_names(state, name)
    return UNKNOWN, None, texts['unknown'].format(name = name) + (
        texts['close'].format(names = ', '.join(close)) if close else texts['no_close']
    )

def render_read(card, texts, *, lines = None, name = None, read = True, lang = 'en', tz = None, pointers = None):
    """
        The result of `read` : `### name (kind) — description`, its aliases, its update day, its lines —
        or an extract : only its `lines` (indices, in card order), then a marker telling how many are not
        shown (`read` : pointing to the `read` tool). `name` : the displayed name (a pinned card) ;
        `pointers` : its compact `Pointers` (`None` : its lines as they are)
    """
    name   = name or card.name
    header = [texts['card'].format(name = name, kind = card.kind, description = card.description)]
    if card.aliases: header.append(texts['aliases'].format(aliases = ', '.join(card.aliases)))
    if card.updated is not None:
        header.append(texts['updated'].format(date = dates.format_human(card.updated, 'day', lang, tz = tz)))
    content, folded = (pointers.lines, pointers.folded) if pointers is not None else (card.lines, ())
    every  = [i for i in range(len(content)) if i not in folded]
    if lines is None: return '\n'.join(header + ([strip_theme(content[i]) for i in every] or [texts['empty_card']]))

    shown  = [strip_theme(content[i]) for i in sorted(lines) if i not in folded]
    hidden = len(every) - len(shown)
    return '\n'.join(header + shown + ([_more_lines(texts, hidden, name, read)] if hidden else []))

def render_children(state, card, texts, *, name = None, compact = NONE):
    """ The sub-cards of the pinned card `card` (displayed as `name`), its lines being in the context : its header, then
        the entry of each child (`- name — description`, `compact` : the mode naming some together) """
    header   = texts['pinned'].format(name = name or card.name, description = card.description)
    children = sorted(state.children(card.name), key = lambda child: child.name)
    return '\n'.join([header, texts['children']] + entry_lines(children, plain = named_together(compact)))

def render_view(card, texts, lines, *, skipped = 0, name = None, lang = 'en', tz = None, pointers = None):
    """ The view of a card read by the agent : its header, its `lines` (indices, in card order), a marker telling
        how many are not shown, and how many of them are already in its context (`skipped`) — `pointers` : see `render_read` """
    text   = render_read(card, texts, lines = lines, name = name, read = False, lang = lang, tz = tz, pointers = pointers).split('\n')
    total  = len(card.lines) - (len(pointers.folded) if pointers is not None else 0)
    hidden = total - len(lines) - skipped
    if hidden: text[-1] = texts['view_hidden'].format(n = hidden)
    elif len(lines) < total: text = text[:-1]
    if skipped: text.append(texts['view_prefetched'].format(n = skipped))
    return '\n'.join(text)

def resolve(state, name):
    """ The readable card named `name` : its exact name, else the card whose name or an alias has the
        same normalized form (« Nausicaä » -> `nausicaa`, « pain maison » -> `pain-maison`) ; `None` otherwise """
    cards = readable_cards(state)
    exact = state.cards.get(name, None)
    if exact is not None and exact in cards: return exact

    form = normalize(name.replace('-', ' '))
    if not form: return None
    for card in cards:
        if form in surface_forms(card): return card
    return None

def close_names(state, name, n = 3):
    """ The names of the readable cards closest to `name` (by name or alias) """
    forms = {}
    for card in readable_cards(state):
        for form in surface_forms(card): forms.setdefault(form, card.name)
    matches = difflib.get_close_matches(normalize(name.replace('-', ' ')), list(forms), n = n * 2, cutoff = 0.6)
    return list(dict.fromkeys(forms[match] for match in matches))[: n]

def _more_lines(texts, n, name, read):
    """ The marker of the `n` lines of the card `name` not shown """
    return texts['more_lines' if read else 'more_lines_no_read'].format(n = n, name = name)

##############################
#          Agenda            #
##############################

def render_agenda_block(entries, now, texts, *, lang = 'en', tz = None):
    """ One line per entry : `- jeudi 15 octobre 2026 à 09:00 (dans 2 jours) — text` (the relative day
        for a day / a time of day ; `AUJOURD'HUI` for the entries of the day, `en cours` for a period
        that contains it) """
    today = dates.to_datetime(now, tz).date()
    return '\n'.join(
        '- {}{} — {}'.format(
            format_entry_date(entry, lang, at_time = texts['at_time'], tz = tz), _relative(entry, today, texts, tz), entry.text
        ) for entry in entries
    )

def render_agenda_read(state, now, texts, *, lang = 'en', tz = None):
    """ The result of `read('agenda')` : every entry to come, with its relative day """
    entries = upcoming(state.agenda.values(), now, tz = tz)
    if not entries: return texts['agenda_empty']
    return render_agenda_block(entries, now, texts, lang = lang, tz = tz)

def _relative(entry, today, texts, tz):
    """ ` (dans 2 jours)` : the relative day of an entry at a day precision (`''` otherwise) """
    start, end, precision = entry_bounds(entry, tz = tz)
    if precision not in ('day', 'minute'): return ''

    first = dates.to_datetime(start, tz).date()
    last  = dates.to_datetime(end - 1., tz).date()
    if first < today <= last: return ' ({})'.format(texts['ongoing'])

    delta = (first - today).days
    if delta == 0:      text = texts['today']
    elif delta == 1:    text = texts['tomorrow']
    elif delta == -1:   text = texts['yesterday']
    elif delta > 1:     text = texts['in_days'].format(n = delta)
    else:               text = texts['days_ago'].format(n = -delta)
    return ' ({})'.format(text)
