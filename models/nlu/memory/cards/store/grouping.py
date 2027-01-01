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
    The **grouping** of the themes of a card into cards of their own — pure code, run at the commit of a unit on the
    cards it changed (`apply.group_cards`), never during the review loop.

    The cards form a **tree** (`Card.parent`, `CardState.root_of`, the namespace `{root}-…` of a root). The theme of a
    line is the name of the card it belongs to (canonical, see `themes.canonical_themes`) : `- Porte du noir.
    #totoro-tenues` in `totoro` is a line of `totoro-tenues` still waiting in `totoro`. One rule for every card :
        - its **core** (the lines themed by its own name : its pointers, the lines of a sub-card) never moves ;
        - **routing** : the lines themed by an existing card of the family move to it, whatever their number, and the
          lines of a theme waiting for a card deeper in the tree move to its nearest existing descendant (`relay`) ;
        - **the cap decides** : beyond its cap (`Grouping.cap`, measured by `Grouping.count`), the eligible themes of the
          card (its children waiting, of at least `min_lines` lines) become new children, the largest first, until the
          card is back under its **target** (`Grouping.target` : `group_ratio` x its cap, the cap itself for a pinned
          card). The other themes wait in the card. A card still over its cap is left to the rethemer (`themer/`).
          A pinned card is measured without its pointers (`Grouping.measured`), as the reader renders it.

    A group moves the lines **word for word** (their theme already names the target), never a pointer line whatever its
    theme. A pointer line (`group_pointer`) takes the place of the first line moved to a descendant of the card, when the
    card names it nowhere else (a cousin is named by its own parent). A new target is a child of the card, described by the description waiting in the card for its theme (`Card.themes`), else by a template
    (`group_description`). The topic of a pointer or of a description takes the accents of the lines of the target
    (`methode` -> « méthode »). The descriptions of the themes no line has anymore are forgotten (`prune_themes`).

    The **pointers** (`point_children`) : a card names each of its children — a child created by a `write`, or whose
    pointer was erased, gets a pointer line appended to its parent. A card « names » a sub-card when one of its lines
    holds its name as a word, never as a theme. The pointers of a card (`pointer_lines`) are its lines naming another
    card of its tree, never one of its ancestors : a child, a deeper card, or a cousin a line names.

    Journaled as `group` operations : recomputed when a unit is committed again, never replayed from a record.
"""

import re
import logging
import collections

from dataclasses import dataclass
from typing import Callable

from ..card import AGENT, USER, Card
from ..special import pinned_names
from ..themes import by_theme, line_theme, slugify, strip_theme, theme_slug

# a word of a text (the forms of the words of a topic)
_WORD_RE    = re.compile(r'[^\W_]+')

logger = logging.getLogger(__name__)

GROUP       = 'group'

# the number of lines from which a theme may become a card
MIN_LINES   = 3

# the target of a card over its cap, as a ratio of its cap (a pinned card : its cap)
GROUP_RATIO = 0.75

@dataclass
class Grouping:
    """
        The grouping of a commit :
            - count     : `text -> int`, the token counter of the reader (one source of truth with `cap_lines`, a
                          pinned card measured on the lines the reader renders : `measured`)
            - cap       : `card -> int | None`, the cap of a card (`None` : no grouping by size)
            - user_name : the name of the user (the description of a sub-card of `user`)
            - min_lines : the number of lines from which a theme is eligible
            - group_ratio   : the target of a card over its cap, as a ratio of its cap (`1` for a pinned card)
            - owner     : `root -> str | None`, the owner of the family of a root in the description of a new
                          sub-card (`None`, or a `None` result : the agent, the user, or the name of the root)
            - movable   : `(card name, line) -> bool`, the lines the grouping may move (`None` : all) — a composite
                          store moves the lines it owns only (`space/space.py`) : the others stay in their card,
                          neither routed nor counted in a theme
            - compact   : `(card, state) -> [lines]`, the lines of a card as they are rendered (its pointers compacted, see
                          `compact.py`), `None` : its lines
    """
    count   : Callable
    cap     : Callable
    user_name   : str   = None
    min_lines   : int   = MIN_LINES
    group_ratio : float = GROUP_RATIO
    owner   : Callable  = None
    movable : Callable  = None
    compact : Callable  = None

    def can_move(self, name, line):
        """ Whether the line `line` of the card `name` may be moved by the grouping """
        return self.movable is None or self.movable(name, line)

    def tokens(self, lines):
        return self.count('\n'.join(lines))

    def size(self, card, state = None):
        """ The tokens of `card` against its cap (its `measured` lines) """
        return self.tokens(measured(card, state, self.compact))

    def target(self, card):
        """ The size a card over its cap is grouped down to (`None` : no cap) """
        cap = self.cap(card)
        if cap is None: return None
        return cap if card.name in pinned_names() else cap * self.group_ratio

    def over_cap(self, card, state = None):
        """ Whether `card` (of `state`) exceeds its cap """
        cap = self.cap(card)
        return cap is not None and self.size(card, state) > cap

def group_card(state, name, grouping, *, prompts, t, source):
    """
        Groups the themes of the card `name` of `state` (modified in place, with new objects) : the routing,
        then the cap — see the module docstring. Returns the groups made, `[(target, n_lines, changed)]`
        (`changed` : the new versions, the source then the target)
    """
    card = state.cards.get(name, None)
    if card is None: return []

    # `{target : lines}` : the themes of a card of the family (routed), the eligible children (a new sub-card)
    root    = state.root_of(name)
    display = prompts.display(name)
    family  = {root} | {sub.name for sub in state.family(root)}
    routed, relayed, eligible = {}, [], {}
    descendants = [sub.name for sub in state.family(name)]
    pointers    = set(pointer_lines(card, state, prompts))
    movable     = [line for i, line in enumerate(card.lines) if i not in pointers and grouping.can_move(name, line)]
    for theme, lines in by_theme(movable).items():
        target = prompts.resolve(theme[1 :]) if theme else None
        if target is None or target == name: continue
        if target in family:
            routed[target] = lines
        elif target in state.cards or not theme_slug(theme[1 :], display):
            continue
        elif holder_of(target, descendants, prompts) is not None:
            relayed.append((holder_of(target, descendants, prompts), theme, lines))
        elif len(lines) >= grouping.min_lines:
            eligible[target] = lines

    groups = []
    def move(target, lines):
        changed = group(state, name, target, grouping, prompts = prompts, t = t, source = source)
        groups.append((target, len(lines), changed))

    for target, lines in routed.items(): move(target, lines)
    for holder, theme, lines in relayed:
        groups.append((holder, len(lines), relay(state, name, holder, theme, t = t, source = source, grouping = grouping)))

    if grouping.over_cap(state.cards[name], state):
        goal = grouping.target(card)
        while grouping.size(state.cards[name], state) > goal and eligible:
            target = max(eligible, key = lambda target: (grouping.tokens(eligible[target]), target))
            move(target, eligible.pop(target))
        if grouping.over_cap(state.cards[name], state):
            # a pinned card over its cap is truncated by its section (never rethemed) : expected at each of its commits
            log = logger.debug if name in pinned_names() else logger.info
            log('[cards] {} stays over its cap of {} tokens ({}) : no theme of at least {} lines'.format(
                name, grouping.cap(card), grouping.size(state.cards[name], state), grouping.min_lines
            ))
    return groups

def group(state, name, target, grouping, *, prompts, t, source):
    """ Moves the lines of the card `name` themed `target` (a name of the store) into the card `target`,
        created as a child of `name` when it does not exist (see the module docstring) : `[source, target]`,
        their new versions """
    card    = state.cards[name]
    theme   = '#' + prompts.display(target)
    pointers = set(pointer_lines(card, state, prompts))
    moving  = lambda i, line: i not in pointers and line_theme(line) == theme and grouping.can_move(name, line)
    moved   = [line for i, line in enumerate(card.lines) if moving(i, line)]
    root    = state.root_of(name)
    existing = state.cards.get(target, None)
    texts   = moved + (existing.lines if existing is not None else [])

    pointer = None
    is_below = existing is None or name in ancestors(state, target)
    if is_below and not names_card(card, target, prompts, exclude = moved):
        parent = existing.parent if existing is not None and existing.parent else name
        pointer = pointer_line(target, name, parent, prompts, texts)

    lines, placed = [], False
    for i, line in enumerate(card.lines):
        if not moving(i, line):
            lines.append(line)
        elif not placed:
            placed = True
            if pointer: lines.append(pointer)
    themes      = dict(card.themes)
    description = themes.pop(prompts.display(target), None)
    source_card = card.next(t = t, source = source, content = '\n'.join(lines), themes = prune_themes(themes, lines))

    if existing is not None:
        target_card = existing.next(t = t, source = source, content = '\n'.join(existing.lines + moved))
    else:
        target_card = Card.new(
            t = t, source = source, name = target, kind = 'topic', parent = name, content = '\n'.join(moved),
            description = (description or '').strip() or prompts.message(
                'group_description', owner = _owner(root, grouping, prompts), topic = _topic(target, root, prompts, texts)
            )
        )

    state.cards[name], state.cards[target] = source_card, target_card
    return [source_card, target_card]

def relay(state, name, holder, theme, *, t, source, grouping = None):
    """ Moves the lines of the card `name` themed `theme` (`'#…'`, a card to come under `holder`) into its existing
        descendant `holder`, their theme and its waiting description kept : `[source, holder]`, their new versions """
    card    = state.cards[name]
    target  = state.cards[holder]
    pointers = set(pointer_lines(card, state))
    moving  = lambda i, line: i not in pointers and line_theme(line) == theme and (grouping is None or grouping.can_move(name, line))
    moved   = [line for i, line in enumerate(card.lines) if moving(i, line)]
    lines   = [line for i, line in enumerate(card.lines) if not moving(i, line)]
    themes  = dict(card.themes)
    description = themes.pop(theme[1 :], None)
    source_card = card.next(t = t, source = source, content = '\n'.join(lines), themes = prune_themes(themes, lines))
    target_card = target.next(
        t = t, source = source, content = '\n'.join(target.lines + moved),
        themes = {** target.themes, ** ({theme[1 :] : description} if description else {})}
    )
    state.cards[name], state.cards[holder] = source_card, target_card
    return [source_card, target_card]

def holder_of(target, descendants, prompts):
    """ The deepest card of `descendants` (names of the store) in whose namespace the card `target` is (`None` :
        none) — the card a line themed `target` waits in """
    name  = prompts.display(target)
    found = [sub for sub in descendants if name.startswith(prompts.display(sub) + '-')]
    return max(found, key = len) if found else None

def prune_themes(themes, lines):
    """ The descriptions of `themes` (`{theme : description}`) whose theme some line of `lines` still has """
    present = {line_theme(line) for line in lines}
    return {theme : text for theme, text in themes.items() if '#' + theme in present}

def point_children(state, name, *, prompts, t, source):
    """ Appends to the card `name` of `state` (modified in place, with a new object) a pointer line to each of
        its children it does not name (see the module docstring) : `(card, targets)`, its new version and the
        children pointed, `None` when it names them all (or is not a card of `state`) """
    card = state.cards.get(name, None)
    if card is None: return None
    targets = [sub for sub in state.children(name) if not names_card(card, sub.name, prompts)]
    if not targets: return None

    lines = card.lines + [
        pointer_line(sub.name, name, name, prompts, sub.lines + [sub.description]) for sub in targets
    ]
    state.cards[name] = card.next(t = t, source = source, content = '\n'.join(lines))
    return state.cards[name], [sub.name for sub in targets]

def ancestors(state, name):
    """ The names of the ancestors of the card `name` of `state`, its parent first """
    result, card = [], state.cards.get(name, None)
    while card is not None and card.parent is not None and card.parent not in result and card.parent != name:
        result.append(card.parent)
        card = state.cards.get(card.parent, None)
    return result

def measured(card, state = None, compact = None):
    """ The lines of `card` its cap is measured on : every line, but the pointers of a pinned card (never rendered by the
        reader : the index lists its children) — `compact` : `(card, state) -> [lines]`, the rendering of the pointers of
        the other cards """
    if state is None: return list(card.lines)
    if card.name not in pinned_names(): return compact(card, state) if compact is not None else list(card.lines)
    pointers = set(pointer_lines(card, state))
    return [line for i, line in enumerate(card.lines) if i not in pointers]

def pointer_lines(card, state, prompts = None):
    """ The indices of the lines of `card` naming another card of its tree in `state` (its pointers, see the module
        docstring : `pointer_targets`) """
    targets = pointer_targets(card.name, state) if state is not None else []
    if not targets: return []
    patterns = [_name_pattern(target, prompts) for target in targets]
    return [
        i for i, line in enumerate(card.lines)
        if any(pattern.search(strip_theme(line)) for pattern in patterns)
    ]

def pointer_targets(name, state):
    """ The cards a pointer of the card `name` of `state` may name : the other cards of its tree (its descendants, its
        cousins), never itself nor one of its ancestors (no group points to them, and their names are words of its lines :
        `nous`, the name of the agent) """
    root    = state.root_of(name)
    exclude = {name, * ancestors(state, name)}
    return [other for other in state.cards if other not in exclude and state.root_of(other) == root]

def names_card(card, name, prompts = None, exclude = ()):
    """ Whether a line of `card` (out of the lines `exclude`) names the card `name` : its displayed name (by
        `prompts`, else `name` itself) as a word, never as a theme """
    pattern = _name_pattern(name, prompts)
    return any(pattern.search(strip_theme(line)) for line in card.lines if line not in exclude)

def names_line(line, name, prompts = None):
    """ Whether `line` names the card `name` (see `names_card`) """
    return bool(_name_pattern(name, prompts).search(strip_theme(line)))

def _name_pattern(name, prompts = None):
    display = prompts.display(name) if prompts is not None else name
    return re.compile(r'(?<![\w#-]){}(?![\w-])'.format(re.escape(display)))

def pointer_line(target, name, parent, prompts, texts = ()):
    """ The pointer line to the card `target` written in the card `name` (its core : themed by its own name), its
        topic the name of `target` without the prefix of `parent`, with the accents of `texts` (see `_topic`) """
    return '{} #{}'.format(
        prompts.message('group_pointer', topic = _topic(target, parent, prompts, texts).capitalize(), name = prompts.display(target)),
        prompts.display(name)
    )

def _topic(target, prefix, prompts, texts = ()):
    """ The topic of the card `target` : its name without the prefix of the card `prefix`, as words — each one as
        `texts` write it most often (its accents : `methode` -> « méthode »), else as in the name """
    name, prefix = prompts.display(target), prompts.display(prefix) + '-'
    slug  = name[len(prefix) :] if name.startswith(prefix) else name
    forms = {}
    for text in texts:
        for word in _WORD_RE.findall(strip_theme(text or '')):
            word = word.lower()
            forms.setdefault(slugify(word), collections.Counter())[word] += 1

    words = []
    for part in slug.split('-'):
        counts = forms.get(part, None)
        # the most frequent form, an accented one first on a tie
        words.append(max(counts, key = lambda word: (counts[word], word != part)) if counts else part)
    return ' '.join(words)

def _owner(root, grouping, prompts):
    """ The owner of the family of `root` in a description : the `owner` of the grouping, else the agent, the user,
        or the name of the root """
    owner = grouping.owner(root) if grouping.owner is not None else None
    if owner: return owner
    if root == AGENT: return prompts.agent
    if root == USER:  return grouping.user_name or prompts.message('default_user')
    return root
