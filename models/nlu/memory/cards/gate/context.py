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
    The **queue** of the gate (pure code) : what a conversation still has to decide, derived from its store (a
    `CardSpace`), the journal of its store (the lineage of its lines, `lineage.py`) and its `GateLog` — never recorded
    apart. Built by the face (`face.py`), by the benchmark and by the dry runs on a copy of an agent.

        - the **cards** to ask (`CardItem`) : the cards of the lines to decide (and their ancestors, and the theme of a
          line waiting for a card of its own) without a level for their current description, the roots of the layers
          being open by definition ; the cards the filter seals are decided without asking (`sealed`) ;
        - the **lines** decided without asking (`filtered` : capped private by the filter, or in a sealed card while
          they replace a line with a status) and the lines to decide (`LineItem` : a new or changed line of a card with
          a level, its cap the lowest of the filter's and of the levels of its card and of its theme) — a line of a
          card without a level waits for it ;
        - the **changes of status** waiting for their confirmation : the decisions of the log (`pending`) and the lines
          of the layers the conversation deleted (`Deletion` : hidden, succeeded by none of its lines, never decided) ;
        - the **cards of the layers the conversation described anew** (its description in the view differs from the one
          of a layer holding the card) : their level asked (with their ancestors), then the new description copied into
          each layer it reaches (`Description`), and the lines a layer shares of a card that no longer reaches it —
          itself or an ancestor described anew at a lower level — withdrawn once confirmed (`Withdrawal` : back,
          intact, in their conversation of origin ; the lines of a seed, of an admin's write or of an admin's share are
          never withdrawn : `space.publish.withdrawable`). A doubt on a card (`unsure`) neither copies nor withdraws.

    A line is new or changed when its key (its normalized form) has no decision ; its previous status (`previous`)
    is that of its first ancestor with one (`lineage.previous`).
"""

import re

from dataclasses import dataclass, field
from typing import Any

from ..card import AGENT
from ..space.layer import OPEN
from ..space.merge import HIDE, layer_of, line_of, override_key
from ..space.publish import withdrawable
from ..special import agent_card_name
from ..store.views import pointer_lines
from ..themes import line_theme, strip_theme
from .filter import card_cap, line_cap, lowest, private_terms, rank
from .lineage import lineage, previous, reached
from .log import PENDING, PRIVATE, description_digest, line_key

# the stages of a decision without LLM
FILTER  = 'filter'
SEALED  = 'sealed'

@dataclass
class CardItem:
    """ A card to ask : its `name` (in the store), its `display`ed name, its `description` (and its `digest`), its
        `parent` (in the store), its `depth`, its `cap` (the filter's), a few of its `lines`, its `path` (the displayed
        names of its ancestors) """
    name    : str
    display : str
    description : str
    digest  : str
    parent  : str
    depth   : int
    cap     : Any
    lines   : list  = field(default_factory = list)
    path    : list  = field(default_factory = list)

@dataclass
class LineItem:
    """ A line to decide : its `card` (in the store), the `line`, its `key`, its `cap`, its `previous` status (`None` :
        a new line) and the key of the line of a layer it `replaces` """
    card    : str
    line    : str
    key     : str
    cap     : Any
    previous    : str   = None
    replaces    : str   = None
    before  : str   = None      # the text of the line it changed (its ancestor with a status)

@dataclass
class Deletion:
    """ A line of a layer deleted by the conversation : its override `key`, the `version` it hid, its `card` and `line` in
        its layer, its `layer` """
    key     : str
    version : int
    card    : str
    line    : str
    layer   : str

@dataclass
class Description:
    """ A new description of the card `card` of the layer `layer`, decided at the level of the layer : the `description`,
        its `digest` """
    card    : str
    layer   : str
    description : str
    digest  : str

@dataclass
class Withdrawal:
    """ A line of a layer whose card no longer reaches the layer : its override `key`, its `card` and `line` in the
        layer, its `layer`, and the card described anew that lowered it (`sealer`, the `digest` of its description) """
    key     : str
    card    : str
    line    : str
    layer   : str
    sealer  : str
    digest  : str

    @property
    def id(self):
        """ The key of its confirmation : asked once per line and per description of the card that lowered it """
        return '{}#{}@{}'.format(self.key, self.sealer, self.digest)

@dataclass
class GateQueue:
    cards   : list  = field(default_factory = list)     # `CardItem`s, by depth
    sealed  : list  = field(default_factory = list)     # the card decisions of the filter
    levels  : dict  = field(default_factory = dict)     # `{name : access | None}` : the known levels
    filtered    : list  = field(default_factory = list) # the line decisions without LLM
    lines   : list  = field(default_factory = list)     # `LineItem`s
    pending : list  = field(default_factory = list)     # the decisions of the log waiting for their confirmation
    deletions   : list  = field(default_factory = list) # `Deletion`s
    described   : list  = field(default_factory = list) # `Description`s
    withdrawals : list  = field(default_factory = list) # `Withdrawal`s
    people  : list  = field(default_factory = list)
    terms   : list  = field(default_factory = list)

    @property
    def empty(self):
        return not (
            self.cards or self.sealed or self.filtered or self.lines or self.described or self.pending or self.deletions
            or self.withdrawals
        )

    @property
    def confirmations(self):
        """ Whether changes of status wait for their confirmation """
        return bool(self.pending or self.deletions or self.withdrawals)

def gate_queue(space, log, *, layers, prompts, agent = None, people = (), ids = (), caps = (), names = None,
               dry_run = False, session = None, counter = None, card_lines_tokens = None):
    """ The `GateQueue` of the conversation of `space` (see the module docstring) — `layers` : the `Layer`s a line may
        be shared in, `prompts` : the `WriterPrompts` (the displayed names, the pointers), `people` : the names of the
        people of the conversation (shown to the gate), `ids` : their other identifiers (terms of the filter only),
        `caps` compiled (`compile_caps`), `names` the option, `session` : the session of the pass (a doubt on a card counts for it only), `counter` : `text -> int`
        (the lines shown with a card, within `card_lines_tokens`) """
    own, state = space.own.state, space.state
    agent_card = agent_card_name(agent)
    covers     = lambda name: any(layer.covers(name, agent_card) for layer in layers)
    access     = {layer.name : layer.access for layer in layers}
    roots      = {AGENT if root == AGENT else root for layer in layers for root in layer.roots}

    lines, hides = log.decided(dry_run = dry_run)
    statuses = log.statuses(dry_run = dry_run)
    decided  = log.cards(dry_run = dry_run, session = session)
    terms    = private_terms(own, people = list(people) + list(ids), agent = agent)
    texts    = {}
    links    = lineage(space.own.records(), covers, texts)
    hidden   = {
        key : version for card in own.cards.values() for key, (mode, version) in card.overrides.items()
        if mode == HIDE and key in space.merged.live
    }
    queue    = GateQueue(people = list(people), terms = terms, pending = log.pending(dry_run = dry_run))

    asked, levels, pending_cards = {}, {}, {}
    def card_of(name):
        """ `(description, parent, depth)` of a card of the view, or of a theme waiting for a card """
        if name in pending_cards: return pending_cards[name]
        card = state.cards.get(name, None)
        if card is None: return None
        return card.description, card.parent, state.depth(name)

    def level(name):
        """ `(level, known)` of the card `name` : its access, `None` (private) — the cards to ask collected """
        if name in levels: return levels[name]
        if name in roots:
            levels[name] = (OPEN, True)
            return levels[name]
        info   = card_of(name)
        if info is None:
            levels[name] = (None, True)
            return levels[name]
        description, parent, depth = info
        parent_level, parent_known = level(parent) if parent is not None else (OPEN, True)
        if parent_known and parent_level is None:
            levels[name] = (None, True)
            return levels[name]

        digest = description_digest(description)
        if (name, digest) in decided:
            layer  = decided[(name, digest)]
            result = (lowest(parent_level, access.get(layer, None)) if parent_known else None, parent_known)
        else:
            display = prompts.display(name)
            cap, reason = card_cap(display, description, terms = terms, caps = caps, names = names)
            if cap is None:
                queue.sealed.append({'name' : name, 'digest' : digest, 'layer' : None, 'stage' : FILTER, 'reason' : reason})
                result = (None, True)
            else:
                asked[name] = CardItem(
                    name = name, display = display, description = description, digest = digest, parent = parent,
                    depth = depth, cap = cap, path = _path(name, card_of, prompts)
                )
                result = (None, False)
        levels[name] = result
        return result

    for card in own.cards.values():
        if not covers(card.name): continue
        pointers = set(pointer_lines(card, state, prompts))
        for i, line in enumerate(card.lines):
            key = line_key(line)
            if i in pointers or key in lines: continue
            prev = previous(key, links, statuses, hidden)
            status, replaces, ancestor = prev if prev is not None else (None, None, None)
            before = _shared_line(space, replaces) if replaces else texts.get(ancestor, None)

            cap, reason = line_cap(line, terms = terms, caps = caps, names = names)
            if cap is None:
                queue.filtered.append(_decision(card.name, line, key, FILTER, status, replaces, before, reason = reason))
                continue

            holders = [card.name]
            theme  = line_theme(line)
            if theme:
                target = prompts.resolve(theme[1 :])
                if target not in (card.name, None) and target not in state.cards and covers(target):
                    pending_cards[target] = (card.themes.get(theme[1 :], ''), card.name, state.depth(card.name) + 1)
                if target in pending_cards or (target in state.cards and target != card.name): holders.append(target)

            found = [level(name) for name in holders]
            if any(known and value is None for value, known in found):
                if status is not None:
                    queue.filtered.append(_decision(card.name, line, key, SEALED, status, replaces, before))
                continue
            if not all(known for _, known in found): continue
            queue.lines.append(LineItem(
                card = card.name, line = line, key = key, cap = lowest(cap, * (value for value, _ in found)),
                previous = status, replaces = replaces, before = before
            ))

    # the cards of the layers described anew : their level asked (with their ancestors) when it is not known
    renewed = _renewed(space, state, covers)
    for name in renewed: level(name)

    queue.levels = {name : value for name, (value, known) in levels.items() if known}
    queue.cards  = sorted(asked.values(), key = lambda item: (item.depth, item.name))
    for item in queue.cards: item.lines = _sample(item.name, own, card_lines_tokens, counter, prompts)

    # the lines of the layers deleted by the conversation : hidden, succeeded by none of its lines, never decided
    current   = [line_key(line) for card in own.cards.values() if covers(card.name) for line in card.lines]
    succeeded = reached(current, links, statuses) | {d['replaces'] for d in queue.pending if d.get('replaces', None)}
    for key, version in hidden.items():
        if key in succeeded or '{}@{}'.format(key, version) in hides: continue
        layer, store = space.layer(layer_of(key))
        found = line_of(store.state, key)
        if found is not None: queue.deletions.append(Deletion(key, version, found[0], found[1], layer.name))

    # the cards described anew : their description copied into the layers they reach, the lines of the layers they no
    # longer reach withdrawn — on the levels decided for good (a doubt waits)
    firm      = log.cards(dry_run = dry_run)
    copied    = log.described(dry_run = dry_run)
    answered  = log.confirmations(dry_run = dry_run)
    decided_level = lambda name: _decided_level(name, state, firm, roots, access)
    allowed   = {}      # `{layer : keys}` : the lines of a layer the gate may withdraw, read at their first need
    for layer, store in space.layers:
        for name, shared in store.state.cards.items():
            floor, sealer = _lowered(name, state, renewed, decided_level)
            if sealer is None: continue
            if name in renewed and layer.name in renewed[name] and rank(layer.access) <= rank(floor):
                description = state.cards[name].description
                digest      = description_digest(description)
                if (layer.name, name, digest) not in copied:
                    queue.described.append(Description(name, layer.name, description, digest))
            elif rank(layer.access) > rank(floor):
                digest = description_digest(state.cards[sealer].description)
                if layer.name not in allowed: allowed[layer.name] = withdrawable(store, layer.name)
                for line, (line_id, _) in shared.ids.items():
                    key = override_key(layer.name, line_id)
                    withdrawal = Withdrawal(key, name, line, layer.name, sealer, digest)
                    if key in hidden or withdrawal.id in answered or key not in allowed[layer.name]: continue
                    queue.withdrawals.append(withdrawal)
    return queue

def card_level(space, log, name, *, layers, dry_run = False, session = None):
    """ The level of the card `name` of the view of `space` for its current description (an access, `None` : private
        or not decided) — the lowest of its decision and of those of its ancestors, the roots of `layers` open """
    level, known = level_of(space, log, name, layers = layers, dry_run = dry_run, session = session)
    return level if known else None

def level_of(space, log, name, *, layers, dry_run = False, session = None):
    """ `(level, known)` of the card `name` of the view of `space` for its current description (see `card_level`) :
        `known` when the card and its ancestors are decided (`level` `None` : private) — `log` `None` : nothing decided """
    access  = {layer.name : layer.access for layer in layers}
    roots   = {AGENT if root == AGENT else root for layer in layers for root in layer.roots}
    decided = log.cards(dry_run = dry_run, session = session) if log is not None else {}
    return _decided_level(name, space.state, decided, roots, access)

def batch(lines, budget, count):
    """ The lines of the next pass within `budget` tokens : whole cards in order, the first card always — cut when it is
        alone beyond the budget (`None` : every line) """
    if budget is None: return list(lines)
    cards = list(dict.fromkeys(item.card for item in lines))
    taken, total = [], 0
    for name in cards:
        tokens = sum(count(item.line) for item in lines if item.card == name)
        if taken and total + tokens > budget: break
        taken.append(name)
        total += tokens
    if len(taken) > 1 or total <= budget: return [item for item in lines if item.card in taken]

    part, left = [], budget
    for item in lines:
        if item.card != taken[0]: continue
        if part and count(item.line) > left: break
        part.append(item)
        left -= count(item.line)
    return part

def is_change(status, layer):
    """ Whether a line of previous status `status` (`None` : a new line) decided in `layer` (`None` : private) changes
        of status """
    if status is None: return False
    return (layer or PRIVATE) != status

def decision(item, layer, stage, *, reason = None):
    """ The decision of the line `item` (a `LineItem`) in `layer` (`None` : private) : waiting for its confirmation
        when its status changes """
    return {
        'key' : item.key, 'card' : item.card, 'line' : item.line, 'layer' : layer, 'stage' : stage, 'reason' : reason,
        'previous' : item.previous, 'replaces' : item.replaces, 'before' : item.before,
        'confirm' : PENDING if is_change(item.previous, layer) else None
    }

def _decision(card, line, key, stage, status, replaces, before, *, reason = None):
    """ A decision « private » without LLM """
    item = LineItem(card = card, line = line, key = key, cap = None, previous = status, replaces = replaces, before = before)
    return decision(item, None, stage, reason = reason)

def _decided_level(name, state, decided, roots, access):
    """ `(level, known)` of the card `name` of `state` for its current description, from the decisions `decided`
        (`{(name, digest) : layer | None}`) : the lowest of its level and of those of its ancestors, the `roots` open —
        `known` : every card of the chain decided """
    level, seen = OPEN, set()
    while name is not None and name not in roots and name not in seen:
        seen.add(name)
        card = state.cards.get(name, None)
        if card is None: return None, False
        key  = (name, description_digest(card.description))
        if key not in decided: return None, False
        level = lowest(level, access.get(decided[key], None))
        name  = card.parent
    return level, True

def _renewed(space, state, covers):
    """ `{card : [layer names]}` : the cards of the layers of `space` whose description in the view `state` differs from
        the one of the layer """
    renewed = {}
    for layer, store in space.layers:
        for name, shared in store.state.cards.items():
            card = state.cards.get(name, None)
            if card is not None and covers(name) and card.description != shared.description:
                renewed.setdefault(name, []).append(layer.name)
    return renewed

def _lowered(name, state, renewed, decided_level):
    """ `(level, sealer)` : the lowest level of the cards described anew in the chain of the card `name` (itself and its
        ancestors), `sealer` the one giving it — `(None, None)` : none in the chain, or one of them not decided yet """
    floor, sealer, seen = OPEN, None, set()
    while name is not None and name in state.cards and name not in seen:
        seen.add(name)
        if name in renewed:
            value, known = decided_level(name)
            if not known: return None, None
            if sealer is None or rank(value) < rank(floor): floor, sealer = value, name
        name = state.cards[name].parent
    return (floor, sealer) if sealer is not None else (None, None)

def _shared_line(space, key):
    _, store = space.layer(layer_of(key))
    found = line_of(store.state, key)
    return found[1] if found is not None else None

def _path(name, card_of, prompts):
    path, info = [], card_of(name)
    while info is not None and info[1] is not None:
        path.insert(0, prompts.display(info[1]))
        info = card_of(info[1])
    return path

def _sample(name, own, budget, counter, prompts):
    """ The first lines of the card `name` (or of the lines waiting for it) within `budget` tokens, without theme nor
        pointer """
    card = own.cards.get(name, None)
    if card is not None:
        pointers = set(pointer_lines(card, own, prompts))
        lines    = [line for i, line in enumerate(card.lines) if i not in pointers]
    else:
        theme = '#{}'.format(prompts.display(name))
        lines = [line for card in own.cards.values() for line in card.lines if line_theme(line) == theme]
    sample, left = [], budget
    for line in lines:
        text = re.sub(r'^\s*[-*•]\s*', '', strip_theme(line)).strip()
        if budget is not None and counter is not None:
            if sample and counter(text) > left: break
            left -= counter(text)
        sample.append(text)
    return sample
