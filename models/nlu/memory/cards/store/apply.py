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
    The application of a commit to a `CardState` (pure code, run under the lock of the caller) : the accepted
    operations of a unit (`apply_operations`), the binding of the members of a room (`bind_people`), then the grouping
    of the cards they changed (`group_cards`) — the semantics of `CardStore.commit` / `CardStore.regroup`
    (`commit_records`, `regroup_records`), written once for every store of cards.

    **Placement** (`place`) : a card changed in the working state goes through `place(card) -> (journaled,
    working)` — `journaled` : the version written to the journal (`None` : nothing to journal), `working` : the
    version the working state keeps for the next operations. A plain store journals the card itself (`place =
    None`) ; a composite store (`space/space.py`) journals the part of the card it owns and keeps the merged view.

    **Records** (`record`) : `{id, op, card, entry, version, t, unit, rank, state, messages, evidence, reason}` —
    `id = {unit}#{rank}` (a group : `{unit}#{rank}`, `{unit}#{rank}.1`, …).

    **Members of a room** (`bind_people`) : after the operations of a unit of a room, the cards of its members are
    bound to them (`people.bind`, journaled as `BIND`), before the grouping.
"""

import logging

from ..card import AGENDA, AgendaEntry, CardError, Operation
from ..people import BIND, bind
from .grouping import GROUP, group_card, point_children, prune_themes
from ..tools import apply_operation, operation_card
from ..tools.write import WRITE, Write

logger = logging.getLogger(__name__)

def accepted(operations):
    """ The accepted `operations`, in rank order """
    return sorted((op for op in operations if op.accepted), key = lambda op: op.rank)

def commit_records(state, operations, *, unit, t, base, prompts, shown, current, scope = None, people = None,
                   grouping = None, place = None):
    """
        The commit of the accepted `operations` (in rank order, see `accepted`) of `unit` on `state` (a working copy,
        modified in place) : `(records, rejected, grouped)` — the operations, then the members of a room bound
        (`people`), then the cards they changed grouped (`grouping`, `None` : none). See `apply_operations` for the
        other arguments
    """
    records, rejected = apply_operations(
        state, operations, unit = unit, t = t, base = base, prompts = prompts, shown = shown, current = current,
        scope = scope, place = place
    )
    rank = operations[-1].rank + 1
    if people: rank = bind_people(state, people, records, unit = unit, t = t, rank = rank, place = place)
    grouped = []
    if grouping is not None:
        touched = list(dict.fromkeys(record['card'] for record in records if not record['entry']))
        grouped = group_cards(state, touched, records, grouping, unit = unit, t = t, prompts = prompts, rank = rank, place = place)
    return records, rejected, grouped

def regroup_records(state, names, grouping, *, unit, t, prompts, place = None):
    """ The grouping of the cards `names` of `state` without operation : `(records, grouped)` """
    records = []
    grouped = group_cards(
        state, [name for name in names if name in state.cards], records, grouping, unit = unit, t = t, prompts = prompts,
        rank = 0, place = place
    )
    return records, grouped

def log_commit(unit, rejected = (), grouped = ()):
    """ Logs the rejections and the groups of the commit of `unit` """
    if rejected:
        logger.info('[cards] {} operation(s) of {} rejected by the commit : {}'.format(
            len(rejected), unit, [op.error for op in rejected]
        ))
    if grouped: logger.info('[cards] {} : theme(s) grouped {}'.format(unit, grouped))

def apply_operations(state, operations, *, unit, t, base, prompts, shown, current, scope = None, place = None):
    """
        Applies the accepted `operations` (in rank order) to `state` (modified in place) : `(records, rejected)`.
            - base / shown  : the state the writer worked on and `{name : version}` of the cards it was shown
            - current   : the state of the store before the commit (the version control of a `write`)
            - scope     : the `CardScope` of the pass (`None` : no check)
            - place     : see the module docstring
        A rejected operation is a copy, with its error (in the language of `prompts`)
    """
    records, rejected, ids = [], [], {}
    for op in operations:
        try:
            if scope is not None: scope.check(operation_card(op), display = prompts.display, lang = prompts.lang)
            if op.op == WRITE: Write.check_stale(op, current, shown)
            changed, _ = apply_operation(state, op, t = t, unit = unit, base = base, ids = ids)
        except CardError as error:
            copy = Operation.from_record(op.to_record())
            copy.reject(error, prompts.lang)
            rejected.append(copy)
            continue

        if isinstance(changed, AgendaEntry):
            records.append(record(
                '{}#{}'.format(unit, op.rank), op.op, None, changed.id, changed.state(), version = changed.version, t = t,
                unit = unit, rank = op.rank, messages = op.messages, evidence = op.evidence, reason = op.reason
            ))
            continue

        journaled = _place(state, changed, place)
        if journaled is None: continue
        records.append(record(
            '{}#{}'.format(unit, op.rank), op.op, changed.name, None, journaled.state(), version = journaled.version,
            t = t, unit = unit, rank = op.rank, messages = op.messages, evidence = op.evidence, reason = op.reason
        ))
    return records, rejected

def bind_people(state, people, records, *, unit, t, rank, place = None):
    """ Binds the cards of the members `people` (`[(key, name, card)]`, see `people.bind`) in `state`, their records
        appended to `records` from the rank `rank` on : the next rank """
    source = {'unit' : unit, 'messages' : []}
    for card in bind(state, people, t = t, source = source):
        journaled = _place(state, card, place)
        if journaled is None: continue
        records.append(record(
            '{}#{}'.format(unit, rank), BIND, card.name, None, journaled.state(), version = journaled.version, t = t,
            unit = unit, rank = rank
        ))
        rank += 1
    return rank

def group_cards(state, names, records, grouping, *, unit, t, prompts, rank, place = None):
    """
        Groups the themes of the cards `names` of `state` (`grouping.group_card`) and of the existing cards they
        move lines to, then points these cards and their parents to all their children (`grouping.point_children`),
        their records appended to `records` from the rank `rank` on : the groups made (`[{card, target, lines}]`),
        then the pointers added (`{card, target, pointer : True}`) ; `place` : see the module docstring
    """
    grouped = []
    source  = {'unit' : unit, 'messages' : []}
    def journal(card, suffix = ''):
        journaled = _place(state, card, place)
        if journaled is None: return
        records.append(record(
            '{}#{}{}'.format(unit, rank, suffix), GROUP, card.name, None, journaled.state(), version = journaled.version,
            t = t, unit = unit, rank = rank
        ))

    # the existing cards that receive lines (routed, relayed) are grouped in turn (each card once)
    names = list(dict.fromkeys(names))
    for name in names:
        existing = set(state.cards)
        for target, n_lines, changed in group_card(state, name, grouping, prompts = prompts, t = t, source = source):
            if target in existing and target not in names: names.append(target)
            for i, card in enumerate(changed): journal(card, '.{}'.format(i) if i else '')
            grouped.append({'card' : name, 'target' : target, 'lines' : n_lines})
            rank += 1

    # the descriptions of the themes no line has anymore are forgotten
    for name in names:
        card = state.cards.get(name, None)
        if card is None or not card.themes: continue
        themes = prune_themes(card.themes, card.lines)
        if themes == card.themes: continue
        journal(card.next(t = t, source = source, themes = themes))
        rank += 1

    # then each of these cards and their parents names all its children (a child created by a `write` : its pointer)
    parents = dict.fromkeys(
        parent for name in names if name in state.cards for parent in (name, state.cards[name].parent) if parent
    )
    for parent in parents:
        pointed = point_children(state, parent, prompts = prompts, t = t, source = source)
        if pointed is None: continue
        card, targets = pointed
        journal(card)
        rank += 1
        grouped.extend({'card' : card.name, 'target' : target, 'pointer' : True} for target in targets)
    return grouped

def record(id, op, card, entry, state, *, version, t, unit = None, rank = None, messages = (), evidence = (), reason = None):
    """ A record of the journal of a store (see the module docstring) """
    return {
        'id' : id, 'op' : op, 'card' : card if entry is None else AGENDA, 'entry' : entry, 'version' : version, 't' : t,
        'unit' : unit, 'rank' : rank, 'state' : state, 'messages' : list(messages),
        'evidence' : list(evidence), 'reason' : reason
    }

def _place(state, card, place):
    """ `card` placed in `state` : its journaled version (see the module docstring) """
    if place is None:
        state.cards[card.name] = card
        return card
    journaled, working = place(card)
    if working is None:
        state.cards.pop(card.name, None)
    else:
        state.cards[card.name] = working
    return journaled
