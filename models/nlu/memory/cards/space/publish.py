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
    The **moves of lines** between the store of a conversation and the shared layers of its agent — the only paths
    into a layer besides its seed — and the **journal** of the layers :
        - `publish` : lines of a conversation moved into a layer (never copied) — a line replacing a line of the layer the
          conversation overrode (`replaces` : its key, the `hide` it resolves) keeps its id ; a line moved into an
          `announced` layer stays in the view of its conversation (a `show` override) ;
        - `unpublish` : a line of a layer removed (the conversation changed its mind, a `hide` resolved without
          replacement) ;
        - `retract` : a line of a layer back, intact, into the store of the conversation it came from (the right of an
          admin on the visibility of a line, never on its content), decided private in the journal of its gate (never
          proposed again) ; `withdraw` : the same move made by the gate of a conversation (a line of a card sealed since
          it was shared), never for a line of a seed or of an admin (`withdrawable`) ; `move_back` : the move itself (an
          admin's share of a line of a layer into another one) ;
        - `describe` : the description of a card of a layer replaced (a card described anew by a conversation, the new
          description decided at the level of the layer) ;
        - `edit_layer` : the write of a layer by an admin (a line added, replaced — its id kept —, or removed) ;
        - `layer_events` : the journal of a layer, line by line (`add`, `replace`, `remove`), with the provenance of
          each change (the conversation and the unit of a publication : never its texts) ; `publisher` : the
          conversation that published a line, `line_origins` : those of every line of a layer, `withdrawable` : the lines
          of a layer the gate may withdraw.

    A move is two commits under one unit id (`{unit}#{rank}` in each store) : the layer first, then the store of the
    conversation (a move back : the store of the conversation first, then the layer) — each one idempotent, so a move
    interrupted between them is completed by doing it again. A layer
    records only the **reference** of a publication (`origin : {conv, unit}`), never the reason of a write nor its
    evidence.
"""

from dataclasses import dataclass

from ....conversations import Conversation
from ..card import AGENT
from ..themes import strip_theme
from .layer import LayerSet
from .merge import SHOW, layer_of, line_of, override_key
from ..store.grouping import GROUP

# the operations of the journal of a layer (`layer_events`)
ADD     = 'add'
REPLACE = 'replace'
REMOVE  = 'remove'

# the prefix of the unit of an admin's share (`admin.share_line`) : the origin of the lines it publishes
SHARE_UNIT  = 'share:'

@dataclass(frozen = True)
class Move:
    """ A line of the card `card` of a conversation moved into the layer `layer` ; `replaces` : the key (`{layer}:{id}`)
        of the line of the layer it replaces (`None` : a new line) """
    card    : str
    line    : str
    layer   : str
    replaces    : str   = None

def publish(space, moves, *, unit, t, conv_id, agent_card = AGENT, prompts = None, grouping = None):
    """
        Moves the lines `moves` (`Move`s) of the store of the conversation `conv_id` of `space` (a `CardSpace`) into its
        layers (see the module docstring), under `unit`. A line out of the roots of its layer (`Layer.covers`,
        `agent_card` : the displayed name of the identity), or no longer in the store of the conversation, is a
        `ValueError`. `prompts` / `grouping` : the grouping of the cards of a layer (`None` : none).
        Returns `{key : line}` : the keys of the lines published
    """
    moves = list(moves)
    own   = space.own.state
    for move in moves:
        layer, _ = space.layer(move.layer)
        if not layer.covers(move.card, agent_card):
            raise ValueError('The card {!r} is out of the roots {} of the layer {!r}'.format(move.card, list(layer.roots), layer.name))
        card = own.cards.get(move.card, None)
        if card is None or move.line not in card.lines:
            raise ValueError('The line {!r} is not in the card {!r} of the conversation'.format(move.line, move.card))

    origin, published = {'conv' : str(conv_id), 'unit' : str(unit)}, {}
    for name in dict.fromkeys(move.layer for move in moves):
        layer, store = space.layer(name)
        changes, renames = {}, {}
        for move in [move for move in moves if move.layer == name]:
            lines = changes.setdefault(move.card, list(store.get(move.card).lines) if store.get(move.card) else [])
            old   = line_of(store.state, move.replaces) if move.replaces and layer_of(move.replaces) == name else None
            if old is not None and old[0] == move.card:
                lines[lines.index(old[1])] = move.line
                renames.setdefault(move.card, {})[move.line] = old[1]
            else:
                if old is not None:
                    # the line replaced is in another card of the layer : removed from it
                    other = changes.setdefault(old[0], list(store.get(old[0]).lines))
                    if old[1] in other: other.remove(old[1])
                if move.line not in lines: lines.append(move.line)
        store.put([
            {'name' : card, 'content' : '\n'.join(lines), ** _metadata(space, card, store)} for card, lines in changes.items()
        ], unit = unit, t = t, renames = renames, origin = origin, grouping = grouping, prompts = prompts)
        for move in [move for move in moves if move.layer == name]:
            located = _locate(store.state, move.line)
            if located is not None: published[override_key(name, located[1][0])] = move.line

    # the other layers : a replaced line of another layer is removed from it
    for move in moves:
        if move.replaces and layer_of(move.replaces) != move.layer:
            _remove(space, move.replaces, unit = unit, t = t, origin = origin)

    # the store of the conversation : the lines moved out, the overrides resolved, a `show` for an announced line
    cards   = {(move.layer, move.line) : move.card for move in moves}
    shows   = {
        key : (cards[(layer_of(key), line)], _version(space, key)) for key, line in published.items()
        if not space.layer(layer_of(key))[0].is_open
    }
    resolve = {move.replaces for move in moves if move.replaces}
    _update_own(space, {move.card for move in moves}, unit = unit, t = t, drop = {(move.card, move.line) for move in moves},
                resolve = resolve, shows = shows)
    return published

def unpublish(space, key, *, unit, t, conv_id):
    """ Removes the line `key` (`{layer}:{id}`) from its layer (its `hide` in the store of the conversation resolved) :
        the line removed (`None` : unknown) """
    line = _remove(space, key, unit = unit, t = t, origin = {'conv' : str(conv_id), 'unit' : str(unit)})
    owner = [name for name, card in space.own.state.cards.items() if key in card.overrides]
    _update_own(space, owner, unit = unit, t = t, resolve = {key})
    return line

def retract(directory, key, *, unit, t, reason = None):
    """
        Moves the line `key` (`{layer}:{id}`) of a layer of the agent `directory` back, intact, into the store of the
        conversation it was published from (its provenance, see `layer_events`) — the card it is in, created there when
        needed. Returns `(conv, card, line)`, `None` when the line is unknown
    """
    store = LayerSet.open(directory).store(layer_of(key))
    if line_of(store.state, key) is None: return None
    conv = publisher(store, key)
    if conv is None: raise ValueError('The line {} has no conversation of origin (a seed, an admin)'.format(key))

    from .. import CardStore
    own = CardStore.open(Conversation(id = conv, directory = directory).conv_dir)
    return (conv, ) + move_back(store, own, key, unit = unit, t = t, reason = reason)

def withdraw(space, key, *, unit, t, conv_id, directory = None, reason = None):
    """
        The gate of the conversation `conv_id` (its `space`) moves the line `key` of a layer back, intact, into the store
        of the conversation it was published from — `space.own` for its own lines, else the store of that conversation of
        the agent `directory` —, decided private in the journal of its gate (see `retract`). Returns `(conv, card, line)`,
        `None` when the line left its layer, or is not `withdrawable` (a seed, an admin's write or share : never
        withdrawn)
    """
    layer, store = space.layer(layer_of(key))
    if key not in withdrawable(store, layer.name): return None
    conv = publisher(store, key)

    from .. import CardStore
    own = space.own if conv == str(conv_id) else CardStore.open(Conversation(id = conv, directory = directory).conv_dir)
    return (conv, ) + move_back(store, own, key, unit = unit, t = t, reason = reason)

def move_back(store, own, key, *, unit, t, reason = None, decide = True, origin = None):
    """ The line `key` of the layer `store` moved back, intact, into the store `own` (its card created there when needed,
        its override there forgotten) : `(card, line)`. In order, each step persisted before the next — the line decided
        private in the journal of the gate of `own` (the gate never proposes it again ; `decide = False` : the caller
        journaled its own decision first), written into `own`, then removed from its layer (the record of the layer
        with `origin`, default `{retract : key}`) : a move interrupted never loses the line, and is completed by doing it
        again """
    from ..gate.log import RETRACT, GateLog, line_key

    card, line = line_of(store.state, key)
    if decide:
        GateLog.open(own).append({
            'id' : '{}:{}@{}'.format(RETRACT, key, t), 'unit' : unit, 'kind' : RETRACT, 't' : t, 'reason' : reason,
            'decisions' : [{'key' : line_key(line), 'card' : card, 'line' : line, 'layer' : None, 'replaces' : None, 'stage' : RETRACT}]
        })

    current, shared = own.get(card), store.get(card)
    if current is None or line not in current.lines or key in current.overrides:
        lines     = list(current.lines) if current is not None else []
        overrides = {k : v for k, v in (current.overrides if current is not None else {}).items() if k != key}
        own.put([{
            'name' : card, 'content' : '\n'.join(lines + ([line] if line not in lines else [])), 'overrides' : overrides,
            ** ({} if current is not None else {'kind' : shared.kind, 'description' : shared.description, 'parent' : shared.parent})
        }], unit = unit, t = t, reason = reason)
        own.save()

    remaining = [other for other in shared.lines if other != line]
    store.put([{'name' : card, 'content' : '\n'.join(remaining)}], unit = unit, t = t, reason = reason, origin = origin or {'retract' : key})
    store.save()
    return card, line

def describe(space, descriptions, *, unit, t, conv_id):
    """ The cards of the layers of `space` given their new descriptions (`[(layer, card, description)]`) by the
        conversation `conv_id`, under `unit` (idempotent) — the cards journaled """
    origin, changes = {'conv' : str(conv_id), 'unit' : str(unit)}, {}
    for layer, card, description in descriptions:
        changes.setdefault(layer, []).append({'name' : card, 'description' : description})
    records = []
    for layer, cards in changes.items():
        _, store = space.layer(layer)
        records.extend(store.put(cards, unit = unit, t = t, origin = origin))
    return records

def publisher(store, key):
    """ The conversation that published the line `key` (`{layer}:{id}`) of the layer `store` : the `origin` of the
        record that gave this line its id — `None` : a seed, an admin, or a line not in the layer """
    found = line_of(store.state, key)
    if found is None: return None
    return line_origins(store, layer_of(key)).get(key, None)

def line_origins(store, layer):
    """ `{key : conv}` of the current lines of the layer `layer` (its `store`), in one pass over its journal : the
        conversation of the record that gave each line, as it is now, its id (`None` : a seed, an admin) """
    return {key : origin.get('conv', None) for key, origin in _origins(store, layer).items()}

def withdrawable(store, layer):
    """ The keys of the current lines of the layer `layer` (its `store`) the gate may withdraw : the lines a gate
        published — never a line of a seed, of an admin's write (`edit_layer`) or of an admin's share (`SHARE_UNIT`) :
        the admin's decision prevails over the level of its card """
    return {
        key for key, origin in _origins(store, layer).items()
        if origin.get('conv', None) is not None and not str(origin.get('unit', None) or '').startswith(SHARE_UNIT)
    }

def edit_layer(store, card, *, old = None, new = None, unit, t, reason = None, ** metadata):
    """ The write of a layer by an admin : the line `old` of the card `card` replaced by `new` (its id kept), `new` added
        (`old = None`), or `old` removed (`new = None`) ; `metadata` : the other fields of a new card (`kind`,
        `description`, `parent`) — the records journaled """
    current = store.get(card)
    lines   = list(current.lines) if current is not None else []
    if old is not None and old not in lines: raise ValueError('The line {!r} is not in the card {!r} of the layer'.format(old, card))
    if old is not None and new is not None:
        lines[lines.index(old)] = new
    elif old is not None:
        lines.remove(old)
    elif new is not None:
        lines.append(new)
    return store.put(
        [{'name' : card, 'content' : '\n'.join(lines), ** (metadata if current is None else {})}], unit = unit, t = t,
        reason = reason, renames = {card : {new : old}} if old is not None and new is not None else None
    )

def layer_events(store, layer):
    """
        The journal of the layer `layer` (its `store`), line by line, in order : `[{layer, card, key, op, before, after,
        version, t, unit, origin, reason}]` — `op` : `add` (a new id), `replace` (an id whose line changed), `remove` (an
        id gone) ; a line moved to another card of the layer (a group), or given another theme, is no event
    """
    events, current, moving = [], {}, set()     # `moving` : the ids a group took out of a card, not in another one yet
    for record in store.records():
        if record.get('entry', None): continue
        name, ids = record['card'], {line : tuple(value) for line, value in (record['state'].get('ids', None) or {}).items()}
        before = current.get(name, {})
        after  = {value[0] : (line, value[1]) for line, value in ids.items()}
        moved  = moving | {line_id for card, lines in current.items() if card != name for line_id in lines}
        base   = {
            'layer' : layer, 'card' : name, 't' : record.get('t', None), 'unit' : record.get('unit', None),
            'origin' : record.get('origin', None), 'reason' : record.get('reason', None)
        }
        for line_id, (line, version) in after.items():
            if line_id not in before:
                if line_id in moved: continue
                events.append({** base, 'key' : override_key(layer, line_id), 'op' : ADD, 'before' : None, 'after' : line, 'version' : version})
            elif _bare(before[line_id][0]) != _bare(line):
                events.append({** base, 'key' : override_key(layer, line_id), 'op' : REPLACE, 'before' : before[line_id][0], 'after' : line, 'version' : version})
        for line_id, (line, version) in before.items():
            if line_id in after: continue
            if any(line_id in lines for card, lines in current.items() if card != name): continue
            if record['op'] == GROUP:
                moving.add(line_id)
                continue
            events.append({** base, 'key' : override_key(layer, line_id), 'op' : REMOVE, 'before' : line, 'after' : None, 'version' : version})
        moving -= set(after)
        current[name] = after
    return events

##############################
#          Helpers           #
##############################

def _metadata(space, card, store):
    """ The fields of a new card of a layer : those of its version in the view """
    if store.get(card) is not None: return {}
    view = space.get(card)
    return {'kind' : view.kind, 'description' : view.description, 'parent' : view.parent} if view is not None else {}

def _origins(store, layer):
    """ `{key : origin}` of the current lines of the layer `layer` (its `store`), in one pass over its journal : the
        `origin` of the record that gave each line, as it is now but for its theme, its id (`{}` : a seed, an admin's
        write) """
    first = {}
    for record in store.records():
        origin = record.get('origin', None) or {}
        for line, value in (record['state'].get('ids', None) or {}).items():
            first.setdefault((value[0], _bare(line)), origin)
    return {
        override_key(layer, line_id) : first.get((line_id, _bare(line)), {})
        for card in store.state.cards.values() for line, (line_id, _) in card.ids.items()
    }

def _bare(line):
    """ The text of a line of a layer : a theme is no part of what was published """
    return strip_theme(line).strip()

def _locate(state, line):
    """ `(card, [id, version])` of the line `line` in a layer (`None` : not found) """
    for card in state.cards.values():
        if line in card.ids: return card.name, card.ids[line]
    return None

def _version(space, key):
    layer, store = space.layer(layer_of(key))
    found = line_of(store.state, key)
    return store.get(found[0]).ids[found[1]][1] if found is not None else 1

def _remove(space, key, *, unit, t, origin):
    """ Removes the line `key` from its layer : the line (`None` : unknown) """
    _, store = space.layer(layer_of(key))
    found = line_of(store.state, key)
    if found is None: return None
    card, line = found
    store.put([{'name' : card, 'content' : '\n'.join(other for other in store.get(card).lines if other != line)}],
              unit = unit, t = t, origin = origin)
    return line

def _update_own(space, cards, *, unit, t, drop = (), resolve = (), shows = None):
    """ The store of the conversation after a move : the lines `drop` (`(card, line)`) removed, the overrides `resolve`
        forgotten, `shows` (`{key : (card, version)}`) added as `show` overrides on their card """
    own, shows, resolve = space.own, dict(shows or {}), set(resolve)
    names = list(cards) + [name for name, card in own.state.cards.items() if set(card.overrides) & resolve]
    changes = []
    for name in dict.fromkeys(names):
        card = own.get(name)
        if card is None: continue
        overrides = {key : value for key, value in card.overrides.items() if key not in resolve}
        overrides.update({key : [SHOW, version] for key, (target, version) in shows.items() if target == name})
        changes.append({
            'name' : name, 'content' : '\n'.join(line for line in card.lines if (name, line) not in drop), 'overrides' : overrides
        })
    if changes: own.put(changes, unit = unit, t = t)
