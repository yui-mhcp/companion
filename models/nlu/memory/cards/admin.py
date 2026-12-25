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
    The **administration** of the cards of an agent — read from its storage, never through a prompt :
        - `agent_spaces(directory)` : the conversations of the agent (their kind, their description, their participants,
          the counts of their cards and of the statuses of their lines at the gate) and the cards of each one (the store
          of each conversation, `cards = False` : the counts only), the shared layers (their access, their roots, their
          cards with the ids of their lines, the conversation each line came from, its pointers and the layers it may
          be shared in), the policy of the agent and its occupant ;
        - `conversation_cards(directory, conv_id)` : the cards of one conversation, each line with its status at the gate
          of the conversation, the lines it shared in the layers, the level of each card at its gate and the layers it may
          be shared in ;
        - `identity_journal(directory)` : the journal of the shared layers, line by line (`layer_events` : `add`,
          `replace`, `remove`), each change with what made it — the decision of the gate of its conversation of origin
          (read in the log of the gate of that conversation : its stage, the status before, the answer of its question),
          an admin's share, a retract, or an admin / a seed ;
    and the two actions on the visibility of a line (never on its content) :
        - `retract_line(directory, key, reason)` : a line of a layer back, intact, in the conversation it came from,
          decided private there (`publish.retract`) ;
        - `share_line(directory, layer, …)` : a line of a conversation, or of another layer, moved into the layer `layer`,
          decided by the admin in the log of the gate of its conversation.

    The reads take the stores as they are : the instance open in the process, else a private copy read from the journal
    (never saved, its index never opened : a reader of the stores of a served model). The actions write the stores : they
    run in the process that holds them (`BaseLLM.retract`, `BaseLLM.share`), whose instances they update.
"""

import os
import time

from ...conversations import Conversation
from ...conversations.storage import conversation_dir, conversation_ids, load_config
from ..utils import MEMORY_DIR
from .special import agent_card_name
from .store.store import STORE_DIR, CardStore
from .store.views import pointer_lines
from .space.layer import LAYERS_DIR, LayerSet, build_layers
from .space.merge import HIDE, SHOW, layer_of, line_of, override_key
from .space.publish import SHARE_UNIT, Move, layer_events, line_origins, move_back, publish, publisher, retract
from .space.space import CardSpace
from .gate.context import FILTER, SEALED as SEALED_STAGE, level_of
from .gate.lineage import lineage, previous
from .gate.log import ADMIN, GATE_DIR, PENDING, PRIVATE, RETRACT, UNSURE, GateLog, line_key

# the decisions of the gate made without question
_UNASKED    = (FILTER, SEALED_STAGE)

# the source of a change of a layer made by an admin's share (`identity_journal`)
SHARE       = 'share'

# the status of a line of a conversation retracted by an admin (`conversation_cards`), besides `private`, `unsure`,
# `pending` and the name of a layer
RETRACTED   = 'retracted'

# the level of a card decided private (`conversation_cards`), besides the access of a layer
SEALED      = 'private'

# the codes of a share refused (`ShareRefused`)
NOT_SHAREABLE   = 'not_shareable'
NOT_RETRACTABLE = 'not_retractable'

class ShareRefused(ValueError):
    """ A share refused (`share_line`) : `code` — `not_shareable` (an unknown layer, the layer of the line itself, a
        card out of the roots of the layer, a pointer) or `not_retractable` (a line of a seed or of an admin : never
        moved) — and a message ; picklable (it crosses the process of a served model) """
    def __init__(self, code, message = None):
        super().__init__('{} : {}'.format(code, message) if message else code)
        self.code   = code
        self.message    = message

    def __reduce__(self):
        return type(self), (self.code, self.message)

def agent_spaces(directory, *, cards = True, agent = None):
    """
        The spaces of the agent `directory` : `{conversations : [{id, name, kind, description, participants, occupant, cards,
        agenda, counts}], layers : [{name, access, roots, cards}], policy, occupant, agent_card}` — a card : `{name, parent,
        kind, description, lines, overrides}` (a card of a layer : `ids`, `{line : [id, version]}`, `origins`, `{line :
        conv | None}`, `pointers`, its lines naming a child, and `shareable`, the layers it may be shared in, instead of
        its overrides) ; `counts` : `{cards, lines, hidden, shown, gate : {status : n}}` (see `conversation_cards`) ;
        `cards = False` : the cards of the conversations left out (`[]`), their counts kept ; `agent` : the name of the
        agent (`agent_card` : the name of its identity card, the roots of the layers being under it)
    """
    policy      = _layer_set(directory)
    occupant    = policy.occupant if policy is not None else None
    defined     = _layers(policy)
    agent_card  = agent_card_name(agent)
    conversations = []
    for conv_id in conversation_ids(directory, require_config = False):
        conv_dir = conversation_dir(directory, conv_id)
        config   = load_config(conv_dir, default = {}) or {}
        store    = _store(conv_dir)
        own      = list(store.state.cards.values()) if store is not None else []
        statuses = _line_statuses(conv_dir) if store is not None else {}
        conversations.append({
            'id'    : conv_id, 'name' : config.get('name', None), 'kind' : config.get('kind', None),
            'description' : config.get('description', None),
            'participants'  : list(config.get('participants', None) or []),
            'occupant'  : occupant == conv_id,
            'cards' : [_card(card) for card in own] if cards else [],
            'agenda'    : len(store.state.agenda) if store is not None else 0,
            'counts'    : _counts(own, statuses)
        })
    layers = []
    for layer in defined:
        store   = _layer_store(directory, layer.name)
        origins = line_origins(store, layer.name) if store is not None else {}
        layers.append({
            'name' : layer.name, 'access' : layer.access, 'roots' : list(layer.roots),
            'cards' : [
                {** _card(card, origins = origins, layer = layer.name), 'pointers' : _pointers(card, store.state),
                 'shareable' : _shareable(card.name, defined, agent_card)}
                for card in store.state.cards.values()
            ] if store is not None else []
        })
    return {
        'conversations' : conversations, 'layers' : layers,
        'policy'    : policy.policy if policy is not None else None,
        'occupant'  : occupant, 'agent_card' : agent_card
    }

def conversation_cards(directory, conv_id, *, agent = None):
    """
        The cards of the conversation `conv_id` of the agent `directory` (`None` : no such conversation) : `{id, name,
        kind, description, participants, cards : [{name, parent, kind, description, lines, overrides, gate, pointers,
        shared, shareable, level}], agenda, agent_card}` :
            - `gate` : `{line : {status, stage, layer, reason}}` for the lines decided by the gate of the conversation,
              `status` : `private`, `unsure` (a doubt, asked again), `pending` (a change of status waiting for its
              confirmation), `retracted` (an admin's retract) or the layer decided (a dry run, a move refused at its
              application, a share interrupted), `reason` : the reason of a cap of the filter (`pattern`, `name`, `url`,
              …) ; a line never decided has no entry (a card out of the roots of the layers is never asked) ;
            - `pointers` : the lines naming a child of the card (never shared by the admin) ;
            - `shared` : `[{line, key, layer, version, pointer}]`, the lines of the card the conversation shared in the
              layers (a card held only by the layers is listed with them) ;
            - `shareable` : the layers the card may be shared in (their roots, `agent` : the name of the agent) ;
            - `level` : the level of the card at the gate of the conversation for its current description — the access of
              a layer, `private` (the card or an ancestor sealed), `None` (not decided)
    """

    if str(conv_id) not in conversation_ids(directory, require_config = False): return None
    conv_id  = str(conv_id)
    conv_dir = conversation_dir(directory, conv_id)
    config   = load_config(conv_dir, default = {}) or {}
    store    = _store(conv_dir)
    defined  = _layers(_layer_set(directory))
    agent_card = agent_card_name(agent)
    if store is None:
        return {** _conversation(conv_id, config), 'cards' : [], 'agenda' : 0, 'agent_card' : agent_card}

    held     = [(layer, _layer_store(directory, layer.name)) for layer in defined]
    held     = [(layer, layer_store) for layer, layer_store in held if layer_store is not None]
    space    = CardSpace(store, held)
    state    = space.state
    log      = _gate_log(conv_dir)
    statuses = _line_statuses(conv_dir)
    shared   = _shared_lines(held, conv_id, state)

    def entry(card, lines, overrides):
        level, known = level_of(space, log, card.name, layers = defined) if defined else (None, False)
        return {
            'name' : card.name, 'parent' : card.parent, 'kind' : card.kind, 'description' : card.description,
            'lines' : lines, 'overrides' : overrides,
            'gate' : {line : statuses[_key(line)] for line in lines if _key(line) in statuses},
            'pointers' : _pointers(card, state) if lines else [],
            'shared' : shared.get(card.name, []), 'shareable' : _shareable(card.name, defined, agent_card),
            'level' : (level or SEALED) if known else None
        }

    cards = [entry(card, list(card.lines), dict(card.overrides)) for card in store.state.cards.values()]
    for name in shared:
        if name in store.state.cards: continue
        view = state.cards.get(name, None) or next(s.state.cards[name] for _, s in held if name in s.state.cards)
        cards.append(entry(view, [], {}))
    return {** _conversation(conv_id, config), 'cards' : cards, 'agenda' : len(store.state.agenda), 'agent_card' : agent_card}

def identity_journal(directory, *, layers = None):
    """
        The journal of the shared layers of the agent `directory` (the layers `layers`, default : every layer on disk), in
        order : the events of `layer_events` (`{layer, card, key, op, before, after, version, t, unit, origin, reason}`),
        each one with its `source` — `gate` (a publication : `conv` its conversation, `decision` the decision of its gate
        on the line, `None` when its log has none), `share` (an admin's share, `share_line` : `conv` the conversation of
        the line, `decision` its decision, stage `admin`), `retract` (`key` : the line moved back), or `admin` (a seed,
        an admin's write)
    """
    names   = layers if layers is not None else _layer_names(directory)
    logs    = {}
    events  = []
    for name in names:
        store = _layer_store(directory, name)
        if store is None: continue
        for event in layer_events(store, name):
            events.append({** event, 'source' : _source(directory, event, logs)})
    return sorted(events, key = lambda event: event['t'] if event['t'] is not None else 0.)

def retract_line(directory, key, *, reason = None, t = None):
    """
        The line `key` (`{layer}:{id}`) of a layer of the agent `directory` back, intact, in the conversation it was
        published from, decided private there (see `publish.retract`) — in the process holding the stores. Returns
        `{key, conv, card, line}`, `None` when the line is not in its layer ; a line of a seed or of an admin (no
        conversation of origin) is a `ValueError`
    """
    t      = t if t is not None else time.time()
    result = retract(directory, key, unit = 'retract:{}@{}'.format(key, t), t = t, reason = reason)
    if result is None: return None
    conv, card, line = result
    return {'key' : key, 'conv' : conv, 'card' : card, 'line' : line}

def share_line(directory, layer, *, conv = None, card = None, line = None, key = None, agent = None, reason = None, t = None):
    """
        An admin's share of a line into the layer `layer` of the agent `directory` : the line `line` of the card `card` of
        the conversation `conv` (a line of its store), or the line `key` (`{layer}:{id}`) of another layer (moved back,
        intact, into its conversation of origin, then into `layer`). In order, each step persisted before the next :
            1. the decision of the admin in the log of the gate of the conversation (a record `admin` : the gate never
               proposes the line again, never replays the record), answering the decisions of the line waiting for their
               confirmation ;
            2. the line of another layer moved back into the conversation (`publish.move_back`) ;
            3. the line moved into `layer` (`publish.publish`) — a line succeeding a line of a layer the conversation still
               hides replaces it (its id kept, the line of another layer removed from it).
        The filter of the gate and the level of the card are never asked : the admin decides (`conversation_cards` gives
        them). Run by the process holding the stores (`BaseLLM.share`). Returns `{conv, card, line, layer, key,
        previous}` — `key` : the key of the line in `layer`, `previous` : its status before (a layer, `private`, `None` :
        never decided) —, `None` when the line is not where it is said to be ; a refused share raises a `ShareRefused`
    """

    t       = t if t is not None else time.time()
    layers  = LayerSet.open(directory)
    defined = _layers(layers)
    target  = next((item for item in defined if item.name == layer), None)
    agent_card = agent_card_name(agent)
    if target is None: raise ShareRefused(NOT_SHAREABLE, 'Unknown layer {!r}'.format(layer))

    source = None
    if key is not None:
        source = layer_of(key)
        if source == layer: raise ShareRefused(NOT_SHAREABLE, 'The line {} is already in the layer {!r}'.format(key, layer))
        if source not in {item.name for item in defined}: return None
        shared = layers.store(source)
        found  = line_of(shared.state, key)
        if found is None: return None
        conv = publisher(shared, key)
        if conv is None: raise ShareRefused(NOT_RETRACTABLE, 'The line {} has no conversation of origin (a seed, an admin)'.format(key))
        card, line = found
    if conv is None or card is None or line is None or str(conv) not in conversation_ids(directory, require_config = False): return None
    conv = str(conv)
    if not target.covers(card, agent_card):
        raise ShareRefused(NOT_SHAREABLE, 'The card {!r} is out of the roots {} of the layer {!r}'.format(card, list(target.roots), layer))

    own   = CardStore.open(Conversation(id = conv, directory = directory).conv_dir)
    space = CardSpace(own, layers.stores(defined))
    log   = GateLog.open(own)
    lkey  = line_key(line)
    if source is None:
        current = own.get(card)
        if current is None or line not in current.lines: return None
        if line in _pointers(current, space.state):
            raise ShareRefused(NOT_SHAREABLE, 'The line {!r} points to a child of the card {!r}'.format(line, card))

    statuses = log.statuses()
    pending  = [decision for decision in log.pending() if decision['key'] == lkey]
    replaces, status = None, source
    if source is None:
        hidden   = {
            override for item in own.state.cards.values() for override, (mode, _) in item.overrides.items()
            if mode == HIDE and override in space.merged.live
        }
        covers   = lambda name: any(item.covers(name, agent_card) for item in defined)
        ancestor = previous(lkey, lineage(own.records(), covers), statuses, hidden)
        replaces = next((d['replaces'] for d in reversed(pending) if d.get('replaces', None)), None) or (ancestor[1] if ancestor else None)
        if replaces not in hidden: replaces = None
        status   = statuses.get(lkey, None) or (ancestor[0] if ancestor else None)
        if pending: status = pending[-1].get('previous', None) or PRIVATE

    unit = '{}{}@{}'.format(SHARE_UNIT, lkey, t)
    log.append({
        'id' : unit, 'unit' : unit, 'kind' : ADMIN, 't' : t, 'reason' : reason,
        'decisions' : [{
            'key' : lkey, 'card' : card, 'line' : line, 'layer' : layer, 'stage' : ADMIN, 'reason' : reason,
            'previous' : status, 'replaces' : replaces, 'moved' : key
        }],
        'confirmations' : [
            {'key' : d['key'], 'kind' : 'line', 'answer' : False, 'card' : d['card'], 'line' : d['line'], 'layer' : d['layer'],
             'replaces' : d.get('replaces', None), 'version' : None}
            for d in pending
        ]
    })
    if source is not None:
        move_back(layers.store(source), own, key, unit = '{}~back'.format(unit), t = t, reason = reason, decide = False,
                  origin = {'conv' : conv, 'unit' : '{}~back'.format(unit)})
    published = publish(space, [Move(card, line, layer, replaces = replaces)], unit = unit, t = t, conv_id = conv, agent_card = agent_card)
    own.save()
    layers.save()
    return {
        'conv' : conv, 'card' : card, 'line' : line, 'layer' : layer,
        'key' : next((k for k, value in published.items() if value == line), None), 'previous' : status
    }

def line_origin(directory, key):
    """ The conversation that published the line `key` of a layer of the agent `directory` (`None` : a seed, an admin, or
        a line not in its layer) """
    store = _layer_store(directory, layer_of(key))
    return publisher(store, key) if store is not None and line_of(store.state, key) is not None else None

##############################
#          Helpers           #
##############################

def _source(directory, event, logs):
    """ What made the change `event` of a layer (see `identity_journal`) """
    origin = event.get('origin', None) or {}
    if 'retract' in origin: return {'kind' : 'retract', 'key' : origin['retract']}
    conv   = origin.get('conv', None)
    if conv is None: return {'kind' : 'admin'}
    if conv not in logs: logs[conv] = _gate_records(directory, conv)
    unit   = str(origin.get('unit', '') or '').split('~', 1)[0]
    record = logs[conv].get(unit, None)
    kind   = SHARE if record is not None and record.get('kind', None) == ADMIN else 'gate'
    return {'kind' : kind, 'conv' : conv, 'unit' : unit, 'decision' : _decision(record, event) if record else None}

def _decision(record, event):
    """ The decision of the gate record `record` on the line of `event` : `{kind, stage, layer, previous, answer}` — `kind`
        : `confirm`, `pass`, or `admin` (a share) """
    line, key = event['after'] if event['after'] is not None else event['before'], event['key']
    if record.get('kind', None) == 'confirm':
        for confirmation in record.get('confirmations', ()):
            if confirmation.get('line', None) == line or confirmation.get('replaces', None) == key:
                return {
                    'kind' : 'confirm', 'stage' : confirmation.get('kind', None), 'layer' : confirmation.get('layer', None),
                    'previous' : None, 'answer' : confirmation.get('answer', None)
                }
        return None
    asked   = [d for d in record.get('decisions', ()) if d.get('stage', None) not in _UNASKED + (ADMIN, )]
    answers = list(record.get('answers', None) or [])
    for d in record.get('decisions', ()):
        if d.get('line', None) != line and d.get('replaces', None) != key: continue
        answer = answers[asked.index(d)] if d in asked and asked.index(d) < len(answers) else None
        return {
            'kind' : record.get('kind', 'pass'), 'stage' : d.get('stage', None), 'layer' : d.get('layer', None),
            'previous' : d.get('previous', None), 'answer' : answer.get('answer', None) if answer else None
        }
    return None

def _gate_records(directory, conv):
    """ `{unit : record}` of the log of the gate of the conversation `conv` (read from the disk, never kept open) """
    log = _gate_log(conversation_dir(directory, conv))
    return {record['unit'] : record for record in log.records()} if log is not None else {}

def _gate_log(conv_dir):
    """ The log of the gate of the conversation `conv_dir`, read from the disk (`None` : none) """

    path = os.path.join(conv_dir, MEMORY_DIR, STORE_DIR, GATE_DIR)
    return GateLog(path) if os.path.isdir(path) else None

def _line_statuses(conv_dir):
    """ `{line key : {status, stage, layer}}` : the last decision of the gate of the conversation `conv_dir` on each line
        (the decisions of a dry run left out, see `conversation_cards`) """

    log = _gate_log(conv_dir)
    if log is None: return {}
    answers, statuses = log.confirmations(), {}
    for record in log.records(dry_run = False):
        for decision in record.get('decisions', ()):
            stage, layer = decision.get('stage', None), decision.get('layer', None)
            confirm = decision.get('confirm', None) == PENDING
            if stage == RETRACT:                            status = RETRACTED
            elif stage == UNSURE:                           status = UNSURE
            elif confirm and decision['key'] not in answers:    status = PENDING
            elif confirm and not answers[decision['key']]:  status = PRIVATE
            else:                                           status = layer or PRIVATE
            statuses[decision['key']] = {'status' : status, 'stage' : stage, 'layer' : layer, 'reason' : decision.get('reason', None)}
    return statuses

def _counts(cards, statuses):
    """ The counts of the cards `cards` of a conversation : `{cards, lines, hidden, shown, gate : {status : n}}` """

    gate = {}
    for card in cards:
        for line in card.lines:
            status = statuses.get(line_key(line), None)
            if status is not None: gate[status['status']] = gate.get(status['status'], 0) + 1
    overrides = [value[0] for card in cards for value in card.overrides.values()]
    return {
        'cards' : len(cards), 'lines' : sum(len(card.lines) for card in cards),
        'hidden' : overrides.count(HIDE), 'shown' : overrides.count(SHOW), 'gate' : gate
    }

def _conversation(conv_id, config):
    return {
        'id' : conv_id, 'name' : config.get('name', None), 'kind' : config.get('kind', None),
        'description' : config.get('description', None), 'participants' : list(config.get('participants', None) or [])
    }

def _key(line):

    return line_key(line)

def _pointers(card, state):
    """ The pointers of `card` in `state` (its lines naming another card of its tree, see `views.pointer_lines`) """
    return [card.lines[i] for i in pointer_lines(card, state)]

def _shareable(name, layers, agent_card):
    """ The names of the layers of `layers` whose roots hold the card `name` """
    return [layer.name for layer in layers if layer.covers(name, agent_card)]

def _shared_lines(held, conv_id, state):
    """ `{card : [{line, key, layer, version, pointer}]}` : the lines of the layers `held` (`[(Layer, CardStore)]`) shared
        by the conversation `conv_id` """
    shared = {}
    for layer, store in held:
        origins = line_origins(store, layer.name)
        for card in store.state.cards.values():
            pointers = set(_pointers(card, state))
            for line, (line_id, version) in card.ids.items():
                key = override_key(layer.name, line_id)
                if origins.get(key, None) != conv_id: continue
                shared.setdefault(card.name, []).append({
                    'line' : line, 'key' : key, 'layer' : layer.name, 'version' : version, 'pointer' : line in pointers
                })
    return shared

def _layer_set(directory):
    """ The `LayerSet` of the agent `directory` read from the disk (`None` : no layer) """
    path = os.path.join(directory, MEMORY_DIR, LAYERS_DIR)
    return LayerSet(path) if os.path.isdir(path) else None

def _layers(layer_set):
    """ The `Layer`s of the policy of `layer_set` (`[]` : none) """
    return build_layers(layer_set.policy['layers']) if layer_set is not None else []

def _store(owner):
    """ The store of the cards of `owner` as it is (`None` : none on disk) """
    path = os.path.join(owner, MEMORY_DIR, STORE_DIR)
    return CardStore.read(path) if os.path.isdir(path) else None

def _layer_store(directory, name):
    path = os.path.join(directory, MEMORY_DIR, LAYERS_DIR, name)
    return CardStore.read(path, line_ids = True) if os.path.isdir(path) else None

def _layer_names(directory):
    path = os.path.join(directory, MEMORY_DIR, LAYERS_DIR)
    if not os.path.isdir(path): return []
    names = list((LayerSet(path).policy['layers'] or {}).keys())
    return names + sorted(name for name in os.listdir(path) if os.path.isdir(os.path.join(path, name)) and name not in names)

def _card(card, *, origins = None, layer = None):
    """ A card as the reads give it : with its overrides, or (a card of the layer `layer`) the ids of its lines and the
        conversation each one came from (`origins`, see `line_origins`) """
    data = {'name' : card.name, 'parent' : card.parent, 'kind' : card.kind, 'description' : card.description, 'lines' : list(card.lines)}
    if layer is None: return {** data, 'overrides' : dict(card.overrides)}
    return {
        ** data, 'ids' : {line : list(value) for line, value in card.ids.items()},
        'origins' : {line : (origins or {}).get(override_key(layer, value[0]), None) for line, value in card.ids.items()}
    }
