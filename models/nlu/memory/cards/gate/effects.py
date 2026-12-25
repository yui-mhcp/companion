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
    The **effects** of the records of the gate on the stores (pure code, no LLM) :
        - `confirm_items`   : the confirmations of a queue (a change of status, a line of a layer deleted, a line of a
          card sealed since it was shared), each with the question asked ;
        - `effects_of`      : what a record changes (`GateEffects`), `unapplied` : whether some of it is not in the stores ;
        - `move_allowed`    : whether a line may reach its layer (the levels of its card and of its theme) ;
        - `apply_effects`   : the moves (`publish`), the lines retired (`unpublish`) or withdrawn (`withdraw`), the
          descriptions copied (`describe`) — each one idempotent ;
        - `gate_surface`    : the summary of the records of a session (`cards_gate`).
"""

import logging

from typing import NamedTuple

from ..space import Move, describe, layer_of, line_of, publish, unpublish, withdraw
from ..themes import line_theme, strip_theme
from .context import card_level
from .filter import lowest, rank
from .log import CARDS, CONFIRM, PASS, PENDING, PRIVATE, UNSURE, description_digest

logger = logging.getLogger(__name__)

# the kinds of a confirmation : a change of status, a line of a layer deleted, a line of a card sealed since it was shared
LINE_CHANGE = 'line'
DELETION    = 'hide'
SEAL        = 'seal'

class GateEffects(NamedTuple):
    """ What a record changes in the stores : the lines shared (`Move`s), the keys of the lines of the layers retired
        and withdrawn, the descriptions copied (`[(layer, card, description)]`) """
    moves       : tuple = ()
    retired     : tuple = ()
    withdrawn   : tuple = ()
    described   : tuple = ()

def hidden_versions(state):
    """ `{key : version}` of the lines of the layers hidden by the conversation (the overrides of its cards) """
    return {key : version for card in state.cards.values() for key, (_, version) in card.overrides.items()}

def confirm_items(queue, *, prompts, display, hidden):
    """ The confirmations of `queue` : `[{key, kind, card, line, layer, replaces, version, question}]` (`replaces` : the
        key of the line of a layer it retires or withdraws, `prompts` : the `GatePrompts`, `hidden` : `hidden_versions`) """
    def status(value, line):
        return prompts.status_line.format(status = value or PRIVATE, line = strip_theme(line or '').strip())

    items = []
    for d in queue.pending:
        effect = 'retire' if not d['layer'] else 'add' if d.get('previous', None) == PRIVATE else 'move'
        items.append({
            'key' : d['key'], 'kind' : LINE_CHANGE, 'card' : d['card'], 'line' : d['line'], 'layer' : d['layer'],
            'replaces' : d.get('replaces', None), 'version' : hidden.get(d.get('replaces', None), None),
            'question' : {
                'key' : d['key'], 'card' : display(d['card']), 'before' : status(d.get('previous', None), d.get('before', None)),
                'after' : status(d['layer'], d['line']),
                'effect' : prompts.effects[effect].format(layer = d['layer'] or d.get('previous', None))
            }
        })
    for deletion in queue.deletions:
        items.append({
            'key' : deletion.key, 'kind' : DELETION, 'card' : deletion.card, 'line' : deletion.line, 'layer' : None,
            'replaces' : deletion.key, 'version' : deletion.version,
            'question' : {
                'key' : deletion.key, 'card' : display(deletion.card), 'before' : status(deletion.layer, deletion.line),
                'after' : prompts.deleted, 'effect' : prompts.effects['retire']
            }
        })
    for withdrawal in queue.withdrawals:
        items.append({
            'key' : withdrawal.id, 'kind' : SEAL, 'card' : withdrawal.card, 'line' : withdrawal.line, 'layer' : None,
            'replaces' : withdrawal.key, 'version' : None,
            'question' : {
                'key' : withdrawal.id, 'card' : display(withdrawal.card), 'before' : status(withdrawal.layer, withdrawal.line),
                'after' : prompts.sealed.format(card = display(withdrawal.sealer)), 'effect' : prompts.effects['retire']
            }
        })
    return items

def effects_of(record):
    """ The `GateEffects` of a record (a `pass` or a `confirm`, nothing for the others) """
    kind = record.get('kind', PASS)
    if kind == PASS:
        return GateEffects(
            moves = tuple(
                Move(d['card'], d['line'], d['layer'], replaces = d.get('replaces', None))
                for d in record['decisions'] if d['layer'] and d.get('confirm', None) != PENDING
            ),
            described = tuple((d['layer'], d['card'], d['description']) for d in record.get('described', ()))
        )
    if kind != CONFIRM: return GateEffects()
    yes = [c for c in record['confirmations'] if c['answer']]
    return GateEffects(
        moves = tuple(Move(c['card'], c['line'], c['layer'], replaces = c['replaces']) for c in yes if c['kind'] == LINE_CHANGE and c['layer']),
        retired   = tuple(dict.fromkeys(c['replaces'] for c in yes if c['kind'] != SEAL and not c['layer'] and c['replaces'])),
        withdrawn = tuple(dict.fromkeys(c['replaces'] for c in yes if c['kind'] == SEAL))
    )

def unapplied(record, space):
    """ Whether some effects of a record (journaled, its application interrupted) are not in the stores of `space` """
    unit, effects, own = record['unit'], effects_of(record), space.own
    layer = lambda name: space.layer(name)[1].state
    return bool(
        (effects.moves and not own.is_consolidated(unit))
        or any(not own.is_consolidated('{}~{}'.format(unit, key)) for key in effects.retired)
        or any(line_of(layer(layer_of(key)), key) is not None for key in effects.withdrawn)
        or any(
            card in layer(name).cards and layer(name).cards[card].description != description
            for name, card, description in effects.described
        )
    )

def move_allowed(move, space, log, *, layers, resolve, dry_run = False, session = None):
    """ Whether the line of `move` may reach its layer : within the level of its card, and of the card its theme waits
        for (`resolve` : the name of a card in the store from its displayed name) """
    access_of   = {layer.name : layer.access for layer in layers}
    access  = access_of.get(move.layer, None)
    level   = card_level(space, log, move.card, layers = layers, dry_run = dry_run, session = session)
    theme   = line_theme(move.line)
    if theme and level is not None:
        target = resolve(theme[1 :])
        state  = space.state
        if target not in (move.card, None) and target not in state.cards:
            description = state.cards[move.card].themes.get(theme[1 :], '') if move.card in state.cards else ''
            layer = log.cards(dry_run = dry_run, session = session).get((target, description_digest(description)), None)
            level = lowest(level, access_of.get(layer, None))
        elif target in state.cards and target != move.card:
            level = lowest(level, card_level(space, log, target, layers = layers, dry_run = dry_run, session = session))
    return access is not None and level is not None and rank(access) <= rank(level)

def apply_effects(record, space, *, allowed, conv_id, directory, agent_card, prompts, grouping):
    """ Applies the effects of a record to `space` : a move whose line left the store, or not `allowed`, is skipped
        (logged) """
    unit, t = record['unit'], record['t']
    effects = effects_of(record)
    own     = space.own.state
    present = [move for move in effects.moves if move.card in own.cards and move.line in own.cards[move.card].lines]
    if len(present) < len(effects.moves):
        logger.warning('[cards] {} line(s) of {} left the store before their publication'.format(len(effects.moves) - len(present), unit))
    moves   = [move for move in present if allowed(move)]
    if len(moves) < len(present):
        logger.error('[cards] {} line(s) of {} beyond the level of their card : kept private'.format(len(present) - len(moves), unit))
    if moves and not space.own.is_consolidated(unit):
        publish(space, moves, unit = unit, t = t, conv_id = conv_id, agent_card = agent_card, prompts = prompts, grouping = grouping)
    for key in effects.retired:
        retire = '{}~{}'.format(unit, key)
        if not space.own.is_consolidated(retire): unpublish(space, key, unit = retire, t = t, conv_id = conv_id)
    for key in effects.withdrawn:
        withdraw(space, key, unit = '{}~{}'.format(unit, key), t = t, conv_id = conv_id, directory = directory, reason = SEAL)
    if effects.described:
        describe(space, effects.described, unit = '{}~describe'.format(unit), t = t, conv_id = conv_id)

def gate_surface(records):
    """ The summary of the records of the last session the gate decided (`None` : no record) : its last unit, its number
        of passes, and its decisions summed """
    records = [record for record in records if record.get('kind', PASS) in (PASS, CARDS, CONFIRM)]
    if not records: return None
    last      = records[-1]
    records   = [record for record in records if record.get('session', None) == last.get('session', None)]
    decisions = [d for record in records for d in record.get('decisions', ())]
    cards     = [c for record in records for c in record.get('cards', ())]
    confirms  = [c for record in records for c in record.get('confirmations', ())]
    return {
        'unit' : last['unit'], 'passes' : len(records), 'dry_run' : last.get('dry_run', False),
        'shared' : sum(1 for d in decisions if d['layer'] and d.get('confirm', None) != PENDING)
                 + sum(1 for c in confirms if c['answer'] and c['layer']),
        'private' : sum(1 for d in decisions if not d['layer']),
        'filtered' : sum(1 for d in decisions if d['stage'] == 'filter'),
        'unsure' : sum(1 for d in decisions if d['stage'] == UNSURE) + sum(1 for c in cards if c.get('stage', None) == UNSURE),
        'sealed' : sum(1 for c in cards if not c.get('layer', None) and c.get('stage', None) != UNSURE),
        'pending' : sum(1 for d in decisions if d.get('confirm', None) == PENDING),
        'confirmed' : sum(1 for c in confirms if c['answer']),
        'refused' : sum(1 for c in confirms if not c['answer']),
        'retired' : sum(1 for c in confirms if c['answer'] and not c['layer'] and c['kind'] != SEAL),
        'withdrawn' : sum(1 for c in confirms if c['answer'] and c['kind'] == SEAL),
        'described' : sum(len(record.get('described', ())) for record in records)
    }
