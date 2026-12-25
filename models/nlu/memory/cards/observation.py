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
    The **observation** of the `cards` memory (its `surface`, the evaluation) — deterministic, never
    read by the memory itself :
        - read face : `new_observed` (the observations of a turn : `cards_reads`, `cards_agenda`,
          `cards_candidates`, `cards_prefetch_ms`, `cards_embedded`), `index_surface` (`cards_index` : the
          entries of the frozen index, its refreshes, the digests of the frozen sections, the hidden lines
          of the capped pinned cards) and `candidate` (a candidate line of the prefetch) ;
        - provenance (with shared layers) : `provenance` (the layer and the key of each line of a card rendered to the
          agent or to a writer, `None` for the store of the conversation — the audit of the leaks crosses these keys
          with the stores of the other conversations, never their texts) and `RenderedLog` (`cards_rendered` : the
          provenance of the lines rendered to the agent in a turn, persisted per turn) ;
        - write face : `write_surface` (`cards_write` : the last written unit) and `Snapshot`
          (`cards_snapshot`, taken after a session close : the journal records and the decisions since the
          previous one, the nearest card of each card created meanwhile).
"""

import os
import hashlib
import collections

from ..utils import SCORE_DECIMALS, get_memory_log, last_turn_message
from .card import Operation
from .special import readable_cards
from .tools.write import WRITE
from .store.index import line_key

# the log of the provenance of the turns, in the folder of the store of the conversation
RENDER_DIR  = 'rendered'

##############################
#         Read face          #
##############################

def new_observed():
    """ The observations of a turn, before any rendering """
    return {
        'cards_reads' : [], 'cards_agenda' : [], 'cards_candidates' : [], 'cards_prefetch_ms' : None, 'cards_embedded' : 0,
        'cards_prefetch_skipped' : False
    }

def provenance(store, name, lines):
    """ `[[layer, key]]` of the `lines` of the card `name` of `store` (a `CardSpace` : `origin`, `None` for the store of
        the conversation ; the key of a line in the index, `line_key`) """
    origin = getattr(store, 'origin', None)
    return [[origin(name, line) if origin is not None else None, line_key(name, line)] for line in lines]

class RenderedLog:
    """
        The provenance of the lines rendered to the agent (with shared layers, or the cards of other conversations) :
        `blocks`, the observation of the current turn (`{block : [[layer, key]]}`, the frozen pinned cards as
        `pinned_cards`, a line of another conversation `['@{conv}', key]`), persisted per turn in the folder of the store
        of the conversation (`{own}/rendered/`, its keys only, `None` : in memory)
    """
    def __init__(self, store):
        self.store  = store
        self.log    = get_memory_log(os.path.join(store.own.path, RENDER_DIR)) if store.own.path else None
        self.blocks = {}
        self._pinned    = []        # the provenance of the lines of the frozen pinned cards

    def begin_turn(self):
        self.blocks = {}

    def freeze(self, names):
        """ The frozen sections were rendered again : the provenance of the lines of the pinned cards `names` """
        cards = self.store.state.cards
        self._pinned = [item for name in names if name in cards for item in provenance(self.store, name, cards[name].lines)]

    def pinned(self):
        """ The frozen pinned cards are rendered in the turn """
        self.blocks['pinned_cards'] = list(self._pinned)

    def add(self, block, cards, lines = None):
        """ The lines of `cards` rendered in `block` (`lines` : `{name : indices}`, default : all) """
        rendered = self.blocks.setdefault(block, [])
        for card in cards:
            shown = card.lines if lines is None else [card.lines[i] for i in sorted(lines.get(card.name, ())) if i < len(card.lines)]
            rendered.extend(provenance(self.store, card.name, shown))

    def extend(self, block, items):
        """ `items` (`[[origin, key]]`, e.g. the lines of a card of another store) rendered in `block` """
        self.blocks.setdefault(block, []).extend([list(item) for item in items])

    def end_turn(self, turn):
        """ Appends the provenance of `turn` to the log : `{id, session, t, rendered}`, `id` the message of the turn """
        if self.log is None or not self.blocks or getattr(turn, 'session', None) is None: return
        message = last_turn_message(turn.session)
        if message is None: return
        record_id = '{}:{}'.format(turn.session.id, message.id)
        if record_id in self.log: return
        self.log.append([{
            'id' : record_id, 'session' : str(turn.session.id), 't' : getattr(turn, 'now', None),
            'rendered' : {block : [list(item) for item in items] for block, items in self.blocks.items()}
        }])

    def save(self):
        if self.log is not None: self.log.save_data()

def index_surface(frozen, refreshes):
    """ `cards_index` : the description of the `FrozenSections` `frozen` (`None` : never rendered) """
    if frozen is None: return {'entries' : 0, 'omitted' : 0, 'refreshes' : refreshes}
    return {
        'entries' : frozen.entries, 'omitted' : frozen.omitted, 'refreshes' : refreshes,
        'sections' : {'pinned_cards' : digest(frozen.pinned), 'memory_index' : digest(frozen.index)},
        ** ({'pinned_truncated' : dict(frozen.hidden)} if frozen.hidden else {})
    }

def candidate(candidate, linked):
    """ The observation of a candidate line of the prefetch : `{name, line, score, lexical}` """
    score, name, index, _ = candidate
    return {'name' : name, 'line' : index, 'score' : round(score, SCORE_DECIMALS), 'lexical' : name in linked}

def digest(text):
    """ The short digest of a frozen section (`None` : no section) and its length in characters """
    if not text: return None
    return {'hash' : hashlib.sha1(text.encode('utf-8')).hexdigest()[: 16], 'chars' : len(text)}

##############################
#         Write face         #
##############################

def write_surface(decision):
    """ `cards_write` : the observation of the last written unit (`None` : none) — its operations by type,
        its rejections by code, the targets of its groups and of the pointers the commit added, the oversized
        sub-cards, its blocks, latency and tokens """
    if decision is None: return None
    operations = [Operation.from_record(op) for op in decision['operations']]
    return {
        'unit'  : decision['unit'],
        'operations'    : dict(collections.Counter(op.op for op in operations if op.accepted)),
        'rejected'  : dict(collections.Counter(op.error for op in operations if not op.accepted)),
        'commit_rejected'   : dict(collections.Counter(op['error'] for op in decision['commit_rejected'])),
        'grouped'   : [group['target'] for group in decision.get('grouped', ()) if not group.get('pointer', False)],
        'pointed'   : [group['target'] for group in decision.get('grouped', ()) if group.get('pointer', False)],
        'oversize'  : dict(decision.get('oversize', {})),
        'rounds'    : len(decision['rounds']),
        'latency'   : decision['latency'],
        'n_output_tokens'   : decision['n_output_tokens']
    }

class Snapshot:
    """
        The `cards_snapshot` of the evaluation : due after a session close (`arm`), taken once (`take`) —
        the journal records and the decisions since the previous snapshot (the state of the cards is their
        projection), the nearest card of each card created meanwhile (`duplicates` : its duplicate
        candidate, by embedding) and the sizes of the state
    """
    def __init__(self, enabled = False):
        self.enabled    = bool(enabled)
        self.due        = False
        self.offsets    = {'journal' : 0, 'decisions' : 0}     # what the previous snapshots covered
        self._taken     = None

    def arm(self, due):
        """ Makes a snapshot due (a session close) or not (a new turn) """
        self.due, self._taken = self.enabled and due, None

    def take(self, store, decisions, *, nearest = True):
        """ The snapshot (taken once per close) : `decisions` is the log of the decisions ; `nearest` :
            whether the store has vectors (the duplicates) """
        if self._taken is not None: return self._taken

        journal   = store.records(self.offsets['journal'])
        decisions = [dict(record) for i, record in enumerate(decisions) if i >= self.offsets['decisions']]
        self.offsets = {
            'journal' : self.offsets['journal'] + len(journal), 'decisions' : self.offsets['decisions'] + len(decisions)
        }

        duplicates = []
        for record in journal:
            if record['op'] != WRITE or record.get('entry', None) or record['version'] != 1: continue
            near = store.nearest(record['card']) if nearest else None
            duplicates.append({
                'name' : record['card'], 'nearest' : near[0] if near else None,
                'score' : round(float(near[1]), SCORE_DECIMALS) if near else None
            })

        self._taken = {
            'journal'   : journal,
            'decisions' : decisions,
            'duplicates'    : duplicates,
            'n_cards'   : len(readable_cards(store.state)),
            'n_entries' : len(store.state.planned())
        }
        return self._taken
