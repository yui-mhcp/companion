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
    `CardSpace` : the cards a conversation sees — the store of the conversation (`own`, the only one it writes)
    merged with the shared layers of its agent (`layer.py`), behind the interface of a `CardStore` : the faces of the
    memory read and write it as they would a store.

    **Read** : `state` is the merged view (`merge.py` : the `open` layers, the lines of the `announced` ones marked
    `show`, then `own`), recomputed when a store commits (keyed by the states of its stores, each one replaced as a whole
    at a commit : no lock) — with empty layers, the state of `own` itself (the prompts are byte-identical) ;
    `announced` holds the announced lines, never in the view (read by `read`, announced by the prefetch). The embeddings
    of the lines are those of the index of each store (a line has the same key in every store) : the scores are united,
    the vectors computed are given to every store (each one keeps the lines it holds).

    **Write** : the operations of a unit, then the grouping of the cards they changed, are applied to the merged view
    (`store/apply.py`, as a store would) — the grouping moving the lines of `own` only (`Grouping.movable`) — and every
    card they change is **split** back into its part of `own` (`merge.split`) : the records of the commit are those of
    `own`. A layer is never written by a conversation : a line of a layer removed or changed by an operation gets a
    `hide` override in `own` (a correction of the conversation, kept when the layer changes).

    The journal of the units, the decisions, the history, the agenda and the nearest card are those of `own`
    (`records`, `is_consolidated`, `unit_changes` — its cards merged with the current layers —, `nearest`).
"""

import threading

from dataclasses import replace

from ..card import AGENT
from ..store.apply import accepted, commit_records, log_commit, regroup_records
from .merge import layer_of, live_keys, merge, merge_card, overrides_of, split

class CardSpace:
    """
        Arguments :
            - own   : the `CardStore` of the conversation
            - layers    : `[(Layer, CardStore)]`, the shared layers in their order
    """
    def __init__(self, own, layers = ()):
        self.own    = own
        self.layers = list(layers)
        self._lock  = threading.Lock()
        self._states    = None      # the states `_merged` was made from
        self._merged    = None

    @property
    def path(self):
        return self.own.path

    @property
    def lock(self):
        return self.own.lock

    @property
    def journal(self):
        return self.own.journal

    @property
    def journal_file(self):
        return self.own.journal_file

    @property
    def merged(self):
        """ The `MergedState` of the current states of the stores """
        states = [self.own.state] + [store.state for _, store in self.layers]
        with self._lock:
            # the states themselves are kept : the address of a state released may be the one of a new state
            if self._states is None or any(a is not b for a, b in zip(states, self._states)):
                self._merged = merge(states[0], [(layer, state) for (layer, _), state in zip(self.layers, states[1 :])])
                self._states = states
            return self._merged

    @property
    def state(self):
        """ The merged view (`merge.merge`) """
        return self.merged.state

    @property
    def announced(self):
        """ The `CardState` of the announced lines (never in the view) """
        return self.merged.announced

    def __repr__(self):
        return '<CardSpace own={} layers={}>'.format(self.own, [layer.name for layer, _ in self.layers])

    ##############################
    #            Read            #
    ##############################

    def get(self, name):
        return self.state.cards.get(name, None)

    def agenda(self):
        return self.own.agenda()

    def history(self, name):
        return self.own.history(name)

    def view(self, name):
        """ The `CardView` of the card `name` (`None` : a card of `own` only, or unknown) """
        return self.merged.views.get(name, None)

    def origin(self, name, line):
        """ The layer holding the line `line` of the card `name`, in the view or announced (`None` : `own`) """
        view = self.view(name)
        if view is None: return None
        if line in view.shared:
            key = view.shared[line][0]
            return layer_of(key) if key is not None else None
        if view.announced is None or line not in view.announced.lines: return None
        return next((
            layer.name for layer, store in self.layers
            if not layer.is_open and name in store.state.cards and line in store.state.cards[name].lines
        ), None)

    def outdated(self):
        """ `[(key, seen, current)]` : the overrides of `own` on a line of a layer changed since (the version it saw, its
            current version) — the correction of the conversation prevails, observed only """
        current = {}
        for layer, store in self.layers:
            for card in store.state.cards.values():
                for line_id, version in card.ids.values(): current['{}:{}'.format(layer.name, line_id)] = version
        return [
            (key, version, current[key]) for key, (_, version) in overrides_of(self.own.state).items()
            if key in current and current[key] > version
        ]

    def unit_changes(self, unit, *, exclude = ()):
        """ The changes of `unit` in `own` (`CardStore.unit_changes`), each card merged with the current layers (a card
            the unit created in `own` : its version of the layers before it, `None` when they have none) """
        overrides = overrides_of(self.own.state)
        def merged(name, card):
            layers = self._held(name)
            if not layers: return card
            return merge_card(name, card, layers, overrides).card
        return [
            (merged(after.name, before), merged(after.name, after)) for before, after in self.own.unit_changes(unit, exclude = exclude)
        ]

    def records(self, start = 0):
        return self.own.records(start)

    def nearest(self, name):
        return self.own.nearest(name)

    def is_consolidated(self, unit):
        return self.own.is_consolidated(unit)

    ##############################
    #           Write            #
    ##############################

    def seed(self, cards = (), agenda = (), *, t = None):
        """ Seeds `own` (see `CardStore.seed`) """
        return self.own.seed(cards, agenda, t = t)

    def seed_layer(self, name, cards, *, t = None, agent_card = None):
        """ Seeds the layer `name` with `cards` (idempotent, see `CardStore.seed`) — a card neither in its roots
            (`Layer.covers`, `agent_card` : the displayed name of the identity) nor the child of a card of its roots is a
            `ValueError` """
        layer, store = self.layer(name)
        accepted = set(store.state.cards)
        for card in cards:
            card_name = card['name'] if isinstance(card, dict) else card.name
            parent    = card.get('parent', None) if isinstance(card, dict) else card.parent
            if not (layer.covers(card_name, agent_card or AGENT) or parent in accepted):
                raise ValueError('The card {!r} is out of the roots {} of the layer {!r}'.format(card_name, list(layer.roots), name))
            accepted.add(card_name)
        return store.seed(cards, t = t)

    def commit(self, operations, *, unit, t, base, prompts, shown = None, grouping = None, scope = None, people = None):
        """ The commit of a unit on the merged view, journaled in `own` (see the module docstring and `CardStore.commit`) """
        operations = accepted(operations)
        if shown is None: shown = base.versions()
        with self.own.lock:
            if self.own.is_consolidated(unit) or not operations: return [], []
            merged = self.merged
            place, own_state = self._placer()
            records, rejected, grouped = commit_records(
                merged.state.copy(), operations, unit = unit, t = t, base = base, prompts = prompts, shown = shown,
                current = merged.state, scope = scope, people = people, place = place,
                grouping = self._movable(grouping, own_state) if grouping is not None else None
            )
            self.own.append(records)
        log_commit(unit, rejected, grouped)
        return rejected, grouped

    def regroup(self, names, *, unit, t, prompts, grouping):
        """ The grouping of the cards `names` of the merged view without operation (see `CardStore.regroup`) """
        with self.own.lock:
            if self.own.is_consolidated(unit): return []
            place, own_state = self._placer()
            records, grouped = regroup_records(
                self.merged.state.copy(), names, self._movable(grouping, own_state), unit = unit, t = t, prompts = prompts,
                place = place
            )
            self.own.append(records)
        log_commit(unit, grouped = grouped)
        return grouped

    def _placer(self):
        """ `(place, own_state)` : the placement of a card of the working copy of a commit (see `store/apply.py`) — its
            part of `own` (`merge.split`, applied to `own_state`, the working copy of `own`) and its merged version """
        own_state = self.own.state.copy()
        held, live = self._held, live_keys([(layer, store.state) for layer, store in self.layers])

        def place(card):
            layers = held(card.name)
            before = own_state.cards.get(card.name, None)
            if not layers:
                own_state.cards[card.name] = card
                return card, card

            view  = merge_card(card.name, before, layers, overrides_of(own_state))
            after = split(view, card, before, live = live, t = card.updated, source = card.sources[-1] if card.sources else None)
            if after is not None: own_state.cards[card.name] = after
            working = merge_card(card.name, own_state.cards.get(card.name, None), layers, overrides_of(own_state)).card
            return (after if after is not None and after is not before else None), working
        return place, own_state

    def _movable(self, grouping, own_state):
        """ `grouping` moving the lines of the working copy of `own` only """
        def movable(name, line):
            card = own_state.cards.get(name, None)
            return card is not None and line in card.lines
        return replace(grouping, movable = movable)

    def _held(self, name):
        """ `[(Layer, Card)]` : the versions of the card `name` in the layers """
        return [(layer, store.state.cards[name]) for layer, store in self.layers if name in store.state.cards]

    def layer(self, name):
        """ `(Layer, CardStore)` of the layer `name` (`ValueError` : not one of the layers of the space) """
        for layer, store in self.layers:
            if layer.name == name: return layer, store
        raise ValueError('Unknown layer {!r} (configured : {})'.format(name, [layer.name for layer, _ in self.layers]))

    ##############################
    #           Index            #
    ##############################

    @property
    def stores(self):
        return [self.own] + [store for _, store in self.layers]

    def claim_missing(self, model, *, limit = None):
        """ The lines to embed of every store (see `CardStore.claim_missing`) """
        lines = []
        for store in self.stores:
            lines.extend(store.claim_missing(model, limit = limit - len(lines) if limit else None))
            if limit and len(lines) >= limit: break
        return lines

    def missing(self, model, cards):
        """ The lines of the cards `cards` (of the view) without a vector in the store holding them """
        names, seen, missing = {card.name for card in cards}, set(), []
        for store in self.stores:
            current = [card for name, card in store.state.cards.items() if name in names]
            for line in store.missing(model, current):
                if line[0] not in seen:
                    seen.add(line[0])
                    missing.append(line)
        return missing

    def add_vectors(self, lines, vectors, model):
        """ Gives the vectors of `lines` to every store (each one keeps the lines it holds) """
        for store in self.stores: store.add_vectors(lines, vectors, model)

    def release_pending(self, lines):
        for store in self.stores: store.release_pending(lines)

    def line_scores(self, queries, cards):
        """ `{card name : [(line index, line, score)]}` : the lines of `cards` (of the view) scored in the index of every
            store (the best score of a line, see `CardStore.line_scores`) """
        result = {}
        for store in self.stores:
            for name, lines in store.line_scores(queries, cards).items():
                scores = result.setdefault(name, {})
                for i, line, score in lines:
                    if i not in scores or score > scores[i][1]: scores[i] = (line, score)
        return {name : [(i, line, score) for i, (line, score) in sorted(lines.items())] for name, lines in result.items()}

    def search(self, queries, *, k, exclude = (), keep = None):
        """ `[(name, score)]` : the `k` cards of the view nearest to `queries` (see `CardStore.search`) """
        exclude = set(exclude)
        cards   = [
            card for card in self.state.cards.values() if card.name not in exclude and (keep is None or keep(card.name))
        ]
        scores  = {name : max(score for _, _, score in lines) for name, lines in self.line_scores(queries, cards).items() if lines}
        return sorted(scores.items(), key = lambda item: (-item[1], item[0]))[: k]

    def link(self, text, *, cards = None):
        """ The names of the cards (of `cards`, default : the view) whose name or alias appears in `text` """
        return self.own.link(text, cards = list(cards) if cards is not None else list(self.state.cards.values()))

    ##############################
    #           Storage          #
    ##############################

    def save(self, *, index = False):
        """ Persists `own` and the layers (their index at a session close) """
        self.own.save(index = index)
        for _, store in self.layers: store.save(index = index)
