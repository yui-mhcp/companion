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
    `WriteScope` : **where a reorganization of the cards writes** (the grouping without LLM, the rethemer, the
    reorganizer) — one method for the lines of a shared layer and for those of a conversation, one scope at a time :

        - a **layer** (`layer_scope`) : its store alone. It sees its own cards and lines only (never those of a
          conversation : a private name would leak into the layer), so a line of the layer moves within its layer, its
          text, its id and its visibility unchanged. What the view of the conversation adds to a card counts against its
          cap (`rest`) ;
        - the **conversation** (`own_scope`) : the merged view (`CardSpace`), where the lines of its own store only move.

    `CardMemoryBase.write_scopes` lists them : the layers first (a conversation that publishes into them only), then the
    conversation. A card is measured as the conversation reads it (`over`) : a layer and a conversation may be within the
    cap of a card, and their union over it.
"""

from dataclasses import dataclass, replace
from typing import Any, Callable

from .themes import normalize, strip_theme

@dataclass
class WriteScope:
    """
        - name  : the name of the layer (`None` : the conversation)
        - store : the `CardStore` written
        - view  : what is read, and what commits (`state`, `commit`, `regroup`) : the store of the layer, or the
                  store of the conversation merged with the layers
        - over  : `() -> {card : tokens}`, the cards over their cap the store holds lines of
        - grouping  : `() -> Grouping`, the grouping of a commit in this scope
    """
    name    : str
    store   : Any
    view    : Any
    over    : Callable
    grouping    : Callable

    def __repr__(self):
        return '<WriteScope {}>'.format(self.name or 'own')

    def version(self, name):
        """ The version of the card `name` in the store written (the identity of a decision) """
        return self.store.state.cards[name].version

    def lines(self, name):
        """ The lines of the card `name` the store holds : the only ones that move """
        card = self.store.state.cards.get(name, None)
        return set(card.lines) if card is not None else set()

    def held(self, operation):
        """ The `theme` operation `operation` on the lines the store holds only (a line gone since is left out) """
        lines = {normalize(strip_theme(line)) for line in self.lines(operation.data['name'])}
        data  = {** operation.data, 'lines' : [item for item in operation.data['lines'] if normalize(item[0]) in lines]}
        return replace(operation, data = data)

def own_scope(store, *, over, grouping):
    """ The scope of the conversation of `store` (a `CardStore`, or a `CardSpace`) """
    def held():
        cards = store.own.state.cards
        return {name : tokens for name, tokens in over().items() if name in cards and cards[name].lines}
    return WriteScope(name = None, store = store.own, view = store, over = held, grouping = grouping)

def layer_scope(space, layer, store, *, over, size, grouping):
    """ The scope of the layer `layer` (its `store`) of the `CardSpace` `space` ; `over(state)` : the cards of a state
        over their cap, `size(card, state)` : the tokens of a card. An `announced` layer, out of the view, is
        measured alone """
    def held():
        if not layer.is_open: return over(store.state)
        cards = store.state.cards
        return {name : tokens for name, tokens in over(space.state).items() if name in cards and cards[name].lines}

    def rules():
        rules, view, state = grouping(), space.state, store.state
        rest = {}
        def cap(card):
            """ The cap of a card of the layer, less what the view adds to it (read once, before the grouping) """
            limit = rules.cap(card)
            if limit is None or not layer.is_open: return limit
            if card.name not in rest:
                merged, alone  = view.cards.get(card.name, None), state.cards.get(card.name, None)
                rest[card.name] = max(0, size(merged, view) - (size(alone, state) if alone is not None else 0)) if merged is not None else 0
            return max(1, limit - rest[card.name])
        return replace(rules, cap = cap)
    return WriteScope(name = layer.name, store = store, view = store, over = held, grouping = rules)
