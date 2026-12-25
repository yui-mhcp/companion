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
    The **merge** of the store of a conversation (`own`) with the shared layers of its agent, and the **split** of a
    card of the merged view back into its part of `own` (pure code, see `space.py`).

    **Merge**, card by card (`merge_card`), the layers in their order :
        - the lines of the layers first (each layer in its order), then those of `own` ; a line of a layer is
          **hidden** by an override of `own` on its id (`hide`, whatever its version : the correction of the
          conversation prevails over a new version of the layer), and **masked** by a line of `own` of the same
          normalized form (`own` prevails) or by an earlier line of a layer ;
        - an `open` layer is in the view ; an `announced` one only for its lines marked `show` by `own` (its other lines
          form the `announced` card, never in the view) ;
        - the metadata : those of `own` when it wrote them (a description, a parent), else those of the first layer in
          the view ; the aliases and the waiting themes united ; the agenda is the agenda of `own` ;
        - the version : the sum of the versions of the card in `own` and in the layers (monotone : a store never deletes
          a card) ; a card in no layer is the card of `own` itself.
    **Split** (`split`) : a card of the merged view changed by an operation (the working copy of a commit) gives back
    the version of its part of `own` — a line already in `own` stays there, a line of a layer still in the view stays
    in its layer, a new line goes to `own` ; a line of a layer in the view that disappeared gets a `hide` override (and
    so do the lines of the layers a line of `own` masked, when it disappears) ; the overrides of ids no layer has
    anymore are forgotten ; the metadata kept in `own` are those differing from the layers'.
"""

from dataclasses import dataclass, field

from ..card import Card, CardState
from ..themes import normalize
from .layer import OPEN

# the modes of an override (`Card.overrides`)
HIDE    = 'hide'
SHOW    = 'show'

def override_key(layer, line_id):
    """ The key of an override : `{layer}:{id}` """
    return '{}:{}'.format(layer, line_id)

def layer_of(key):
    """ The layer of an override key """
    return key.split(':', 1)[0]

def line_of(state, key):
    """ `(card, line)` of the line of id `key` (`{layer}:{id}`) in the state of its layer (`None` : not found) """
    line_id = key.split(':', 1)[1]
    for card in state.cards.values():
        for line, (other, _) in card.ids.items():
            if other == line_id: return card.name, line
    return None

@dataclass
class CardView:
    """
        A card of the merged view and the provenance of its lines :
            - card      : the card in the view (`None` : not in the view)
            - announced : the card of its `announced` lines (`None` : none)
            - shared    : `{line : (key, version)}` of the lines of the layers in the view
            - masked    : `{line of own : [(key, version)]}` : the lines of the layers it masks
            - base      : the first card of a layer in the view (the metadata of reference, `None` : none)
            - layers    : the cards of the layers holding the card, in order
    """
    card    : Card  = None
    announced   : Card  = None
    shared  : dict  = field(default_factory = dict)
    masked  : dict  = field(default_factory = dict)
    base    : Card  = None
    layers  : list  = field(default_factory = list)

    @property
    def layer_aliases(self):
        return {alias for card in self.layers for alias in card.aliases}

    @property
    def layer_themes(self):
        themes = {}
        for card in reversed(self.layers): themes.update(card.themes)
        return themes

@dataclass
class MergedState:
    """ The merged view of a store and its layers : `state` (the view), `announced` (the announced cards), `views`
        (`{name : CardView}` of the cards held by a layer) and `live` (the override keys of the lines of the layers) """
    state   : CardState
    announced   : CardState = field(default_factory = CardState)
    views   : dict  = field(default_factory = dict)
    live    : set   = field(default_factory = set)

def overrides_of(state):
    """ `{key : (mode, version)}` : the overrides of every card of `state` (a key is global : a line keeps its id when
        it moves to another card of its layer) """
    overrides = {}
    for card in state.cards.values():
        for key, (mode, version) in card.overrides.items(): overrides[key] = (mode, version)
    return overrides

def live_keys(layers):
    """ The override keys of the lines of `layers` (`[(Layer, CardState)]`) """
    return {
        override_key(layer.name, line_id) for layer, state in layers for card in state.cards.values()
        for line_id, _ in card.ids.values()
    }

def merge(own, layers):
    """ The `MergedState` of the `CardState` `own` with `layers` (`[(Layer, CardState)]`, in order) — `own` itself when
        no layer holds a card """
    if not any(state.cards for _, state in layers): return MergedState(own)

    overrides = overrides_of(own)
    names     = list(own.cards) + [name for _, state in layers for name in state.cards if name not in own.cards]
    cards, announced, views = {}, {}, {}
    for name in dict.fromkeys(names):
        held = [(layer, state.cards[name]) for layer, state in layers if name in state.cards]
        if not held:
            cards[name] = own.cards[name]
            continue
        view = views[name] = merge_card(name, own.cards.get(name, None), held, overrides)
        if view.card is not None: cards[name] = view.card
        if view.announced is not None: announced[name] = view.announced
    return MergedState(
        CardState(cards = cards, agenda = own.agenda), CardState(cards = announced), views, live_keys(layers)
    )

def merge_card(name, own, held, overrides):
    """ The `CardView` of the card `name` : its version of `own` (`None` : none) merged with its versions of the layers
        `held` (`[(Layer, Card)]`, in order), under `overrides` (see `overrides_of`) """
    own_lines = own.lines if own is not None else []
    own_forms = {}
    for line in own_lines: own_forms.setdefault(normalize(line), line)

    view, seen, visible, hidden = CardView(layers = [card for _, card in held]), set(own_forms), [], []
    contributors = []
    for layer, card in held:
        shown_any = False
        for line in card.lines:
            line_id, version = card.ids.get(line, (None, 0))
            key  = override_key(layer.name, line_id) if line_id is not None else None
            mode = overrides.get(key, (None, None))[0] if key is not None else None
            if mode == HIDE: continue
            form = normalize(line)
            if not (layer.access == OPEN or mode == SHOW):
                hidden.append((form, line))
                continue
            if form in own_forms:
                if key is not None: view.masked.setdefault(own_forms[form], []).append((key, version))
                continue
            if form in seen: continue
            seen.add(form)
            view.shared[line] = (key, version)
            visible.append(line)
            shown_any = True
        if layer.access == OPEN or shown_any: contributors.append(card)

    announced = [line for form, line in hidden if form not in seen]
    if announced:
        first = next(card for layer, card in held if layer.access != OPEN)
        view.announced = Card(
            name = name, kind = first.kind, description = first.description, content = '\n'.join(dict.fromkeys(announced)),
            parent = first.parent, version = sum(card.version for layer, card in held if layer.access != OPEN),
            created = first.created, updated = max(card.updated or 0. for _, card in held), sources = list(first.sources)
        )

    if not contributors:
        view.card = own
        return view

    view.base = base = contributors[0]
    themes = {}
    for card in reversed(contributors): themes.update(card.themes)
    if own is not None: themes.update(own.themes)
    times   = [card.created for card in [own, * contributors] if card is not None and card.created is not None]
    updates = [card.updated for card in [own, * view.layers] if card is not None and card.updated is not None]
    view.card = Card(
        name    = name,
        kind    = own.kind if own is not None else base.kind,
        description = own.description if own is not None and own.description else base.description,
        content = '\n'.join(visible + own_lines),
        aliases = list(dict.fromkeys((own.aliases if own is not None else []) + [a for card in contributors for a in card.aliases])),
        parent  = own.parent if own is not None and own.parent else base.parent,
        themes  = themes,
        person  = own.person if own is not None else None,
        version = (own.version if own is not None else 0) + sum(card.version for card in view.layers),
        created = min(times) if times else None,
        updated = max(updates) if updates else None,
        sources = list(own.sources if own is not None else base.sources)
    )
    return view

def split(view, after, own, *, live, t, source):
    """
        The version of `own` (the card of the conversation, `None` : none) for the card `after` of the merged view
        (changed from the card of `view`, see the module docstring) : `own` itself when its part did not change, `None`
        when it has no part ; `live` : the override keys of the lines of the layers ; `t` / `source` : the time and the
        provenance of the new version
    """
    present   = set(after.lines)
    own_lines = set(own.lines) if own is not None else set()
    lines     = [line for line in after.lines if line in own_lines or line not in view.shared]

    overrides = {key : list(value) for key, value in (own.overrides if own is not None else {}).items() if key in live}
    for line, (key, version) in view.shared.items():
        if key is not None and line not in present: overrides[key] = [HIDE, version]
    for line, masked in view.masked.items():
        if line in present: continue
        for key, version in masked: overrides[key] = [HIDE, version]

    base    = view.base
    fields  = {
        'kind'      : after.kind,
        'description'   : after.description if base is None or after.description != base.description else '',
        'aliases'   : [alias for alias in after.aliases if alias not in view.layer_aliases],
        'parent'    : after.parent if base is None or after.parent != base.parent else None,
        'themes'    : {theme : text for theme, text in after.themes.items() if view.layer_themes.get(theme, None) != text},
        'content'   : '\n'.join(lines),
        'overrides' : overrides,
        'person'    : after.person
    }
    if own is not None:
        if all(getattr(own, key) == value for key, value in fields.items()): return own
        return own.next(t = t, source = source, ** fields)
    if base is not None and not (lines or overrides or fields['description'] or fields['aliases'] or fields['themes'] or fields['person']):
        return None
    return Card.new(t = t, source = source, name = after.name, ** fields)
