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
    `CardScope` : what a writing pass of the `cards` memory sees and writes in the store — the single source
    of this rule, for the writer (its snapshot, the cards it shows, lists, links and searches), its toolkit
    (the `owned` rejections) and the commit of the store (checked again there : a decision committed again
    after a change of the configuration) :
        - the **main** scope (`family = None`) : every card out of the `hidden` families (those owned by the
          other passes) — the special cards and the agenda included ;
        - the scope of a pass owning a `family` (`family.py`) : the root and the namespace of its family
          only (never the agenda). The other visible cards stay in its snapshot (an `edit` on one of them is
          `owned`, not `unknown_card`), but are never shown, listed, linked nor searched.
    The hidden families are removed from the snapshot of the pass : its prompt is the one it would have on a
    store without them.

    Its parts, for a state of the store :
        anchors     the cards always shown : the pinned ones (main), the root of the family
        index_cards the cards of its index : the cards it may write, the pinned ones excepted, down to the
                    children of a root (the deeper cards are named by the pointers of their parent)
        selectable  the cards it may show besides its anchors (linked by name, or nearest by embedding) :
                    the cards it may write at any depth, neither pinned, anchors nor special
        linkable    the selectable cards linked by their name in a unit (none for a family never linked)
"""

from dataclasses import dataclass

from utils.translation import Translation, get_translation
from .card import AGENT, USER, CardError
from .family import CardFamily, family_of
from .special import family_root, get_special, parent_for, pinned_names, special_cards

# the rejection of an operation out of the scope of its pass
OWNED   = 'owned'

MESSAGES    = {
    # a pass writing in a family it does not own
    'foreign'   : Translation(
        fr = 'la fiche `{name}` est tenue par un autre module : ne l\'écris pas',
        en = 'the card `{name}` is held by another module: do not write it'
    ),
    # a pass writing out of the family it owns
    'outside'   : Translation(
        fr = "la fiche `{name}` n'est pas à toi : ce module n'écrit que dans les fiches `{root}` (la racine et ses fiches `{root}-…`)",
        en = 'the card `{name}` is not yours: this module only writes in the `{root}` cards (the root and its `{root}-…` cards)'
    )
}

@dataclass(frozen = True)
class CardScope:
    """
        Arguments :
            - family    : the `CardFamily` owned by the pass, `None` for the main pass (every card out of the
                          `hidden` families)
            - hidden    : the `CardFamily`s owned by the other passes (never seen nor written)
    """
    family  : CardFamily    = None
    hidden  : tuple         = ()

    def __post_init__(self):
        object.__setattr__(self, 'hidden', tuple(self.hidden or ()))

    @property
    def is_main(self):
        return self.family is None

    def __repr__(self):
        return '<CardScope family={} hidden={}>'.format(
            self.family.name if self.family is not None else None, [family.name for family in self.hidden]
        )

    ##############################
    #       Visible / owned      #
    ##############################

    def visible(self, name):
        """ Whether the card `name` (of the store) is in the snapshot of the pass (in no hidden family) """
        return family_of(name, self.hidden) is None

    def writable(self, name):
        """ Whether the pass may write the card `name` (of the store ; `agenda` : the agenda) """
        if self.family is not None: return self.family.contains(name)
        return self.visible(name)

    def error(self, name, *, display = str, lang = 'en'):
        """ The `CardError` `owned` of a write of the card `name` (of the store) out of the scope, `None` when
            allowed ; `display` : the name of a card as the model reads it """
        if self.writable(name): return None
        if self.family is not None:
            message = MESSAGES['outside'].format(name = display(name), root = display(self.family.name))
        else:
            message = MESSAGES['foreign'].format(name = display(name))
        return CardError(OWNED, get_translation(message, lang))

    def check(self, name, *, display = str, lang = 'en'):
        """ Raises the `CardError` `owned` of a write of the card `name` out of the scope (see `error`) """
        error = self.error(name, display = display, lang = lang)
        if error is not None: raise error

    def parent(self, name, state, agent_card = AGENT, user_card = USER):
        """ The direct parent of the card `name` (of the store) : its own for an existing card, else
            `special.parent_for` — within the owned family, a card of the family (its root at least) """
        card = state.cards.get(name, None)
        if card is not None: return card.parent
        parent = parent_for(name, state, agent_card, user_card)
        if self.family is not None and self.family.contains(name) and name != self.family.name:
            if parent is None or not self.family.contains(parent): parent = self.family.name
        return parent

    def root(self, name, state, agent_card = AGENT, user_card = USER):
        """ The root of the family of the card `name` (of the store) : the root of the owned family for a card
            of its namespace, else `special.family_root` (`agent_card` / `user_card` : the displayed names of the
            identity card and of the `user` card) """
        if self.family is not None and self.family.contains(name): return self.family.name
        return family_root(name, state, agent_card, user_card)

    ##############################
    #         Its cards          #
    ##############################

    def anchors(self, state):
        """ The names of the cards of `state` always shown to the pass : the root of its family, else the pinned
            cards (in their order) """
        if self.family is not None: return [self.family.name] if self.family.name in state.cards else []
        return [name for name in pinned_names() if name in state.cards]

    def writable_cards(self, state):
        """ The cards of `state` the pass may write, the pinned ones excepted """
        pinned = set(pinned_names())
        return [card for card in state.cards.values() if card.name not in pinned and self.writable(card.name)]

    def index_cards(self, state):
        """ The cards of `state` listed in the index of the pass : those it may write, the pinned ones excepted, the
            roots and their children """
        return [card for card in self.writable_cards(state) if state.depth(card.name) <= 1]

    def selectable(self, state):
        """ The cards of `state` the pass may show besides its anchors : the cards it may write, neither anchors
            nor special """
        anchors = set(self.anchors(state))
        return [card for card in self.writable_cards(state) if card.name not in anchors and get_special(card.name) is None]

    def linkable(self, state):
        """ The selectable cards of `state` linked by their name in a unit (none for a family never linked) """
        if self.family is not None and not self.family.linked: return []
        return self.selectable(state)

    def snapshot(self, store, user_name, prompts):
        """ The state the pass works on : a snapshot of `store` without the hidden families, the special cards
            created at their first need added (e.g. an empty `user`, `version = 0`), then the root of the owned
            family (empty, its description the template's `family_description`, else the family's) """
        state = store.state.copy()
        if self.hidden:
            for name in [name for name in state.cards if not self.visible(name)]: del state.cards[name]
        for special in special_cards():
            if special.name in state.cards: continue
            default = special.default(user_name, prompts)
            if default is not None: state.cards[default.name] = default
        if self.family is not None and self.family.name not in state.cards:
            state.cards[self.family.name] = self.family.root_card(
                user = user_name, agent = prompts.agent, lang = prompts.lang, description = prompts.family_description
            )
        return state

    ##############################
    #           Prompts          #
    ##############################

    def variables(self, prompts):
        """ The variables of the prompts of the pass : `writer_family` (the displayed name of its root) """
        return {'writer_family' : prompts.display(self.family.name)} if self.family is not None else {}

    def describe(self):
        """ What defines the scope for the model (json-able, the `prompt_version`) : `{}` for the main pass """
        if self.family is None: return {}
        return {'family' : [self.family.name, self.family.kind], 'messages' : {k : v.to_dict() for k, v in MESSAGES.items()}}

    @classmethod
    def of(cls, families, name = None):
        """ The scope of the pass `name` among the passes owning `families` (`{pass : CardFamily}`, `None` : the
            main pass) : its family, the families of the other passes hidden """
        family = families.get(name, None) if name is not None else None
        return cls(family = family, hidden = [other for other in families.values() if other is not family])
