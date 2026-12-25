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
    The members of a room and their cards of a person (pure code, no LLM). In a room (a conversation of kind `group`),
    the writer of a unit is told the card of each member who writes in it (`participants`), and the commit of its
    main pass **binds** these cards to their members (`bind`, journaled as `BIND`) : a card bound to a member
    (`Card.person` = their stable key, `user_id` else name, see `utils.units.message_speaker`) stays theirs whatever
    their name, a new name of theirs being added to its aliases.

    The card of a member (`card_for`) : the card bound to them, else an unbound card of a person named by the slug of
    their name or carrying their name as an alias, else a **new name** — the slug of their name, followed by a number
    when it is taken or reserved (`lea2` : never `lea-2`, which would be a card of the namespace of `lea`).

    A bound card is the member's : the review warns of a line added to it without a message of this member in evidence
    nor an attribution (`review.check_round`, `hearsay`).
"""

from dataclasses import dataclass

from .card import AGENT, USER
from .special import get_special
from .themes import normalize, slugify

# the operation of the journal binding a card to a member
BIND    = 'bind'

# the kinds of a card of a person (bound when it is the card of a member, see `card_for`)
PERSON_KINDS    = ('person', 'personne')

# the slug of a member whose name has none (e.g. only emojis)
_FALLBACK   = 'membre'

@dataclass(frozen = True)
class Participant:
    """ A member who writes in a unit : `key` (their stable key), `name` (their name in the unit), `card` (the name of
        their card of a person, `card_for`) and whether it `exists` """
    key     : str
    name    : str
    card    : str
    exists  : bool  = True

    def to_record(self):
        return [self.key, self.name, self.card]

def bound_card(state, key):
    """ The name of the card of `state` bound to the member `key` (`None` : none) """
    if key is None: return None
    return next((card.name for card in state.cards.values() if card.person == key), None)

def card_for(state, key, name, *, reserved = (), taken = ()):
    """ The name of the card of the member `key` named `name` in `state` (see the module docstring) ; `reserved` : the
        names a new card may not take (e.g. the displayed names of the special cards), `taken` : the new names already
        given to other members of the unit """
    bound = bound_card(state, key)
    if bound is not None: return bound

    base = slugify(name or '') or slugify(key or '') or _FALLBACK
    form = normalize(name or '')
    for card in state.cards.values():
        if card.person is not None or str(card.kind).lower() not in PERSON_KINDS: continue
        if card.name == base or (form and form in (normalize(alias) for alias in card.aliases)): return card.name

    blocked = set(reserved) | set(taken)
    candidate, n = base, 1
    while candidate in state.cards or candidate in blocked or get_special(candidate) is not None:
        n += 1
        candidate = '{}{}'.format(base, n)
    return candidate

def participants(unit, state, *, reserved = ()):
    """ The `Participant`s of `unit` (`Unit.speakers`) in `state`, in the order of their first message """
    result, taken = [], []
    for key, name in unit.speakers():
        card = card_for(state, key, name, reserved = reserved, taken = taken)
        if card not in state.cards: taken.append(card)
        result.append(Participant(key = key, name = name, card = card, exists = card in state.cards))
    return result

def bind(state, people, *, t, source):
    """
        The cards of `state` bound by the commit of a unit whose members are `people` (`[(key, name, card)]`, see
        `Participant.to_record`) : `[card]`, their new versions (not placed in `state`). The card of a member is bound
        to them when it exists, is a card of a person and is bound to nobody (their name added to its aliases when
        it is not its name) ; a card already bound to them gets their new name as an alias. A card bound to another
        member is never touched
    """
    changed = []
    for key, name, card_name in people or ():
        card = state.cards.get(card_name, None)
        if card is None or card.name in (AGENT, USER) or get_special(card.name) is not None: continue
        if card.person is not None and card.person != key: continue
        if card.person is None and str(card.kind).lower() not in PERSON_KINDS: continue

        aliases = list(card.aliases)
        if name and normalize(name) != normalize(card.name.replace('-', ' ')) and normalize(name) not in (normalize(a) for a in aliases):
            aliases.append(name)
        if card.person == key and aliases == card.aliases: continue
        changed.append(card.next(t = t, source = source, person = key, aliases = aliases))
    return changed
