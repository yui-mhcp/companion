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
    The special cards : every `SpecialCard` subclass
    with a `name` defined in a module of this package (not starting with `_`) is registered here, in
    the order of the pinned cards (`PINNED_ORDER`), then by name.
        - `agent`   : the identity of the agent — pinned, created empty at its first need, protected (a
                      turn of the agent in evidence + a `reason`) ; the model reads and writes it under
                      the slug of the agent's name
                      (`agent_card_name` : « Totoro » -> `totoro`), the store keeps it under `agent`
        - `user`    : the profile of the user — pinned, created empty at its first need ; in a room (a conversation
                      of kind `group`), the card of the room, read and written under `room_card_name` (`salon`)
        - `agenda`  : the dated events to come — structured entries, its own tools (`plan`, ...)
        - `documents` : the documents of the agent — a reserved name (the listing is rendered by the code)
    The policy of a special card covers its **family** (`family_root`) : its descendants (`totoro-tenues`,
    `user-musique`, `user-musique-piano`, see `store/grouping.py`) are checked by the policy of their root.
"""

from utils.generic_utils import import_submodules
from utils.translation import Translation, get_translation

from .base import SpecialCard
from ..card import AGENT, USER
from ..themes import slugify

# the order of the pinned cards (shown first to the writer)
PINNED_ORDER    = (AGENT, USER)

# the displayed name of the `user` card in a room : the card of the room (see `room_card_name`)
ROOM_CARD   = Translation(fr = 'salon', en = 'room')

_special    = {}

for _module in import_submodules(__package__, filter_fn = lambda name: name.endswith('.py')):
    for _value in vars(_module).values():
        if not (isinstance(_value, type) and issubclass(_value, SpecialCard) and _value.name): continue
        if _value.name not in _special:
            _special[_value.name] = _value()
        elif type(_special[_value.name]) is not _value:
            raise ValueError('Two special cards are named `{}`'.format(_value.name))

def _rank(name):
    return (PINNED_ORDER.index(name) if name in PINNED_ORDER else len(PINNED_ORDER), name)

_special = {name : _special[name] for name in sorted(_special, key = _rank)}

def get_special(name):
    """ The `SpecialCard` of the reserved name `name` (`None` for a regular card) """
    return _special.get(name, None) if isinstance(name, str) else None

def special_cards():
    return list(_special.values())

def pinned_names():
    """ The names of the pinned cards, in order (`agent`, `user`) """
    return [card.name for card in _special.values() if card.pinned]

def readable_cards(state):
    """ The cards of the index : neither pinned nor special, in state order """
    return [card for card in state.cards.values() if card.name not in _special]

def agent_card_name(agent = None):
    """ The name of the identity card as the model reads and writes it : the slug of the name of the
        agent (« Totoro » -> `totoro`), `agent` when there is none (or when its slug is not a free name) """
    if not agent: return AGENT
    slug = slugify(agent)
    return slug if slug and (slug == AGENT or slug not in _special) else AGENT

def display_names(agent = None, user = None):
    """ `{name in the store : displayed name}` of the pinned cards for the agent : the identity card under
        the slug of the agent's name (`agent_card_name`), `user` under the name of the user (if known) — in a room,
        the name of the card of the room (`room_card_name`) """
    names = {AGENT : agent_card_name(agent)}
    if user: names[USER] = user
    return names

def room_card_name(lang = None):
    """ The name of the `user` card in a room (a conversation of kind `group`) as the writer and the agent read it :
        the card of the room (`salon`, `room`) """
    return get_translation(ROOM_CARD, lang if lang in ROOM_CARD.langs else 'fr')

def family_root(name, state, agent_card = AGENT, user_card = USER):
    """ The name (of the store) of the root of the family of the card `name` : the root of an existing
        card (`CardState.root_of`), else the root of the parent it would have (`parent_for`) — `user-piano` ->
        `user`, `totoro-tenues` -> `agent` (`agent_card` / `user_card` : the displayed names of the identity card and
        of the `user` card) —, else `name` """
    if name in state.cards: return state.root_of(name)
    parent = parent_for(name, state, agent_card, user_card)
    return state.root_of(parent) if parent is not None else name

def parent_for(name, state, agent_card = AGENT, user_card = USER):
    """ The direct parent (a name of the store) of a new card `name` : the existing card with the longest name of
        which `name` is in the namespace (`{parent}-…`, the identity card under its displayed name `agent_card`, the
        `user` card under `user_card`), a special card only when pinned — `user-projet-tenues` -> `user-projet` when it
        exists, else `user` —, else a pinned card whose namespace it is in (created at its first need), else `None`
        (a root) """
    shown = {AGENT : agent_card, USER : user_card}
    best, size = None, 0
    for other in state.cards:
        if other == name: continue
        special = get_special(other)
        if special is not None and not special.pinned: continue
        prefix = shown.get(other, other) + '-'
        if name.startswith(prefix) and len(prefix) > size: best, size = other, len(prefix)
    if best is not None: return best
    for pinned in pinned_names():
        if name.startswith(shown.get(pinned, pinned) + '-'): return pinned
    return None
