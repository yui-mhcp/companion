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
    `CardFamily` : a family of cards **owned** by a writing pass of the `cards` memory — its root and the
    sub-cards of its namespace (`{root}-…` : grouped by the themes of the root, or created by the pass).
    Declared by the configuration of the memory (never by the scanned registry of `special/` : a module state
    would leak from an agent to another), it is the policy of a namespace for both faces of the memory :
        - the writers : the pass owning it writes **only** in it, the other passes neither see it nor write
          in it (see `scope.py`, `CardScope`) ;
        - the agent reads it like any other card (index, prefetch, `read`) : a family is neither pinned nor
          special ; `name_bonus` is the bonus of its cards in the prefetch.
    Its root is created at the first need of its pass (empty, `version = 0`, like `user`), its description
    being a template (`{user}` / `{agent}`).

    A family of **several roots** (`roots`) is a namespace of roots instead : every card `{name}-…` without a parent
    is a root of its own (e.g. `doc` : the root `doc-<slug>` of each document and its sub-cards `doc-<slug>-…`). The
    family is then never a card itself : a pass writes in one of its roots at a time (`root_family`), the `cap`
    being the cap of each root.

    Configuration (`CardFamily.build`) : `{name, kind, description, cap, name_bonus, roots}` —
        - name  : the root (a slug, not a special name)
        - kind  : the kind of the root
        - description   : the template of its index entry (a `str`, `{lang : text}` or a `Translation`),
          overridden by the `family_description` of the template of the pass
        - cap   : the cap of the root in tokens (the grouping of its themes, see `store/grouping.py`) ; `None` :
          the `card_max_tokens` of the memory
        - name_bonus    : the bonus of the prefetch for a card of the family named in the query window ;
          `None` : the reader's, `0` : the family is never linked by its name (neither by the prefetch
          nor by the selection of its pass) — e.g. a root named by a common word
        - roots : a namespace of roots (see above)
    The families of a memory are disjoint (`check_families`) : a card belongs to one family at most.
"""

import re

from dataclasses import dataclass
from typing import Any

from utils.translation import Translation, get_translation
from .card import Card
from .special import get_special

_SLUG_RE    = re.compile(r'^[a-z0-9]+(?:-[a-z0-9]+)*$')

@dataclass(frozen = True)
class CardFamily:
    name    : str
    kind    : str   = 'topic'
    description : Any   = None
    cap     : int   = None
    name_bonus  : float = None
    roots   : bool  = False

    def __post_init__(self):
        if not isinstance(self.name, str) or not _SLUG_RE.match(self.name):
            raise ValueError('The root of a family must be a slug, got {!r}'.format(self.name))
        if get_special(self.name) is not None:
            raise ValueError('The root of a family cannot be a special card : {!r}'.format(self.name))

    @property
    def linked(self):
        """ Whether a card of the family may be linked by its name (`name_bonus` not `0`) """
        return self.name_bonus is None or bool(self.name_bonus)

    def __repr__(self):
        return '<CardFamily {}>'.format(self.name)

    def contains(self, name):
        """ Whether the card `name` (of the store) is in the family : its root, or a card of its namespace """
        return isinstance(name, str) and (name == self.name or name.startswith(self.name + '-'))

    def is_root(self, card):
        """ Whether `card` (of the store) is a root of the family : the family itself, or a card of its namespace
            without parent for a family of several roots """
        if self.roots: return card.parent is None and self.contains(card.name) and card.name != self.name
        return card.name == self.name

    def root_family(self, root, *, kind = None, description = None):
        """ The family of the root `root` of a family of several roots (`doc-<slug>` of `doc`) : its own root, the
            `kind`, `cap` and `name_bonus` of the namespace """
        if not self.roots or not self.contains(root) or root == self.name:
            raise ValueError('{!r} is not a root of the family {!r}'.format(root, self.name))
        return CardFamily(
            name = root, kind = kind or self.kind, description = description if description is not None else self.description,
            cap = self.cap, name_bonus = self.name_bonus
        )

    def root_card(self, *, user = None, agent = None, lang = 'en', description = None):
        """ The root created at the first need (empty, `version = 0`) : its description is `description`
            (the template's), else the family's, formatted with `user` / `agent` """
        text = description if description is not None else self.description
        text = get_translation(text, lang) if text is not None else self.name
        return Card(name = self.name, kind = self.kind, description = text.format(user = user, agent = agent))

    def get_config(self):
        description = self.description.to_dict() if isinstance(self.description, Translation) else self.description
        return {
            'name' : self.name, 'kind' : self.kind, 'description' : description, 'cap' : self.cap,
            'name_bonus' : self.name_bonus, ** ({'roots' : True} if self.roots else {})
        }

    @classmethod
    def build(cls, config):
        """ The `CardFamily` of `config` (a `CardFamily`, its root name, or its `dict`) """
        if isinstance(config, cls): return config
        if isinstance(config, str): return cls(name = config)
        if not isinstance(config, dict) or 'name' not in config:
            raise ValueError('A family is `{{name, kind, description, cap, name_bonus, roots}}`, got {!r}'.format(config))
        return cls(** config)

def family_of(name, families):
    """ The family of `families` the card `name` belongs to (`None` : none) """
    for family in families:
        if family.contains(name): return family
    return None

def check_families(families):
    """ Raises a `ValueError` unless `families` (`CardFamily`s) are disjoint : distinct roots, none in the
        namespace of another one (`nous` and `nous-x` : the cards `nous-x-…` would belong to both) """
    families = list(families)
    for i, family in enumerate(families):
        for other in families[i + 1 :]:
            if family.contains(other.name) or other.contains(family.name):
                raise ValueError('The families {!r} and {!r} overlap'.format(family.name, other.name))
