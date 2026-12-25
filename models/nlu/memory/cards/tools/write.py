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
    `write(name, description, content, *, kind, aliases, evidence, reason)` : creates a card, or
    replaces it as a whole — only a card shown to the writer (or written by its program) : another
    existing card is an `unseen_write` ; at the commit, a card that changed since it was shown is a
    `stale_write` (`check_stale`). The themes of its lines are canonical (`CardToolkit.canonical_text`),
    and a card written in the namespace of a pinned one (`totoro-musique`) or of the family owned by the pass
    (`CardToolkit.root`) joins its family (`parent`). A card out of the scope of the pass is `owned`.
"""

import re

from utils.translation import Translation
from ..card import Card, CardError
from .base import CardTool

WRITE   = 'write'

# the name of a card : a slug, of at most `MAX_NAME_LENGTH` characters for a root (the default `name_length` of a
# toolkit), its own part of at most `SLUG_LENGTH` characters for a child (its name without the name of its parent,
# the default `slug_length` of a toolkit : the name of a card grows with its depth)
_SLUG_RE    = re.compile(r'^[a-z0-9]+(?:-[a-z0-9]+)*$')
MAX_NAME_LENGTH = 40
SLUG_LENGTH     = 24

# a week written twice (« la semaine du semaine du 2026-09-21 ») : `before` / `after` give a week with
# its label, their docstring asks for the preposition « la » / "the" before it
_WEEK_DOUBLED   = re.compile(r'\b(semaine du|week of)\s+\1\b', re.I)

class Write(CardTool):
    name    = WRITE
    order   = 10
    target  = 'name'
    description = Translation(
        fr = "Crée une nouvelle fiche `name`. `content` : des puces markdown, une information par ligne.\nSur une fiche existante, la remplace entièrement : seulement si son contenu t'est montré, et préfère `edit` pour la modifier.",
        en = "Creates a new card `name`. `content`: markdown bullets, one piece of information per line.\nOn an existing card, replaces it entirely: only if its content is shown to you, and prefer `edit` to modify it."
    )
    messages    = {
        'created'       : Translation(fr = '{name} : fiche créée', en = '{name}: card created'),
        'bad_name'      : Translation(
            fr = "nom de fiche invalide {name!r} : un nom n'a que des lettres minuscules sans accent, des chiffres et des tirets, en {max} caractères au plus ({length} ici)",
            en = 'invalid card name {name!r}: a name has only lowercase letters without accents, digits and hyphens, in {max} characters at most ({length} here)'
        ),
        'bad_slug'      : Translation(
            fr = "nom de fiche trop long {name!r} : sous la fiche `{parent}`, la fin du nom (`{slug}`) a {max} caractères au plus ({length} ici)",
            en = 'card name too long {name!r}: under the card `{parent}`, the end of the name (`{slug}`) has {max} characters at most ({length} here)'
        ),
        'replaced'      : Translation(fr = '{name} : fiche remplacée', en = '{name}: card replaced'),
        'unseen_write'  : Translation(
            fr = "la fiche {name!r} existe déjà et ne t'est pas montrée : complète-la avec `edit(..., old=None, ...)`",
            en = 'the card {name!r} already exists and is not shown to you: complete it with `edit(..., old=None, ...)`'
        ),
        'stale_write'   : Translation(
            fr = "la fiche {name!r} a changé depuis qu'elle t'a été montrée",
            en = 'the card {name!r} has changed since it was shown to you'
        )
    }

    def call(self, name: str, description: str, content: str, *, kind: str = 'topic', aliases: list = None,
             evidence: list, reason: str = None):
        toolkit = self.toolkit
        target  = toolkit.resolve(name)
        with self.operation(target) as op:
            if not isinstance(name, str) or not _SLUG_RE.match(name):
                raise self.error('bad_name', name = name, max = toolkit.name_length, length = len(str(name)))
            toolkit.check_owned(target)
            parent = toolkit.parent(target)
            self.check_length(name, parent)
            toolkit.check_special(target, op, evidence)
            replaced = target in toolkit.state.cards
            if replaced and not toolkit.is_whole(target):
                raise self.error('unseen_write', name = name)
            op.data = {
                'name' : target, 'description' : description, 'content' : toolkit.canonical_text(content, target),
                'kind' : kind, 'aliases' : list(aliases or []), 'parent' : parent
            }

        toolkit.apply(op)
        toolkit.created.add(target)
        self.log('replaced' if replaced else 'created', name = name)

    def check_length(self, name, parent):
        """ The length of the name `name` written by the model : its slug under its `parent` (a name of the store),
            the whole name for a root """
        toolkit = self.toolkit
        if parent is None:
            if len(name) > toolkit.name_length:
                raise self.error('bad_name', name = name, max = toolkit.name_length, length = len(name))
            return
        prefix = toolkit.prompts.display(parent) + '-'
        slug   = name[len(prefix) :] if name.startswith(prefix) else name
        if len(slug) > toolkit.slug_length:
            raise self.error(
                'bad_slug', name = name, parent = toolkit.prompts.display(parent), slug = slug, max = toolkit.slug_length,
                length = len(slug)
            )

    @staticmethod
    def apply(state, op, *, t, source, base = None, ids = None):
        data   = op.data
        fields = {
            'name'      : data['name'],
            'kind'      : data['kind'] or 'topic',
            'description'   : (data['description'] or '').strip(),
            'content'   : (data['content'] or '').strip(),
            'aliases'   : list(data['aliases'] or []),
            'parent'    : data.get('parent', None)
        }
        previous = state.cards.get(data['name'], None)
        card = previous.next(t = t, source = source, ** fields) if previous is not None else Card.new(t = t, source = source, ** fields)
        state.cards[card.name] = card
        return card, None

    @classmethod
    def check_stale(cls, op, current, shown):
        """ At the commit : a `write` on a card that changed since the writer was shown it (`shown` :
            `{name : version}` ; another conversation committed a version, or created it) is a
            `stale_write` """
        name = op.data['name']
        if name in current.cards and shown.get(name, None) != current.cards[name].version:
            raise CardError('stale_write', cls.messages['stale_write'].format(name = name))

def single_week(text):
    """ `text` with a week written twice written once """
    return _WEEK_DOUBLED.sub(r'\1', text) if isinstance(text, str) else text
