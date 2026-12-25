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
    `theme` : the operation of the **rethemer** (`themer/`) — finer themes given to the lines of a card, its content
    otherwise unchanged, and the descriptions of its new themes kept in the card (`Card.themes`, the description of
    the sub-card the grouping may create, see `grouping.group`). Its data : `name` (the card), `lines` (`[[line,
    theme]]` : a line, without its theme, and its new theme, as the model reads the names) and `themes` (`{theme :
    description}`).

    `apply` matches each line on the **current** content of the card by its normalized form (`themes.normalize`) : a
    line changed since the rethemer read the card keeps its theme, a new line too — the operation is **lossless** by
    construction (checked : only the themes of the lines change). The commit then groups the card as usual.

    The tool is never offered to a writing pass (`offered = False`) : the rethemer has its own tool, `theme(name,
    lines, description)` on the references `L1…` of its toolkit (`themer/toolkit.py`) ; this class carries the
    semantics of the operation, committed by the store (`CardStore.commit`).
"""

from utils.translation import Translation
from ..card import CardError
from ..themes import line_theme, normalize, set_theme, strip_theme
from .base import CardTool

THEME   = 'theme'

class Theme(CardTool):
    name    = THEME
    order   = 90
    target  = 'name'
    offered = False
    description = Translation(
        fr = 'Donne des thèmes plus précis aux lignes de la fiche `name`.',
        en = 'Gives finer themes to the lines of the card `name`.'
    )
    messages    = {
        'not_offered'   : Translation(fr = "`theme` n'est pas un outil de cette passe", en = '`theme` is not a tool of this pass'),
        'unknown_card'  : Translation(fr = "la fiche {name!r} n'existe pas", en = 'the card {name!r} does not exist'),
        'lossy'         : Translation(
            fr = 'la fiche {name!r} perdrait des lignes : seuls les thèmes changent',
            en = 'the card {name!r} would lose lines: only the themes change'
        )
    }

    def call(self, name: str, lines: list, description: str = None):
        raise self.error('not_offered')

    @staticmethod
    def apply(state, op, *, t, source, base = None, ids = None):
        data = op.data
        card = state.cards.get(data['name'], None)
        if card is None and base is not None: card = base.cards.get(data['name'], None)
        if card is None: raise CardError('unknown_card', Theme.messages['unknown_card'].format(name = data['name']))

        themes = {normalize(line) : theme for line, theme in data.get('lines', None) or [] if theme}
        lines  = [set_theme(line, '#' + themes[normalize(line)]) if normalize(line) in themes else line for line in card.lines]
        if [normalize(strip_theme(line)) for line in lines] != [normalize(strip_theme(line)) for line in card.lines]:
            raise CardError('lossy', Theme.messages['lossy'].format(name = data['name']))

        present = {line_theme(line) for line in lines}
        waiting = {
            ** card.themes,
            ** {theme : text.strip() for theme, text in (data.get('themes', None) or {}).items() if text and '#' + theme in present}
        }
        card = card.next(t = t, source = source, content = '\n'.join(lines), themes = waiting)
        state.cards[card.name] = card
        return card, None
