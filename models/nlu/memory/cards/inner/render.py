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
    What the agent reads of a family of inner conversations standing in the index by a single entry (the key `index` of
    the family, see `families.py`) — pure code, the texts in French and English (`TEXTS`) :
        - `index_line`  : the entry of the index, its cost constant : the number of cards, the day of the last one
        - `listing`     : `read('{label}')`, one line per root, the most recent first, within a budget
"""

from utils.translation import Translation, get_translation
from ...utils import dates
from ..themes import strip_theme

def _t(fr, en):
    return Translation(fr = fr, en = en)

TEXTS   = {
    'index_line'    : _t(
        "- {label} — {cards}{last}. `read('{label}')` les liste.", "- {label} — {cards}{last}. `read('{label}')` lists them."
    ),
    'cards_one'     : _t('{n} fiche', '{n} card'),
    'cards_many'    : _t('{n} fiches', '{n} cards'),
    'last'          : _t(', la dernière : {date}', ', the last one: {date}'),
    'title'         : _t('{cards}, à lire avec `read` et leur nom :', '{cards}, to read with `read` and their name:'),
    'line'          : _t('- {name} — {text}', '- {name} — {text}'),
    'more'          : _t('- … et {n} autres, plus anciennes', '- … and {n} more, older'),
    'empty'         : _t('Aucune fiche pour le moment.', 'No card for now.')
}

def get_texts(lang = None):
    return {key : get_translation(text, lang or 'en') for key, text in TEXTS.items()}

def index_line(label, roots, texts, *, lang = 'en', tz = None):
    """ The entry `label` of the index for the cards `roots` (`None` : no card) """
    if not roots: return None
    created = [card.created for card in roots if card.created is not None]
    last    = texts['last'].format(date = dates.format_human(max(created), 'day', lang, tz = tz)) if created else ''
    return texts['index_line'].format(label = label, cards = _cards(roots, texts), last = last)

def listing(roots, texts, *, generic = (), count = None, max_tokens = None):
    """ `(text, shown)` : the cards `roots`, the most recent first, within `max_tokens` (`count(text)`, at least one, the
        others counted) — each one with its description, its first line instead of a `generic` one (the description every
        card of the family is created with) ; `shown` : the cards whose first line is rendered """
    if not roots: return texts['empty'], []
    roots = sorted(roots, key = lambda card: (-(card.created or 0.), card.name))
    out   = [texts['title'].format(cards = _cards(roots, texts))]
    used, shown = count(out[0]) if count is not None else 0, []
    for i, card in enumerate(roots):
        text    = (card.description or '').strip()
        first   = bool(card.lines) and (not text or text in generic)
        if first: text = strip_theme(card.lines[0]).strip().lstrip('-*•').strip()
        line    = texts['line'].format(name = card.name, text = text) if text else '- {}'.format(card.name)
        cost    = count(line) if count is not None else 0
        if max_tokens is not None and used + cost > max_tokens and i:
            out.append(texts['more'].format(n = len(roots) - i))
            break
        out.append(line)
        used += cost
        if first: shown.append(card)
    return '\n'.join(out), shown

def _cards(roots, texts):
    return texts['cards_one' if len(roots) == 1 else 'cards_many'].format(n = len(roots))
