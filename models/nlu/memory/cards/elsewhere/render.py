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
    What the agent reads of the cards of the other conversations — pure code, the texts in French and English (`TEXTS`,
    resolved for a language by `get_texts`) :
        - `index_entry` : the group of the index of its memory (`[ailleurs]`, one line per borrowed root : `- revisions:nous —
          salon avec Nausicaä : …`)
        - `read_source` : `read('revisions:nous')` — a card of the family of a borrowed root, under its prefixed name, its
          pointers to its children prefixed too, after a header telling where it comes from
    A source is a `dict` : `prefix`, `kind`, `handle`, `description`, `names`, `more`, `roots` (see `face.py`).
"""

import re

from dataclasses import replace

from utils.translation import Translation, get_translation
from ..reader import render as reader_render
from ..compact import NONE, compact_pointers
from ..store.views import card_view, pointer_lines
from ..store.grouping import pointer_targets
from ..themes import normalize

# the separator of the prefix of a conversation and the name of one of its cards (`revisions:nous`)
SEPARATOR   = ':'

def _t(fr, en):
    return Translation(fr = fr, en = en)

TEXTS   = {
    'group'     : _t('ailleurs', 'elsewhere'),
    'intro'     : _t(
        "Des fiches d'autres conversations dont les personnes d'ici font aussi partie, en lecture seule. Lis-les avec `read` et leur nom complet, préfixe compris.",
        'Cards of other conversations the people here are also part of, read only. Read them with `read` and their whole name, prefix included.'
    ),
    'line'      : _t('- {name} — {source} : {description}', '- {name} — {source}: {description}'),
    'room'      : _t('salon', 'room'),
    'dm'        : _t('conversation', 'conversation'),
    'handle'    : _t(' #{handle}', ' #{handle}'),
    'with'      : _t(' avec {names}', ' with {names}'),
    'more_one'  : _t(' et {n} autre', ' and {n} other'),
    'more_many' : _t(' et {n} autres', ' and {n} others'),
    'described' : _t(' ({description})', ' ({description})'),
    'header'    : _t(
        "Fiche d'une autre conversation ({source}), en lecture seule :",
        'A card of another conversation ({source}), read only:'
    ),
    'unknown'   : _t(
        'Aucune fiche {name!r} dans cette conversation. Ses fiches lisibles : {names}.',
        'No card {name!r} in this conversation. Its readable cards: {names}.'
    )
}

def get_texts(lang = None):
    """ The texts in `lang` (English when unknown), `{key : text}` """
    lang = lang if lang in ('fr', 'en') else 'en'
    return {key : get_translation(text, lang) for key, text in TEXTS.items()}

def prefixed(source, name):
    """ The name of the card `name` of `source` for the agent : `{prefix}:{name}` """
    return '{}{}{}'.format(source['prefix'], SEPARATOR, name)

def source_text(source, texts, *, handle = True):
    """ Where a source is : `salon #revisions avec Nausicaä et 2 autres (aide aux révisions)` (`handle = False` : without its
        handle, e.g. after its prefix) """
    text = texts['room' if source.get('kind', None) == 'group' else 'dm']
    if handle and source.get('handle', None): text += texts['handle'].format(handle = source['handle'])
    if source.get('names', None):
        text += texts['with'].format(names = ', '.join(source['names']))
        if source.get('more', 0):
            text += texts['more_one' if source['more'] == 1 else 'more_many'].format(n = source['more'])
    if source.get('description', None):
        text += texts['described'].format(description = source['description'].strip())
    return text

def index_entry(sources, texts):
    """ The text of the group of the index (`None` : no borrowed root) — `sources` : `[(source, state)]` """
    lines = [
        texts['line'].format(
            name = prefixed(source, root), source = source_text(source, texts, handle = False),
            description = state.cards[root].description or ''
        ).rstrip(' :')
        for source, state in sources for root in source['roots'] if root in state.cards
    ]
    return '\n'.join([texts['intro']] + lines) if lines else None

def readable_names(state, roots):
    """ The names of the cards of `state` borrowed through `roots` : each root, then its descendants """
    names = []
    for root in roots:
        if root not in state.cards: continue
        names.extend([root] + [card.name for card in state.family(root)])
    return list(dict.fromkeys(names))

def resolve(state, roots, name):
    """ The card named `name` among the borrowed cards of `state` : its exact name, else its normalized form or an alias
        (`None` : none) """
    names = readable_names(state, roots)
    if name in names: return state.cards[name]
    key = normalize(name.replace('-', ' '))
    for card_name in names:
        card = state.cards[card_name]
        if normalize(card_name.replace('-', ' ')) == key or any(normalize(alias) == key for alias in card.aliases):
            return card
    return None

def with_prefixed_pointers(card, state, source, lines = None):
    """ A copy of `card` (with the `lines` rendered at the indices of its own, default : its own) whose
        pointers name the cards of its tree with the prefix of `source` (a `read` of one of them
        never reaches a card of the conversation of the agent) """
    pointers = set(pointer_lines(card, state))
    lines    = list(lines if lines is not None else card.lines)
    if not pointers: return card
    children = sorted(pointer_targets(card.name, state), key = len, reverse = True)
    pattern  = re.compile(r'(?<![\w{sep}-])({names})(?![\w-])'.format(
        sep = re.escape(SEPARATOR), names = '|'.join(re.escape(name) for name in children)
    ))
    lines = [
        pattern.sub(lambda match: prefixed(source, match.group(1)), line) if i in pointers else line
        for i, line in enumerate(lines)
    ]
    return card.copy(content = '\n'.join(lines))

def read_source(state, source, name, texts, reader_texts, *, budget = None, count = None, recent = None, lang = 'en', tz = None,
                compact = NONE):
    """
        `read('{prefix}:{name}')` : `(card, text)` — `card` the card read (`None` : none of the borrowed cards, the text
        then names them). A card longer than `budget` tokens (`count` : `text -> int`) is read by its view (its head and
        tail, its pointers kept). `compact` : the mode of its pointers (`compact.py`)
    """
    card = resolve(state, source['roots'], name)
    if card is None:
        names = ', '.join(prefixed(source, card_name) for card_name in readable_names(state, source['roots']))
        return None, texts['unknown'].format(name = prefixed(source, name), names = names)

    pointers = compact_pointers(card, state, lang, mode = compact)
    shown  = with_prefixed_pointers(card, state, source, pointers.lines if pointers is not None else None)
    if pointers is not None: pointers = replace(pointers, lines = tuple(shown.lines))
    lines  = pointers.rendered if pointers is not None else shown.lines
    title  = prefixed(source, card.name)
    header = texts['header'].format(source = source_text(source, texts))
    if budget is not None and count is not None and count('\n'.join(lines)) > budget:
        kwargs  = {'recent' : recent} if recent is not None else {}
        folded  = pointers.folded if pointers is not None else ()
        indices = card_view(shown.lines, budget, count, keep = pointer_lines(card, state), skip = folded, ** kwargs)
        text    = reader_render.render_view(shown, reader_texts, indices, name = title, lang = lang, tz = tz, pointers = pointers)
    else:
        text    = reader_render.render_read(shown, reader_texts, name = title, lang = lang, tz = tz, pointers = pointers)
    return card, '{}\n{}'.format(header, text)
