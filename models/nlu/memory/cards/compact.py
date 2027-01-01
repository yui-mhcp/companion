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
    The **compact** rendering of the sub-cards (pure code, the option `compact` of the memory) : sub-cards named together
    on a single line instead of one line each. Two places, each one with its **mode** (`resolve_compact`) :
        - `index`       : the entries of the index of the agent (and the listing of the sub-cards of a pinned card)
        - `pointers`    : the pointer lines of a card to its children
    and three modes :
        - `none`    : a line per sub-card
        - `plain`   : the sub-cards whose description tells nothing more than their name are named together, the ones with a
          real description keep their line
        - `all`     : every sub-card is named together (in the index, the real descriptions are not shown anymore ; a
          pointer line never shows the description)

        - `is_plain(card)`  : whether the description of a sub-card only repeats its name — each of its words is a word of
          the name, the owner before a colon (« Anna : musique », the template of a description made by the grouping)
          ignored whatever it is ;
        - the **index** : `named_together`, the entries named together, one line per group (`render.index_lines`), never a
          root ;
        - the **pointers** of a card (`compact_pointers`) : its pointer lines to its direct children become one line
          (« - Sous-fiches : user-films, user-musique »). A line is such a pointer when it has the exact form of the lines
          the grouping writes (`group_pointer`) : a line naming a card and telling something else is a line like any other.

    Only the renderings to the agent and the measure of a cap are compact : the store keeps every pointer line. The
    indices of the lines are kept (`Pointers`) : the line of the sub-cards takes the place of the first pointer, the others
    are folded into it. A pinned card is never compacted : its pointers are neither rendered nor measured.
"""

import re
import functools

from dataclasses import dataclass

from utils.translation import Translation, get_translation
from .options import resolve_options
from .special import pinned_names
from .themes import slugify, strip_theme

SUB_CARDS   = Translation(fr = '- Sous-fiches : {names}', en = '- Sub-cards: {names}')

# the modes of the compact rendering
NONE    = 'none'
PLAIN   = 'plain'
ALL     = 'all'
MODES   = (NONE, PLAIN, ALL)

# the defaults of the option `compact`
COMPACT = {'index' : NONE, 'pointers' : NONE}

# the owner starting a description (« Anna : musique »)
_OWNER_RE   = re.compile(r'^[^:]*:\s+(?=\S)')

@dataclass(frozen = True)
class Pointers:
    """
        The compact pointers of a card :
            - lines     : the lines of the card, at their indices, the first pointer replaced by the line of the sub-cards
            - first     : the index of this line
            - folded    : the indices of the other pointers (their line is not rendered)
    """
    lines   : tuple
    first   : int
    folded  : frozenset

    @property
    def rendered(self):
        """ The lines rendered """
        return [line for i, line in enumerate(self.lines) if i not in self.folded]

def resolve_compact(value):
    """ `{index, pointers}` : the modes of the option `compact` — a mode for both, or a `dict` overriding `COMPACT` (`None` /
        `False` : `none`) """
    if isinstance(value, str): value = {key : value for key in COMPACT}
    elif value is True: raise ValueError('`compact` is a mode among {} or a `dict` of modes, got True'.format(MODES))
    options = resolve_options('compact', value or None, COMPACT)
    options = {key : mode or NONE for key, mode in options.items()}
    for key, mode in options.items():
        if mode not in MODES: raise ValueError('`compact.{}` is a mode among {}, got {!r}'.format(key, MODES, mode))
    return options

def is_plain(card):
    """ Whether the description of `card` only repeats its name (see the module docstring) """
    words = set(slugify(_OWNER_RE.sub('', (card.description or '').strip(), count = 1)).split('-')) - {''}
    return words <= set(card.name.split('-'))

def named_together(mode):
    """ `card -> bool` : whether the entry of a card in an index is its name among others in the mode `mode` — a sub-card
        only, a root keeps its entry (`None` : no card) """
    if mode == NONE: return None
    return lambda card: card.parent is not None and (mode == ALL or is_plain(card))

def compact_pointers(card, state, lang = 'en', *, mode = PLAIN):
    """ The `Pointers` of `card` in `state` in the mode `mode` (`None` : fewer than two pointers to compact, or a pinned
        card) """
    if mode == NONE or state is None or card.name in pinned_names(): return None
    pointed = [(i, pointed_card(line, card.name)) for i, line in enumerate(card.lines)]
    pointed = [(i, state.cards[name]) for i, name in pointed if name in state.cards]
    pointed = [(i, child) for i, child in pointed if child.parent == card.name and (mode == ALL or is_plain(child))]
    if len(pointed) < 2: return None

    first = pointed[0][0]
    names = list(dict.fromkeys(child.name for _, child in pointed))
    lines = list(card.lines)
    lines[first] = get_translation(SUB_CARDS, lang).format(names = ', '.join(names))
    return Pointers(tuple(lines), first, frozenset(i for i, _ in pointed[1 :]))

def compact_lines(card, state, lang = 'en', *, mode = PLAIN):
    """ The lines of `card` as they are rendered : its pointers compacted """
    pointers = compact_pointers(card, state, lang, mode = mode)
    return pointers.rendered if pointers is not None else list(card.lines)

def pointed_card(line, parent):
    """ The name of the child of the card `parent` the line `line` points to, when it has the exact form of a pointer
        line, its topic the end of the name of the child (`None` : any other line) """
    for pattern in _pointer_patterns():
        match = pattern.match(strip_theme(line).strip())
        if match is None: continue
        name = match.group('name')
        slug = name[len(parent) + 1 :] if name.startswith(parent + '-') else name
        if slugify(match.group('topic')) == slug: return name
    return None

@functools.lru_cache(maxsize = None)
def _pointer_patterns():
    """ The forms of a pointer line, one per language """
    # the texts of the writer import the package of the writer : at the first use only
    from .writer.prompts import POINTER

    return tuple(
        re.compile('^{}$'.format(
            re.escape(POINTER.template(lang)).replace(re.escape('{topic}'), '(?P<topic>.+?)').replace(re.escape('{name}'), r'(?P<name>[\w-]+)')
        )) for lang in POINTER.langs
    )
