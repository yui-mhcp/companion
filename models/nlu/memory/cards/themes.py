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
    The **forms of a line** of a card (pure code) : its theme, its normalized form, the slugs.

    The **theme** of a line (`- Aime Max Richter. #musique`) is the name of the card the line belongs
    to — the card itself for its core, else a sub-card in the making (grouped at the commit, see
    `store/grouping.py`). It is read tolerantly (`THEME_RE`), written canonical (`canonical_themes` : the
    `slugify` shared with the names of the cards, a short theme being a child of the card it is written in),
    ignored by the match of `edit` (`normalize`, see `tools/edit.py`) and never read by the agent
    (`strip_theme`).
"""

import re
import unicodedata

from utils.text import convert_to_ascii

# the theme ending a line : read tolerantly (an accented theme is matched, then canonicalized at the
# writing : `canonical_themes`), never with a `\s` class before it : `$` with `re.M` must not eat the
# newline of the previous line
THEME_RE    = re.compile(r'[ \t]+(#[^\s#]+)[ \t]*$', re.M)

def slugify(text):
    """ The slug of `text` (« Musique à l'oreille » -> `musique-a-l-oreille`) : the names of the cards
        and their themes """
    text = convert_to_ascii(str(text)).lower()
    return re.sub(r'[^a-z0-9]+', '-', text).strip('-')

def normalize(text):
    """ Lowercase, no accent, no bullet, no theme, punctuation and spaces collapsed : the tolerant
        comparison of two lines (the match of `edit`, the copies of the prefetch, the lexical link) """
    text = unicodedata.normalize('NFKD', text.lower())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    text = THEME_RE.sub('', text)
    text = re.sub(r'^\s*[-*•]\s*', '', text, flags = re.M)
    text = re.sub(r'[^\w]+', ' ', text)
    return ' '.join(text.split())

def line_theme(line):
    """ The theme ending `line` (`'#musique'`, as written), `None` without """
    match = THEME_RE.search(line)
    return match.group(1) if match else None

def strip_theme(text):
    """ `text` without the themes of its lines : what the agent reads, what is embedded """
    return THEME_RE.sub('', text)

def set_theme(line, theme):
    """ `line` ending with the theme `theme` (`'#musique'`, `None` : no theme) """
    line = strip_theme(line).rstrip()
    return '{} {}'.format(line, theme) if theme else line

def by_theme(lines):
    """ `{theme : [lines]}` of `lines` (`None` : the lines without theme), in the order of their first line """
    groups = {}
    for line in lines: groups.setdefault(line_theme(line), []).append(line)
    return groups

def canonical_themes(text, name, root):
    """
        `text`, written into the card `name`, with the theme of each line canonical : its slug (a theme
        whose slug is empty is removed), kept as is when it is the name of the card, the root of its family
        `root` or a name of the namespace of the root (`user-musique` : a card of the family, existing or
        waiting to be one), the name of the card when it ends it (`#piano` in `user-piano` : its core), else a
        **child** of the card : `#musique` written in `user` -> `#user-musique`, in `user-piano` ->
        `#user-piano-musique` (the names as the model reads them) — the last word of the card is not repeated
        (`#piano-jazz` in `user-piano` -> `#user-piano-jazz`)
    """
    if not isinstance(text, str): return text

    def canonical(match):
        theme = canonical_theme(match.group(1), name, root)
        return ' #' + theme if theme else ''

    return THEME_RE.sub(canonical, text)

def canonical_theme(theme, name, root):
    """ The canonical form of the theme `theme` (without `#`) written in the card `name` of the family `root` (see
        `canonical_themes`), `None` when its slug is empty """
    slug = slugify(str(theme or '').lstrip('#'))
    if not slug: return None
    if slug in (name, root) or slug.startswith(root + '-'): return slug
    # a theme starting with the last word of the card repeats it (`resultats-canaux` in `doc-pfl-resultats`)
    last = name.rsplit('-', 1)[-1]
    if name != root and slug.startswith(last + '-'): slug = slug[len(last) + 1 :]
    return name if name.endswith('-' + slug) else '{}-{}'.format(name, slug)

def theme_slug(theme, name):
    """ The slug of the theme `theme` (a name, without `#`) relative to the card `name` : `musique` for
        `user-piano-musique` in `user-piano`, `None` when it is not a child of the card """
    prefix = name + '-'
    return theme[len(prefix) :] if isinstance(theme, str) and theme.startswith(prefix) else None
