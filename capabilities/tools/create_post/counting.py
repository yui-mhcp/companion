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
    How a platform counts the length of a post (`COUNTERS`, by name) :
        - `graphemes`   : the characters a reader sees (a grapheme cluster : an emoji with its modifiers, a letter with
                          its accents), e.g. Bluesky ;
        - `x`           : the weighted count of X — a link counts `URL_WEIGHT`, an emoji 2, a character of the common
                          scripts (latin, punctuation) 1, any other 2, on the text in NFC.
"""

import unicodedata

import regex

# the weighted count of X : the characters of these ranges count 1 (in hundredths : `_LIGHT`), the others 2, an emoji 2,
# a link 23
URL_WEIGHT  = 23
_LIGHT      = 100
_HEAVY      = 200
_LIGHT_RANGES   = ((0, 4351), (8192, 8205), (8208, 8223), (8242, 8247))

# a link as the platforms read it : with its scheme, or a `www.` domain
URL_RE      = regex.compile(r'(?:https?://|www\.)[^\s<>"]+', regex.IGNORECASE)
# the punctuation ending a sentence after a link, never part of it
_TRAILING   = '.,;:!?)'

_GRAPHEME   = regex.compile(r'\X')
_EMOJI      = regex.compile(r'\p{Extended_Pictographic}|\p{Regional_Indicator}')

def count_graphemes(text):
    """ The number of grapheme clusters of `text` """
    return len(_GRAPHEME.findall(text or ''))

def count_x(text):
    """ The weighted length of `text` on X (see the module docstring) """
    text  = unicodedata.normalize('NFC', text or '')
    total = 0
    last  = 0
    for match in URL_RE.finditer(text):
        url = match.group(0).rstrip(_TRAILING)
        total += _weight(text[last : match.start()]) + URL_WEIGHT * _LIGHT
        last   = match.start() + len(url)
    total += _weight(text[last :])
    return -(-total // _LIGHT)

def links(text):
    """ The links of `text` (see `URL_RE`), without the punctuation ending a sentence after them """
    return [match.group(0).rstrip(_TRAILING) for match in URL_RE.finditer(text or '')]

def _weight(text):
    """ The weight of `text` without link, in hundredths """
    total = 0
    for cluster in _GRAPHEME.findall(text):
        if _EMOJI.search(cluster):
            total += _HEAVY
            continue
        for char in cluster:
            code = ord(char)
            total += _LIGHT if any(start <= code <= end for start, end in _LIGHT_RANGES) else _HEAVY
    return total

COUNTERS    = {'graphemes' : count_graphemes, 'x' : count_x}
