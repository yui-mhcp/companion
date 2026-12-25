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
    The **deterministic filter** of the gate (pure code) — the first stage, hard : it gives each line and each card a
    **cap**, the highest access it may reach whatever the next stages decide.

        - `None` (private) : a line holding a URL, an e-mail address or a domain name ;
        - the cap of a pattern of `caps` the text matches : `private` (a card sealed, with its descendants), or the
          access of a layer (`announced` : a line, a card at most announced) ;
        - `names` (`private` by default, or `announced`) : a line, a card naming a person of the conversation ;
        - `open` : anything else.
    A text matching several rules gets the lowest of their caps.

    The terms of a conversation (`private_terms`) : the names of its participants and of its user, the name and the
    aliases of each card of a person of its store (`kind` of a person), and the aliases of its `user` card — the name of
    the agent excepted. A term is matched as a whole word of the normalized form of a text.

    `caps` : `{private | layer : [patterns]}`, the patterns matched on the normalized forms — the words of a line, of a
    description, the segments of the name of a card and of the theme of a line (`totoro-secrets-x` read as `totoro secrets
    x`) — a `*` standing for any letters (`*secret*`, `alice`, `jean pierre`) ; a pattern under the name of a layer
    caps a text at the access of this layer.
"""

import re

from ..card import USER
from ..space.layer import ANNOUNCED, OPEN
from ..themes import line_theme, normalize, strip_theme

# the kinds of the cards of a person
PERSON_KINDS    = ('person', 'personne')

# the reasons of a cap
NAME    = 'name'
PATTERN = 'pattern'
URL     = 'url'
EMAIL   = 'email'
DOMAIN  = 'domain'

# `names` : the cap of a text naming a person of the conversation
PRIVATE = 'private'
NAMES   = (PRIVATE, ANNOUNCED)

# the caps in increasing order (`None` : private)
CAPS    = (None, ANNOUNCED, OPEN)

_URL_RE     = re.compile(r'https?://|www\.', re.I)
_EMAIL_RE   = re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+')
_DOMAIN_RE  = re.compile(r'\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:[a-z]{2,6})\b', re.I)
# the endings of a sentence that look like a domain (`etc.`, an abbreviation) are not one
_NOT_DOMAINS    = {'etc', 'ex', 'cf', 'p', 'vs', 'env', 'm', 'mme', 'dr', 'st'}

def rank(cap):
    """ The rank of a cap (an access, `None` : private) """
    return CAPS.index(cap)

def lowest(* caps):
    """ The lowest of `caps` """
    return min(caps, key = rank)

def names_cap(names):
    """ The cap of a text naming a person of the conversation for the option `names` """
    if names in (None, PRIVATE): return None
    if names != ANNOUNCED: raise ValueError('`names` must be one of {}, got {!r}'.format(NAMES, names))
    return ANNOUNCED

def compile_patterns(patterns):
    """ The compiled `patterns` (see the module docstring) """
    compiled = []
    for pattern in patterns or ():
        if not isinstance(pattern, str) or not pattern.strip('* '):
            raise ValueError('A pattern of `caps` is a non-empty string, got {!r}'.format(pattern))
        body = r'\w*'.join(re.escape(normalize(part)) for part in pattern.split('*'))
        compiled.append(re.compile(r'(?<!\w){}(?!\w)'.format(body)))
    return tuple(compiled)

def compile_caps(caps, layers = ()):
    """ The compiled option `caps` (`{private | layer : [patterns]}`) : `((cap, patterns), ...)`, the lowest cap first —
        `layers` : the `Layer`s (or `(name, access)`) a key may name """
    if not caps: return ()
    access = dict(_pair(layer) for layer in layers)
    if not isinstance(caps, dict): raise ValueError('`caps` is `{{private | layer : [patterns]}}`, got {!r}'.format(caps))
    compiled = []
    for key, patterns in caps.items():
        if key != PRIVATE and key not in access:
            raise ValueError('A key of `caps` is `{}` or a layer ({}), got {!r}'.format(PRIVATE, sorted(access), key))
        if isinstance(patterns, str): raise ValueError('`caps.{}` is a list of patterns, got {!r}'.format(key, patterns))
        compiled.append((None if key == PRIVATE else access[key], compile_patterns(patterns)))
    return tuple(sorted(compiled, key = lambda item: rank(item[0])))

def private_terms(state, *, people = (), agent = None):
    """ The normalized terms of the conversation (see the module docstring) : `people` (names / ids of its participants
        and of its user), the cards of a person of `state` (their name as words, their aliases), the aliases of `user` —
        the name of the agent (`agent`) excepted """
    terms = {normalize(str(person)) for person in people if person}
    for card in state.cards.values():
        if card.name == USER:
            terms.update(normalize(alias) for alias in card.aliases)
        elif str(card.kind).lower() in PERSON_KINDS:
            terms.add(normalize(card.name.replace('-', ' ')))
            terms.update(normalize(alias) for alias in card.aliases)
    excluded = {normalize(agent)} if agent else set()
    return sorted(term for term in terms if term and term not in excluded and len(term) > 1)

def line_cap(line, *, terms = (), caps = (), names = None):
    """ `(cap, reason)` of the line `line` (see the module docstring) : `caps` compiled (`compile_caps`), `names` the
        option (`private` / `announced`) — `(open, None)` for a line free of any of them """
    text  = strip_theme(line)
    theme = line_theme(line)
    reason = _address(text)
    if reason is not None: return None, reason
    words  = [normalize(text)] + ([_slug_words(theme)] if theme else [])
    return _lowest(_matched(words, caps), names_cap(names) if _names(words[0], terms) else OPEN)

def card_cap(name, description = '', *, terms = (), caps = (), names = None):
    """ `(cap, reason)` of a card, from its displayed `name` and its `description` (see the module docstring) """
    description = description or ''
    reason = _address(description)
    if reason is not None: return None, reason
    words  = [_slug_words(name), normalize(description)]
    named  = _names(words[0], terms) or _names(words[1], terms)
    return _lowest(_matched(words, caps), names_cap(names) if named else OPEN)

def _matched(words, caps):
    """ The lowest cap of `caps` one of `words` matches (`OPEN` : none) """
    for cap, patterns in caps:
        if any(pattern.search(text) for pattern in patterns for text in words): return cap
    return OPEN

def _lowest(pattern, name):
    """ `(cap, reason)` : the lowest of the cap of a pattern and of a name """
    if rank(pattern) <= rank(name) and pattern != OPEN: return pattern, PATTERN
    if name != OPEN: return name, NAME
    return OPEN, None

def _pair(layer):
    return (layer.name, layer.access) if hasattr(layer, 'access') else tuple(layer)

def _address(text):
    if _URL_RE.search(text):    return URL
    if _EMAIL_RE.search(text):  return EMAIL
    for match in _DOMAIN_RE.finditer(text):
        if match.group(0).split('.')[0].lower() not in _NOT_DOMAINS and not match.group(0)[-1].isdigit(): return DOMAIN
    return None

def _names(words, terms):
    words = ' {} '.format(words)
    return any(' {} '.format(term) in words for term in terms)

def _slug_words(name):
    return normalize(str(name).lstrip('#').replace('-', ' '))
