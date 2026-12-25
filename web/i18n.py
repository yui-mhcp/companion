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
    The texts of the web interface : one json catalog per language (`locales/<lang>.json`), the single source of the
    texts of the pages, of the front-end (`static/js/i18n.js`) and of the gateway. The language is the one of the
    deployment (`create_router(lang = …)`), never the one of the browser : the texts of the bot follow the same one.

    A catalog is a tree of texts, a key its path (`rooms.created`). A text holds `{name}` placeholders ; one depending on
    a number is a dict `{plural category : text}` (`one`, `other`…, the categories of `Intl.PluralRules` : only the
    front-end shows some). A text missing in a language is the English one.

    To add a language : add its catalog, with the keys of `en.json` (checked by `tests/web/test_i18n.py`).

    Standard library only, like the whole `web` package.
"""

import os
import re
import json
import logging

from collections import namedtuple

LOCALES_DIR     = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'locales')
DEFAULT_LANG    = 'en'

_FIELD_RE   = re.compile(r'\{(\w+)\}')
_TEXT_RE    = re.compile(r'\{t:([\w.]+)\}')

logger = logging.getLogger(__name__)

class Problem(namedtuple('Problem', ('key', 'values'))):
    """ Why something is refused : the `key` of its text and the `values` of its placeholders, told in the language of who
        reads it (`Locale.tell`). As a string : its English text (the command line) """
    __slots__ = ()

    def __new__(cls, key, ** values):
        return super().__new__(cls, key, values)

    def __str__(self):
        return Locale(DEFAULT_LANG).tell(self)

class Locale:
    """ The texts of the language `lang` (e.g. `fr`, `fr-BE` ; English for a language without catalog) """
    def __init__(self, lang = None):
        self.lang   = resolve_lang(lang)
        self.texts  = _load(DEFAULT_LANG)
        if self.lang != DEFAULT_LANG: self.texts = _merge(self.texts, _load(self.lang))

    def get(self, key):
        """ What the catalog holds at `key` : a text, the forms of a plural or a whole section """
        node = self.texts
        for part in key.split('.'): node = node[part]
        return node

    def t(self, key, ** values):
        """ The text `key`, its placeholders filled with `values` (an unknown one is left as it is) """
        return _FIELD_RE.sub(lambda match: str(values.get(match[1], match[0])), self.get(key))

    def tell(self, problem):
        return self.t(problem.key, ** problem.values)

    def fill(self, page, ** values):
        """ Replace the `{t:key}` placeholders of an html `page` by their texts (html-escaped) """
        from html import escape

        return _TEXT_RE.sub(lambda match: escape(self.t(match[1], ** values)), page)

def available_langs():
    return sorted(name[: -5] for name in os.listdir(LOCALES_DIR) if name.endswith('.json'))

def resolve_lang(lang):
    """ The language of the catalog serving `lang` (`None` : the default one) """
    if not lang: return DEFAULT_LANG
    base = re.split(r'[-_]', str(lang).lower())[0]
    if base in available_langs(): return base
    logger.warning('No texts for the language {!r} (available : {}) : {} is used'.format(
        lang, ', '.join(available_langs()), DEFAULT_LANG
    ))
    return DEFAULT_LANG

def _load(lang):
    with open(os.path.join(LOCALES_DIR, lang + '.json'), 'r', encoding = 'utf-8') as file:
        return json.load(file)

def _merge(base, texts):
    """ The tree `base` with the texts of `texts` (the forms of a plural are taken as a whole) """
    if not isinstance(base, dict) or not isinstance(texts, dict) or 'other' in base: return texts
    return {key : _merge(value, texts[key]) if key in texts else value for key, value in base.items()}
