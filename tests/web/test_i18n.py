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

""" Tests for the texts of the web interface (`web/i18n.py`, `web/locales/`) : the languages say the same things, every
text used exists, every text is used, and none is written out of the catalogs. """

import os
import re
import ast

import pytest

from web import STATIC_DIR, i18n
from web.i18n import Locale, Problem, available_langs

WEB_DIR     = os.path.dirname(STATIC_DIR)
PLURALS     = {'zero', 'one', 'two', 'few', 'many', 'other'}
SECTIONS    = tuple(Locale().texts)
# the letters and quotes of a text which is not an English one
FOREIGN_RE  = re.compile('[«»À-ÖØ-öø-ÿœŒ]')
# a text put in the page as it is : a word with a capital, or several words (never a key, a class nor a selector)
SHOWN_RE    = re.compile(
    r'(?:\bel\("\w+", (?:"[^"]*"|null), |\bbutton\(|textContent = |placeholder = |title = |alt = |addNotice\(|confirm\(|'
    r'"aria-label", )"[^"]*[A-Za-z]{2}'
)

def _flat(texts, prefix = ''):
    """ `{key : text or the forms of a plural}` """
    out = {}
    for key, value in texts.items():
        if isinstance(value, dict) and 'other' not in value: out.update(_flat(value, prefix + key + '.'))
        else: out[prefix + key] = value
    return out

def _fields(value):
    texts = value.values() if isinstance(value, dict) else [value]
    return [set(re.findall(r'\{(\w+)\}', text)) for text in texts]

def _files(* extensions):
    for root, _, names in os.walk(WEB_DIR):
        for name in names:
            path = os.path.join(root, name)
            relative = os.path.relpath(path, WEB_DIR).replace(os.sep, '/')
            # the sources of the themes are never served (the mockups of their author)
            if name.endswith(extensions) and not relative.startswith('themes/'):
                with open(path, encoding = 'utf-8') as file: yield relative, file.read()

def _code(path, text):
    """ The code of a script or a page, without its comments """
    if path.endswith('.html'): return re.sub(r'<!--.*?-->', '', text, flags = re.S)
    text = re.sub(r'/\*.*?\*/', '', text, flags = re.S)
    return re.sub(r'(^|\s)//.*', '', text)

def _strings(text):
    """ The strings of a python module, without its docstrings """
    tree = ast.parse(text)
    docs = {
        id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]

def _used():
    """ The keys the pages, the scripts and the gateway name, and the sections they read by code """
    keys, sections = set(), set()
    names = re.compile(r'''["'{:]((?:%s)(?:\.\w+)+)(\.)?["'}]''' % '|'.join(SECTIONS))
    for path, text in _files('.js', '.html', '.py'):
        text = _code(path, text) if not path.endswith('.py') else text
        keys.update(match[1] for match in names.finditer(text))
        sections.update(re.findall(r'\blabel\("([\w.]+)"', text) + re.findall(r'\bcodeLabel\("([\w.]+)"', text))
        sections.update(re.findall(r'errorText\([^;]*?"(\w+\.errors)"', text))
    # the page of an invitation gets its whole section
    return keys, sections | {'invite'}


@pytest.mark.parametrize('lang', [lang for lang in available_langs() if lang != i18n.DEFAULT_LANG])
def test_the_languages_say_the_same_things(lang):
    english, texts = _flat(i18n._load(i18n.DEFAULT_LANG)), _flat(i18n._load(lang))

    assert set(english) == set(texts)
    for key, value in english.items():
        assert isinstance(value, dict) == isinstance(texts[key], dict), key
        # the same placeholders, in each form of a plural
        fields = _fields(value) + _fields(texts[key])
        assert all(other == fields[0] for other in fields), key

def test_the_texts_are_never_empty():
    for lang in available_langs():
        for key, value in _flat(i18n._load(lang)).items():
            forms = value if isinstance(value, dict) else {'other' : value}
            assert set(forms) <= PLURALS and all(isinstance(t, str) and t.strip() for t in forms.values()), key

def test_every_text_used_exists_and_every_text_is_used():
    texts = _flat(Locale().texts)
    keys, sections = _used()

    named = {key for key in keys if key not in sections and not key.endswith(('.html', '.json'))}
    assert named <= set(texts), sorted(named - set(texts))
    unused = {key for key in texts if key not in keys and not any(key.startswith(s + '.') for s in sections)}
    assert not unused, sorted(unused)

def test_no_text_is_written_out_of_the_catalogs():
    for path, text in _files('.js', '.html'):
        code = _code(path, text)
        assert not FOREIGN_RE.search(code), (path, FOREIGN_RE.search(code))
        assert not SHOWN_RE.search(code), (path, SHOWN_RE.search(code))
    for path, text in _files('.py'):
        # the letters a name may hold (`NAME_RE`) are not a text
        found = [s for s in _strings(text) if FOREIGN_RE.search(s) and not s.startswith('^')]
        assert not found, (path, found)

def test_a_text_is_filled():
    locale = Locale('fr')
    text = locale.t('rooms.created', name = '{agent} & co')
    # a value is never filled again
    assert '{agent} & co' in text and '{name}' not in text
    assert '{name}' in locale.t('rooms.created')
    assert locale.fill('<p>{t:rooms.created}</p>', name = '<b>').count('&lt;b&gt;') == 1

@pytest.mark.parametrize('lang, expected', [
    (None, 'en'), ('', 'en'), ('en', 'en'), ('fr', 'fr'), ('fr-BE', 'fr'), ('FR_fr', 'fr'), ('xx', 'en'), ('../en', 'en')
])
def test_the_language_of_a_deployment(lang, expected):
    assert Locale(lang).lang == expected

def test_a_missing_text_is_the_english_one(tmp_path, monkeypatch):
    (tmp_path / 'en.json').write_text('{"a": {"x": "X", "n": {"one": "1", "other": "{n}"}}, "b": "B"}')
    (tmp_path / 'it.json').write_text('{"a": {"n": {"other": "{n} !"}}, "b": "Bi"}')
    monkeypatch.setattr(i18n, 'LOCALES_DIR', str(tmp_path))
    assert Locale('it').texts == {'a' : {'x' : 'X', 'n' : {'other' : '{n} !'}}, 'b' : 'Bi'}

def test_a_problem_is_told_in_a_language():
    problem = Problem('problems.password_short', min = 12)
    assert '12' in str(problem) and str(problem) == Locale().tell(problem) != Locale('fr').tell(problem)
