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

""" Shared builders of the tests of the documents pass (not collected) :

- ``document`` : a `DocumentText` of `n` passages (two sections, pages), its outline
- ``units`` : its `DocumentUnit`s (root ``doc-rapport``)
- ``DOC_TEMPLATE`` : the texts of a fake documents pass (a template of the tests, never the prompt of an agent)
"""

from models.nlu.memory.library import DocumentText, Passage
from models.nlu.memory.cards import CardFamily
from models.nlu.memory.cards.documents import DocumentWriter, document_units
from models.nlu.memory.cards.documents.units import render_passage
from models.nlu.memory.utils import TokenCounter

from .._helpers import T, TZ

ROOT    = 'doc-rapport'
FAMILY  = CardFamily(name = 'doc', kind = 'document', cap = 500, name_bonus = 0, roots = True)

DOC_TEMPLATE = {
    'system'    : {'fr' : 'DOCS {{ writer_agent }} / {{ writer_family }}', 'en' : 'DOCS EN {{ writer_family }}'},
    'tools'     : {'fr' : 'API {{ writer_family }}\n```python\n{{ python_signatures }}\n```', 'en' : 'API EN\n```python\n{{ python_signatures }}\n```'},
    'query'     : {
        'fr' : 'DOCUMENT\n{{ writer_document }}\n{% if writer_outline %}OUTLINE\n{{ writer_outline }}\n{% endif %}INDEX\n{{ writer_index }}\nCARDS\n{{ writer_cards }}\nTEXT\n{{ text }}',
        'en' : 'QUERY EN {{ text }}'
    },
    'review_start'  : {'fr' : '```python\n# revue de test\n'}
}

def document(n = 6, *, sha = 'a' * 64, title = 'Rapport annuel', language = 'en', words = 120):
    """ A document of `n` passages of `words` words : the first half in the section `1. Intro` (page 1), the rest in
        `2. Results` (page 2) """
    passages = [
        Passage(index = i + 1, text = ' '.join(['word{}'.format(i)] * words) + '.', page = 1 if i < n // 2 else 2,
                section = '1. Intro' if i < n // 2 else '2. Results')
        for i in range(n)
    ]
    return DocumentText(
        sha = sha, title = title, language = language, passages = passages, pages = 2,
        outline = [(1, '1. Intro', 1), (1, '2. Results', 2)]
    )

def units(doc = None, *, unit_tokens = 2048, root = ROOT, lang = 'fr', agent = 'Totoro'):
    return document_units(doc or document(), root = root, unit_tokens = unit_tokens, t = T, lang = lang, tz = TZ, agent = agent)

def writer(** kwargs):
    return DocumentWriter(** {'family' : FAMILY, 'template' : DOC_TEMPLATE, ** kwargs})

def half_tokens(doc):
    """ A budget of units cutting `doc` in two units """
    count = TokenCounter().count_text
    total = sum(count(render_passage('P00', p)) + 1 for p in doc.read_passages)
    return total // 2 + 2
