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

""" Shared builders of the card tests (not collected) :

- ``T`` / ``TZ`` / ``TODAY`` : the time of the units (2026-10-03 06:00, a Saturday, in Paris)
- ``PROMPTS`` : the French prompts of the agent ``Totoro`` (its identity card : ``agent`` in the store,
  ``totoro`` for the model)
- ``unit`` / ``card`` / ``state`` : a consolidation unit, a committed card, a ``CardState``
- ``toolkit`` / ``run`` / ``errors`` : a ``CardToolkit`` on a state, a program run as one block of the
  review loop (``truncated`` : cut by ``max_new_tokens``), the errors of its statements
- ``text`` : a message of a tool (a ``Translation``) in a language — the tests compare to the texts of
  the code, never to a copied sentence
- ``KeywordEmbedder`` / ``indexed`` / ``seeded_store`` / ``CharCounter`` : an embedder with one axis per
  keyword, a store whose lines are embedded, a seeded store, a counter of one token per character
- ``tool_texts`` : every text of the tools of the writer (descriptions, summaries, errors), by language
- ``unicode_tool_llm`` : a ``FakeToolLLM`` whose tokenizer knows every character of the prompts
- ``LENS_TEMPLATE`` : the texts of a fake lens (a writer template of the tests, never the prompt of an agent)
"""

import string

import numpy as np

from utils.text import Tokenizer
from utils.translation import get_translation
from models.nlu.conversations import Message
from models.nlu.memory.utils import Unit
from models.nlu.memory.cards import Card, AgendaEntry, CardState, CardStore, CardToolkit, get_prompts, reader
from models.nlu.tools import Interpreter

from ..._helpers import TOOLS_TEMPLATE, TOOL_TOKENS, TOOL_RESPONSE, FakeToolLLM, build_fake_llm

T       = 1_791_000_000.0       # 2026-10-03 06:00 (Saturday), Paris
TZ      = 'Europe/Paris'
TODAY   = '2026-10-03'
PROMPTS = get_prompts('fr', agent = 'Totoro')

def unit(* texts, lang = 'fr', agent = None, user = 'anna', t = T, tz = TZ):
    """ A unit of the alternated messages `texts` (user first : `T1`, `T2`, …), one second apart """
    messages = [
        Message(role = 'user' if i % 2 == 0 else 'assistant', content = text, user = user, time = t + i, id = 'm{}'.format(i + 1))
        for i, text in enumerate(texts)
    ]
    return Unit(id = 'c/s/m1', conv = 'c', session = 's', messages = messages, lang = lang, tz = tz, agent = agent)

def card(name, * lines, ** kwargs):
    """ A committed card (`version = 1`) made of `lines` """
    return Card(name, content = '\n'.join(lines), ** {'version' : 1, ** kwargs})

def state(* cards, agenda = ()):
    return CardState(cards = {c.name : c for c in cards}, agenda = {entry.id : entry for entry in agenda})

def entry(id, when, text, ** kwargs):
    return AgendaEntry(id, when, text, ** {'version' : 1, ** kwargs})

def toolkit(state, unit_ = None, *, shown = None, prompts = PROMPTS, ** kwargs):
    """ The `CardToolkit` of `state` (every card shown by default) on `unit_` (default : one user message) """
    unit_ = unit_ or unit('Je vais chez le dentiste jeudi.', 'Bon courage !')
    shown = list(state.cards) if shown is None else list(shown)
    return CardToolkit(state, unit_, shown = shown, prompts = prompts, agent = prompts.agent, ** kwargs)

def run(api, code, *, truncated = False):
    """ `code` executed as one block of the review loop : the whole block it ends (`CardToolkit.block`) """
    program = Interpreter(api, bindings = api.bindings(), profile = 'expressions', lang = api.lang).run(code)
    return api.block(api.close_round(program, truncated = truncated))

def errors(round_):
    return [statement.error for statement in round_.statements if statement.error]

def codes(api):
    """ The error codes of the rejected operations of `api` """
    return [op.error for op in api.rejected]

def text(translation, lang = 'fr', ** kwargs):
    """ A message of the code (a `Translation`, formatted with `kwargs`) in `lang` """
    return get_translation(translation.format(** kwargs) if kwargs else translation, lang)

class KeywordEmbedder:
    """ One axis per keyword : a text is embedded on the axes of the keywords it contains """
    keywords = ('velo', 'jardin', 'chat', 'japon')

    def embed(self, texts, ** kwargs):
        return np.asarray([[float(k in t.lower()) + 1e-3 for k in self.keywords] for t in texts], dtype = 'float32')

def indexed(store, embedder = None, model = 'fake'):
    """ Embeds the lines of the cards of `store` (the job of the memory) : the embedder """
    embedder = embedder or KeywordEmbedder()
    lines    = store.claim_missing(model)
    if lines: store.add_vectors(lines, embedder.embed([text for _, _, text in lines]), model)
    return embedder

def seeded_store(* cards, t = T - 100):
    """ A store seeded with `cards`, `(name, description)` pairs (one line : the description) """
    store = CardStore(None)
    store.seed([{'name' : name, 'description' : description, 'content' : '- ' + description + '.'} for name, description in cards], t = t)
    return store

class CharCounter:
    """ One token per character : the costs of a test are exact """
    def count_text(self, text):
        return len(text or '')

def tool_texts():
    """ `[(key, {lang : text})]` : every text of the tools of the writer (`CardToolkit.describe`) """
    described = CardToolkit.describe()
    texts = []
    for name, record in described['tools'].items():
        texts.append((name, record['description']))
        texts.extend(('{}.{}'.format(name, key), text) for key, text in record['messages'].items())
    texts.extend(described['messages'].items())
    for name, messages in described['special'].items():
        texts.extend(('{}.{}'.format(name, key), text) for key, text in messages.items())
    return texts

def prompt_charset():
    """ Every character of the texts of the writer (a DM and a room) and of the reader (both languages) """
    chars = set()
    for lang in ('fr', 'en'):
        for kind in (None, 'group'):
            prompts = get_prompts(lang, kind = kind)
            chars.update(''.join(map(str, prompts.parts().values())), * prompts.user_card.values(), * prompts.agent_card_data.values())
        chars.update(''.join(reader.get_texts(lang).values()))
    chars.update(str(CardToolkit.describe()))
    return chars

def unicode_tool_llm(lang = 'fr'):
    """ A `FakeToolLLM` with a lossless char tokenizer knowing every character of the prompts """
    symbols   = ['\x00'] + sorted((prompt_charset() | set(string.printable)) - set('\x0b\x0c\r\x00'))
    tokenizer = Tokenizer(
        symbols, level = 'char', cleaners = [], template = TOOLS_TEMPLATE,
        additional_tokens = ['<think>', '</think>', * TOOL_TOKENS, TOOL_RESPONSE]
    )
    return build_fake_llm(cls = FakeToolLLM, tokenizer = tokenizer, lang = lang)

# the texts of the fake lens (a template of the test : never the prompt of an agent)
LENS_TEMPLATE = {
    'family_description'    : {'fr' : '{user} et {agent} : test', 'en' : '{user} and {agent}: test'},
    'system'    : {'fr' : 'LENS {{ writer_agent }} / {{ writer_user }} / {{ writer_family }}', 'en' : 'LENS EN {{ writer_family }}'},
    'tools'     : {'fr' : 'API {{ writer_family }}\n```python\n{{ python_signatures }}\n```', 'en' : 'API EN\n```python\n{{ python_signatures }}\n```'},
    'query'     : {
        'fr' : 'INDEX\n{{ writer_index }}\nCARDS\n{{ writer_cards }}\n{% if writer_pinned %}PINNED\n{{ writer_pinned }}\n{% endif %}DIFF\n{{ writer_diff }}\nTEXT\n{{ text }}',
        'en' : 'QUERY EN {{ text }}'
    },
    'review_start'  : {'fr' : '```python\n# revue de test\n'}
}
