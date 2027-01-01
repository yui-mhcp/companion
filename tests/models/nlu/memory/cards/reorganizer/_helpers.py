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

""" Shared builders of the tests of the reorganizer (not collected) :

- ``Answers`` : a model answering the questions from a script, `{line : its card}` — the same card in the catalogue and in the
  close view unless `catalogue` tells another one —, recording the kind of its questions ; the grouping is played apart
- ``play_groups`` : the grouping of the lines scripted (`{theme : [lines]}`), through the toolkit of the rethemer
- ``embed`` : one axis per letter
"""

import re
import string

from types import SimpleNamespace

import numpy as np

from models.nlu.memory.cards.themer.toolkit import bare_line
from models.nlu.memory.cards.themer.task import CardThemer, ThemeResult, theme_key

def embed(texts, ** _):
    return np.array([[text.lower().count(c) + .01 for c in string.ascii_lowercase] for text in texts], dtype = 'float32')

class Answers:
    name    = 'answers'
    lang    = 'fr'
    tokenizer   = None

    def __init__(self, homes = None, *, catalogue = None, coherent = True, before = None):
        self.homes      = homes or {}
        self.catalogue  = {** self.homes, ** (catalogue or {})}
        self.coherent   = coherent
        self.before = before        # called before each answer
        self.asked  = []            # `(kind, text)`
        self.model  = SimpleNamespace(supports_guided_decoding = True)

    def infer(self, text, *, system, possible_answers = None, ** _):
        if self.before is not None: self.before()
        kind = 'catalogue' if possible_answers is None else 'coherent' if set(possible_answers) == {'o', 'n'} else 'choice'
        self.asked.append((kind, text))
        line = next((line for line in sorted(self.catalogue, key = len, reverse = True) if line in text.split('?')[0]), None)
        if kind == 'coherent': answer = 'o' if self.coherent else 'n'
        elif kind == 'catalogue': answer = self.catalogue.get(line, None) or 'aucune'
        else:
            letters = {name : letter for letter, name in re.findall(r'^(\w) : `([^`]+)`', text, re.M)}
            answer  = letters.get(self.homes.get(line, None), 'y')
        return {'predicted' : answer, 'n_input_tokens' : 10, 'n_output_tokens' : 1}

def play_groups(monkeypatch, groups = None):
    """ The grouping gives `groups` (`{theme : [bare lines]}`, `None` : nothing) : the contexts it was given """
    contexts = []
    def run(self, context, model):
        contexts.append(context)
        toolkit = self.toolkit(context)
        refs    = {bare_line(context.card.lines[ref.index]) : ref for ref in toolkit.refs.values()}
        for theme, lines in (groups or {}).items():
            toolkit.record(theme, [refs[line] for line in lines if line in refs], 'Sur ' + theme)
        card = context.card
        version = context.version or card.version
        return ThemeResult(unit = theme_key(card.name, version), card = card.name, version = version, t = card.updated, operation = toolkit.operation(context.card.name), calls = toolkit.calls)
    monkeypatch.setattr(CardThemer, 'run', run)
    return contexts
