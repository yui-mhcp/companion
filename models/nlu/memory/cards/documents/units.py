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
    The **units** of the documents pass : a document is read part by part, in its order — a unit is about
    `unit_tokens` of its passages (the bibliography ending it excluded), cut at the start of a section when one is
    near the share of the unit. Pure code : the units are a function of the content (the estimated counter, never
    the tokenizer of a model : the same units with or without it).

    - `DocumentUnit`    : the **unit protocol** of the pass — the fields the writer reads of a conversation unit
      (`id`, `lang`, `tz`, `agent`, `t_end`, `text`, `messages`, `turns`, `queries`, `query_vectors`) and its own
      evidence : the
      passages `P1…` of the unit (`refs`, `PassageRef`), its excerpt (`[P3] (p. 4 · 2. Methods) …`)
    - `PassageRef`      : a passage `P3` of a program (an `ExcerptTurn` of role `user` : its `message` is its
      id in the document, `{sha}/p{index}`)
    - `split_units` / `document_units` : the cut of a document into units ; `unit_id` : `doc:{sha}/{k}`
"""

import math
import re

from dataclasses import dataclass, field

from ...utils import TokenCounter
from ...utils.units import ExcerptTurn

# the prefix of the id of a unit of a document : `doc:{sha}/{k}`
UNIT_PREFIX = 'doc:'

def unit_id(sha, k):
    return '{}{}/{}'.format(UNIT_PREFIX, sha, k)

def parse_unit_id(key):
    """ `(sha, k)` of the id (or the key of a pass) of a unit of a document, `None` : not one """
    match = re.match(r'^{}([0-9a-f]+)/(\d+)'.format(UNIT_PREFIX), str(key))
    return (match.group(1), int(match.group(2))) if match else None

def passage_label(passage):
    """ `(p. 4 · 2. Methods) ` : its page and section when known """
    parts = (['p. {}'.format(passage.page)] if passage.page else []) + ([passage.section] if passage.section else [])
    return '({}) '.format(' · '.join(parts)) if parts else ''

def render_passage(var, passage):
    return '[{}] {}{}'.format(var, passage_label(passage), passage.text)

def split_units(passages, unit_tokens, count):
    """ `[(start, stop)]` : the passages in balanced units of about `unit_tokens`, cut at the start of a section when
        one is near the share of the unit """
    if not passages: return []
    sizes = [count(render_passage('P00', p)) + 1 for p in passages]
    total = sum(sizes)
    n     = max(1, min(len(passages), math.ceil(total / unit_tokens)))
    cumul = [0]
    for size in sizes: cumul.append(cumul[-1] + size)

    cuts = [0]
    for k in range(1, n):
        target  = total * k / n
        options = range(cuts[-1] + 1, len(passages) - (n - k) + 1)
        near    = [i for i in options if target - 0.3 * unit_tokens <= cumul[i] <= target + 0.2 * unit_tokens]
        starts  = [i for i in near if passages[i].section != passages[i - 1].section]
        pool    = starts or near or list(options)
        cuts.append(min(pool, key = lambda i: abs(cumul[i] - target)))
    cuts.append(len(passages))
    return list(zip(cuts[:-1], cuts[1:]))

@dataclass(frozen = True, repr = False)
class PassageRef(ExcerptTurn):
    """ A passage `P3` of a program : the evidence of a call (role `user` : never a `no_user_turn`), its `message` =
        its id in the document (`{sha}/p{index}`) """
    page    : int   = field(default = None, compare = False)
    section : str   = field(default = None, compare = False)

    @property
    def var(self):
        return 'P{}'.format(self.index)

    def __repr__(self):
        return self.var

    def __getitem__(self, key):
        raise TypeError('{} est un passage du document, pas un texte'.format(self.var))

@dataclass
class DocumentUnit:
    """
        A unit of a document : the `k`-th of its `n` units, its `passages` (named `P1…` in the unit) ; `root` /
        `title` / `language` / `pages` / `outline` : what the pass knows of the document ; `t` : the arrival of the
        document (the time of its commits, never the clock) ; `lang` / `tz` / `agent` : the speakers of the
        conversation that received it
    """
    id      : str
    sha     : str
    k       : int
    n       : int
    passages    : list
    root    : str
    title   : str
    language    : str   = None
    pages   : int   = None
    outline : list  = field(default_factory = list)
    t       : float = None
    lang    : str   = None
    tz      : object    = None
    agent   : str   = None
    messages    : list  = field(default_factory = list)
    # `{id(embedder) : vectors}` : the embeddings of the passages (`query_vectors`)
    _vectors    : dict  = field(default_factory = dict, init = False, repr = False, compare = False)

    @property
    def t_start(self):
        return self.t

    @property
    def t_end(self):
        return self.t

    @property
    def text(self):
        return '\n'.join(p.text for p in self.passages)

    def turns(self):
        """ No turn : the passages are bound by the toolkit of the pass (`refs`) """
        return []

    def refs(self):
        """ The `PassageRef`s `P1…` of the unit """
        return [
            PassageRef(
                index = i, message = '{}/p{}'.format(self.sha, p.index), role = 'user', time = self.t, tz = self.tz,
                page = p.page, section = p.section
            )
            for i, p in enumerate(self.passages, start = 1)
        ]

    def queries(self):
        return [p.text for p in self.passages]

    def query_vectors(self, embedder):
        """ The `(n, dim)` embeddings of the passages by `embedder`, computed once per unit and embedder (the views
            of the cards shown to the pass) """
        key = id(embedder)
        if key not in self._vectors:
            from ...utils import embed_texts

            self._vectors[key] = embed_texts(embedder, self.queries())
        return self._vectors[key]

    def excerpt(self):
        return '\n'.join(render_passage('P{}'.format(i), p) for i, p in enumerate(self.passages, start = 1))

    def passage_text(self, var):
        """ The text of the passage `P3` of the unit (`None` : not one) """
        match = re.fullmatch(r'P(\d+)', str(var))
        if not match or not 1 <= int(match.group(1)) <= len(self.passages): return None
        return self.passages[int(match.group(1)) - 1].text

def unit_bounds(document, unit_tokens):
    """ The `(start, stop)` bounds of the units of `document` (its read passages), with the estimated counter """
    return split_units(document.read_passages, unit_tokens, TokenCounter().count_text)

def document_units(document, *, root, unit_tokens, t = None, lang = None, tz = None, agent = None):
    """ The `DocumentUnit`s of `document` (a `DocumentText`), in order """
    passages = document.read_passages
    bounds   = unit_bounds(document, unit_tokens)
    return [
        DocumentUnit(
            id = unit_id(document.sha, k), sha = document.sha, k = k, n = len(bounds), passages = passages[start : stop],
            root = root, title = document.title, language = document.language, pages = document.pages,
            outline = list(document.outline), t = t, lang = lang, tz = tz, agent = agent
        )
        for k, (start, stop) in enumerate(bounds, start = 1)
    ]
