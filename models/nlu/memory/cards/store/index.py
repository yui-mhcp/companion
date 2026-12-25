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
    `CardIndex` : the **derived** indexes of the cards of an agent — never a truth, rebuilt from the
    journal when needed :
        - the embeddings of the **lines** of the cards (a `VectorDatabase` keyed by `key`,
          entries `{key, card, model}`) : the embedded text of a line is `line_text` (`'{name as words}:
          {line}'` : a short line keeps its subject ; without its theme, so that setting or
          changing a theme embeds nothing again) and its key `{card}#{hash of the text}`
          — a line unchanged across versions keeps its vector, a new line is simply missing (`missing`),
          an entry no line has anymore is dropped (`prune`). The lines are scored for a query by
          `VectorIndex.score` on their rows (`line_scores`) ; the score of a card is that of its best
          line (`search`) ; a card is represented by the centroid of its lines (`nearest`). Saved as a
          whole (`save`, at a session close), like the index of the episodic memory ;
        - the **lexical link** (`link`) : the cards whose name (`pain-maison` -> « pain maison ») or an
          alias appears in a text, as whole words (case, accents and punctuation ignored).
    Not thread-safe : the `CardStore` calls it under its lock.
"""

import functools

from types import MappingProxyType

import numpy as np

from ...utils import open_vector_index, text_hash
from ..themes import normalize, strip_theme

def line_text(name, line):
    """ The embedded text of the line `line` of the card `name` """
    return '{}: {}'.format(name.replace('-', ' '), strip_theme(line).strip())

def line_key(name, line):
    """ The key of the line `line` of the card `name` in the index """
    return '{}#{}'.format(name, text_hash(line_text(name, line)))

def card_lines(card):
    """ `{key : (line index, line)}` of the lines of `card` (a line written twice : its first one) — cached by
        its name and content (a card is never mutated : the read path hashes each line once), read-only """
    return _card_lines(card.name, card.content)

@functools.lru_cache(maxsize = 4096)
def _card_lines(name, content):
    lines = {}
    for i, line in enumerate(line for line in content.split('\n') if line.strip()):
        lines.setdefault(line_key(name, line), (i, line))
    return MappingProxyType(lines)

class CardIndex:
    def __init__(self, path = None):
        self.path   = path
        self.vectors    = open_vector_index(path, 'key', label = 'cards')
        self.updated    = False

    def __len__(self):
        return len(self.vectors)

    def __repr__(self):
        return '<CardIndex lines={}>'.format(len(self.vectors))

    ##############################
    #         Embeddings         #
    ##############################

    def missing(self, cards, model):
        """ `[(key, card name, text)]` : the lines of `cards` without a vector of `model` """
        missing = []
        for card in cards:
            for key, (_, line) in card_lines(card).items():
                if key in self.vectors and self.vectors.get(key)['model'] == model: continue
                missing.append((key, card.name, line_text(card.name, line)))
        return missing

    def insert(self, lines, vectors, model):
        """ (Re-)inserts the vectors of `lines` (`[(key, card name, text)]`, their stale vectors replaced) """
        stale = [key for key, _, _ in lines if key in self.vectors]
        if stale: self.vectors.multi_pop(stale)
        self.vectors.multi_insert([
            {'key' : key, 'card' : name, 'model' : model} for key, name, _ in lines
        ], vectors = np.asarray(vectors, dtype = 'float32'))
        self.updated = True

    def prune(self, cards):
        """ Drops the vectors of the lines that no card of `cards` (the whole state) has anymore """
        keys  = {key for card in cards for key in card_lines(card)}
        stale = [key for key in self.vectors.column('key') if key not in keys]
        if stale:
            self.vectors.multi_pop(stale)
            self.updated = True

    def line_scores(self, queries, cards):
        """ `{card name : [(line index, line, score)]}` : the lines of `cards` with a vector, scored by
            their best query of the `(n, dim)` `queries` (in card order) """
        lines = [(card.name, i, line, key) for card in cards for key, (i, line) in card_lines(card).items()]
        rows  = self.vectors.rows([key for *_, key in lines]) if lines else np.zeros((0, ), dtype = 'int64')
        kept  = [(entry, row) for entry, row in zip(lines, rows) if row >= 0]
        if not kept: return {}

        scores = np.asarray(self.vectors.vectors.score(np.asarray(queries, dtype = 'float32'), [row for _, row in kept]))
        scores = scores.max(axis = 0)
        result = {}
        for ((name, i, line, _), _), score in zip(kept, scores):
            result.setdefault(name, []).append((i, line, float(score)))
        return result

    def search(self, queries, cards, *, k = None):
        """ `[(name, score)]` : the `k` best `cards` for the `(n, dim)` `queries`, a card scored by its
            best line (and its best query : the fusion of the per-message searches), best first """
        scores = {
            name : max(score for _, _, score in lines) for name, lines in self.line_scores(queries, cards).items()
        }
        return sorted(scores.items(), key = lambda item: (-item[1], item[0]))[: k]

    def nearest(self, card, cards):
        """ `(other, score)` : the card of `cards` nearest to `card` (the cosine of the centroids of their
            lines), `None` when `card` has no vector or no other card has one """
        center = self._centroid(card)
        if center is None: return None

        best = None
        for other in cards:
            if other.name == card.name: continue
            vector = self._centroid(other)
            if vector is None: continue
            score = float(center @ vector)
            if best is None or score > best[1]: best = (other.name, score)
        return best

    def _centroid(self, card):
        """ The normalized mean of the vectors of the lines of `card` (`None` without vector) """
        rows = self.vectors.rows(list(card_lines(card)))
        rows = rows[rows >= 0]
        if not len(rows): return None
        center = np.asarray(self.vectors.vectors[rows], dtype = 'float32').mean(axis = 0)
        norm   = np.linalg.norm(center)
        return center / norm if norm > 0 else None

    ##############################
    #        Lexical link        #
    ##############################

    def link(self, cards, text):
        """ The names of the `cards` whose name or an alias appears in `text` (whole words), in order of
            first appearance """
        text = ' {} '.format(normalize(text or ''))
        found = []
        for card in cards:
            positions = [
                text.find(' {} '.format(form)) for form in surface_forms(card) if form
            ]
            positions = [position for position in positions if position >= 0]
            if positions: found.append((min(positions), card.name))
        return [name for _, name in sorted(found)]

    def save(self):
        if self.path and self.updated and len(self.vectors):
            self.vectors.save()
            self.updated = False

def surface_forms(card):
    """ The normalized forms of a card : its name (dashes as spaces) and its aliases """
    return [normalize(card.name.replace('-', ' '))] + [normalize(alias) for alias in card.aliases]
