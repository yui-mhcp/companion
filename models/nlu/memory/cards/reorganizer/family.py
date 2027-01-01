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
    `FamilyView` : the family of a card as the questions of the reorganizer show it (no LLM) — the **destinations** of
    its lines, `{displayed name : [lines]}` : every other card of its family but its ancestors (a line never goes back
    up), the card itself (`own`, never a root : its lines are of every topic), and the themes of the card without card
    yet (`themes`).

    A card is shown by its title (`titles` : its name, and its description when it says more), with some of its lines,
    bare (neither bullet nor theme, never a pointer). `candidates` : the cards nearest to the lines asked — the mean of
    their `TOP` best lines, encoded alone (without the name of their card, unlike the index of the store).
"""

import threading

import numpy as np

from ..compact import is_plain
from ..store.grouping import ancestors, pointer_lines
from ..themer.toolkit import bare_line

# the best lines of a card its nearness is the mean of
TOP     = 2

class Encoder:
    """ The normalized embeddings of texts by `embed` (`texts -> (n, dim)`), each one computed once """
    def __init__(self, embed):
        self.embed  = embed
        self._cache = {}
        self._lock  = threading.Lock()

    def __call__(self, texts):
        with self._lock:
            missing = [text for text in dict.fromkeys(texts) if text not in self._cache]
            if missing:
                vectors = np.asarray(self.embed(missing), dtype = 'float32')
                norms   = np.linalg.norm(vectors, axis = -1, keepdims = True)
                self._cache.update(zip(missing, vectors / np.where(norms > 0., norms, 1.)))
            return np.stack([self._cache[text] for text in texts])

class FamilyView:
    """
        Arguments :
            - state / name  : the card `name` of the `CardState` `state`
            - names     : the `WriterPrompts` (the displayed names)
            - encode    : an `Encoder`
            - numbered  : the indices of the lines of the card to sort
            - k / k_all : the cards offered to a question : the `k` nearest, all of them up to `k_all`
            - examples  : the lines shown with a card
    """
    def __init__(self, state, name, *, names, encode, numbered, k = 8, k_all = 20, examples = 2):
        self.card       = state.cards[name]
        self.display    = names.display(name)
        self.is_root    = self.card.parent is None
        self.encode     = encode
        self.numbered   = list(numbered)
        self.k, self.k_all, self.examples   = k, k_all, examples

        root, above = state.root_of(name), set(ancestors(state, name))
        self.cards  = {}
        self.titles = {}
        for card in [state.cards[root]] + list(state.family(root)):
            display = names.display(card.name)
            self.titles[display] = '`{}`{}'.format(display, '' if is_plain(card) else ' ({})'.format(card.description))
            if card.name == name or card.name in above: continue
            pointers = set(pointer_lines(card, state, names))
            self.cards[display] = [bare_line(line) for i, line in enumerate(card.lines) if i not in pointers]
        self.themes = {}

    def __repr__(self):
        return '<FamilyView card={} cards={} themes={}>'.format(self.display, len(self.cards), len(self.themes))

    def text(self, i):
        """ The line `i` of the card, bare """
        return bare_line(self.card.lines[i])

    def add_theme(self, theme, indices):
        """ A theme of the card without card yet becomes a destination, with the lines `indices` """
        self.themes[theme] = [self.text(i) for i in indices]
        self.titles.setdefault(theme, '`{}`'.format(theme))

    def own(self, asked = ()):
        """ The card itself as a destination, without the lines `asked` (`{}` : a root) """
        if self.is_root: return {}
        return {self.display : [self.text(i) for i in self.numbered if i not in asked]}

    def without(self, target, i):
        """ `{target : its lines}`, the line `i` left out """
        text = self.text(i)
        return {target : [line for line in self.themes.get(target, None) or self.cards.get(target, []) if line != text]}

    def central_line(self, lines):
        """ The line of `lines` nearest to their mean, the first one on a tie (always with two lines : rounded) """
        vectors = self.encode(lines)
        return lines[int(np.round(vectors @ vectors.mean(axis = 0), 4).argmax())]

    def candidates(self, cards, texts, *, keep = ()):
        """ `{card : [example lines]}` of `cards` in alphabetical order : the nearest to the lines `texts`,
            the card itself and those of `keep` always, each with its lines nearest to `texts` """
        k       = self.k if len(cards) > self.k_all else len(cards)
        vectors = self.encode(texts)
        scores  = {name : self.encode(lines) @ vectors.T for name, lines in cards.items() if lines}
        near    = lambda name: -float(np.sort(scores[name], axis = 0)[::-1][: TOP].mean())
        chosen  = sorted(scores, key = near)[: k]
        if self.display in scores and self.display not in chosen: chosen.append(self.display)
        shown   = {name : [cards[name][i] for i in np.argsort(-scores[name].max(axis = 1))[: self.examples]] for name in chosen}
        for name in keep:
            if name not in shown: shown[name] = cards[name][: self.examples]
        return dict(sorted(shown.items()))
