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

""" The repetition of an answer (`models/nlu/repetition.py`) : runs of words found in earlier answers, the share of the
answer, of its last paragraph, the paragraphs at least half repeated, the main source """

from models.nlu import repetition
from models.nlu.repetition import N, coverage, ngrams, paragraphs, repeats, words

SENTENCE    = 'la confiance ne se décrète pas elle se construit jour après jour entre nous'
OTHER       = 'aujourd hui nous parlons de tout autre chose sans aucun lien avec le reste'

def test_words_and_runs():
    assert words("C'est l'ÉTÉ !") == ['c', 'est', 'l', 'été']
    tokens = words(SENTENCE)
    assert len(ngrams(tokens, N)) == len(tokens) - N + 1 and ngrams(tokens[: N - 1], N) == set()
    assert coverage(tokens, ngrams(tokens, N)) == 1. and coverage(tokens, set()) == 0.
    assert coverage(tokens[: N - 1], ngrams(tokens, N)) == 0.

def test_paragraphs():
    assert paragraphs('Un.\n\n\nDeux.\n  \nTrois.\n\n?') == ['Un.', 'Deux.', 'Trois.']

def test_nothing_repeated():
    assert repeats(OTHER, [('a1', SENTENCE)]) is None
    assert repeats(OTHER, []) is None
    assert repeats('trop court', [('a1', 'trop court')]) is None

def test_a_repeated_last_paragraph():
    text   = OTHER + '\n\n' + SENTENCE
    result = repeats(text, [('a1', OTHER[: 20]), ('a2', 'Bonjour.\n\n' + SENTENCE)])
    assert result['source'] == 'a2' and result['paragraphs'] == [1] and result['tail'] == 1.
    assert 0 < result['ratio'] < 1 and result['source_ratio'] == result['ratio']

def test_a_whole_answer_repeated():
    result = repeats(SENTENCE, [('a1', SENTENCE)])
    assert result == {'ratio' : 1., 'tail' : 1., 'paragraphs' : [0], 'source' : 'a1', 'source_ratio' : 1.}
    assert repetition.N == N
