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

""" `models.nlu.processors.repetition_guard` : the penalties of the guard on token sequences (no model) """

import pickle

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from models.nlu.processors import RepetitionGuard, guard_tokens
from models.nlu.processors.repetition_guard import LETTER, LEAD, TRAIL, word_flags

PROMPT  = [100, 101, 102]
VOCAB   = 200

def _step(guard, generated, vocab = VOCAB, logits = None):
    """ Calls `guard` on the request `PROMPT + generated` : `{token : penalty}` subtracted from zero logits """
    logits = torch.zeros(1, 1, vocab) if logits is None else logits
    guard(0, logits, [PROMPT + list(generated)], None, None)
    return {i : round(-float(v), 4) for i, v in enumerate(logits[0, 0]) if v}

def _replay(guard, histories):
    """ The penalties of each call, the history of each call given (the prompt first) """
    return [_step(guard, history) for history in [[]] + list(histories)]

def test_a_run_is_penalized_from_allowed_tokens():
    guard = RepetitionGuard([[1, 2, 3, 4, 5, 6]], multiplier = 1., base = 2., allowed = 2, stale = 0)
    steps = _replay(guard, [[1], [1, 2], [1, 2, 3], [1, 2, 3, 4]])
    assert steps == [{}, {}, {3 : 1.}, {4 : 2.}, {5 : 4.}]

def test_a_run_never_crosses_two_answers():
    guard = RepetitionGuard([[1, 2], [3, 4]], multiplier = 1., base = 2., allowed = 2, stale = 0)
    # `1 2` then `3` : a run of the first answer would continue with the second one, it does not
    assert _replay(guard, [[1], [1, 2]]) == [{}, {}, {}]

def test_a_run_of_two_answers_penalizes_both_continuations():
    guard = RepetitionGuard([[1, 2, 3], [1, 2, 9]], multiplier = 1., base = 2., allowed = 2, stale = 0)
    assert _replay(guard, [[1], [1, 2]])[-1] == {3 : 1., 9 : 1.}

def test_protected_tokens_and_cap():
    guard = RepetitionGuard([[1, 2, 3]], multiplier = 1., base = 2., allowed = 2, stale = 0, protected = [3])
    assert _replay(guard, [[1], [1, 2]])[-1] == {}

    guard = RepetitionGuard([[1] * 30 + [5]], multiplier = 1., base = 2., allowed = 2, stale = 0, cap = 10.)
    assert max(_replay(guard, [[1] * 20])[-1].values()) == 10.

def test_paragraph_openings():
    guard = RepetitionGuard(
        openings = [[10, 11, 12, 13], [10, 14]], breaks = [99], opening_multiplier = 1., opening_base = 2.,
        opening_allowed = 2, stale = 0
    )
    steps = _replay(guard, [[10], [10, 11], [10, 11, 20], [10, 11, 20, 99], [10, 11, 20, 99, 10]])
    assert steps == [
        {},                         # the start of the answer : a single token is never penalized
        {11 : 1., 14 : 1.},         # `10` : the openings of both paragraphs
        {12 : 2.},
        {},                         # diverged
        {},                         # a new paragraph
        {11 : 1., 14 : 1.}
    ]

def test_openings_are_limited_to_the_start_of_a_paragraph():
    opening = list(range(10, 20))
    guard   = RepetitionGuard(openings = [opening], opening_multiplier = 1., opening_base = 1., opening_tokens = 4, stale = 0)
    steps   = _replay(guard, [opening[: i] for i in range(1, 6)])
    assert [bool(step) for step in steps] == [False, True, True, True, False, False]

def test_a_stale_history_penalizes_the_same_positions():
    """ A history missing the token sampled at the previous call (an overlapping runtime) : the same targets """
    exact  = RepetitionGuard([[1, 2, 3, 4, 5, 6]], multiplier = 1., base = 2., allowed = 2)
    stale  = RepetitionGuard([[1, 2, 3, 4, 5, 6]], multiplier = 1., base = 2., allowed = 2)
    sampled = [1, 2, 3, 4]
    assert _replay(exact, [sampled[: i] for i in range(1, 5)]) == _replay(stale, [sampled[: i - 1] for i in range(1, 5)])

    exact  = RepetitionGuard(openings = [[10, 11, 12]], opening_multiplier = 1., opening_base = 2.)
    stale  = RepetitionGuard(openings = [[10, 11, 12]], opening_multiplier = 1., opening_base = 2.)
    assert _replay(exact, [[10], [10, 11]]) == _replay(stale, [[], [10]])

def _end_probability(guard, temperature, end = 7):
    torch.manual_seed(0)
    logits = torch.randn(1, 1, 12)
    logits[..., 4] = 6.         # the copy dominates
    logits[..., end] = 3.       # the end of the message is second
    before = logits.clone()
    for history in ([], [1], [1, 2]): guard(0, logits if history == [1, 2] else logits.clone(), [PROMPT + history], None, None)
    if temperature > 0:
        p = lambda l: torch.softmax(l.float() / temperature, -1)[0, 0, end]
    else:
        p = lambda l: l[0, 0, end] - torch.cat([l[0, 0, : end], l[0, 0, end + 1 :]]).max()
    return float(p(before)), float(p(logits))

@pytest.mark.parametrize('temperature', [0.7, 0.])
def test_eos_neutral_keeps_the_end_of_the_message(temperature):
    kwargs = {'multiplier' : 1., 'base' : 2., 'allowed' : 2, 'stale' : 0, 'ends' : [7], 'temperature' : temperature}
    before, after = _end_probability(RepetitionGuard([[1, 2, 4]], eos_neutral = True, ** kwargs), temperature)
    assert after == pytest.approx(before, abs = 1e-5)
    # without it, the end of the message takes the mass of the penalized copy
    before, after = _end_probability(RepetitionGuard([[1, 2, 4]], ** kwargs), temperature)
    assert after > before

def test_the_ends_are_protected():
    guard = RepetitionGuard([[1, 2, 7]], multiplier = 1., base = 2., allowed = 2, stale = 0, ends = [7, -1, None])
    assert guard.ends == (7, ) and 7 in guard.protected
    assert _replay(guard, [[1], [1, 2]])[-1] == {}

def test_from_texts_and_active():
    encode = lambda text: [int(word) for word in text.split()]
    paragraphs = lambda text: text.split('\n\n')
    guard  = RepetitionGuard.from_texts(['1 2 3\n\n4 5', '', '6'], encode = lambda t: encode(t.replace('\n', ' ')), paragraphs = paragraphs)
    assert list(guard.source) == [1, 2, 3, 4, 5, -1, 6]
    assert guard.openings == [(1, 2, 3), (4, 5), (6, )]
    assert not guard.active
    assert RepetitionGuard.from_texts(['1 2'], encode = encode, paragraphs = paragraphs, multiplier = 1.).active
    assert not RepetitionGuard([], multiplier = 1., opening_multiplier = 1.).active

def test_pickled_with_its_state():
    guard = RepetitionGuard([[1, 2, 3, 4]], multiplier = 1., base = 2., allowed = 2, stale = 0)
    _replay(guard, [[1], [1, 2]])
    clone = pickle.loads(pickle.dumps(guard))
    assert _step(clone, [1, 2, 3]) == _step(guard, [1, 2, 3])

def test_guard_tokens():
    class Tokenizer:
        vocab_size  = 5
        texts       = ['a', '.\n\n', '<|im_end|>', '\n', '<b c>']
        def decode_ids(self, i): return self.texts[i]

    breaks, protected, words = guard_tokens(Tokenizer())
    assert breaks == {1} and protected == {2}
    assert list(words) == [word_flags(text) for text in Tokenizer.texts]

@pytest.mark.parametrize('text, flags', [
    (' Bonjour', LETTER | LEAD), ('jour', LETTER), ('-être', 0), ('://', 0), ('7', 0), (' 0', LEAD),
    ('.\n\n', TRAIL), (' ', LEAD | TRAIL), ('\ufffd', 0)
])
def test_word_flags(text, flags):
    assert word_flags(text) == flags


# the start of a word : a token of `_TEXTS` (its id = its index) is penalized only where it starts a word
_TEXTS  = ['', 'Bon', 'jour', ' tout', ' le', ' monde', ' lien', ' https', '://', 'exemple', '.fr', ' ', '0', '6',
           ' et', 'Cou', 'cou', ' !', ' Ça', ' va', 'l', "'", 'homme']
_WORDS  = np.array([word_flags(text) for text in _TEXTS], dtype = 'uint8')

def _ids(* texts):
    return [_TEXTS.index(text) for text in texts]

def test_a_run_is_penalized_at_the_start_of_a_word():
    source = _ids('Bon', 'jour', ' tout', ' le', ' monde')
    kwargs = {'multiplier' : 1., 'base' : 2., 'allowed' : 1, 'stale' : 0}
    steps  = _replay(RepetitionGuard([source], words = _WORDS, ** kwargs), [source[: i] for i in range(1, 4)])
    # `jour` continues `Bon` : the penalty falls on ` tout`, with the length the run reached
    assert steps == [{}, {}, {source[2] : 2.}, {source[3] : 4.}]
    steps  = _replay(RepetitionGuard([source], words = _WORDS, word_boundaries = False, ** kwargs), [source[: 1]])
    assert steps[-1] == {source[1] : 1.}

def test_a_copied_url_or_number_stays_exact():
    source = _ids(' lien', ' https', '://', 'exemple', '.fr', ' ', '0', '6', ' ', '0', '6', ' et', 'l', "'", 'homme')
    kwargs = {'multiplier' : 1., 'base' : 1., 'allowed' : 1, 'stale' : 0}
    steps  = _replay(RepetitionGuard([source], words = _WORDS, ** kwargs), [source[: i] for i in range(1, len(source))])
    assert {token for step in steps for token in step} == set(_ids(' https', ' et'))
    steps  = _replay(
        RepetitionGuard([source], words = _WORDS, word_boundaries = False, ** kwargs), [source[: i] for i in range(1, len(source))]
    )
    assert set(_ids('://', 'exemple', '0', '6', 'homme')) <= {token for step in steps for token in step}

def test_an_opening_is_penalized_at_the_start_of_a_word():
    opening = _ids('Cou', 'cou', ' !', ' Ça', ' va')
    guard   = RepetitionGuard(openings = [opening], words = _WORDS, opening_multiplier = 1., opening_base = 2., stale = 0)
    steps   = _replay(guard, [opening[: i] for i in range(1, 4)])
    # `cou` continues the word, ` !` is no word : the first penalty falls on ` Ça` (m = 4)
    assert steps == [{}, {}, {}, {opening[3] : 4.}]

def test_a_stale_history_penalizes_the_same_word_starts():
    source  = _ids('Bon', 'jour', ' tout', ' le', ' monde')
    kwargs  = {'multiplier' : 1., 'base' : 2., 'allowed' : 1, 'words' : _WORDS}
    exact   = RepetitionGuard([source], stale = 0, ** kwargs)
    stale   = RepetitionGuard([source], ** kwargs)
    assert _replay(exact, [source[: i] for i in range(1, 4)]) == _replay(stale, [source[: i - 1] for i in range(1, 4)])

    opening = _ids('Cou', 'cou', ' !', ' Ça', ' va')
    kwargs  = {'opening_multiplier' : 1., 'opening_base' : 2., 'words' : _WORDS}
    exact   = RepetitionGuard(openings = [opening], stale = 0, ** kwargs)
    stale   = RepetitionGuard(openings = [opening], ** kwargs)
    assert _replay(exact, [opening[: i] for i in range(1, 4)]) == _replay(stale, [opening[: i - 1] for i in range(1, 4)])

def test_the_flags_of_the_vocabulary_are_not_pickled():
    words = np.full(100_000, LETTER | LEAD, dtype = 'uint8')
    guard = RepetitionGuard([[1, 2, 3, 4]], words = words, multiplier = 1.)
    assert len(pickle.dumps(guard)) < 10_000


# --- `measure` : the penalties replayed on the generated tokens ---------------------------------------

_MEASURED = {
    'multiplier' : 1., 'base' : 2., 'allowed' : 2, 'opening_multiplier' : 1., 'opening_base' : 2., 'opening_allowed' : 2
}

@pytest.mark.parametrize('stale', [0, 1])
@pytest.mark.parametrize('tokens', [
    [1, 2, 3, 4, 5, 6], [1, 2, 3, 9, 8, 7], [9, 2, 3, 4, 9, 9, 9], [7, 50, 1, 2, 3], [9]
])
def test_measure_replays_the_penalties_of_the_runtime(stale, tokens):
    """ The same penalties as those subtracted from the logits, the runtime giving its history `stale` tokens late """
    build = lambda: RepetitionGuard([[1, 2, 3, 4, 5, 6]], openings = [[1, 2, 3]], breaks = [50], stale = stale, ** _MEASURED)
    guard = build()
    steps = [_step(guard, tokens[: max(0, i - stale)]) for i in range(len(tokens) + 1)]
    highest = [max(step.values(), default = 0.) for step in steps]

    assert build().measure(tokens) == {
        'steps' : len(tokens), 'penalized' : sum(1 for v in highest[: -1] if v),
        'left'  : sum(1 for step, token in zip(steps, tokens) if step and token not in step),
        'max'   : max(highest[: -1]), 'tail' : max(highest[: -1][-3 :]), 'end' : highest[-1]
    }

def test_measure_tells_a_copy_from_an_answer_leaving_it():
    guard = RepetitionGuard([[1, 2, 3, 4, 5, 6]], multiplier = 1., base = 2., allowed = 2, stale = 0)
    assert guard.measure([1, 2, 3, 4]) == {'steps' : 4, 'penalized' : 2, 'left' : 0, 'max' : 2., 'tail' : 2., 'end' : 4.}
    assert guard.measure([1, 2, 9, 9, 9, 9]) == {'steps' : 6, 'penalized' : 1, 'left' : 1, 'max' : 1., 'tail' : 0., 'end' : 0.}

def test_measure_leaves_the_end_of_the_message_out_and_the_guard_unchanged():
    guard = RepetitionGuard([[1, 2, 3, 4]], multiplier = 1., base = 2., allowed = 2, stale = 0, ends = [90])
    _replay(guard, [[1], [1, 2]])
    before = guard.penalties()

    record = guard.measure([1, 2, 90])
    assert record == guard.measure([1, 2]) and record['steps'] == 2 and record['end'] == 1.
    assert before and guard.penalties() == before
    assert guard.measure([]) == {'steps' : 0, 'penalized' : 0, 'left' : 0, 'max' : 0., 'tail' : 0., 'end' : 0.}
