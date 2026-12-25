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

""" The retrieval query of a turn (`utils/query.py`) : the window (the previous user messages, then the query of the
turn), its text, its vector — the embedding of its text, or the embeddings of its messages mixed (`weight` for the
query of the turn) — and the short queries """

from types import SimpleNamespace

import numpy as np
import pytest

from models.nlu.memory.utils import is_short_query, query_messages, query_text, query_vector

# one direction per text (a unit vector scaled : the mix normalizes each message first)
VECTORS = {
    'Je pense à Nausicaä'    : np.array([[3., 0., 0.]], dtype = 'float32'),
    'Et le jardin ?'    : np.array([[0., 2., 0.]], dtype = 'float32'),
    'Bonjour'           : np.array([[0., 0., 1.]], dtype = 'float32')
}

def _turn(messages, query = None):
    session = SimpleNamespace(messages = [SimpleNamespace(role = role, text = text) for role, text in messages])
    return SimpleNamespace(session = session, query = query)

def _embed(calls):
    def embed(text):
        calls.append(text)
        return VECTORS.get(text, np.array([[1., 1., 1.]], dtype = 'float32'))
    return embed

def test_the_window():
    turn = _turn([('user', 'Bonjour'), ('assistant', 'Salut'), ('user', 'Je pense à Nausicaä'), ('assistant', 'Ah ?')], 'Et le jardin ?')
    assert query_messages(turn) == ['Je pense à Nausicaä', 'Et le jardin ?']
    assert query_messages(turn, 2) == ['Bonjour', 'Je pense à Nausicaä', 'Et le jardin ?']
    assert query_messages(turn, 0) == ['Et le jardin ?']
    assert query_text(turn) == 'Je pense à Nausicaä\nEt le jardin ?'

def test_the_vector_of_the_text():
    """ Without weight : the embedding of the text of the window (the messages joined) """
    calls = []
    turn  = _turn([('user', 'Je pense à Nausicaä')], 'Et le jardin ?')
    query_vector(turn, _embed(calls))
    assert calls == ['Je pense à Nausicaä\nEt le jardin ?']

def test_the_mixed_vector():
    """ With a weight : each message embedded and normalized, the query of the turn weighing `weight`, the mean of the
        previous ones the rest, the mix normalized """
    calls  = []
    turn   = _turn([('user', 'Bonjour'), ('user', 'Je pense à Nausicaä')], 'Et le jardin ?')
    vector = query_vector(turn, _embed(calls), query_turns = 2, weight = 0.75)
    assert calls == ['Bonjour', 'Je pense à Nausicaä', 'Et le jardin ?']
    expected = np.array([0.125, 0.75, 0.125], dtype = 'float32')
    assert vector.shape == (1, 3) and vector.dtype == np.float32
    np.testing.assert_allclose(vector[0], expected / np.linalg.norm(expected), rtol = 1e-6)

    # the query weighing everything : its own direction
    np.testing.assert_allclose(query_vector(turn, _embed([]), weight = 1.)[0], [0., 1., 0.], atol = 1e-6)

@pytest.mark.parametrize('messages, query, expected', [
    ([], 'Et le jardin ?', ['Et le jardin ?']),                               # no previous message : the query alone
    ([('user', 'Je pense à Nausicaä')], None, ['Je pense à Nausicaä']),       # no query : the text of the window
])
def test_the_mixed_vector_without_two_messages(messages, query, expected):
    calls = []
    query_vector(_turn(messages, query), _embed(calls), weight = 0.75)
    assert calls == expected

def test_no_message():
    assert query_vector(_turn([], None), _embed([])) is None
    assert query_vector(_turn([('assistant', 'Salut')], ''), _embed([]), weight = 0.75) is None

def test_a_short_query():
    assert is_short_query(_turn([], 'Merci !'), 3) and not is_short_query(_turn([], 'Et le jardin ?'), 3)
    assert not is_short_query(_turn([], 'Merci'), None)
