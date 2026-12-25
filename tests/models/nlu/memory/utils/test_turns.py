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

""" The turns of a session (``models.nlu.memory.utils.turns``) : a turn is opened by a user message
(the copies of a resumed session excluded) and holds the messages following it. """

from types import SimpleNamespace

from models.nlu.memory.utils import (
    TokenCounter, is_turn_message, turn_messages, last_turn_message, turn_of, answer_of,
    history_before, group_turns, message_get, message_text, turn_user, last_user_metadata
)

from .._helpers import T0, FakeTokenizer, open_session


def _session():
    """ `user a -> assistant -> tool -> user b -> assistant` """
    conv, session = open_session()
    session.add_message(text = 'a', role = 'user', time = T0)
    session.add_message(text = 'answer to a', role = 'assistant', time = T0)
    session.add_message(text = 'tool output', role = 'tool', time = T0)
    session.add_message(text = 'b', role = 'user', time = T0 + 1)
    session.add_message(text = 'answer to b', role = 'assistant', time = T0 + 1)
    return session

def test_turn_messages_exclude_the_copies():
    session = _session()
    users   = [m for m in session.messages if m.role == 'user']
    assert turn_messages(session) == users and all(is_turn_message(m) for m in users)
    assert not is_turn_message(session.messages[1])

    copy, = session.add_copies([users[0]])
    assert copy.copied_from is not None and not is_turn_message(copy)
    assert turn_messages(session) == users and last_turn_message(session) is users[-1]

def test_last_turn_message_of_an_empty_session():
    _, session = open_session()
    assert last_turn_message(session) is None and turn_messages(session) == []

def test_turn_of_and_answer_of():
    session = _session()
    a, answer_a, tool, b, answer_b = session.messages

    assert turn_of(session, a) == [a, answer_a, tool] and turn_of(session, b) == [b, answer_b]
    assert answer_of(session, a) is answer_a and answer_of(session, b) is answer_b

    # not answered yet / not in the session
    c = session.add_message(text = 'c', role = 'user', time = T0 + 2)
    assert turn_of(session, c) == [c] and answer_of(session, c) is None
    _, other = open_session('c2')
    assert turn_of(other, a) == [] and answer_of(other, a) is None

def test_history_before():
    session = _session()
    b = session.messages[3]
    assert history_before(session, b) == session.messages[:3]
    assert history_before(session, session.messages[0]) == []

def test_group_turns():
    session = _session()
    a, answer_a, tool, b, answer_b = session.messages
    assert group_turns(session.messages) == [[a, answer_a, tool], [b, answer_b]]
    # leading non-user messages form a turn of their own
    assert group_turns([answer_a, tool, b, answer_b]) == [[answer_a, tool], [b, answer_b]]
    assert group_turns([]) == []


# --- messages ----------------------------------------------------------------------

def test_message_text_and_fields():
    session = _session()
    assert message_text(session.messages[0]) == 'a' and message_get(session.messages[0], 'role') == 'user'
    assert message_text('raw') == 'raw'

    # a message `dict` : its text, or the text parts of its content
    assert message_text({'role' : 'user', 'text' : 'hi'}) == 'hi'
    assert message_text({'role' : 'user', 'content' : 'hi'}) == 'hi'
    assert message_text({'role' : 'user', 'content' : [{'type' : 'text', 'text' : 'hi'}, {'type' : 'image', 'image' : 'x.png'}]}) == 'hi'
    assert message_get({'role' : 'tool'}, 'role') == 'tool' and message_get({}, 'user', 'x') == 'x'


# --- TokenCounter ------------------------------------------------------------------

def test_token_counter_with_tokenizer():
    session = _session()
    counter = TokenCounter(FakeTokenizer())
    assert counter.count(session.messages[1]) == 3                     # `answer to a`
    assert counter.count_text('') == 0

def test_token_counter_estimates_without_tokenizer():
    session = _session()
    counter = TokenCounter()
    # ~4 characters per token, rounded up
    assert counter.count(session.messages[0]) == 1                     # `a`
    assert counter.count(session.messages[1]) == 3                     # `answer to a` : 11 chars
    assert counter.count_text('x' * 8) == 2 and counter.count_text('x' * 9) == 3

def test_token_counter_caches_by_message_id():
    session = _session()

    class _Counting(FakeTokenizer):
        calls = 0
        def tokenize(self, text):
            _Counting.calls += 1
            return super().tokenize(text)

    counter = TokenCounter(_Counting())
    for _ in range(3): counter.count(session.messages[1])
    assert _Counting.calls == 1

def test_token_counter_with_a_measure():
    """ A message measured as it is rendered (e.g. `BaseLLM.count_message`) rather than by its text """
    session = _session()
    counter = TokenCounter(FakeTokenizer(), measure = lambda message: 100)
    assert counter.count(session.messages[1]) == 100 and counter.count_text('a b') == 2

def test_turn_user_prefers_the_kwarg_of_the_turn():
    _, session = open_session()
    session.add_message(text = 'a', role = 'user', user = 'anna', time = T0)
    assert turn_user(SimpleNamespace(session = session, kwargs = {})) == 'anna'
    assert turn_user(SimpleNamespace(session = session, kwargs = {'user' : 'pazu'})) == 'pazu'

def test_last_user_metadata_skips_the_messages_without_it():
    _, session = open_session()
    assert last_user_metadata(session, 'lang') is None
    session.add_message(text = 'a', role = 'user', time = T0, metadata = {'lang' : 'en', 'agent' : 'Totoro'})
    session.add_message(text = 'answer', role = 'assistant', time = T0, metadata = {'lang' : 'fr'})
    session.add_message(text = 'b', role = 'user', time = T0 + 1, metadata = {'agent' : 'Totoro'})
    assert last_user_metadata(session, 'lang') == 'en' and last_user_metadata(session, 'agent') == 'Totoro'


# --- heard messages and exchanges ----------------------------------------------------------

def _room():
    """ `a -> answer -> heard h1, h2 -> b -> answer -> heard h3` (the heard messages : `BaseLLM.observe`) """
    from models.nlu.conversations import HEARD

    conv, session = open_session()
    session.add_message(text = 'a', role = 'user', user = 'anna', time = T0)
    session.add_message(text = 'answer to a', role = 'assistant', time = T0)
    session.add_message(text = 'h1', role = 'user', user = 'pazu', time = T0 + 1, metadata = {HEARD : True})
    session.add_message(text = 'h2', role = 'user', user = 'sophie', time = T0 + 2, metadata = {HEARD : True})
    session.add_message(text = 'b', role = 'user', user = 'anna', time = T0 + 3)
    session.add_message(text = 'answer to b', role = 'assistant', time = T0 + 3)
    session.add_message(text = 'h3', role = 'user', user = 'pazu', time = T0 + 4, metadata = {HEARD : True})
    return session

def test_a_heard_message_is_not_a_turn():
    from models.nlu.memory.utils import is_heard

    session = _room()
    a, _, h1, h2, b, _, h3 = session.messages
    assert turn_messages(session) == [a, b] and last_turn_message(session) is b
    assert is_heard(h1) and is_heard(h1.to_json()) and not is_heard(a)
    # the turn of `a` ends at the next user message, heard or not : the answer of a turn is unchanged
    assert answer_of(session, a).text == 'answer to a' and turn_of(session, a) == session.messages[:2]

def test_the_heard_messages_join_the_next_exchange():
    from models.nlu.memory.utils import exchange_key, exchanges, exchange_of, waits_for_turn

    session = _room()
    a, answer_a, h1, h2, b, answer_b, h3 = session.messages
    groups  = group_turns(session.messages)
    assert groups == [[a, answer_a], [h1, h2, b, answer_b], [h3]]
    assert [exchange_key(group) for group in groups] == [a, b, h3]
    assert list(exchanges(session)) == [str(a.id), str(b.id), str(h3.id)]
    assert exchange_of(session, h2) == groups[1] and exchange_of(session, b.id) == groups[1]
    assert [waits_for_turn(group) for group in groups] == [False, False, True]

def test_exchanges_without_heard_messages_are_the_turns():
    session = _session()
    groups  = group_turns(session.messages)
    assert [group[0] for group in groups] == turn_messages(session)
    assert all(group == turn_of(session, group[0]) for group in groups)
