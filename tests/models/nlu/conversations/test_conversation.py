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

""" Tests for :class:`models.nlu.conversations.conversation.Conversation` and its lazy ``History``.

Covers the basic views (id / directory layout), `declare`, the session
**resolution** matrix (new session, explicit session id, inactivity, resumption
of a closed session by copies), ``close_session``, the session listing (``session_ids`` /
``iter_sessions``, chronological even with collision suffixes), the ``history`` scopes (a ``list``
for ``session``, a lazy backward ``History`` for ``conversation``), the rollback state of an aborted
turn, the bounded cache of the closed sessions of a persisted conversation, and the
``config.json`` round-trip (``save`` / ``load``).

Every time is injected (``now``) : see ``_base.T0``. The end-to-end on-disk scenarios (through the
``ConversationManager``) live in ``test_persistence.py``.
"""

import os

import pytest

from utils import dump_json, load_json
from models.nlu.conversations import (
    Conversation, ConversationManager, History, Session, SESSION, CONVERSATION, EXPLICIT, INACTIVITY,
    DM, GROUP, DM_PARTICIPANT, KIND_MISMATCH, TurnRefused
)
from models.nlu.conversations import conversation as conversation_module

from ._base import T0, T0_ID, MINUTE, HOUR, make_conv, fill_session, persist, texts

INACTIVITY_GAP = 30 * MINUTE


def _open(conv, now, turns = 1, ** kwargs):
    """ Resolve the session of a turn at `now`, then add `turns` turns to it (like a live turn). """
    session, closed = conv.resolve_session(now, ** kwargs)
    fill_session(session, turns, start = now)
    return session, closed


# --- basics ------------------------------------------------------------------------

def test_id_is_stringified():
    assert Conversation(id = 42).id == '42'

def test_default_id_is_unique():
    first, second = Conversation(), Conversation()
    assert isinstance(first.id, str) and first.id != second.id

def test_in_memory_conversation():
    conv = Conversation(id = 'c1')
    assert not conv.is_persisted
    assert conv.conv_dir is None
    assert conv.get_session_dir('s') is None
    assert conv.save() is None

def test_persisted_conversation_layout(agent_dir):
    conv = Conversation(id = 'c1', directory = agent_dir)
    assert conv.is_persisted
    assert conv.conv_dir == os.path.join(agent_dir, 'conversations', 'c1')
    assert conv.get_session_dir('s') == os.path.join(agent_dir, 'conversations', 'c1', 's')

def test_no_messages_attribute():
    # what a turn sees of the past is decided by the selectors (`history`), never implicitly
    assert not hasattr(Conversation(), 'messages')

def test_equality_ignores_directory_and_loaded_sessions(agent_dir):
    first  = Conversation(id = 'c1')
    second = Conversation(id = 'c1', directory = agent_dir)
    assert first == second
    first.resolve_session(T0)
    second.last_session, second.last_time = first.last_session, first.last_time
    assert first == second


# --- declare ----------------------------------------------------------------------

def test_declare_keeps_what_the_caller_tells():
    conv = Conversation()
    conv.declare(kind = 'group', description = ' a room ', name = 'Server / #Révisions', audience = ['a', 'b'])
    assert (conv.kind, conv.description, conv.name, conv.audience) == ('group', 'a room', 'Server / #Révisions', ['a', 'b'])

    conv.declare()
    assert (conv.kind, conv.description, conv.name, conv.audience) == ('group', 'a room', 'Server / #Révisions', ['a', 'b'])

def test_declare_refuses_a_contradicting_kind():
    conv = Conversation(kind = 'dm')
    with pytest.raises(TurnRefused):
        conv.declare(kind = 'group', description = 'unchanged')
    assert conv.description is None


# --- resolve_session -----------------------------------------------------------

def test_resolve_opens_first_session():
    conv = Conversation(id = 'c1')
    session, closed = conv.resolve_session(T0)

    assert closed == []
    assert isinstance(session, Session)
    assert (session.id, session.conv_id, session.start) == (T0_ID, 'c1', T0)
    assert not session.is_closed and session.continues is None and len(session) == 0

    assert (conv.last_session, conv.last_time) == (T0_ID, T0)
    assert conv.active_session is session
    assert conv.session_ids == [T0_ID]

def test_resolve_resumes_active_session_within_inactivity():
    conv = Conversation()
    first, _ = _open(conv, T0)         # last activity : T0 + 1

    session, closed = conv.resolve_session(T0 + 1 + MINUTE, inactivity = INACTIVITY_GAP)
    assert session is first and closed == []

def test_resolve_inactivity_boundary_is_inclusive():
    conv = Conversation()
    first, _ = _open(conv, T0)

    session, closed = conv.resolve_session(T0 + 1 + INACTIVITY_GAP, inactivity = INACTIVITY_GAP)
    assert session is first and closed == []

def test_resolve_closes_expired_session_at_last_activity():
    conv = Conversation()
    first, _ = _open(conv, T0)         # last activity : T0 + 1
    now = T0 + 1 + INACTIVITY_GAP + 1

    session, closed = conv.resolve_session(now, inactivity = INACTIVITY_GAP)

    assert closed == [first]
    assert first.is_closed and first.reason == INACTIVITY
    # `end` = the last activity, **not** the `now` of the turn detecting the expiration
    assert first.end == T0 + 1

    assert session is not first and session.start == now and session.continues is None
    assert conv.last_session == session.id
    assert conv.active_session is session
    assert conv.session_ids == [first.id, session.id]

def test_resolve_empty_session_expires_from_its_start():
    conv = Conversation()
    first, _ = conv.resolve_session(T0)

    _, closed = conv.resolve_session(T0 + INACTIVITY_GAP + 1, inactivity = INACTIVITY_GAP)
    assert closed == [first] and first.end == T0

def test_resolve_without_inactivity_never_expires():
    conv = Conversation()
    first, _ = _open(conv, T0)

    session, closed = conv.resolve_session(T0 + 1000 * HOUR, inactivity = None)
    assert session is first and closed == []

def test_resolve_new_session_closes_active():
    conv = Conversation()
    first, _ = _open(conv, T0)

    session, closed = conv.resolve_session(T0 + MINUTE, new_session = True)

    assert closed == [first]
    assert first.reason == EXPLICIT and first.end == T0 + 1
    assert session is not first and session.continues is None
    assert conv.active_session is session

def test_resolve_new_session_without_active_session():
    conv = Conversation()
    first, _ = _open(conv, T0)
    conv.close_session()

    session, closed = conv.resolve_session(T0 + MINUTE, new_session = True)
    assert closed == []
    assert session is not first and conv.session_ids == [first.id, session.id]

def test_resolve_metadata_is_set_on_the_opened_session():
    # `metadata` describes the session this call **opens** (e.g. the id of the external
    # benchmark session it replays), never one that is resumed
    conv = Conversation()
    first, _ = conv.resolve_session(T0, metadata = {'source_session_id' : 'haystack_1'})
    assert first.metadata == {'source_session_id' : 'haystack_1'}

    resumed, _ = conv.resolve_session(T0 + MINUTE, metadata = {'source_session_id' : 'haystack_2'})
    assert resumed is first and first.metadata == {'source_session_id' : 'haystack_1'}

    second, _ = conv.resolve_session(T0 + HOUR, new_session = True, metadata = {'source_session_id' : 'haystack_2'})
    assert second.metadata == {'source_session_id' : 'haystack_2'}

def test_resolve_metadata_defaults_to_an_empty_dict():
    conv = Conversation()
    first, _ = conv.resolve_session(T0)
    second, _ = conv.resolve_session(T0 + HOUR, new_session = True)

    assert first.metadata == {} and second.metadata == {}
    # not the *same* dict : two sessions never share their metadata
    assert first.metadata is not second.metadata

def test_resolve_same_second_gets_collision_suffix():
    conv = Conversation()
    first, _  = conv.resolve_session(T0)
    second, _ = conv.resolve_session(T0 + 0.5, new_session = True)

    assert (first.id, second.id) == (T0_ID, T0_ID + '_1')
    assert conv.session_ids == [T0_ID, T0_ID + '_1']

def test_resolve_explicit_active_session_ignores_inactivity():
    conv = Conversation()
    first, _ = _open(conv, T0)

    session, closed = conv.resolve_session(
        T0 + 1000 * HOUR, session_id = first.id, inactivity = INACTIVITY_GAP
    )
    assert session is first and closed == []
    assert not first.is_closed

def test_resolve_explicit_closed_session_is_continued():
    conv = Conversation()
    first, _  = _open(conv, T0, turns = 2)
    second, _ = _open(conv, T0 + HOUR, new_session = True)
    end_first = first.end
    now = T0 + 2 * HOUR

    session, closed = conv.resolve_session(now, session_id = first.id)

    # the active session is closed (explicit), the closed one is **never** reopened
    assert closed == [second] and second.reason == EXPLICIT
    assert first.is_closed and first.end == end_first and len(first) == 4

    # a new session continues it, starting from copies of its messages
    assert session not in (first, second)
    assert session.start == now and session.continues == first.id
    assert texts(session) == texts(first)
    assert [m.copied_from for m in session] == [str(m.id) for m in first]
    assert conv.active_session is session

def test_resolve_explicit_closed_session_without_active_session():
    conv = Conversation()
    first, _ = _open(conv, T0)
    conv.close_session()

    session, closed = conv.resolve_session(T0 + HOUR, session_id = first.id)
    assert closed == [] and session.continues == first.id and len(session) == 2

def test_resolve_continuation_of_a_continuation_points_to_originals():
    conv = Conversation()
    first, _ = _open(conv, T0)
    conv.close_session()

    second, _ = conv.resolve_session(T0 + HOUR, session_id = first.id)
    fill_session(second, 1, start = T0 + HOUR, prefix = 'own ')
    conv.close_session()

    third, _ = conv.resolve_session(T0 + 2 * HOUR, session_id = second.id)
    assert third.continues == second.id
    assert [m.copied_from for m in third] == [str(m.id) for m in first] + [str(m.id) for m in second[2:]]

def test_resolve_explicit_session_id_is_stringified():
    # a platform may hand a non-`str` id : it is compared / looked up as a `str`
    conv = Conversation()
    conv.resolve_session(T0)
    fill_session(conv.active_session, 1, start = T0)
    conv.close_session()

    class _Id:
        def __init__(self, value): self.value = value
        def __str__(self): return self.value

    session, _ = conv.resolve_session(T0 + HOUR, session_id = _Id(T0_ID))
    assert session.continues == T0_ID and len(session) == 2

    # the active session given as a non-`str` id is resumed as is
    same, closed = conv.resolve_session(T0 + HOUR + 1, session_id = _Id(session.id))
    assert same is session and closed == []

def test_resolve_unknown_session_raises_without_side_effect():
    conv = Conversation()
    first, _ = _open(conv, T0)

    with pytest.raises(ValueError):
        conv.resolve_session(T0 + MINUTE, session_id = 'unknown')

    assert conv.active_session is first and not first.is_closed
    assert conv.session_ids == [first.id]

def test_resolve_new_session_wins_over_session_id():
    conv = Conversation()
    first, _ = _open(conv, T0)
    conv.close_session()

    session, _ = conv.resolve_session(T0 + HOUR, session_id = first.id, new_session = True)
    assert session.continues is None and len(session) == 0

def test_resumed_session_does_not_expire_immediately():
    # regression : the copies keep their (old) time, they must not count as the last activity
    conv = Conversation()
    first, _ = _open(conv, T0)
    conv.close_session()

    now = T0 + 10 * HOUR
    resumed, _ = conv.resolve_session(now, session_id = first.id)

    session, closed = conv.resolve_session(now + MINUTE, inactivity = INACTIVITY_GAP)
    assert session is resumed and closed == []

def test_close_resumed_session_never_ends_before_start():
    conv = Conversation()
    first, _ = _open(conv, T0)
    conv.close_session()

    resumed, _ = conv.resolve_session(T0 + 10 * HOUR, session_id = first.id)
    conv.close_session()
    assert resumed.end == resumed.start == T0 + 10 * HOUR


# --- close_session -----------------------------------------------------------------

def test_close_session_without_session_returns_none():
    conv = Conversation()
    assert conv.close_session() is None
    _open(conv, T0)
    conv.close_session()
    assert conv.close_session() is None

def test_close_session_defaults():
    conv = Conversation()
    first, _ = _open(conv, T0)     # last activity : T0 + 1

    assert conv.close_session() is first
    assert first.end == T0 + 1 and first.reason == EXPLICIT
    assert conv.last_time == T0 + 1
    # the pointer stays on the last session, which is simply no longer active
    assert conv.last_session == first.id
    assert conv.active_session is None

def test_close_session_at_given_time_and_reason():
    conv = Conversation()
    first, _ = _open(conv, T0)     # last activity : T0 + 1

    conv.close_session(T0 + HOUR, reason = 'command')
    assert (first.end, first.reason) == (T0 + HOUR, 'command')
    # `last_time` is the last **activity**, not the `end` (same value as `ConversationManager.save`)
    assert conv.last_time == T0 + 1


# --- active_session / get_session --------------------------------------------------

def test_active_session_none_without_sessions():
    conv = Conversation()
    assert conv.active_session is None
    assert conv.session_ids == []

def test_get_session(sample_conv):
    first_id, second_id = sample_conv.session_ids
    assert sample_conv.get_session(first_id).id == first_id
    assert sample_conv.get_session(second_id) is sample_conv.active_session
    assert sample_conv.get_session('unknown') is None


# --- session_ids / iter_sessions ---------------------------------------------------

def test_session_ids_are_chronological_and_a_copy():
    conv = make_conv(n_sessions = 3)
    ids  = conv.session_ids
    assert ids == [T0_ID, '2027-01-15_09-00-00', '2027-01-15_10-00-00']

    ids.append('junk')
    assert len(conv.session_ids) == 3

def test_iter_sessions_order_and_before():
    conv = make_conv(n_sessions = 3)
    ids  = conv.session_ids

    assert [s.id for s in conv.iter_sessions()] == ids[::-1]
    assert [s.id for s in conv.iter_sessions(reverse = False)] == ids
    # strictly before the given session
    assert [s.id for s in conv.iter_sessions(before = ids[2])] == [ids[1], ids[0]]
    assert list(conv.iter_sessions(before = ids[0])) == []

def test_many_collisions_stay_chronological():
    # regression : 12 sessions opened within the same second (`..._10` / `..._11` must come last)
    conv = Conversation()
    for i in range(12):
        session, _ = conv.resolve_session(T0, new_session = True)
        session.add_message(text = 'm{}'.format(i), role = 'user', time = T0)

    expected = [T0_ID] + ['{}_{}'.format(T0_ID, i) for i in range(1, 12)]
    assert conv.session_ids == expected
    assert [s.id for s in conv.iter_sessions(before = expected[10])] == expected[:10][::-1]
    assert texts(conv.history(CONVERSATION)) == ['m{}'.format(i) for i in range(12)]


# --- history : session scope -------------------------------------------------------

def test_history_session_scope_is_the_active_session(sample_conv):
    history = sample_conv.history()

    assert isinstance(history, list)
    assert texts(history) == texts(sample_conv.active_session)
    assert all(m.text.startswith('s1 ') for m in history)

def test_history_session_scope_is_a_copy(sample_conv):
    history = sample_conv.history(SESSION)
    history.append('junk')
    assert len(sample_conv.active_session) == 4

def test_history_session_scope_explicit_session(sample_conv):
    first = sample_conv.get_session(sample_conv.session_ids[0])
    assert texts(sample_conv.history(SESSION, first)) == texts(first)

def test_history_session_scope_without_session():
    assert Conversation().history(SESSION) == []
    conv = make_conv(n_sessions = 1, close_last = True)
    assert conv.history(SESSION) == []

def test_history_session_scope_includes_copies():
    conv = Conversation()
    first, _ = _open(conv, T0)
    conv.close_session()
    resumed, _ = conv.resolve_session(T0 + HOUR, session_id = first.id)

    # the copies are the starting point of the resumed session
    assert texts(conv.history(SESSION)) == texts(first)

def test_history_invalid_scope_raises(sample_conv):
    with pytest.raises(ValueError):
        sample_conv.history('agent')


# --- history : conversation scope --------------------------------------------------

def test_history_conversation_scope_is_chronological():
    conv    = make_conv(n_sessions = 3, turns = 1)
    history = conv.history(CONVERSATION)

    assert isinstance(history, History)
    assert texts(history) == [
        's0 user message 0', 's0 assistant message 0',
        's1 user message 0', 's1 assistant message 0',
        's2 user message 0', 's2 assistant message 0',
    ]

def test_history_conversation_scope_stops_at_the_given_session():
    conv   = make_conv(n_sessions = 3, turns = 1)
    middle = conv.get_session(conv.session_ids[1])

    assert texts(conv.history(CONVERSATION, middle)) == [
        's0 user message 0', 's0 assistant message 0', 's1 user message 0', 's1 assistant message 0'
    ]

def test_history_conversation_scope_without_active_session():
    conv = make_conv(n_sessions = 2, turns = 1, close_last = True)
    assert len(conv.history(CONVERSATION)) == 4

def test_history_conversation_scope_skips_copies():
    conv = Conversation()
    first, _ = _open(conv, T0)
    conv.close_session()
    resumed, _ = conv.resolve_session(T0 + HOUR, session_id = first.id)
    resumed.add_message(text = 'new', role = 'user', time = T0 + HOUR)

    # the originals are counted once (in their own session)
    assert texts(conv.history(CONVERSATION)) == texts(first) + ['new']

def test_history_conversation_scope_with_a_resumed_session_in_the_middle():
    # A, then B resuming A (copies + own turn), then C : every message is counted once
    conv = Conversation()
    first, _ = _open(conv, T0)
    conv.close_session()

    resumed, _ = conv.resolve_session(T0 + HOUR, session_id = first.id)
    fill_session(resumed, 1, start = T0 + HOUR, prefix = 'resumed ')
    last, _ = _open(conv, T0 + 2 * HOUR, new_session = True)

    assert texts(conv.history(CONVERSATION)) == texts(first) + texts(resumed[2:]) + texts(last)
    # from the resumed session : its own messages, after the originals of its copies
    assert texts(conv.history(CONVERSATION, resumed)) == texts(first) + texts(resumed[2:])

def test_history_reversed_is_most_recent_first():
    conv = make_conv(n_sessions = 2, turns = 1)
    assert texts(reversed(conv.history(CONVERSATION))) == [
        's1 assistant message 0', 's1 user message 0', 's0 assistant message 0', 's0 user message 0'
    ]

def test_history_sequence_protocol():
    conv    = make_conv(n_sessions = 2, turns = 1)
    history = conv.history(CONVERSATION)

    assert bool(history)
    assert len(history) == 4
    assert history[0].text == 's0 user message 0'
    assert texts(history[-2:]) == ['s1 user message 0', 's1 assistant message 0']

    copy = history.copy()
    assert isinstance(copy, list) and texts(copy) == texts(history)
    copy.append('junk')
    assert len(history) == 4

def test_history_empty():
    history = Conversation().history(CONVERSATION)
    assert not history
    assert len(history) == 0 and list(reversed(history)) == []

def test_history_reversed_loads_sessions_lazily(agent_dir, session_loads):
    persist(make_conv(n_sessions = 3, turns = 1, directory = agent_dir))
    conv = Conversation.load(agent_dir, 'c1')
    ids  = conv.session_ids

    history = conv.history(CONVERSATION)
    assert session_loads == [ids[2]]           # the active session only

    iterator = reversed(history)
    assert texts([next(iterator), next(iterator)]) == ['s2 assistant message 0', 's2 user message 0']
    assert session_loads == [ids[2]]           # the current session is exhausted, nothing more loaded

    assert next(iterator).text == 's1 assistant message 0'
    assert session_loads == [ids[2], ids[1]]   # one step back = one session loaded

def test_history_bool_does_not_load_previous_sessions(agent_dir, session_loads):
    persist(make_conv(n_sessions = 3, turns = 1, directory = agent_dir))
    conv = Conversation.load(agent_dir, 'c1')

    assert conv.history(CONVERSATION)
    assert session_loads == [conv.session_ids[2]]

def test_history_full_access_is_cached(agent_dir, session_loads):
    persist(make_conv(n_sessions = 3, turns = 1, directory = agent_dir))
    conv    = Conversation.load(agent_dir, 'c1')
    history = conv.history(CONVERSATION)

    assert len(history) == 6
    n_loads = len(session_loads)
    conv._sessions.clear()                     # even if the sessions are dropped from the cache
    assert texts(reversed(history))[0] == 's2 assistant message 0'
    assert len(history) == 6
    assert len(session_loads) == n_loads


# --- get_state / set_state (rollback of an aborted turn) ---------------------------

def test_get_state_fields(sample_conv):
    assert set(sample_conv.get_state()) == {
        'kind', 'description', 'participants', 'audience', 'last_session', 'last_time', 'suspended', '_sessions',
        '_session_ids'
    }

def test_get_state_returns_independent_copies(sample_conv):
    state = sample_conv.get_state()
    state['participants'].append('junk')
    state['_sessions'].clear()
    state['_session_ids'].append('junk')

    assert 'junk' not in sample_conv.participants
    assert len(sample_conv._sessions) == 2
    assert len(sample_conv.session_ids) == 2

def test_set_state_discards_the_session_opened_by_an_aborted_turn():
    conv = Conversation()
    first, _ = _open(conv, T0)
    state = conv.get_state()

    second, closed = conv.resolve_session(T0 + HOUR, new_session = True)
    conv.declare(description = 'aborted')
    conv.set_state(state)

    assert conv.last_session == first.id
    assert conv.session_ids == [first.id]
    assert second.id not in conv._sessions
    assert conv.description is None
    # the closing done by the resolution is a fact : the session stays closed
    assert closed == [first] and first.is_closed
    assert conv.active_session is None

def test_set_state_back_to_no_session():
    conv  = Conversation()
    state = conv.get_state()
    conv.resolve_session(T0)
    conv.set_state(state)

    assert conv.last_session is None and conv.last_time is None
    assert conv.session_ids == [] and conv.active_session is None

def test_set_state_same_state_restorable_twice():
    conv = Conversation()
    _open(conv, T0)
    state = conv.get_state()

    conv.resolve_session(T0 + HOUR, new_session = True)
    conv.add_participant('first')
    conv.set_state(state)
    # `set_state` copies : the restored containers are not aliased to `state`
    conv.resolve_session(T0 + 2 * HOUR, new_session = True)
    conv.add_participant('second')
    conv.set_state(state)

    assert conv.session_ids == [T0_ID]
    assert conv.participants == []
    assert list(state['_sessions']) == [T0_ID] and state['participants'] == []


# --- get_config --------------------------------------------------------------------

def test_get_config_excludes_sessions_and_directory(agent_dir):
    conv   = make_conv(n_sessions = 2, directory = agent_dir, name = 'chat')
    config = conv.get_config()

    assert set(config) == {
        'id', 'name', 'kind', 'description', 'participants', 'audience', 'inactivity', 'timezone', 'last_session',
        'last_time', 'suspended', 'metadata'
    }
    assert config['last_session'] == conv.session_ids[-1]


# --- bounded cache of the closed sessions ------------------------------------------

def test_flushed_closed_sessions_are_evicted(agent_dir, monkeypatch):
    monkeypatch.setattr(conversation_module, '_max_sessions_in_memory', 2)

    conv = Conversation(id = 'c1', directory = agent_dir)
    for i in range(4):
        session, closed = _open(conv, T0 + i * HOUR, new_session = True)
        # like the `ConversationManager` : closed sessions + the turn's session are flushed
        for s in closed + [session]: s.save(conv.get_session_dir(s.id))

    ids = conv.session_ids
    assert list(conv._sessions) == ids[2:]
    assert len(ids) == 4

    # an evicted session is transparently reloaded from disk (then the cache is bounded again)
    reloaded = conv.get_session(ids[0])
    assert reloaded is not None and reloaded.is_closed and len(reloaded) == 2
    assert list(conv._sessions) == [ids[3], ids[0]]

def test_active_session_is_never_evicted(agent_dir, monkeypatch):
    monkeypatch.setattr(conversation_module, '_max_sessions_in_memory', 0)

    conv = Conversation(id = 'c1', directory = agent_dir)
    for i in range(3):
        session, closed = _open(conv, T0 + i * HOUR, new_session = True)
        for s in closed + [session]: s.save(conv.get_session_dir(s.id))

    assert list(conv._sessions) == [conv.last_session]

def test_unflushed_sessions_are_never_evicted(agent_dir, monkeypatch):
    monkeypatch.setattr(conversation_module, '_max_sessions_in_memory', 1)

    conv = make_conv(n_sessions = 3, directory = agent_dir)     # nothing saved
    assert len(conv._sessions) == 3

def test_in_memory_sessions_are_never_evicted(monkeypatch):
    monkeypatch.setattr(conversation_module, '_max_sessions_in_memory', 1)

    conv = make_conv(n_sessions = 4)
    for session in conv._sessions.values(): session._n_logged = len(session)
    conv.resolve_session(T0 + 10 * HOUR, new_session = True)
    assert len(conv._sessions) == 5


# --- save / load (config.json) -----------------------------------------------------

def test_save_writes_config_json(agent_dir):
    conv = Conversation(id = 'c1', directory = agent_dir, kind = 'dm')
    filename = conv.save()

    assert filename == os.path.join(agent_dir, 'conversations', 'c1', 'config.json')
    assert not os.path.exists(filename + '.tmp')

    config = load_json(filename)
    assert config['id'] == 'c1'
    assert 'directory' not in config and '_sessions' not in config and '_session_ids' not in config
    assert config['kind'] == 'dm'

def test_save_writes_the_given_sessions_only(agent_dir):
    conv = make_conv(n_sessions = 2, directory = agent_dir)
    conv.save()
    assert os.listdir(conv.conv_dir) == ['config.json']

    last = conv.get_session(conv.last_session)
    conv.save(last, None)
    assert sorted(os.listdir(conv.conv_dir)) == sorted(['config.json', last.id])
    assert conv.last_time == last.last_time

def test_save_of_an_in_memory_conversation_writes_nothing():
    conv = make_conv(n_sessions = 1)
    assert conv.save(conv.get_session(conv.last_session)) is None

def test_load_round_trip(agent_dir):
    conv = Conversation(
        id = 'c1', name = 'chat', directory = agent_dir, inactivity = 60., metadata = {'topic' : 'demo'}
    )
    conv.declare(kind = 'group', description = 'a room', audience = ['a'])
    conv.resolve_session(T0)
    conv.save()

    loaded = Conversation.load(agent_dir, 'c1')

    for key in ('id', 'name', 'kind', 'description', 'audience', 'inactivity', 'last_session', 'last_time', 'metadata'):
        assert getattr(loaded, key) == getattr(conv, key), key
    assert loaded.directory == agent_dir

def test_load_ignores_the_unknown_keys_of_an_older_config(agent_dir):
    Conversation(id = 'c1', directory = agent_dir).save()
    filename = os.path.join(agent_dir, 'conversations', 'c1', 'config.json')
    dump_json(filename, {** load_json(filename), 'prompts' : {}, 'documents' : ['a.pdf'], 'instructions' : []})

    loaded = Conversation.load(agent_dir, 'c1')
    assert loaded.id == 'c1' and 'documents' not in loaded.get_config()

def test_load_unknown_returns_none(agent_dir):
    assert Conversation.load(agent_dir, 'unknown') is None

def test_load_accepts_non_str_id(agent_dir):
    Conversation(id = 42, directory = agent_dir).save()
    assert Conversation.load(agent_dir, 42).id == '42'

def test_load_discovers_sessions_lazily(agent_dir, session_loads):
    conv = persist(make_conv(n_sessions = 3, directory = agent_dir))

    loaded = Conversation.load(agent_dir, 'c1')
    assert session_loads == []
    assert loaded.session_ids == conv.session_ids     # listed from the directory, not loaded
    assert session_loads == []

    active = loaded.active_session
    assert session_loads == [conv.last_session]
    assert texts(active) == texts(conv.active_session)
    assert not active.is_closed


# --- kind / participants ------------------------------------------------------------

def test_the_kind_is_fixed_by_its_first_declaration():
    conv = Conversation(id = 'c')
    conv.declare_kind(None)
    assert conv.kind is None and not conv.is_group
    conv.declare_kind(GROUP)
    conv.declare_kind(GROUP)
    assert conv.kind == GROUP and conv.is_group
    with pytest.raises(TurnRefused) as error:
        conv.declare_kind(DM)
    assert error.value.code == KIND_MISMATCH and conv.kind == GROUP
    with pytest.raises(ValueError):
        Conversation(id = 'd', kind = 'channel')

def test_a_dm_admits_a_single_participant():
    dm = Conversation(id = 'c', kind = DM)
    dm.add_participant('anna')
    dm.add_participant('anna')
    dm.check_participant(None)
    with pytest.raises(TurnRefused) as error:
        dm.check_participant('pazu')
    assert error.value.code == DM_PARTICIPANT and dm.participants == ['anna']

    for kind in (GROUP, None):
        conv = Conversation(id = 'c', kind = kind)
        conv.add_participant('anna')
        conv.add_participant('pazu')
        assert conv.participants == ['anna', 'pazu']

def test_a_refusal_is_picklable():
    import pickle
    error = pickle.loads(pickle.dumps(TurnRefused(DM_PARTICIPANT, 'no')))
    assert isinstance(error, TurnRefused) and error.code == DM_PARTICIPANT and error.message == 'no'

def test_the_kind_and_participants_are_persisted(agent_dir):
    conv = Conversation(id = 'c', directory = agent_dir, kind = DM)
    conv.add_participant('anna')
    conv.save()
    loaded = Conversation.load(agent_dir, 'c')
    assert loaded.kind == DM and loaded.participants == ['anna']

def test_the_manager_declares_the_kind_of_an_existing_conversation(agent_dir):
    manager = ConversationManager()
    conv = manager.get_conv(conv_id = 'c', directory = agent_dir)
    assert conv.kind is None
    assert manager.get_conv(conv_id = 'c', directory = agent_dir, kind = GROUP).kind == GROUP
    with pytest.raises(TurnRefused):
        manager.get_conv(conv_id = 'c', directory = agent_dir, kind = DM)

def test_the_description_is_kept_and_persisted(agent_dir):
    manager = ConversationManager()
    conv = manager.get_conv(conv_id = 'c', directory = agent_dir, description = ' a channel of help ')
    assert conv.description == 'a channel of help'
    # `None` : unchanged ; a new one replaces it
    assert manager.get_conv(conv_id = 'c', directory = agent_dir).description == 'a channel of help'
    assert manager.get_conv(conv_id = 'c', directory = agent_dir, description = 'general').description == 'general'
    conv.save()
    assert Conversation.load(agent_dir, 'c').description == 'general'
    with pytest.raises(ValueError):
        conv.describe(42)

def test_the_name_is_kept_and_persisted(agent_dir):
    manager = ConversationManager()
    conv = manager.get_conv(conv_id = 'c', directory = agent_dir, conv_name = ' Serveur / #salon ')
    assert conv.name == 'Serveur / #salon'
    # `None` or an empty name : unchanged ; a new one replaces it
    assert manager.get_conv(conv_id = 'c', directory = agent_dir, conv_name = ' ').name == 'Serveur / #salon'
    assert manager.get_conv(conv_id = 'c', directory = agent_dir, conv_name = 'Serveur / #autre').name == 'Serveur / #autre'
    conv.save()
    assert Conversation.load(agent_dir, 'c').name == 'Serveur / #autre'
    with pytest.raises(ValueError):
        conv.rename(42)

def test_the_handle_is_the_slug_of_the_last_part_of_the_name():
    assert Conversation(id = 'c').handle is None
    assert Conversation(id = 'c', name = 'Serveur de Totoro / #Révisions Stats').handle == 'revisions-stats'
    assert Conversation(id = 'c', name = '#general').handle == 'general'
    # a last part without letter nor digit : no handle
    assert Conversation(id = 'c', name = 'Serveur / ###').handle is None
