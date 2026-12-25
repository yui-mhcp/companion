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

""" Tests for :class:`models.nlu.conversations.session.Session` and its module helpers.

Covers the session ids (``make_session_id`` : readable UTC date + collision suffix, and the
chronological ``session_sort_key``), the read-only views (``len`` / indexing / membership /
``get_message`` / ``participants`` / ``last_time``), the ``add_message`` content-parsing
matrix and metadata routing, the resumption copies (``add_copies``), ``close``, the rollback state
(``get_state`` / ``set_state``) and the on-disk format (``save`` / ``load`` : ``config.json`` +
append-only ``messages.jsonl``).
"""

import os
import time

import pytest

from utils import load_json, load_data
from models.nlu.conversations import Session, Message, HEARD, EXPLICIT, INACTIVITY
from models.nlu.conversations import make_session_id, session_sort_key
from models.nlu.conversations import session as session_module

from ._base import T0, T0_ID, HOUR, make_session, fill_session, texts


# --- make_session_id ---------------------------------------------------------------

def test_session_id_is_readable_utc_start_date():
    assert make_session_id(T0) == T0_ID
    assert make_session_id(T0 + HOUR + 61) == '2027-01-15_09-01-01'

def test_session_id_truncates_sub_seconds():
    assert make_session_id(T0 + 0.999) == T0_ID

def test_session_id_collision_suffix():
    assert make_session_id(T0, existing = {T0_ID}) == T0_ID + '_1'
    assert make_session_id(T0, existing = {T0_ID, T0_ID + '_1'}) == T0_ID + '_2'
    # only the exact id collides : an unrelated existing id is ignored
    assert make_session_id(T0, existing = {'other'}) == T0_ID

def test_session_id_is_deterministic():
    # a pure function of (start, existing ids) : a replay of the log produces the same ids
    existing = {T0_ID, T0_ID + '_1'}
    assert make_session_id(T0, existing) == make_session_id(T0, set(existing))


# --- session_sort_key --------------------------------------------------------------

def test_sort_key_orders_collision_suffixes_numerically():
    next_second = make_session_id(T0 + 1)
    ids = [T0_ID + '_10', next_second, T0_ID + '_2', T0_ID, T0_ID + '_1']

    expected = [T0_ID, T0_ID + '_1', T0_ID + '_2', T0_ID + '_10', next_second]
    assert sorted(ids, key = session_sort_key) == expected
    # a plain lexicographic sort would put `_10` before `_2` (the bug the key fixes)
    assert sorted(ids) != expected

def test_sort_key_plain_ids_keep_lexicographic_order():
    ids = ['b', 'a_x', 'a', 'c-1']
    assert sorted(ids, key = session_sort_key) == sorted(ids)

def test_sort_key_is_a_total_order():
    # `_0` / zero-padded suffixes never come from `make_session_id`, but distinct ids must
    # still get distinct keys (the id itself is the final tie-break)
    assert session_sort_key('a') != session_sort_key('a_0')
    assert session_sort_key('a_1') != session_sort_key('a_01')


# --- views -------------------------------------------------------------------------

@pytest.fixture
def session():
    """ An open session with 2 turns (4 messages, times T0 .. T0 + 3). """
    return fill_session(make_session(), turns = 2)

def test_defaults():
    session = Session(id = 's1')
    assert session.conv_id is None and session.start is None
    assert session.end is None and session.reason is None and session.continues is None
    assert session.messages == [] and session.participants == [] and session.metadata == {}
    assert not session.is_closed
    assert session.last_time is None

def test_len_getitem(session):
    assert len(session) == 4
    assert session[0].text == 'user message 0'
    assert session[-1].text == 'assistant message 1'

def test_contains_by_id_str_or_message(session):
    message = session[1]
    assert message.id in session
    assert str(message.id) in session
    assert message in session
    assert 'unknown-id' not in session

def test_get_message(session):
    message = session[2]
    assert session.get_message(message.id) is message
    assert session.get_message(str(message.id)) is message
    assert session.get_message('unknown-id') is None

def test_participants_single(session):
    assert session.participants == ['anna']

def test_participants_multi_users(session):
    session.add_message(text = 'hi', role = 'user', user = 'pazu', time = T0 + 10)
    assert session.participants == ['anna', 'pazu']

def test_participants_use_stable_user_id():
    session = make_session()
    session.add_message(text = 'a', role = 'user', user = 'Anna', user_id = 42, time = T0)
    session.add_message(text = 'b', role = 'user', user = 'Anna (renamed)', user_id = 42, time = T0 + 1)

    # the display name changed, the stable id did not : a single participant
    assert session.participants == [42]

def test_participants_exclude_non_user_roles_and_copies():
    session = make_session()
    session.add_message(text = 'a', role = 'assistant', user = 'bot', time = T0)
    session.add_message(text = 'b', role = 'user', user = 'pazu', copied_from = 'x', time = T0 + 1)
    session.add_message(text = 'c', role = 'user', time = T0 + 2)     # anonymous
    assert session.participants == []

def test_last_time(session):
    assert make_session().last_time == T0      # empty : its start
    assert session.last_time == T0 + 3         # its last message

def test_last_time_ignores_copies():
    # regression : a resumed session only holds copies (with their original, older, time) :
    # its last activity is its start, not the time of the copied messages
    previous = fill_session(make_session('old', start = T0 - HOUR), turns = 1)
    resumed  = make_session(start = T0)
    resumed.add_copies(previous.messages)

    assert resumed.last_time == T0

    resumed.add_message(text = 'new', role = 'user', time = T0 + 5)
    assert resumed.last_time == T0 + 5

def test_last_time_ignores_heard_messages(session):
    # a heard message (the agent listening to a room) is not an activity : the session is not kept open by it
    session.add_message(text = 'aside', role = 'user', user = 'pazu', time = T0 + 50, metadata = {HEARD : True})
    assert session.last_time == T0 + 3
    assert session.last_message_time == T0 + 50
    assert 'pazu' in session.participants

def test_close_is_never_before_a_heard_message(session):
    session.add_message(text = 'aside', role = 'user', user = 'pazu', time = T0 + 50, metadata = {HEARD : True})
    session.close(None, INACTIVITY)
    assert session.end == T0 + 50

def test_hash_ignores_messages(session):
    # hashed on (id, conv_id) only : stable while the session grows
    before = hash(session)
    session.add_message(text = 'more', role = 'user', time = T0 + 10)
    assert hash(session) == before


# --- add_message : content parsing -------------------------------------------------

def test_add_message_from_string(asserts):
    session = make_session()
    msg = session.add_message('hello', role = 'user')
    asserts.assert_equal('hello', msg.content)
    assert session[-1] is msg

def test_add_message_stamps_conv_and_session_ids():
    session = make_session(conv_id = 'c9')
    msg = session.add_message('hello', role = 'user')
    assert msg.conv_id == 'c9'
    assert msg.session_id == T0_ID
    assert msg.copied_from is None

def test_add_message_from_dict(asserts):
    session = make_session()
    msg = session.add_message({'text' : 'hi'}, role = 'assistant')
    asserts.assert_equal('hi', msg.content)
    asserts.assert_equal('assistant', msg.role)

def test_add_message_from_dict_with_role(asserts):
    session = make_session()
    msg = session.add_message({'text' : 'hi', 'role' : 'user', 'user' : 'pazu'})
    asserts.assert_equal('user', msg.role)
    asserts.assert_equal('pazu', msg.user)

def test_add_message_text_kwarg(asserts):
    msg = make_session().add_message(text = 'hi', role = 'user')
    asserts.assert_equal('hi', msg.content)

def test_add_message_explicit_content(asserts):
    content = [{'type' : 'text', 'text' : 'a'}]
    msg = make_session().add_message(content = content, role = 'user')
    asserts.assert_equal(content, msg.content)

def test_add_message_multimodal_builds_content_list(asserts):
    msg = make_session().add_message(text = 'caption', image = 'u.png', role = 'user')

    # two content keys -> a list of typed content dicts (order follows CONTENT_KEYS)
    assert isinstance(msg.content, list)
    asserts.assert_equal({'text' : 'caption', 'type' : 'text'}, msg.content[0])
    asserts.assert_equal({'image' : 'u.png', 'type' : 'image'}, msg.content[1])

def test_add_message_multimodal_list_and_dict(asserts):
    msg = make_session().add_message(
        image = ['a.png', {'image' : 'b.png', 'type' : 'image'}], role = 'user'
    )
    asserts.assert_equal(2, len(msg.content))
    asserts.assert_equal({'image' : 'a.png', 'type' : 'image'}, msg.content[0])
    asserts.assert_equal({'image' : 'b.png', 'type' : 'image'}, msg.content[1])

def test_add_message_multimodal_skips_unsupported_items(asserts):
    # an item that is neither a `str` nor a `dict` is logged and dropped
    msg = make_session().add_message(image = [1, 'a.png'], role = 'user')
    asserts.assert_equal([{'image' : 'a.png', 'type' : 'image'}], msg.content)

def test_add_message_url_key_strips_url_suffix(asserts):
    msg = make_session().add_message(text = 'c', image_url = 'http://x/img.png', role = 'user')
    # the `_url` suffix is dropped from the `type` but kept as the content key
    asserts.assert_equal({'image_url' : 'http://x/img.png', 'type' : 'image'}, msg.content[1])

def test_add_message_none_content_keys_are_ignored(asserts):
    msg = make_session().add_message(text = None, image = 'a.png', role = 'user')
    asserts.assert_equal([{'image' : 'a.png', 'type' : 'image'}], msg.content)

def test_add_message_without_content_raises():
    session = make_session()
    with pytest.raises(RuntimeError):
        session.add_message(role = 'user')
    assert len(session) == 0

def test_add_message_without_role_raises():
    with pytest.raises(TypeError):
        make_session().add_message(text = 'hi')

def test_add_message_attachments_field(asserts):
    msg = make_session().add_message(text = 'see', role = 'user', attachments = ['a.pdf'])
    asserts.assert_equal(['a.pdf'], msg.attachments)
    assert 'attachments' not in msg.metadata

# --- add_message : time forwarding (injectable-clock contract) ----------------------
# `BaseLLM.infer` passes the turn's `now` as `time = now` : it must reach the `Message.time`
# field (not metadata) so that the persisted log is deterministically replayable.

def test_add_message_forwards_time(asserts):
    session = make_session()
    msg     = session.add_message(text = 'hi', role = 'user', time = 1234.5)

    asserts.assert_equal(1234.5, msg.time)
    assert 'time' not in msg.metadata

def test_add_message_time_defaults_to_wallclock():
    before = time.time()
    msg    = make_session().add_message(text = 'hi', role = 'user')
    after  = time.time()
    assert before <= msg.time <= after


# --- add_message : metadata routing ------------------------------------------------

def test_add_message_routes_unknown_kwargs_to_metadata(asserts):
    msg = make_session().add_message(text = 'hi', role = 'user', time = 1234.5, foo = 'bar')

    asserts.assert_equal(1234.5, msg.time)
    asserts.assert_equal({'foo' : 'bar'}, msg.metadata)

def test_add_message_explicit_metadata(asserts):
    msg = make_session().add_message(
        text = 'hi', role = 'user', user = 'pazu', time = 1.0, metadata = {'a' : 1}
    )
    asserts.assert_equal({'a' : 1}, msg.metadata)
    asserts.assert_equal('pazu', msg.user)

def test_add_message_explicit_metadata_disables_routing():
    # deliberate (see `Turn.message_kwargs`) : with an explicit `metadata`, a leftover non-field
    # kwarg is **not** silently routed, it reaches `Message(** kwargs)` and raises
    session = make_session()
    with pytest.raises(TypeError):
        session.add_message(text = 'hi', role = 'user', metadata = {'a' : 1}, foo = 'bar')
    assert len(session) == 0


# --- closed session ----------------------------------------------------------------

def test_closed_session_rejects_messages(session):
    session.close(None, EXPLICIT)
    with pytest.raises(RuntimeError):
        session.add_message(text = 'late', role = 'user')
    assert len(session) == 4


# --- add_copies --------------------------------------------------------------------

def test_add_copies_structure():
    previous = fill_session(make_session('old', conv_id = 'c0', start = T0 - HOUR), turns = 1)
    resumed  = make_session(conv_id = 'c1')
    copies   = resumed.add_copies(previous.messages)

    assert copies == resumed.messages
    assert len(copies) == 2
    for original, copy in zip(previous.messages, copies):
        assert copy.id != original.id
        assert copy.copied_from == str(original.id)
        assert copy.session_id == T0_ID and copy.conv_id == 'c1'
        # the content and the original time are kept
        assert (copy.role, copy.content, copy.user, copy.time) == (
            original.role, original.content, original.user, original.time
        )
    assert len({str(copy.id) for copy in copies}) == 2

def test_add_copies_leaves_originals_untouched():
    previous = fill_session(make_session('old', start = T0 - HOUR), turns = 1)
    ids      = [message.id for message in previous.messages]
    make_session().add_copies(previous.messages)

    assert [message.id for message in previous.messages] == ids
    assert all(message.session_id == 'old' and message.copied_from is None for message in previous)

def test_add_copies_keeps_metadata():
    previous = make_session('old', start = T0 - HOUR)
    previous.add_message(text = 'hi', role = 'user', time = T0 - HOUR, score = 0.5)
    copy     = make_session().add_copies(previous.messages)[0]
    assert copy.metadata == {'score' : 0.5}

def test_copy_of_copy_points_to_original():
    first  = fill_session(make_session('s1', start = T0), turns = 1)
    second = make_session('s2', start = T0 + HOUR)
    second.add_copies(first.messages)
    second.add_message(text = 'own', role = 'user', time = T0 + HOUR)

    third = make_session('s3', start = T0 + 2 * HOUR)
    third.add_copies(second.messages)

    # the copies of copies point to the *original* ; the own message of `s2` is an original
    assert [m.copied_from for m in third] == [str(m.id) for m in first] + [str(second[-1].id)]

def test_add_copies_do_not_add_participants():
    previous = fill_session(make_session('old', start = T0 - HOUR), turns = 1)
    resumed  = make_session()
    resumed.add_copies(previous.messages)
    assert resumed.participants == []


# --- close -------------------------------------------------------------------------

def test_close_defaults_to_last_activity(session):
    assert session.close(None, INACTIVITY) is session
    assert session.is_closed
    assert session.end == T0 + 3
    assert session.reason == INACTIVITY

def test_close_at_given_time(session):
    session.close(T0 + 100, EXPLICIT)
    assert session.end == T0 + 100
    assert session.reason == EXPLICIT

def test_close_never_before_last_activity(session):
    session.close(T0, EXPLICIT)
    assert session.end == T0 + 3

def test_close_empty_session_ends_at_start():
    session = make_session()
    session.close(None, EXPLICIT)
    assert session.end == T0

def test_close_resumed_session_never_ends_before_start():
    # regression (see `test_last_time_ignores_copies`)
    previous = fill_session(make_session('old', start = T0 - HOUR), turns = 1)
    resumed  = make_session(start = T0)
    resumed.add_copies(previous.messages)
    resumed.close(None, EXPLICIT)
    assert resumed.end == T0

def test_close_twice_raises(session):
    session.close(None, EXPLICIT)
    with pytest.raises(RuntimeError):
        session.close(None, EXPLICIT)
    assert session.reason == EXPLICIT


# --- get_state / set_state ---------------------------------------------------------

def test_get_state_returns_independent_copies(session):
    state = session.get_state()
    assert set(state) == {'messages', 'participants'}

    state['messages'].append('junk')
    state['participants'].append('junk')
    assert len(session) == 4
    assert session.participants == ['anna']

def test_set_state_rolls_back_an_aborted_turn(session):
    state = session.get_state()
    session.add_message(text = 'aborted', role = 'user', user = 'pazu', time = T0 + 10)
    session.set_state(state)

    assert texts(session)[-1] == 'assistant message 1'
    assert len(session) == 4
    assert session.participants == ['anna']

def test_set_state_same_state_restorable_twice(session):
    state = session.get_state()

    session.add_message(text = 'first', role = 'user', user = 'pazu', time = T0 + 10)
    session.set_state(state)
    # `set_state` copies : the restored lists are not aliased to `state`
    session.add_message(text = 'second', role = 'user', user = 'sophie', time = T0 + 11)
    session.set_state(state)

    assert len(session) == 4
    assert len(state['messages']) == 4
    assert state['participants'] == ['anna']

def test_set_state_does_not_reopen_a_closed_session(session):
    # a closing is a fact (persisted right away) : it is not part of the rollback state
    state = session.get_state()
    session.close(None, INACTIVITY)
    session.set_state(state)
    assert session.is_closed


# --- get_config --------------------------------------------------------------------

def test_get_config_excludes_messages_and_watermark(session):
    config = session.get_config()
    assert 'messages' not in config and '_n_logged' not in config
    assert set(config) == {
        'id', 'conv_id', 'start', 'end', 'reason', 'continues', 'participants', 'metadata'
    }
    assert config['id'] == T0_ID


# --- save / load -------------------------------------------------------------------

def _messages_file(directory):
    return os.path.join(directory, 'messages.jsonl')

def _config_file(directory):
    return os.path.join(directory, 'config.json')

@pytest.fixture
def session_dir(tmp_path):
    return str(tmp_path / 'session')

def test_save_layout(session, session_dir):
    assert session.save(session_dir) == 4
    assert session._n_logged == 4

    config = load_json(_config_file(session_dir))
    assert config['id'] == T0_ID
    assert 'messages' not in config and '_n_logged' not in config

    records = load_data(_messages_file(session_dir))
    assert len(records) == 4
    # one flattened message per line : no nested `metadata`, no config entry
    assert all('role' in record and 'content' in record for record in records)
    assert all('metadata' not in record for record in records)

def test_save_appends_only_new_messages(session, session_dir):
    session.save(session_dir)
    session.add_message(text = 'more', role = 'user', time = T0 + 10)

    assert session.save(session_dir) == 5
    assert len(load_data(_messages_file(session_dir))) == 5

def test_save_without_new_messages_rewrites_config_only(session, session_dir):
    session.save(session_dir)
    session.close(None, INACTIVITY)
    session.save(session_dir)

    assert len(load_data(_messages_file(session_dir))) == 4
    config = load_json(_config_file(session_dir))
    assert config['end'] == T0 + 3 and config['reason'] == INACTIVITY

def test_save_empty_session_writes_config_only(session_dir):
    session = make_session()
    assert session.save(session_dir) == 0
    assert os.path.exists(_config_file(session_dir))
    assert not os.path.exists(_messages_file(session_dir))
    assert Session.load(session_dir).messages == []

def test_save_is_atomic_for_config(session, session_dir):
    session.save(session_dir)
    assert not os.path.exists(_config_file(session_dir) + '.tmp')

def test_crash_before_the_messages_append_keeps_the_session(session, session_dir, monkeypatch):
    # regression : the config is written **first** — a crash before the messages append leaves
    # a loadable (empty) session, instead of a `messages.jsonl` without config (session lost)
    def _crash(* args, ** kwargs):
        raise OSError('crash (test)')

    monkeypatch.setattr(session_module, 'dump_data', _crash)
    with pytest.raises(OSError):
        session.save(session_dir)

    loaded = Session.load(session_dir)
    assert loaded is not None
    assert (loaded.id, loaded.start, len(loaded)) == (T0_ID, T0, 0)
    # the watermark was not advanced : the next save logs every message
    assert session._n_logged == 0

    monkeypatch.undo()
    assert session.save(session_dir) == 4
    assert texts(Session.load(session_dir)) == texts(session)

def test_load_round_trip(session_dir):
    session = make_session(conv_id = 'c1', continues = 'older', metadata = {'origin' : 'bench'})
    fill_session(session, turns = 2)
    session.add_message(text = 'scored', role = 'user', user = 'pazu', time = T0 + 10, score = 0.5)
    session.close(None, INACTIVITY)
    session.save(session_dir)

    loaded = Session.load(session_dir)
    for key in ('id', 'conv_id', 'start', 'end', 'reason', 'continues', 'participants', 'metadata'):
        assert getattr(loaded, key) == getattr(session, key), key

    assert loaded._n_logged == len(session)
    assert all(isinstance(message, Message) for message in loaded)
    assert texts(loaded) == texts(session)
    assert [str(m.id) for m in loaded] == [str(m.id) for m in session]
    assert [m.time for m in loaded] == [m.time for m in session]
    assert all(m.session_id == T0_ID and m.conv_id == 'c1' for m in loaded)
    assert loaded[-1].metadata == {'score' : 0.5}

def test_loaded_session_appends_only_new_messages(session, session_dir):
    session.save(session_dir)

    loaded = Session.load(session_dir)
    loaded.add_message(text = 'more', role = 'user', time = T0 + 10)
    assert loaded.save(session_dir) == 5
    assert len(load_data(_messages_file(session_dir))) == 5

def test_load_missing_returns_none(tmp_path):
    assert Session.load(str(tmp_path / 'missing')) is None

def test_load_without_config_returns_none(session, session_dir):
    session.save(session_dir)
    os.remove(_config_file(session_dir))
    assert Session.load(session_dir) is None

def test_load_dedups_messages_logged_twice(session, session_dir):
    session.save(session_dir)
    # an interrupted flush (e.g. crash before the watermark update) re-appends the messages
    session._n_logged = 0
    session.save(session_dir)
    assert len(load_data(_messages_file(session_dir))) == 8

    loaded = Session.load(session_dir)
    assert texts(loaded) == texts(session)
    assert loaded._n_logged == 4

def test_load_skips_partial_trailing_line(session, session_dir):
    session.save(session_dir)
    with open(_messages_file(session_dir), 'a', encoding = 'utf-8') as file:
        file.write('{"role": "user", "cont')      # crash mid-write

    loaded = Session.load(session_dir)
    assert texts(loaded) == texts(session)

def test_append_after_partial_trailing_line_keeps_new_message(session, session_dir):
    # regression : the partial line is terminated before the append, otherwise the first new
    # message would be glued to it (one corrupt line) and dropped at load time
    session.save(session_dir)
    with open(_messages_file(session_dir), 'a', encoding = 'utf-8') as file:
        file.write('{"role": "user", "cont')

    session.add_message(text = 'after crash', role = 'user', time = T0 + 10)
    session.save(session_dir)

    assert texts(Session.load(session_dir)) == texts(session)
    with open(_messages_file(session_dir), 'r', encoding = 'utf-8') as file:
        lines = file.read().splitlines()
    assert lines[4] == '{"role": "user", "cont'       # the corrupt line stays isolated
    assert len(lines) == 6

def test_append_after_complete_line_adds_no_blank_line(session, session_dir):
    session.save(session_dir)
    session.add_message(text = 'more', role = 'user', time = T0 + 10)
    session.save(session_dir)

    with open(_messages_file(session_dir), 'r', encoding = 'utf-8') as file:
        content = file.read()
    assert content.endswith('\n') and '\n\n' not in content
    assert len(content.splitlines()) == 5
