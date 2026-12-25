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

""" Tests for :class:`models.nlu.conversations.conversation_manager.ConversationManager`.

Covers the registry (``get_conv`` : creation / reuse / ``(directory, conv_id)`` keys / loading from
disk, the bounded LRU eviction of the persisted conversations, ``pop``), the agent configuration
(``get_agent_config``), the priorities of the effective inactivity gap (``get_inactivity`` :
kwarg > conversation > agent ``config.json`` > manager default) and time zone (``get_timezone``), and the persistence hooks
(``resolve_session`` / ``close_session`` persist the sessions they close, ``save``).

The end-to-end on-disk scenarios (restart, resumption, aborted turn, ...) live in
``test_persistence.py``.
"""

import os

import pytest

from utils import dump_json, load_json
from models.nlu.conversations import ConversationManager, Conversation, Session, EXPLICIT, INACTIVITY
from models.nlu.conversations import conversation_manager as cm

from ._base import T0, MINUTE, HOUR, fill_session, texts


def _write_agent_config(agent_dir, ** config):
    dump_json(os.path.join(agent_dir, 'config.json'), config)


# --- get_conv : creation / reuse ---------------------------------------------------

def test_get_conv_default_in_memory(manager):
    conv = manager.get_conv()

    assert conv.id == 'cli' and conv.directory is None and not conv.is_persisted
    assert (None, 'cli') in manager
    assert len(manager) == 1

def test_get_conv_filters_kwargs_to_init_fields(manager):
    conv = manager.get_conv(
        conv_id = 'c1', name = 'hello', inactivity = 60., metadata = {'k' : 'v'}, documents = ['a.pdf'], junk = 'ignored'
    )
    assert (conv.id, conv.name, conv.inactivity, conv.metadata) == ('c1', 'hello', 60., {'k' : 'v'})
    assert not hasattr(conv, 'junk') and not hasattr(conv, 'documents')

def test_get_conv_never_injects_messages(manager):
    # the conversation has no messages : a `messages` kwarg is not an initial field
    conv = manager.get_conv(conv_id = 'c1', messages = [{'text' : 'hi', 'role' : 'user'}])
    assert conv.session_ids == [] and conv.active_session is None

def test_get_conv_reuses_cached_instance(manager):
    first = manager.get_conv(conv_id = 'c1', name = 'first')
    first.resolve_session(T0)

    second = manager.get_conv(conv_id = 'c1', name = 'second')
    assert second is first
    # the initial fields only apply to a **new** conversation
    assert second.name == 'first'

def test_get_conv_stringifies_id(manager):
    conv = manager.get_conv(conv_id = 42)
    assert conv.id == '42'
    assert manager.get_conv(conv_id = '42') is conv

def test_get_conv_is_keyed_by_agent_directory(manager, tmp_path):
    first, second = str(tmp_path / 'agent1'), str(tmp_path / 'agent2')

    in_memory = manager.get_conv(conv_id = 'c1')
    in_first  = manager.get_conv(conv_id = 'c1', directory = first)
    in_second = manager.get_conv(conv_id = 'c1', directory = second)

    assert len({id(in_memory), id(in_first), id(in_second)}) == 3
    assert (in_first.directory, in_second.directory) == (first, second)
    assert len(manager) == 3

def test_get_conv_creates_unsaved_persisted_conv(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir, name = 'new')
    assert conv.is_persisted and conv.name == 'new'
    # nothing is written until something is saved
    assert not os.path.exists(conv.conv_dir)

def test_get_conv_loads_from_disk(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir, name = 'saved')
    session, _ = manager.resolve_session(conv, T0)
    fill_session(session, 1, start = T0)
    manager.save(conv, session)

    # a fresh registry (e.g. a restart) rebuilds it from `config.json`, ignoring the kwargs
    loaded = ConversationManager().get_conv(conv_id = 'c1', directory = agent_dir, name = 'other')
    assert loaded is not conv
    assert (loaded.name, loaded.last_session, loaded.last_time) == ('saved', session.id, T0 + 1)
    assert texts(loaded.active_session) == texts(session)


# --- get_conv : LRU eviction -------------------------------------------------------

def test_evicts_least_recently_used_persisted_conv(manager, agent_dir, monkeypatch):
    monkeypatch.setattr(cm, '_max_conv_in_memory', 2)

    manager.get_conv(conv_id = 'c1', directory = agent_dir)
    manager.get_conv(conv_id = 'c2', directory = agent_dir)
    manager.get_conv(conv_id = 'c1', directory = agent_dir)     # refreshes `c1`
    manager.get_conv(conv_id = 'c3', directory = agent_dir)

    assert (agent_dir, 'c2') not in manager
    assert (agent_dir, 'c1') in manager and (agent_dir, 'c3') in manager

def test_in_memory_conv_never_evicted(manager, agent_dir, monkeypatch):
    monkeypatch.setattr(cm, '_max_conv_in_memory', 1)

    in_memory = manager.get_conv(conv_id = 'volatile')
    manager.get_conv(conv_id = 'c1', directory = agent_dir)

    # the in-memory conversation is not persisted anywhere : it is kept, the persisted one goes
    assert (None, 'volatile') in manager
    assert (agent_dir, 'c1') not in manager
    assert manager.get_conv(conv_id = 'volatile') is in_memory

def test_evicted_conv_is_reloaded_from_disk(manager, agent_dir, monkeypatch):
    monkeypatch.setattr(cm, '_max_conv_in_memory', 1)

    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir)
    session, _ = manager.resolve_session(conv, T0)
    fill_session(session, 1, start = T0)
    manager.save(conv, session)

    manager.get_conv(conv_id = 'c2', directory = agent_dir)          # evicts `c1`
    reloaded = manager.get_conv(conv_id = 'c1', directory = agent_dir)

    assert reloaded is not conv
    assert reloaded.last_session == session.id
    assert texts(reloaded.active_session) == texts(session)


# --- pop ---------------------------------------------------------------------------

def test_pop_by_id(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir)

    assert manager.pop('c1') is None                              # wrong agent (in-memory)
    assert manager.pop('c1', directory = agent_dir) is conv
    assert (agent_dir, 'c1') not in manager

def test_pop_by_conversation(manager, agent_dir):
    conv = manager.get_conv(conv_id = 42, directory = agent_dir)
    assert manager.pop(conv) is conv
    assert len(manager) == 0

def test_pop_unknown_returns_none(manager):
    assert manager.pop('unknown') is None


# --- get_agent_config --------------------------------------------------------------

def test_agent_config_in_memory_agent(manager):
    assert manager.get_agent_config(None) == {}

def test_agent_config_missing_file(manager, agent_dir):
    assert manager.get_agent_config(agent_dir) == {}

def test_agent_config_is_read_and_cached(manager, agent_dir):
    _write_agent_config(agent_dir, inactivity = 60.)
    assert manager.get_agent_config(agent_dir) == {'inactivity' : 60.}

    _write_agent_config(agent_dir, inactivity = 120.)
    assert manager.get_agent_config(agent_dir) == {'inactivity' : 60.}
    assert ConversationManager().get_agent_config(agent_dir) == {'inactivity' : 120.}


# --- get_inactivity : priorities ---------------------------------------------------

def test_inactivity_default(agent_dir):
    assert ConversationManager().get_inactivity(Conversation()) == 1800.
    assert ConversationManager(inactivity = 10.).get_inactivity(Conversation()) == 10.
    # no agent config file : the manager default
    conv = Conversation(directory = agent_dir)
    assert ConversationManager(inactivity = 10.).get_inactivity(conv) == 10.

def test_inactivity_agent_config_overrides_default(manager, agent_dir):
    _write_agent_config(agent_dir, inactivity = 60.)
    assert manager.get_inactivity(Conversation(directory = agent_dir)) == 60.
    # the agent config of a directory never applies to an in-memory conversation
    assert manager.get_inactivity(Conversation()) == manager.inactivity

def test_inactivity_agent_config_null_disables_expiration(manager, agent_dir):
    _write_agent_config(agent_dir, inactivity = None)
    assert manager.get_inactivity(Conversation(directory = agent_dir)) is None

def test_inactivity_conversation_overrides_agent(manager, agent_dir):
    _write_agent_config(agent_dir, inactivity = 60.)
    assert manager.get_inactivity(Conversation(directory = agent_dir, inactivity = 5.)) == 5.

def test_inactivity_kwarg_overrides_everything(manager, agent_dir):
    _write_agent_config(agent_dir, inactivity = 60.)
    conv = Conversation(directory = agent_dir, inactivity = 5.)
    assert manager.get_inactivity(conv, 1.) == 1.


# --- get_timezone : priorities -----------------------------------------------------

def test_timezone_priorities(manager, agent_dir):
    # default : the machine's local time
    assert ConversationManager().get_timezone(Conversation()) is None
    assert ConversationManager().get_timezone(Conversation(directory = agent_dir)) is None
    # the agent configuration (cached by the manager : written before its first read)
    _write_agent_config(agent_dir, timezone = 'Europe/Brussels')
    assert manager.get_timezone(Conversation(directory = agent_dir)) == 'Europe/Brussels'
    # never for an in-memory conversation
    assert manager.get_timezone(Conversation()) is None
    conv = Conversation(directory = agent_dir, timezone = 'Asia/Tokyo')
    assert manager.get_timezone(conv) == 'Asia/Tokyo'
    assert manager.get_timezone(conv, 'UTC') == 'UTC'

def test_unknown_timezone_raises(manager):
    with pytest.raises(Exception):
        manager.get_timezone(Conversation(), 'Mars/Olympus')


# --- resolve_session ---------------------------------------------------------------

def test_resolve_session_uses_effective_inactivity(manager):
    conv = manager.get_conv(conv_id = 'c1', inactivity = MINUTE)
    first, _ = manager.resolve_session(conv, T0)

    session, closed = manager.resolve_session(conv, T0 + MINUTE + 1)
    assert closed == [first] and first.reason == INACTIVITY and session is not first

    # the kwarg wins over the conversation value
    session2, closed = manager.resolve_session(conv, T0 + 2 * HOUR, inactivity = 3 * HOUR)
    assert session2 is session and closed == []

def test_resolve_session_forwards_explicit_arguments(manager):
    conv = manager.get_conv(conv_id = 'c1')
    first, _ = manager.resolve_session(conv, T0)
    fill_session(first, 1, start = T0)

    second, closed = manager.resolve_session(conv, T0 + MINUTE, new_session = True)
    assert closed == [first] and first.reason == EXPLICIT

    third, closed = manager.resolve_session(conv, T0 + 2 * MINUTE, session_id = first.id)
    assert closed == [second] and third.continues == first.id

def test_resolve_session_persists_closed_sessions(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir)
    first, _ = manager.resolve_session(conv, T0)
    fill_session(first, 1, start = T0)
    manager.save(conv, first)

    second, closed = manager.resolve_session(conv, T0 + HOUR, inactivity = 30 * MINUTE)
    assert closed == [first]

    # the closing is persisted right away (a fact, whatever the outcome of the turn)
    on_disk = Session.load(conv.get_session_dir(first.id))
    assert (on_disk.end, on_disk.reason) == (T0 + 1, INACTIVITY)
    assert load_json(os.path.join(conv.conv_dir, 'config.json'))['last_session'] == second.id

def test_resolve_session_without_closing_writes_nothing(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir)
    manager.resolve_session(conv, T0)
    # the turn persists its session at the end (`save`), the resolution alone writes nothing
    assert not os.path.exists(conv.conv_dir)

def test_resolve_session_in_memory_writes_nothing(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1')
    manager.resolve_session(conv, T0)
    _, closed = manager.resolve_session(conv, T0 + MINUTE, new_session = True)
    assert len(closed) == 1
    assert os.listdir(agent_dir) == []


# --- close_session -----------------------------------------------------------------

def test_close_session_persists(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir)
    session, _ = manager.resolve_session(conv, T0)
    fill_session(session, 1, start = T0)

    assert manager.close_session(conv, reason = 'command') is session
    on_disk = Session.load(conv.get_session_dir(session.id))
    assert on_disk.is_closed and on_disk.reason == 'command' and len(on_disk) == 2
    assert load_json(os.path.join(conv.conv_dir, 'config.json'))['last_time'] == T0 + 1

def test_close_session_at_given_time(manager):
    conv = manager.get_conv(conv_id = 'c1')
    session, _ = manager.resolve_session(conv, T0)
    manager.close_session(conv, T0 + HOUR)
    assert (session.end, session.reason) == (T0 + HOUR, EXPLICIT)

def test_close_session_at_given_time_persisted(manager, agent_dir):
    # regression : `last_time` (the last activity) is the same in memory and on disk, whatever
    # the close time
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir)
    session, _ = manager.resolve_session(conv, T0)
    fill_session(session, 1, start = T0)

    manager.close_session(conv, T0 + HOUR)
    assert Session.load(conv.get_session_dir(session.id)).end == T0 + HOUR
    assert conv.last_time == T0 + 1
    assert load_json(os.path.join(conv.conv_dir, 'config.json'))['last_time'] == T0 + 1

def test_close_session_without_active_session(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir)
    assert manager.close_session(conv) is None
    assert not os.path.exists(conv.conv_dir)


# --- save --------------------------------------------------------------------------

def test_save_in_memory_is_a_no_op(manager):
    conv = manager.get_conv(conv_id = 'c1')
    session, _ = manager.resolve_session(conv, T0)
    fill_session(session, 1, start = T0)

    assert manager.save(conv, session) is False
    assert session._n_logged == 0

def test_save_persists_sessions_then_config(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir)
    session, _ = manager.resolve_session(conv, T0)
    fill_session(session, 2, start = T0)

    assert manager.save(conv, session) is True
    assert session._n_logged == 4
    assert len(Session.load(conv.get_session_dir(session.id))) == 4
    assert os.path.exists(os.path.join(conv.conv_dir, 'config.json'))

def test_save_updates_last_time_of_the_last_session(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir)
    session, _ = manager.resolve_session(conv, T0)
    assert conv.last_time == T0

    fill_session(session, 1, start = T0 + MINUTE)
    manager.save(conv, session)
    assert conv.last_time == T0 + MINUTE + 1
    assert load_json(os.path.join(conv.conv_dir, 'config.json'))['last_time'] == T0 + MINUTE + 1

def test_save_skips_none_sessions(manager, agent_dir):
    conv = manager.get_conv(conv_id = 'c1', directory = agent_dir)
    assert manager.save(conv, None) is True
    # only the conversation config
    assert os.listdir(conv.conv_dir) == ['config.json']
