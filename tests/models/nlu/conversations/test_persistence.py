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

""" End-to-end on-disk scenarios of the conversation layer, driven like ``BaseLLM.infer`` does :
``ConversationManager.get_conv`` -> ``resolve_session`` -> messages added to the session ->
``save(conv, session)``, with a **fresh** ``ConversationManager`` standing for a restart.

Storage, in the agent directory ::

    {agent_dir}/conversations/{conv_id}/
        config.json                 the conversation (last session + last activity, prompts, ...)
        {session_id}/config.json    the session (start, end, reason, participants, continues, ...)
        {session_id}/messages.jsonl append-only, messages only

The unit-level ``save`` / ``load`` of each class are tested in ``test_session.py`` /
``test_conversation.py``.
"""

import os

from utils import load_data, load_json
from models.nlu.conversations import ConversationManager, Session, CONVERSATION, EXPLICIT, INACTIVITY
from models.nlu.conversations import conversation_manager as cm

from ._base import T0, MINUTE, HOUR, fill_session, texts

INACTIVITY_GAP = 30 * MINUTE


def _turn(manager, agent_dir, now, *, conv_id = 'c1', turns = 1, prefix = '', ** kwargs):
    """ One (or several) complete turn(s) at `now`, persisted like `BaseLLM._finalize_turn`. """
    conv = manager.get_conv(conv_id = conv_id, directory = agent_dir)
    session, closed = manager.resolve_session(conv, now, inactivity = INACTIVITY_GAP, ** kwargs)
    fill_session(session, turns, start = now, prefix = prefix)
    manager.save(conv, session)
    return conv, session, closed

def _restart(agent_dir, conv_id = 'c1'):
    """ A fresh registry (e.g. a process restart) : everything is rebuilt from the disk. """
    manager = ConversationManager()
    return manager, manager.get_conv(conv_id = conv_id, directory = agent_dir)


# --- layout ------------------------------------------------------------------------

def test_directory_layout(manager, agent_dir):
    conv, first, _ = _turn(manager, agent_dir, T0)
    _, second, _   = _turn(manager, agent_dir, T0 + HOUR)

    conv_dir = os.path.join(agent_dir, 'conversations', 'c1')
    assert conv.conv_dir == conv_dir
    assert sorted(os.listdir(conv_dir)) == sorted(['config.json', first.id, second.id])
    for session in (first, second):
        assert sorted(os.listdir(os.path.join(conv_dir, session.id))) == ['config.json', 'messages.jsonl']

def test_non_session_directories_are_not_sessions(manager, agent_dir):
    # e.g. `memory/` : the data of the conversation-scoped memories, next to the sessions
    conv, first, _ = _turn(manager, agent_dir, T0)
    os.makedirs(os.path.join(conv.conv_dir, 'memory', 'episodic'))

    _, conv2 = _restart(agent_dir)
    assert conv2.session_ids == [first.id]
    assert [session.id for session in conv2.iter_sessions()] == [first.id]

def test_conversation_config_tracks_the_last_session(manager, agent_dir):
    _turn(manager, agent_dir, T0)
    conv, second, _ = _turn(manager, agent_dir, T0 + HOUR)

    config = load_json(os.path.join(conv.conv_dir, 'config.json'))
    assert config['last_session'] == second.id
    assert config['last_time'] == T0 + HOUR + 1

def test_messages_log_holds_messages_only(manager, agent_dir):
    conv, session, _ = _turn(manager, agent_dir, T0, turns = 2)

    records = load_data(os.path.join(conv.get_session_dir(session.id), 'messages.jsonl'))
    assert [record['content'] for record in records] == texts(session)
    assert all(record['session_id'] == session.id and record['conv_id'] == 'c1' for record in records)

def test_closed_session_config_on_disk(manager, agent_dir):
    conv, first, _ = _turn(manager, agent_dir, T0)
    _turn(manager, agent_dir, T0 + HOUR)

    config = load_json(os.path.join(conv.get_session_dir(first.id), 'config.json'))
    assert (config['start'], config['end'], config['reason']) == (T0, T0 + 1, INACTIVITY)
    assert config['participants'] == ['anna']


# --- restart -----------------------------------------------------------------------

def test_restart_resumes_the_active_session(manager, agent_dir):
    _, session, _ = _turn(manager, agent_dir, T0)

    manager2, conv2 = _restart(agent_dir)
    resumed, closed = manager2.resolve_session(conv2, T0 + MINUTE, inactivity = INACTIVITY_GAP)
    assert closed == [] and resumed.id == session.id and resumed is not session

    fill_session(resumed, 1, start = T0 + MINUTE, prefix = 'more ')
    manager2.save(conv2, resumed)

    # the reloaded watermark only lets the new messages through : no duplicated line
    records = load_data(os.path.join(conv2.get_session_dir(session.id), 'messages.jsonl'))
    assert len(records) == 4

    _, conv3 = _restart(agent_dir)
    assert len(conv3.active_session) == 4

def test_restart_expires_the_session_from_the_persisted_activity(manager, agent_dir):
    _, session, _ = _turn(manager, agent_dir, T0)

    manager2, conv2 = _restart(agent_dir)
    now = T0 + 1 + INACTIVITY_GAP + 1
    new, closed = manager2.resolve_session(conv2, now, inactivity = INACTIVITY_GAP)

    assert [s.id for s in closed] == [session.id]
    assert closed[0].end == T0 + 1 and new.start == now
    assert Session.load(conv2.get_session_dir(session.id)).reason == INACTIVITY

def test_restart_with_another_inactivity_keeps_the_recorded_boundaries(manager, agent_dir):
    """ The boundaries are **recorded**, never re-derived from the configuration : restarting with
        a gap that would have merged the past sessions leaves them as they were closed """
    _, first, _  = _turn(manager, agent_dir, T0, prefix = 'a ')
    _, second, _ = _turn(manager, agent_dir, T0 + HOUR, prefix = 'b ')
    _turn(manager, agent_dir, T0 + 2 * HOUR, prefix = 'c ')

    manager2, conv2 = _restart(agent_dir)
    session, closed = manager2.resolve_session(conv2, T0 + 2 * HOUR + MINUTE, inactivity = 10 * HOUR)
    assert closed == [] and conv2.session_ids == [first.id, second.id, session.id]

    for original in (first, second):
        loaded = conv2.get_session(original.id)
        assert (loaded.start, loaded.end, loaded.reason) == (original.start, original.end, INACTIVITY)
        assert texts(loaded) == texts(original)

def test_restart_conversation_history_across_sessions(manager, agent_dir):
    for i in range(3):
        _turn(manager, agent_dir, T0 + i * HOUR, prefix = 's{} '.format(i))

    _, conv = _restart(agent_dir)
    assert texts(conv.history(CONVERSATION)) == [
        '{}{} message 0'.format(prefix, role)
        for prefix in ('s0 ', 's1 ', 's2 ') for role in ('user', 'assistant')
    ]


# --- resumption of a closed session ------------------------------------------------

def test_resumption_survives_a_restart(manager, agent_dir):
    _, first, _ = _turn(manager, agent_dir, T0, prefix = 'old ')
    _turn(manager, agent_dir, T0 + HOUR, prefix = 'other ')
    conv, resumed, closed = _turn(
        manager, agent_dir, T0 + 2 * HOUR, session_id = first.id, prefix = 'new '
    )
    assert closed[0].reason == EXPLICIT

    _, conv2 = _restart(agent_dir)
    loaded = conv2.active_session

    assert loaded.id == resumed.id and loaded.continues == first.id
    assert [m.copied_from for m in loaded[:2]] == [str(m.id) for m in first]
    # the copies are the starting point of the session ...
    assert texts(conv2.history()) == texts(first) + ['new user message 0', 'new assistant message 0']
    # ... but are counted once conversation-wide
    assert texts(conv2.history(CONVERSATION)) == [
        'old user message 0', 'old assistant message 0',
        'other user message 0', 'other assistant message 0',
        'new user message 0', 'new assistant message 0'
    ]

    # the resumed session was never rewritten
    on_disk = Session.load(conv2.get_session_dir(first.id))
    assert texts(on_disk) == texts(first) and on_disk.end == first.end


# --- aborted turn ------------------------------------------------------------------

def test_aborted_turn_after_a_closing_leaves_a_dangling_pointer(manager, agent_dir):
    conv, first, _ = _turn(manager, agent_dir, T0)

    # an aborted turn : the resolution closed (and persisted) `first`, then the state is rolled back
    state = conv.get_state()
    aborted, closed = manager.resolve_session(conv, T0 + HOUR, inactivity = INACTIVITY_GAP)
    conv.set_state(state)
    assert closed == [first]

    # in memory : back on the (closed) previous session
    assert conv.last_session == first.id and conv.active_session is None

    # on disk : the closing is kept, the pointer designates a session that was never saved
    manager2, conv2 = _restart(agent_dir)
    assert Session.load(conv2.get_session_dir(first.id)).is_closed
    assert conv2.last_session == aborted.id
    assert conv2.active_session is None
    assert conv2.session_ids == [first.id]

    # ... which is harmless : the next turn simply opens a new session
    session, closed = manager2.resolve_session(conv2, T0 + 2 * HOUR, inactivity = INACTIVITY_GAP)
    assert closed == [] and session.id not in (first.id, aborted.id)
    assert conv2.session_ids == [first.id, session.id]

def test_aborted_turn_messages_are_not_persisted(manager, agent_dir):
    conv, session, _ = _turn(manager, agent_dir, T0)

    conv_state, session_state = conv.get_state(), session.get_state()
    manager.resolve_session(conv, T0 + MINUTE, inactivity = INACTIVITY_GAP)
    session.add_message(text = 'aborted', role = 'user', time = T0 + MINUTE)
    session.set_state(session_state)
    conv.set_state(conv_state)

    _turn(manager, agent_dir, T0 + 2 * MINUTE, prefix = 'next ')

    _, conv2 = _restart(agent_dir)
    assert 'aborted' not in texts(conv2.active_session)
    assert len(conv2.active_session) == 4


# --- recovery ----------------------------------------------------------------------

def test_duplicated_flush_is_loaded_once(manager, agent_dir):
    conv, session, _ = _turn(manager, agent_dir, T0, turns = 2)
    session._n_logged = 0                      # e.g. a crash before the watermark update
    manager.save(conv, session)

    _, conv2 = _restart(agent_dir)
    assert texts(conv2.active_session) == texts(session)
    assert len(conv2.history(CONVERSATION)) == 4

def test_evicted_conversation_does_not_duplicate_messages(manager, agent_dir, monkeypatch):
    monkeypatch.setattr(cm, '_max_conv_in_memory', 1)

    conv, session, _ = _turn(manager, agent_dir, T0)
    _turn(manager, agent_dir, T0, conv_id = 'other')                  # evicts `c1`
    assert (agent_dir, 'c1') not in manager

    conv2, session2, _ = _turn(manager, agent_dir, T0 + MINUTE, prefix = 'more ')
    assert conv2 is not conv and session2.id == session.id

    records = load_data(os.path.join(conv2.get_session_dir(session.id), 'messages.jsonl'))
    assert len(records) == 4
    assert len({record['id'] for record in records}) == 4

def test_conversations_of_different_agents_are_isolated(manager, tmp_path):
    first, second = str(tmp_path / 'agent1'), str(tmp_path / 'agent2')
    _turn(manager, first, T0, prefix = 'first ')
    _turn(manager, second, T0, prefix = 'second ')

    # same conversation id, two agents : two independent conversations on disk
    for directory, prefix in ((first, 'first '), (second, 'second ')):
        _, conv = _restart(directory)
        assert texts(conv.active_session) == [prefix + 'user message 0', prefix + 'assistant message 0']
        assert len(conv.session_ids) == 1
