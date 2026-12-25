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

""" Tests for :mod:`models.nlu.conversations.audience` : the audience of a conversation (declared, deduced for a `dm`),
the rule of reading another conversation (`can_read`), and the helpers reading the other conversations of an agent from
the disk (`readable_sources`, `closed_sessions`, `speaker_names`). """

import pytest

from models.nlu.conversations import Conversation, ConversationManager, DM, GROUP
from models.nlu.conversations.audience import (
    audience_of, can_read, closed_sessions, readable_sources, speaker_names
)
from models.nlu.conversations.storage import conversation_ids

from ._base import T0, HOUR, make_conv, persist

def _room(conv_id, audience, directory = None, ** kwargs):
    conv = Conversation(id = conv_id, kind = GROUP, directory = directory, ** kwargs)
    conv.declare_audience(audience)
    return conv

def _dm(conv_id, person, directory = None):
    conv = Conversation(id = conv_id, kind = DM, directory = directory)
    conv.add_participant(person)
    return conv

# --- the audience ------------------------------------------------------------------------------

def test_the_audience_is_declared_deduplicated_and_kept():
    conv = Conversation(id = 'c', kind = GROUP)
    assert conv.audience is None and conv.known_audience is None
    conv.declare_audience(['claude', 'nausicaa', 'claude', None, 42])
    assert conv.audience == ['claude', 'nausicaa', '42'] and conv.known_audience == ['claude', 'nausicaa', '42']
    # `None` : unchanged ; a new one replaces it
    conv.declare_audience(None)
    assert conv.audience == ['claude', 'nausicaa', '42']
    conv.declare_audience(('claude', ))
    assert conv.audience == ['claude']
    for wrong in ('claude', 42, {'claude' : 1}):
        with pytest.raises(ValueError):
            conv.declare_audience(wrong)

def test_the_audience_of_a_dm_is_deduced_from_its_participant_never_for_a_room():
    assert _dm('d', 'claude').known_audience == ['claude']
    assert Conversation(id = 'd', kind = DM).known_audience is None

    room = Conversation(id = 'r', kind = GROUP)
    room.add_participant('claude')
    assert room.known_audience is None
    undeclared = Conversation(id = 'u')
    undeclared.add_participant('claude')
    assert undeclared.known_audience is None

def test_the_audience_is_persisted_and_declared_by_the_manager(agent_dir):
    manager = ConversationManager()
    conv = manager.get_conv(conv_id = 'r', directory = agent_dir, kind = GROUP, audience = ['claude', 'nausicaa'])
    assert conv.audience == ['claude', 'nausicaa']
    assert manager.get_conv(conv_id = 'r', directory = agent_dir).audience == ['claude', 'nausicaa']
    conv.save()
    assert Conversation.load(agent_dir, 'r').audience == ['claude', 'nausicaa']

def test_a_rolled_back_turn_restores_the_audience():
    conv  = _room('r', ['claude'])
    state = conv.get_state()
    conv.declare_audience(['claude', 'nausicaa'])
    conv.set_state(state)
    assert conv.audience == ['claude']

# --- the rule ----------------------------------------------------------------------------------

def test_a_reader_reads_a_source_whose_audience_holds_its_own():
    dm, room, stream = _dm('d', 'claude'), _room('r', ['claude', 'nausicaa']), _room('s', ['claude', 'papa', 'nausicaa', 'x'])
    assert can_read(dm, room) and can_read(dm, stream) and can_read(room, stream)
    assert not can_read(room, dm) and not can_read(stream, room)
    # a member absent from the source : not readable
    other = _room('o', ['claude', 'porco'])
    assert not can_read(other, room) and not can_read(room, other)

def test_a_dm_is_read_by_a_dm_only():
    dm = _dm('d', 'claude')
    # a room whose single member is the person of the dm : its audience is included, it never reads the dm
    alone = _room('r', ['claude'])
    assert not can_read(alone, dm) and can_read(dm, alone)
    undeclared = Conversation(id = 'u')
    undeclared.declare_audience(['claude'])
    assert not can_read(undeclared, dm) and can_read(undeclared, alone)
    assert can_read(_dm('d2', 'claude'), dm)
    # ids only : the inclusion alone
    assert can_read(['claude'], ['claude'])

def test_an_unknown_or_empty_audience_reads_nothing_and_is_read_by_nobody():
    dm, unknown, empty = _dm('d', 'claude'), Conversation(id = 'u', kind = GROUP), _room('e', [])
    assert audience_of(unknown) is None and audience_of(empty) is None
    for conv in (unknown, empty):
        assert not can_read(dm, conv) and not can_read(conv, dm)
    assert audience_of(['b', 'a']) == frozenset({'a', 'b'}) and can_read(['a'], ['a', 'b'])

def test_a_conversation_never_reads_itself():
    room = _room('r', ['claude'])
    assert not can_read(room, room)
    assert can_read(room, _room('r2', ['claude']))

# --- the helpers --------------------------------------------------------------------------------

def test_the_readable_sources_are_read_from_the_disk(agent_dir):
    dm = _dm('claude', 'claude', directory = agent_dir)
    persist(dm)
    for conv_id, audience in (('nausicaa', ['claude', 'nausicaa']), ('porco', ['porco']), ('unknown', None)):
        room = _room(conv_id, audience, directory = agent_dir)
        persist(room)

    assert conversation_ids(agent_dir) == ['claude', 'nausicaa', 'porco', 'unknown']
    assert [source.id for source in readable_sources(dm)] == ['nausicaa']
    assert readable_sources(_dm('mem', 'claude')) == []
    assert readable_sources(Conversation(id = 'u', kind = GROUP, directory = agent_dir)) == []

def test_closed_sessions_since_a_time_the_most_recent_first(agent_dir):
    conv = persist(make_conv(3, directory = agent_dir, close_last = True))
    sessions = list(closed_sessions(conv))
    assert [s['id'] for s in sessions] == list(reversed(conv.session_ids))
    assert all(s['end'] is not None for s in sessions)
    assert [s['id'] for s in closed_sessions(conv, since = T0 + HOUR + 10)] == [conv.session_ids[-1]]
    # at the latest at `until` : the most recent one left out
    ends = [s['end'] for s in sessions]
    assert [s['id'] for s in closed_sessions(conv, until = ends[0] - 1)] == [s['id'] for s in sessions[1 :]]
    assert [s['id'] for s in closed_sessions(conv, until = ends[0])] == [s['id'] for s in sessions]

    open_conv = persist(make_conv(2, conv_id = 'c2', directory = agent_dir))
    assert [s['id'] for s in closed_sessions(open_conv)] == [open_conv.session_ids[0]]

def test_speaker_names_leave_out_the_readers_and_are_bounded(agent_dir):
    conv = Conversation(id = 'r', kind = GROUP, directory = agent_dir)
    session, _ = conv.resolve_session(T0)
    for i, (user, user_id) in enumerate([('Claude', 'claude'), ('Nausicaä', 'nausicaa'), ('Haku', None), ('Nausicaä', 'nausicaa')]):
        session.add_message(text = 'hi', role = 'user', user = user, user_id = user_id, time = T0 + i)
        session.add_message(text = 'hello', role = 'assistant', time = T0 + i + .5)
    conv.close_session()
    persist(conv)

    loaded = Conversation.load(agent_dir, 'r')
    assert speaker_names(loaded, loaded.session_ids) == (['Claude', 'Nausicaä', 'Haku'], 0)
    assert speaker_names(loaded, loaded.session_ids, exclude = ['claude']) == (['Nausicaä', 'Haku'], 0)
    assert speaker_names(loaded, loaded.session_ids, exclude = ['claude'], max_names = 1) == (['Nausicaä'], 1)

# --- an inner conversation -----------------------------------------------------------------------------------

def test_an_inner_conversation_reads_as_its_parent_never_its_parent_itself():
    from models.nlu.conversations import InnerConversation

    dm, other = _dm('dm', 'claude'), _dm('other', 'claude')
    room = _room('room', ['claude', 'nausicaa'])
    inner = InnerConversation(parent = 'dm', parent_kind = DM, inner_id = 'skill-x')
    inner.audience = dm.known_audience
    # the inner conversation of a `dm` reads like a `dm` : another `dm` of its person, its rooms — never its own parent
    assert can_read(inner, other) and can_read(inner, room) and not can_read(inner, dm)
    # its parent unknown : as before, never a `dm`
    unknown = InnerConversation(parent = 'dm', inner_id = 'skill-y')
    unknown.audience = dm.known_audience
    assert not can_read(unknown, other) and can_read(unknown, room)
