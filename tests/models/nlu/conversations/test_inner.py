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

""" The inner conversations of a conversation (`models.nlu.conversations.inner`) : the policy in roles resolved in ids,
the status and the events of an inner conversation (who may decide them), its speakers, its storage under its parent,
its resolution by the `ConversationManager` (audience inherited, first session with copies, never closed by inactivity)
and the suspension of a conversation. """

import os
import pickle

import pytest

from models.nlu.conversations import (
    AGENT_ACTOR, APPROVER, SPEAKER, SUSPENDED, INNER, INNER_STATUS, UNKNOWN_INNER, ConversationSuspended,
    InnerConversation, InnerPolicy, TurnRefused, inner_conv_id
)
from models.nlu.conversations.inner import (
    ABANDONED, DELIVERED, INTERRUPTED, OPEN, PENDING, PROPOSED, REFUSED
)
from models.nlu.conversations.storage import inner_ids

from ._base import T0, MINUTE, HOUR, fill_session


POLICY = InnerPolicy(
    agents = ('agent:bot', ), approve_open = ('admin', ), approve_close = ('admin', ), family = 'skill'
)

def _parent(manager, conv_id = 'dm', directory = None, user = 'anna', kind = 'dm'):
    conv = manager.get_conv(conv_id = conv_id, directory = directory, kind = kind)
    session, _ = manager.resolve_session(conv, T0)
    fill_session(session, turns = 3)
    conv.add_participant(user)
    return conv

def _inner(manager, parent, name = 'skill-weather', policy = POLICY, roles = None, caller = 'anna'):
    roles    = roles if roles is not None else {'admin' : ['anna']}
    resolved = policy.resolve(roles, caller = caller, audience = parent.known_audience)
    inner = manager.create_inner(parent, name)
    inner.reopen(opener = {'kind' : 'tool', 'call_id' : 'call_1', 'caller' : caller}, policy = resolved,
                  audience = parent.known_audience, now = T0)
    return inner


# --- policy ------------------------------------------------------------------------

def test_policy_resolves_its_roles():
    policy = POLICY.resolve({'admin' : ['admin1']}, caller = 'anna', audience = ['anna'])
    assert policy['members'] == ['anna', 'admin1'] and policy['agents'] == ['agent:bot']
    assert policy['speak'] == ['anna', 'admin1', 'agent:bot']
    assert policy['approve_open'] == ['admin1'] and policy['approve_close'] == ['admin1']
    assert policy['family'] == 'skill' and policy['summaries'] == 2

def test_policy_literal_ids_and_audience():
    policy = InnerPolicy(members = ('audience', 'pazu'), speak = None).resolve(audience = ['anna', 'sophie'])
    assert policy['members'] == ['anna', 'sophie', 'pazu'] and policy['speak'] is None
    assert policy['approve_open'] is None and policy['approve_close'] is None

def test_policy_validates_the_agent_context():
    with pytest.raises(ValueError):
        InnerPolicy(agent_context = 'everything')


# --- structure ---------------------------------------------------------------------

def test_inner_id_and_kind(manager):
    parent = _parent(manager)
    inner = _inner(manager, parent)
    assert inner.id == inner_conv_id('dm', 'skill-weather') and inner.kind == INNER
    assert inner.is_inner and not inner.is_group and not parent.is_inner
    assert inner.known_audience == ['anna']

@pytest.mark.parametrize('name', ['', 'a b', 'x/y', None])
def test_inner_ids_are_slugs(name):
    with pytest.raises(ValueError):
        InnerConversation(parent = 'dm', inner_id = name)

def test_opening_needs_an_approval_unless_the_audience_approves(manager):
    """ Opened at once in the DM of an approver, proposed in a room where others read """
    assert _inner(manager, _parent(manager)).status == OPEN

    room   = manager.get_conv(conv_id = 'room', kind = 'group', audience = ['anna', 'pazu'])
    inner = _inner(manager, room)
    assert inner.status == PROPOSED

def test_an_explicit_approval_even_in_the_dm_of_an_approver(manager):
    policy = InnerPolicy(approve_open = ('admin', ), implicit_approval = False)
    assert policy.resolve({'admin' : ['anna']})['implicit_approval'] is False
    inner = _inner(manager, _parent(manager), policy = policy)
    assert inner.status == PROPOSED
    assert inner.record('refuse_open', by = 'anna')['status'] == REFUSED

def test_without_approver_the_opening_is_direct(manager):
    room   = manager.get_conv(conv_id = 'room', kind = 'group', audience = ['anna', 'pazu'])
    inner = _inner(manager, room, policy = InnerPolicy())
    assert inner.status == OPEN


# --- speakers ----------------------------------------------------------------------

def test_only_the_speakers_of_the_policy_speak(manager):
    inner = _inner(manager, _parent(manager))
    inner.check_participant('anna')
    inner.check_participant('agent:bot')
    inner.check_participant(None)
    with pytest.raises(TurnRefused) as error:
        inner.add_participant('ursula')
    assert error.value.code == SPEAKER and 'ursula' not in inner.participants

def test_an_agent_speaks_in_the_inner_conversation_of_a_dm(manager):
    """ An inner conversation is not a `dm` : an agent is a second speaker, never a second participant of the DM """
    parent = _parent(manager)
    inner = _inner(manager, parent)
    inner.add_participant('anna')
    inner.add_participant('agent:bot')
    assert inner.participants == ['anna', 'agent:bot'] and parent.participants == ['anna']
    assert inner.known_audience == ['anna']


# --- events ------------------------------------------------------------------------

def test_events_of_a_delivered_inner_conversation(manager):
    room   = manager.get_conv(conv_id = 'room', kind = 'group', audience = ['anna', 'pazu'])
    inner = _inner(manager, room)

    with pytest.raises(TurnRefused) as error:
        inner.record('approve_open', by = 'pazu')
    assert error.value.code == APPROVER

    assert inner.record('approve_open', by = 'anna', now = 1.)['status'] == OPEN
    assert inner.record('finish', by = AGENT_ACTOR)['status'] == PENDING
    assert inner.record('refuse_close', by = 'anna')['status'] == OPEN
    assert inner.record('finish', by = AGENT_ACTOR)['status'] == PENDING
    record = inner.record('approve_close', by = 'anna', reason = 'good')
    assert record == {'event' : 'approve_close', 'by' : 'anna', 'time' : None, 'from' : PENDING, 'status' : DELIVERED,
                      'reason' : 'good'}
    assert inner.is_closed and not inner.is_active
    assert [event['event'] for event in inner.events] == [
        'open', 'approve_open', 'finish', 'refuse_close', 'finish', 'approve_close'
    ]

def test_an_event_invalid_in_the_status_is_refused(manager):
    inner = _inner(manager, _parent(manager))
    with pytest.raises(TurnRefused) as error:
        inner.record('approve_open', by = 'anna')
    assert error.value.code == INNER_STATUS
    with pytest.raises(ValueError):
        inner.record('explode')

def test_finish_delivers_without_approver_of_the_delivery(manager):
    inner = _inner(manager, _parent(manager), policy = InnerPolicy(approve_close = None))
    assert inner.record('finish', by = AGENT_ACTOR)['status'] == DELIVERED

@pytest.mark.parametrize('event, by, status', [
    ('refuse_open', 'anna', REFUSED),
    ('abandon', AGENT_ACTOR, ABANDONED),
    ('abandon', 'sophie', ABANDONED),        # the caller
    ('interrupt', None, INTERRUPTED),
    ('interrupt', 'anna', INTERRUPTED)
])
def test_closing_events(manager, event, by, status):
    room   = manager.get_conv(conv_id = 'room', kind = 'group', audience = ['sophie', 'pazu'])
    inner = _inner(manager, room, caller = 'sophie')
    assert inner.status == PROPOSED
    assert inner.record(event, by = by)['status'] == status

@pytest.mark.parametrize('event, by', [('abandon', 'pazu'), ('interrupt', AGENT_ACTOR), ('finish', 'pazu')])
def test_who_may_not_decide(manager, event, by):
    inner = _inner(manager, _parent(manager))
    with pytest.raises(TurnRefused) as error:
        inner.record(event, by = by)
    assert error.value.code == APPROVER

def test_an_inner_conversation_opens_again_once_closed(manager):
    parent = _parent(manager)
    inner = _inner(manager, parent)
    with pytest.raises(TurnRefused):
        inner.reopen(opener = {'kind' : 'tool'}, policy = inner.policy)
    inner.record('interrupt')
    opener = {'kind' : 'tool', 'call_id' : 'call_2'}
    assert inner.reopen(opener = opener, policy = inner.policy, audience = ['anna']) == OPEN
    assert inner.opener['call_id'] == 'call_2' and inner.result is None


def test_a_failed_delivery_opens_the_inner_conversation_again(manager):
    inner = _inner(manager, _parent(manager))
    assert inner.status == OPEN
    for by in ('anna', AGENT_ACTOR):
        with pytest.raises(TurnRefused):
            inner.record('delivery_failed', by = by)
    record = inner.record('delivery_failed', reason = 'tests')
    assert record['status'] == OPEN and record['by'] is None and record['reason'] == 'tests'
    inner.record('finish', by = AGENT_ACTOR)
    assert inner.record('delivery_failed')['status'] == OPEN

def test_the_name_of_an_inner_conversation_is_kept_once_given(manager, agent_dir):
    parent = _parent(manager, directory = agent_dir)
    inner = _inner(manager, parent, name = 'workshop-1')
    assert inner.name is None and inner.label == 'workshop-1'
    assert not inner.set_name(None) and not inner.set_name('  ')
    assert inner.set_name(' weather ') and inner.name == 'weather' and inner.label == 'weather'
    assert not inner.set_name('rain') and inner.name == 'weather'
    manager.save(inner)
    assert InnerConversation.load_inner(agent_dir, parent.id, 'workshop-1').name == 'weather'

# --- storage and manager -----------------------------------------------------------

def test_an_inner_conversation_is_stored_under_its_parent(manager, agent_dir):
    parent = _parent(manager, directory = agent_dir)
    manager.save(parent, parent.active_session)
    inner = _inner(manager, parent)
    session, _ = manager.open_inner_session(parent, inner, T0 + MINUTE, anchor = 'call_1', copies = 2)

    assert inner.conv_dir == os.path.join(parent.conv_dir, 'inner', 'skill-weather')
    assert os.path.isfile(os.path.join(inner.conv_dir, 'config.json'))
    assert os.path.isdir(inner.get_session_dir(session.id))
    # the parent never takes the inner conversations for a session
    assert parent.session_ids == [parent.active_session.id] and inner_ids(parent.conv_dir) == ['skill-weather']

    loaded = InnerConversation.load_inner(agent_dir, 'dm', 'skill-weather')
    assert loaded.id == inner.id and loaded.status == OPEN and loaded.policy == inner.policy
    assert loaded.get_session(session.id).metadata == {
        'anchor' : 'call_1', 'announced' : False, 'parent_session' : parent.active_session.id
    }
    # it reads as its parent : the inner conversation of a `dm`
    assert loaded.parent_kind == parent.kind

def test_the_first_session_starts_with_copies_of_the_parent(manager):
    parent = _parent(manager)
    inner = _inner(manager, parent)
    session, _ = manager.open_inner_session(parent, inner, T0 + MINUTE, anchor = 'call_1', copies = 4)

    originals = parent.active_session.messages[-4 :]
    assert [m.copied_from for m in session.messages] == [str(m.id) for m in originals]
    assert [m.content for m in session.messages] == [m.content for m in originals]
    # copies are never part of the conversation-wide history
    assert list(inner.history('conversation', session)) == []

def test_get_inner_refreshes_the_audience(manager, agent_dir):
    room   = manager.get_conv(conv_id = 'room', directory = agent_dir, kind = 'group', audience = ['anna', 'pazu'])
    inner = _inner(manager, room)
    manager.save(inner)

    other  = type(manager)()
    room2  = other.get_conv(conv_id = 'room', directory = agent_dir, audience = ['anna', 'pazu', 'sophie'])
    loaded = other.get_inner(room2, 'skill-weather')
    assert loaded.known_audience == ['anna', 'pazu', 'sophie'] and loaded.status == PROPOSED
    assert other.inner_ids(room2) == ['skill-weather']

def test_an_unknown_inner_conversation_is_refused(manager):
    with pytest.raises(TurnRefused) as error:
        manager.get_inner(_parent(manager), 'nothing')
    assert error.value.code == UNKNOWN_INNER
    assert manager.find_inner(_parent(manager), 'nothing') is None

def test_an_active_inner_conversation_and_a_suspended_conversation_never_expire(manager):
    parent = _parent(manager)
    inner = _inner(manager, parent)
    session, _ = manager.open_inner_session(parent, inner, T0, anchor = 'call_1')
    assert manager.get_inactivity(inner, 60.) is None
    resolved, closed = manager.resolve_session(inner, T0 + 10 * HOUR)
    assert resolved is session and closed == []

    active = parent.active_session
    parent.suspend(inner_id = 'skill-weather', call_id = 'call_1', session = active.id)
    assert manager.get_inactivity(parent, 60.) is None
    assert manager.resolve_session(parent, T0 + 10 * HOUR)[0] is active

    inner.record('interrupt')
    assert manager.get_inactivity(inner, 60.) == 60.


# --- suspension --------------------------------------------------------------------

def test_suspension_is_part_of_the_state(manager):
    parent = _parent(manager)
    state  = parent.get_state()
    record = parent.suspend(inner_id = 't', call_id = 'call_1', tool = 'tool', session = 's', message = 'm', answer = 'a',
                            since = T0)
    assert parent.is_suspended and record['inner_id'] == 't' and record['answer'] == 'a'
    with pytest.raises(RuntimeError):
        parent.suspend(inner_id = 'u', call_id = 'call_2')

    parent.set_state(state)
    assert not parent.is_suspended

    parent.suspend(inner_id = 't', call_id = 'call_1')
    assert parent.resume()['call_id'] == 'call_1' and parent.resume() is None

def test_suspension_is_persisted(manager, agent_dir):
    parent = _parent(manager, directory = agent_dir)
    parent.suspend(inner_id = 't', call_id = 'call_1')
    manager.save(parent)
    loaded = type(manager)().get_conv(conv_id = 'dm', directory = agent_dir)
    assert loaded.suspended['inner_id'] == 't'

def test_conversation_suspended_is_picklable():
    error = pickle.loads(pickle.dumps(ConversationSuspended('t')))
    assert isinstance(error, TurnRefused) and error.code == SUSPENDED and error.inner_id == 't'
