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

""" Tests for :mod:`bots.core.events`, the typed events emitted by a bot. """

import json

from bots.core.events import (
    ALL, CHANNEL, CLOSED, DONE, LOG, ORIGIN, READING, RUNNING, Activity, ExchangeStatus, MessageEvent, Notice,
    Segment, SessionEvent, State, Trace
)


def test_to_dict_has_the_type_and_drops_none_fields(asserts):
    status = ExchangeStatus('e1', RUNNING)

    asserts.assert_equal({'type' : 'exchange', 'exchange_id' : 'e1', 'status' : RUNNING}, status.to_dict())

def test_events_are_json_serializable():
    for event in (
        ExchangeStatus('e1', DONE, modality = 'text'), MessageEvent('e1', 'user', 'hi', final = True),
        Segment('e1', 0, 'hi', rate = 16000), Notice('hi', id = 1),
        State(models = {'llm' : 'ready'}, capabilities = ['text']), Trace('stt_start', 'e1'),
        SessionEvent(CLOSED, session_id = 's1', end = 1.0, reason = 'explicit'),
        MessageEvent('e1', 'user', 'hi', attachments = ['a'])
    ):
        json.dumps(event.to_dict())

def test_audiences(asserts):
    asserts.assert_equal(CHANNEL, ExchangeStatus.audience)
    asserts.assert_equal(CHANNEL, MessageEvent.audience)
    asserts.assert_equal(ORIGIN, Segment.audience)
    asserts.assert_equal(ORIGIN, Notice.audience)
    asserts.assert_equal(ALL, State.audience)
    asserts.assert_equal(LOG, Trace.audience)
    asserts.assert_equal(CHANNEL, SessionEvent.audience)

def test_a_message_is_identified_by_its_role_and_index(asserts):
    first, second = MessageEvent('e1', 'assistant', 'a'), MessageEvent('e1', 'assistant', 'b', index = 1)

    asserts.assert_equal(('assistant', 0), first.key)
    asserts.assert_equal(('assistant', 1), second.key)
    asserts.assert_equal(0, first.to_dict()['index'])
    assert 'attachments' not in first.to_dict()

def test_notice_carries_the_ref_of_its_request(asserts):
    asserts.assert_equal({'type' : 'notice', 'text' : 'hi', 'ref' : 'r1'}, Notice('hi', ref = 'r1').to_dict())

def test_final_statuses():
    assert ExchangeStatus('e1', DONE).is_final
    assert not ExchangeStatus('e1', RUNNING).is_final

def test_state_defaults_are_per_instance():
    a, b = State(), State()
    a.models['llm'] = 'ready'
    assert b.models == {}


def test_an_activity_from_an_event_of_the_turn():
    activity = Activity.from_event('e1', {'action' : READING, 'target' : 'rapport.pdf', 'done' : 2, 'total' : 5, 'other' : 1})
    assert activity.to_dict() == {
        'type' : 'activity', 'exchange_id' : 'e1', 'action' : READING, 'target' : 'rapport.pdf', 'done' : 2, 'total' : 5
    }
    # the malformed fields dropped, not an activity without its action
    assert Activity.from_event('e1', {'action' : READING, 'done' : True, 'total' : '5'}).to_dict() == {
        'type' : 'activity', 'exchange_id' : 'e1', 'action' : READING
    }
    assert Activity.from_event('e1', {'done' : 1}) is None and Activity.from_event('e1', 'reading') is None
