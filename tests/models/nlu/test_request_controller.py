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

""" Tests for :mod:`models.nlu.request_controller` — the per-request lifecycle controller.

Fully keras-free : the runtime stream and the `request_manager` are replaced by minimal fakes
implementing the protocols documented on `RequestController`, and the tokenizer is a real
byte-level `Tokenizer` (one token = one byte, so multi-byte characters are necessarily split
across steps).

Covers the three `STREAM_MODES`, the relay configuration (fixed — and validated — at
construction), the abort paths (before / during the stream, from the manager or from a refusing
consumer), the rollback of the turn state registered with `attach_state` (the `Conversation`
and the `Session` in production — generic `get_state` / `set_state` fakes here : the
participants' own states are tested in their suites) and the sentinel contract :
`END_OF_STREAM` must be sent whatever the outcome, and `END_OF_REQUEST` at most once.
"""

import logging

import pytest

from utils import generation_to_string
from utils.text import Tokenizer
from utils.text.tokenizer import _gpt_pattern
from utils.text.text_processing import bytes_to_unicode
from models.nlu import request_controller
from models.nlu.request_controller import RequestController, END_OF_STREAM, END_OF_REQUEST, cut_at_markers, join_text


@pytest.fixture
def tokenizer():
    byte_encoder = bytes_to_unicode()
    return Tokenizer(
        list(byte_encoder.values()),
        level           = 'token',
        byte_encoder    = byte_encoder,
        split_pattern   = _gpt_pattern,
    )


@pytest.fixture
def padded_tokenizer():
    """ The byte-level tokenizer with an end token as padding token (as `<|eot_id|>` of llama-3.1) """
    byte_encoder = bytes_to_unicode()
    return Tokenizer(
        list(byte_encoder.values()) + ['<|eot|>'],
        level           = 'token',
        byte_encoder    = byte_encoder,
        split_pattern   = _gpt_pattern,
        pad_token       = '<|eot|>'
    )


def _ids(tokenizer, text):
    return [tokenizer._symbol_to_id[tokenizer.byte_encoder[b]] for b in text.encode('utf-8')]


class FakeStream:
    """ Minimal `InferenceStream` : yields the **cumulated** ids, one token at a time """
    def __init__(self, ids, abort_at = None):
        self.ids = ids
        self.abort_at = abort_at

        self.tokens = None
        self._aborted = False
        self.n_yielded = 0

    def __iter__(self):
        for i in range(1, len(self.ids) + 1):
            self.n_yielded += 1
            self.tokens = [[self.ids[: i]]]      # [batch][beam][ids]
            yield self.tokens
            if self._aborted: break

    def abort(self):        self._aborted = True
    def is_aborted(self):   return self._aborted


class FakeManager:
    """ Minimal `request_manager` : records the forwarded items, can abort on demand """
    def __init__(self, abort_after = None, aborted_from_start = False):
        self.items = []
        self.built = False
        self.popped = []
        self.finalized = []
        self.abort_after = abort_after
        self._aborted = aborted_from_start

    def build(self):    self.built = True

    def __call__(self, item, request_id = None):
        self.items.append(item)
        if self.abort_after is not None and len(self.items) > self.abort_after:
            return False
        return True

    def is_aborted(self, request_id):   return self._aborted
    def pop(self, request_id):          self.popped.append(request_id)
    def finalize(self, request_id):     self.finalized.append(request_id)


class FakeParticipant:
    """ A stateful participant of the turn : only the `get_state` / `set_state` protocol of
        `RequestController.attach_state` is exercised here """
    def __init__(self):
        self.items = ['initial']
        self.restored = 0

    # mirrors the real participants (`Session`, `Conversation`, ...), which copy their state :
    # sharing the list would make the rollback restore the mutated one
    def get_state(self):        return {'items' : list(self.items)}
    def set_state(self, state):
        self.items = list(state['items'])
        self.restored += 1


def _controller(** kwargs):
    return RequestController(** kwargs)


# --- stream modes -------------------------------------------------------------------

def test_mode_text_forwards_cumulated_text(asserts, tokenizer):
    received = []
    ctrl = _controller(tokenizer = tokenizer, stream_mode = 'text', callback = received.append)

    stream = FakeStream(_ids(tokenizer, 'café'))
    ctrl.consume(stream)

    texts = [item for item in received if item is not END_OF_STREAM]
    asserts.assert_equal('café', texts[-1])
    # every item is a prefix of the next one : the mode is idempotent / drop-safe
    for prev, cur in zip(texts, texts[1 :]):
        assert cur.startswith(prev), '{!r} does not extend {!r}'.format(cur, prev)


def test_mode_delta_forwards_increments(asserts, tokenizer):
    received = []
    ctrl = _controller(tokenizer = tokenizer, stream_mode = 'delta', callback = received.append)

    ctrl.consume(FakeStream(_ids(tokenizer, 'café')))

    deltas = [item for item in received if item is not END_OF_STREAM]
    asserts.assert_equal('café', ''.join(deltas))
    # the step holding the first byte of 'é' produces nothing and must not be forwarded
    assert '' not in deltas, 'An empty delta was forwarded : {}'.format(deltas)


@pytest.mark.parametrize('stream_mode', ['text', 'delta'])
def test_end_token_is_not_streamed(asserts, padded_tokenizer, stream_mode):
    """ A generation stopped on the end (padding) token : the streamed text is the final decoding,
        which skips it """
    received = []
    ctrl = _controller(tokenizer = padded_tokenizer, stream_mode = stream_mode, callback = received.append)

    ids = _ids(padded_tokenizer, 'café !') + [padded_tokenizer.blank_token_idx]
    ctrl.consume(FakeStream(ids))

    items = [item for item in received if item is not END_OF_STREAM]
    asserts.assert_equal(padded_tokenizer.decode(ids), items[-1] if stream_mode == 'text' else ''.join(items))
    asserts.assert_equal('café !', padded_tokenizer.decode(ids))


def test_mode_raw_forwards_tokens(asserts, tokenizer):
    received = []
    ctrl = _controller(tokenizer = tokenizer, stream_mode = 'raw', callback = received.append)

    ids = _ids(tokenizer, 'abc')
    ctrl.consume(FakeStream(ids))

    items = [item for item in received if item is not END_OF_STREAM]
    asserts.assert_equal(len(ids), len(items))
    asserts.assert_equal([[ids]], items[-1])


def test_unknown_mode_raises_at_creation(tokenizer):
    """ The relay configuration is validated when the request opens, not mid-generation """
    with pytest.raises(ValueError):
        _controller(tokenizer = tokenizer, stream_mode = 'nope', callback = lambda item: None)


def test_text_mode_requires_a_tokenizer():
    with pytest.raises(ValueError):
        _controller(stream_mode = 'text', callback = lambda item: None)


def test_non_streaming_request_needs_no_tokenizer(asserts):
    """ Without any consumer nothing is ever decoded : the tokenizer is then irrelevant """
    ctrl = _controller(stream_mode = 'text')

    asserts.assert_equal(False, ctrl.streaming)
    asserts.assert_equal([[1, 2, 3]], ctrl.consume([[1, 2, 3]]))


def test_plain_output_is_returned_as_is(asserts, tokenizer):
    """ Non-streaming runtimes return plain data (no `abort`) : nothing is relayed """
    received = []
    ctrl = _controller(tokenizer = tokenizer, callback = received.append)

    out = ctrl.consume([[1, 2, 3]])

    asserts.assert_equal([[1, 2, 3]], out)
    asserts.assert_equal([], received)


def test_consume_returns_the_cumulated_tokens(asserts, tokenizer):
    """ The relay is a side-channel : the caller still gets the final (cumulated) tokens """
    ctrl = _controller(tokenizer = tokenizer, callback = lambda item: None)

    ids = _ids(tokenizer, 'abc')
    asserts.assert_equal([[ids]], ctrl.consume(FakeStream(ids)))


# --- sentinels ----------------------------------------------------------------------

def test_a_generation_without_measured_time(asserts, tokenizer, monkeypatch, caplog):
    """ The clock may not move between the first and the last token """
    monkeypatch.setattr(request_controller.time, 'perf_counter', lambda: 1.)
    ids = _ids(tokenizer, 'café')
    with caplog.at_level(logging.INFO, logger = request_controller.logger.name):
        tokens = _controller(tokenizer = tokenizer, stream_mode = 'text', callback = lambda _: None).consume(FakeStream(ids))

    asserts.assert_equal([[ids]], tokens)
    assert generation_to_string(len(ids), 0.) in caplog.text


def test_end_of_stream_is_always_sent(asserts, tokenizer):
    received = []
    ctrl = _controller(tokenizer = tokenizer, callback = received.append)

    ctrl.consume(FakeStream(_ids(tokenizer, 'ab')))

    asserts.assert_equal(END_OF_STREAM, received[-1])


def test_close_sends_end_of_request_once(asserts, tokenizer):
    received = []
    ctrl = _controller(tokenizer = tokenizer, callback = received.append)

    ctrl.close()
    ctrl.close()

    asserts.assert_equal([END_OF_REQUEST], received)


def test_close_then_finalize_sends_end_of_request_once(asserts, tokenizer):
    """ `infer` may close the request on an early path before `finalize` runs """
    received = []
    ctrl = _controller(tokenizer = tokenizer, callback = received.append)

    ctrl.close()
    asserts.assert_equal(True, ctrl.finalize())

    asserts.assert_equal([END_OF_REQUEST], received)


def test_finalize_closes_and_notifies_manager(asserts, tokenizer):
    received, manager = [], FakeManager()
    ctrl = _controller(
        tokenizer = tokenizer, callback = received.append, request_manager = manager, request_id = 7
    )

    asserts.assert_equal(True, ctrl.finalize())
    asserts.assert_equal([END_OF_REQUEST], received)
    asserts.assert_equal([7], manager.finalized)


# --- events ------------------------------------------------------------------------

class EventManager(FakeManager):
    """ A `request_manager` relaying the events of the turn """
    def __init__(self, ** kwargs):
        super().__init__(** kwargs)
        self.events = []

    def notify(self, event, request_id = None):
        self.events.append((request_id, event))
        return True


def test_an_event_reaches_the_manager_only(asserts, tokenizer):
    received, manager = [], EventManager()
    ctrl = _controller(tokenizer = tokenizer, callback = received.append, request_manager = manager, request_id = 3)

    asserts.assert_equal(True, ctrl.notify({'action' : 'reading'}))
    asserts.assert_equal([(3, {'action' : 'reading'})], manager.events)
    # neither a step of the stream for the callback nor for the manager
    asserts.assert_equal([], received)
    asserts.assert_equal([], manager.items)


def test_no_event_without_a_relaying_manager_nor_once_closed(asserts, tokenizer):
    asserts.assert_equal(False, _controller(tokenizer = tokenizer, request_manager = FakeManager()).notify({}))
    asserts.assert_equal(False, _controller(tokenizer = tokenizer, callback = [].append).notify({}))

    manager = EventManager()
    ctrl = _controller(tokenizer = tokenizer, request_manager = manager, request_id = 1)
    ctrl.close()
    asserts.assert_equal(False, ctrl.notify({'action' : 'reading'}))

    aborted = _controller(tokenizer = tokenizer, request_manager = manager, request_id = 2)
    aborted.abort()
    asserts.assert_equal(False, aborted.notify({'action' : 'reading'}))
    asserts.assert_equal([], manager.events)


def test_manager_is_built_at_creation(asserts, tokenizer):
    manager = FakeManager()
    _controller(tokenizer = tokenizer, request_manager = manager)
    asserts.assert_equal(True, manager.built)


# --- abort paths --------------------------------------------------------------------

def test_abort_before_stream_does_not_consume(asserts, tokenizer):
    manager = FakeManager(aborted_from_start = True)
    ctrl = _controller(tokenizer = tokenizer, request_manager = manager, request_id = 1)

    stream = FakeStream(_ids(tokenizer, 'hello'))
    ctrl.consume(stream)

    asserts.assert_equal(0, stream.n_yielded)
    asserts.assert_equal(True, stream.is_aborted())


def test_attach_after_abort_aborts_the_stream(asserts):
    """ A stream attached to an already aborted request must not start generating """
    ctrl = _controller()
    ctrl.abort()

    stream = FakeStream([1, 2, 3])
    ctrl.attach(stream)

    asserts.assert_equal(True, stream.is_aborted())


def test_refusing_consumer_aborts_the_stream(asserts, tokenizer):
    manager = FakeManager(abort_after = 2)
    ctrl = _controller(tokenizer = tokenizer, request_manager = manager, request_id = 1)

    stream = FakeStream(_ids(tokenizer, 'abcdefgh'))
    ctrl.consume(stream)

    asserts.assert_equal(True, ctrl.is_aborted())
    assert stream.n_yielded < 8, 'The stream was fully consumed despite the abort'
    asserts.assert_equal([1], manager.popped)


def test_refused_step_is_not_forwarded_to_the_callback(asserts, tokenizer):
    """ The manager is asked first : a step it refuses aborts the request before reaching the
        `callback` """
    received = []
    ctrl = _controller(
        tokenizer = tokenizer, callback = received.append,
        request_manager = FakeManager(abort_after = 1), request_id = 1
    )

    ctrl.consume(FakeStream(_ids(tokenizer, 'abcd')))

    asserts.assert_equal(True, ctrl.is_aborted())
    asserts.assert_equal(['a'], [item for item in received if item is not END_OF_STREAM])


def test_abort_is_idempotent(asserts, tokenizer):
    participant, manager = FakeParticipant(), FakeManager()
    ctrl = _controller(tokenizer = tokenizer, request_manager = manager, request_id = 1)
    ctrl.attach_state(participant)

    ctrl.abort()
    ctrl.abort()

    asserts.assert_equal(1, participant.restored)
    asserts.assert_equal([1], manager.popped)


def test_finalize_returns_false_when_aborted_meanwhile(asserts, tokenizer):
    class RefusingManager(FakeManager):
        def wait_finalize(self, request_id):
            self._aborted = True
            return False

    manager = RefusingManager()
    ctrl = _controller(
        tokenizer = tokenizer, request_manager = manager, request_id = 3, wait_finalization = True
    )

    asserts.assert_equal(False, ctrl.finalize())
    asserts.assert_equal([3], manager.popped)


def test_wait_finalization_requires_a_manager():
    with pytest.raises(ValueError):
        _controller(wait_finalization = True)


def test_callback_may_be_a_queue_like(asserts, tokenizer):
    class Sink:
        def __init__(self):    self.items = []
        def put(self, item):   self.items.append(item)

    sink = Sink()
    ctrl = _controller(tokenizer = tokenizer, callback = sink)
    ctrl.consume(FakeStream(_ids(tokenizer, 'ok')))

    asserts.assert_equal(END_OF_STREAM, sink.items[-1])


# --- state rollback (`attach_state`) ------------------------------------------------

def test_abort_restores_the_attached_state(asserts, tokenizer):
    """ What an aborted turn mutated must never outlive it """
    participant = FakeParticipant()
    ctrl = _controller(
        tokenizer = tokenizer, request_manager = FakeManager(abort_after = 1), request_id = 1
    )
    ctrl.attach_state(participant)

    participant.items.append('added during the turn')
    ctrl.consume(FakeStream(_ids(tokenizer, 'abcd')))

    asserts.assert_equal(True, ctrl.is_aborted())
    asserts.assert_equal(1, participant.restored)
    asserts.assert_equal(['initial'], participant.items)


def test_every_attached_participant_is_restored(asserts):
    """ Every attached participant (e.g. the conversation and the session) is rolled back """
    first, second, third = FakeParticipant(), FakeParticipant(), FakeParticipant()
    ctrl = _controller()
    for participant in (first, second, third):
        ctrl.attach_state(participant)
        participant.items.append('mutated')

    ctrl.abort()

    for participant in (first, second, third):
        asserts.assert_equal(1, participant.restored)
        asserts.assert_equal(['initial'], participant.items)


def test_attach_state_uses_the_given_snapshot(asserts):
    """ `BaseLLM._resolve_session` snapshots the conversation **before** the session resolution
        and attaches it afterwards : a session opened by an aborted turn is discarded with it """
    conv = FakeParticipant()
    snapshot = conv.get_state()
    conv.items.append('session opened by the resolution')

    ctrl = _controller()
    ctrl.attach_state(conv, snapshot)
    conv.items.append('message of the turn')

    ctrl.abort()

    asserts.assert_equal(['initial'], conv.items)


def test_attach_state_ignores_none(asserts):
    """ A `None` participant is ignored """
    ctrl = _controller()
    ctrl.attach_state(None)

    ctrl.abort()

    asserts.assert_equal(True, ctrl.is_aborted())


def test_no_rollback_without_abort(asserts):
    participant = FakeParticipant()
    ctrl = _controller()
    ctrl.attach_state(participant)
    participant.items.append('kept')

    asserts.assert_equal(True, ctrl.finalize())
    asserts.assert_equal(0, participant.restored)
    asserts.assert_equal(['initial', 'kept'], participant.items)


# ===================================================================================
#  multi-pass relay (tool-calling loop)
# ===================================================================================


@pytest.mark.parametrize('text, expected', [
    ('hello', 'hello'),
    ('hello <tool_call>x', 'hello '),
    ('hello <tool', 'hello '),
    ('hello ``', 'hello '),
    ('hello ```py', 'hello '),
    ('hello ```json', 'hello ```json'),
    ('a ```python\nx\n``` b <tool_call>', 'a ')
])
def test_cut_at_markers(text, expected):
    assert cut_at_markers(text, ('<tool_call>', '```python', '```py\n')) == expected

def test_join_text():
    assert join_text('', 'b') == 'b' and join_text('a', '') == 'a' and join_text('a', 'b') == 'a\nb'


# --- correction of the relayed answer -----------------------------------------------

def test_correct_replaces_the_answer_before_the_end_of_stream(tokenizer):
    received = []
    ctrl = _controller(tokenizer = tokenizer, stream_mode = 'text', callback = received.append)
    ctrl.consume(FakeStream(_ids(tokenizer, 'Hello. Wor')), end_stream = False)

    assert ctrl.correct('Hello.')
    ctrl.end_stream()
    assert received[-2 :] == ['Hello.', END_OF_STREAM]
    # once the stream is ended, nothing is relayed
    assert not ctrl.correct('Hello')

@pytest.mark.parametrize('stream_mode', ['delta', 'raw'])
def test_correct_is_never_relayed_in_incremental_modes(tokenizer, stream_mode):
    received = []
    ctrl = _controller(tokenizer = tokenizer, stream_mode = stream_mode, callback = received.append)
    ctrl.consume(FakeStream(_ids(tokenizer, 'Hello. Wor')), end_stream = False)
    n = len(received)
    assert not ctrl.correct('Hello.') and len(received) == n


def test_the_end_of_a_finalized_request_may_follow_its_events(asserts, tokenizer):
    manager = EventManager()
    ctrl = _controller(tokenizer = tokenizer, request_manager = manager, request_id = 5)
    asserts.assert_equal(True, ctrl.finalize(end = False))
    asserts.assert_equal([], manager.finalized)
    asserts.assert_equal(True, ctrl.notify({'inner' : 'x'}))
    ctrl.end_request()
    ctrl.end_request()
    asserts.assert_equal([5], manager.finalized)
    asserts.assert_equal(False, ctrl.notify({'inner' : 'y'}))
