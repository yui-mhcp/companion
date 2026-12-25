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

""" Tests for `bots.features.llm_feature.streaming` : the speakable segments of a cumulated generation (`get_new_text`),
the reading of the items of a request (`latest_output`), and their relay by `LLMFeature.astream` (its texts and its
events).

The contract of `get_new_text` :
  - the already-emitted segments are subtracted from the cumulated text ;
  - while the generation runs (``final = False``), the trailing (unfinished) sentence is
    dropped and the result must reach ``min_length`` ;
  - an over-long segment is truncated to ``max_length`` ;
  - once finished (``final = True``), whatever remains is emitted as-is, provided it carries
    at least one alphanumeric character ;
  - `emitted` is **never** mutated (the caller owns it, and only appends once the consumer
    succeeded).
"""

import pytest

from bots.features.llm_feature.streaming import get_new_text, MIN_LLM_TEXT_LENGTH, MAX_LLM_TEXT_LENGTH
# --- nothing to emit ---------------------------------------------------------------

@pytest.mark.parametrize('text', ('', None))
def test_empty_text(text):
    assert get_new_text(text, []) is None

def test_too_short_is_not_emitted():
    # shorter than `min_length` -> the loop must wait for more tokens
    assert get_new_text('Bonjour.', []) is None

def test_unfinished_sentence_is_not_emitted():
    # long enough, but no end-of-sentence yet : dropping the trailing sentence empties it
    assert get_new_text('Je suis en train de reflechir a la question', []) is None


# --- nominal streaming case --------------------------------------------------------

def test_emits_complete_sentence_only(asserts):
    text = "Bonjour, comment vas-tu aujourd'hui ? Je suis en train de"

    asserts.assert_equal(
        "Bonjour, comment vas-tu aujourd'hui ?", get_new_text(text, []).strip()
    )

def test_subtracts_emitted_segments(asserts):
    first = get_new_text("Bonjour, comment vas-tu aujourd'hui ? Et toi alors", [])
    assert first is not None

    emitted  = [line.strip() for line in first.split('\n')]
    # the model went on : only the *new* complete sentence must come out
    text     = "Bonjour, comment vas-tu aujourd'hui ? Et toi alors, ca va bien ? Je me"
    new_text = get_new_text(text, emitted)

    assert new_text is not None
    assert 'comment vas-tu' not in new_text
    asserts.assert_equal('Et toi alors, ca va bien ?', new_text.strip())

def test_emitted_is_not_mutated(asserts):
    emitted = ['Bonjour a toi.']
    get_new_text('Bonjour a toi. Comment vas-tu vraiment ? Et', emitted)

    asserts.assert_equal(['Bonjour a toi.'], emitted)

def test_recovers_when_emitted_is_not_a_prefix(asserts):
    # the model rewrote its beginning : the emitted segment is no longer a prefix but is still
    # present, so it must be located and skipped rather than corrupting the output
    text     = "Hmm. Bonjour a toi. Comment vas-tu vraiment ? Et"
    new_text = get_new_text(text, ['Bonjour a toi.'])

    assert new_text is not None
    assert 'Bonjour a toi.' not in new_text
    asserts.assert_equal('Comment vas-tu vraiment ?', new_text.strip())

def test_unknown_emitted_segment_is_ignored(asserts):
    # neither a prefix nor present : the text is left untouched (and still emittable)
    text     = "Bonjour, comment vas-tu aujourd'hui ? Je suis"
    new_text = get_new_text(text, ['quelque chose de totalement absent'])

    asserts.assert_equal("Bonjour, comment vas-tu aujourd'hui ?", new_text.strip())


# --- length bounds -----------------------------------------------------------------

def test_truncates_over_max_length():
    text = ' '.join(['Voici une phrase relativement longue numero {}.'.format(i) for i in range(20)])
    new_text = get_new_text(text, [])

    assert new_text is not None
    # `split_text` cuts on sentence boundaries, so the bound is respected up to its tolerance
    assert len(new_text) <= MAX_LLM_TEXT_LENGTH * 2
    assert len(new_text) < len(text)

def test_custom_bounds(asserts):
    text = 'Salut ! Comment ca va donc aujourd hui ?'

    # the only complete sentence is 'Salut !' : too short for the default bound, emittable
    # as soon as `min_length` allows it
    assert get_new_text(text, [], min_length = MIN_LLM_TEXT_LENGTH) is None
    asserts.assert_equal('Salut !', get_new_text(text, [], min_length = 5).strip())


# --- end of generation -------------------------------------------------------------

def test_final_emits_short_remainder(asserts):
    # `final` : the generation is over, so even a short remainder must be spoken
    asserts.assert_equal('Oui.', get_new_text('Oui.', [], final = True))

def test_final_emits_remainder_after_emitted(asserts):
    new_text = get_new_text(
        'Bonjour a toi. Oui !', ['Bonjour a toi.'], final = True
    )
    asserts.assert_equal('Oui !', new_text)

def test_final_skips_punctuation_only():
    # nothing speakable left : the trailing punctuation must not reach the TTS
    assert get_new_text('Bonjour a toi. ...', ['Bonjour a toi.'], final = True) is None

def test_final_skips_fully_emitted_text():
    assert get_new_text('Bonjour a toi.', ['Bonjour a toi.'], final = True) is None


# --- stream : the texts and the events of a request --------------------------------

import queue
import asyncio
import inspect
import collections

from contextlib import aclosing

from types import SimpleNamespace

from bots.features.llm_feature import LLMFeature
from bots.features.llm_feature.streaming import ONLY_EVENTS, latest_output

END_OF_STREAM   = None
END_OF_REQUEST  = inspect._empty

def _output(content):
    return {'id' : 'r1', 'type' : 'output', 'content' : content}

def _event(content):
    return {'id' : 'r1', 'type' : 'event', 'content' : content}

FINISHED = {'id' : 'r1', 'type' : 'status', 'content' : 'finished'}

class _Manager:
    """ The parent side of the requests : its items arrive in `batches` (those of a batch are available at once) """
    def __init__(self, * batches):
        self.batches = collections.deque(collections.deque(batch) for batch in batches)
        self.current = collections.deque()
        self.aborted = []

    def init_request(self, request_id = None):
        return 'r1'

    def get(self, request_id):
        if not self.current: self.current = self.batches.popleft()
        return self.current.popleft()

    def get_nowait(self, request_id):
        if not self.current: raise queue.Empty
        return self.current.popleft()

    def abort_request(self, request_id):
        self.aborted.append(request_id)

class _Feature:
    """ What `LLMFeature.astream` needs of its feature : a stream manager, a sub-process call, its inner conversations
        (none of the events here is theirs) """
    astream         = LLMFeature.astream
    _next_output    = LLMFeature._next_output

    def __init__(self, manager):
        self.stream_manager = manager
        self.bot    = SimpleNamespace(loop = None, executor = None)
        self.inner  = SimpleNamespace(on_turn_event = _not_inner)

    def prepare_config(self, ** kwargs):
        return kwargs

    def __call__(self, config, loop = None):
        return None

async def _not_inner(origin, event, ** _):
    return False

def test_the_latest_text_is_kept_never_the_events():
    manager = _Manager([_output('Je'), _event('e1'), _output('Je vois'), _event('e2')])
    assert latest_output(manager, 'r1') == ('Je vois', 'Je vois', ['e1'], ['e2'])

    # only events : no text, nothing read that ends anything
    assert latest_output(_Manager([_event('e1')]), 'r1') == (ONLY_EVENTS, None, [], ['e1'])
    # an end of stream stops the draining, after the events read before it
    manager = _Manager([_output('Je'), _event('e1'), _output(END_OF_STREAM), _output('next')])
    assert latest_output(manager, 'r1') == (END_OF_STREAM, 'Je', [], ['e1'])
    assert latest_output(_Manager([FINISHED]), 'r1') == (END_OF_REQUEST, None, [], [])

def test_the_events_are_relayed_in_the_order_of_the_stream():
    """ An event never ends a generation : it is awaited between the texts, in their order """
    manager = _Manager(
        [_output('Je')], [_event('e1')], [_output('Je vois'), _event('e2')], [_event('e3'), _output('Je vois.')],
        [_output(END_OF_STREAM)], [_output(END_OF_REQUEST), FINISHED]
    )
    log = []

    async def on_event(event):
        log.append(('event', event))

    async def main():
        async with aclosing(_Feature(manager).astream('Bonjour', state = {}, on_event = on_event)) as stream:
            async for text, out, _ in stream:
                log.append(('text', text, isinstance(out, str)))

    asyncio.run(main())
    assert log == [
        ('text', 'Je', True), ('event', 'e1'), ('text', 'Je vois', True), ('event', 'e2'),
        ('event', 'e3'), ('text', 'Je vois.', True), ('text', 'Je vois.', False)
    ]
    assert manager.aborted == []

def test_a_failing_event_handler_never_breaks_the_stream():
    manager = _Manager([_output('Oui'), _event('e1')], [_output(END_OF_STREAM)], [_output(END_OF_REQUEST)])

    async def on_event(event):
        raise RuntimeError('broken')

    async def main():
        async with aclosing(_Feature(manager).astream('?', state = {}, on_event = on_event)) as stream:
            return [text async for text, _, _ in stream]

    assert asyncio.run(main()) == ['Oui', 'Oui'] and manager.aborted == []

def test_a_handover_of_the_turn_is_handled_by_the_feature():
    """ The handover of other conversations by the admission of the turn : handled by the feature, never relayed """
    from models.nlu.base_llm import HANDOVER

    handover = {'closed' : [], 'handed' : ['room-salon']}
    manager  = _Manager([_event({HANDOVER : handover}), _output('Oui')], [_output(END_OF_STREAM)], [_output(END_OF_REQUEST)])
    handed, relayed = [], []

    class _Handing(_Feature):
        async def _handed_over(self, value, reason):
            handed.append((value, reason))

    async def on_event(event):
        relayed.append(event)

    async def main():
        async with aclosing(_Handing(manager).astream('?', state = {}, on_event = on_event)) as stream:
            return [text async for text, _, _ in stream]

    assert asyncio.run(main()) == ['Oui', 'Oui']
    assert handed == [(handover, 'inactivity')] and relayed == []
