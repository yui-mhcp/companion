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

""" Tests for :class:`bots.features.push_to_talk.PushToTalk`, the `voice` modality. """

import asyncio

import numpy as np

from bots.features.profiles import PROFILES, voice_resources
from bots.features.push_to_talk import DOCUMENTS_MAX_WAIT, PushToTalk
from bots.core.events import (
    ABORTED, ASSISTANT, DONE, EMPTY_INPUT, ERROR, READING, USER, Activity, MessageEvent, Segment, Trace
)
from bots.core.resources import ResourceManager
from tests.bots._helpers import FakeModel, RecordingBot, make_message

END_OF_STREAM   = None


class _Result:
    def __init__(self, value):
        self.value = value

    async def aget(self):
        await asyncio.sleep(0)
        return self.value

class FakeSTT(FakeModel):
    def __init__(self, text = 'Bonjour', lang = 'fr'):
        super().__init__('stt')
        self.text, self.lang, self.calls = text, lang, []

    def __call__(self, data, loop = None):
        self.calls.append(data)
        return _Result({'text' : self.text, 'lang' : self.lang})

class FakeTTS(FakeModel):
    def __init__(self):
        super().__init__('tts')
        self.texts = []

    def __call__(self, data, loop = None):
        self.texts.append(data['text'])
        return _Result({'audio' : np.zeros(4, dtype = 'float32'), 'rate' : 22050})

class FakeLLM(FakeModel):
    """ Streams `items` (`(segment, out)`), optionally blocking after `block_after` of them """
    def __init__(self, items, block_after = None):
        super().__init__('llm')
        self.items, self.block_after = items, block_after
        self.calls, self.finalized, self.aborted = [], [], []
        self.unblock = None
        self.boundaries = []

    def abort_request(self, request_id):
        if request_id is None: return
        self.aborted.append(request_id)
        self.unblock.set()

    async def announce_boundary(self, origin, now):
        self.boundaries.append(now)
        return None

    def finalize_request(self, request_id):
        self.finalized.append(request_id)

    async def astream_sentences(self, text, *, state = None, on_event = None, ** kwargs):
        self.unblock = asyncio.Event()
        self.calls.append({'text' : text, ** kwargs})
        state.update({'request_id' : 'r1'})
        for i, item in enumerate(self.items):
            if self.block_after is not None and i == self.block_after:
                await self.unblock.wait()
            if isinstance(item, dict):
                if on_event is not None: await on_event(item)
                continue
            segment, out = item
            yield segment, out, 'r1'


def _bot(llm, stt = None, tts = None):
    resources = ResourceManager({'llm' : llm, 'stt' : stt or FakeSTT(), 'tts' : tts or FakeTTS()}, PROFILES)
    return RecordingBot(name = 'test', features = [PushToTalk()], resources = resources, admin_ids = ('anna', ))

def _voice(bot, exchange_id = 'v1', ** kwargs):
    return bot.start_exchange(
        make_message(), 'voice', exchange_id = exchange_id,
        data = {'audio' : np.zeros(160, dtype = 'float32'), 'rate' : 16000}, ** kwargs
    )

def _messages(bot):
    return [(e.role, e.index, e.text, e.final) for e in bot.of_type(MessageEvent)]


def test_a_push_is_transcribed_answered_and_spoken(asserts):
    llm = FakeLLM([('Salut.', 'Salut. Ça va'), ('Ça va ?', END_OF_STREAM)])
    bot = _bot(llm)

    asyncio.run(_voice(bot))

    asserts.assert_equal([
        (USER, 0, 'Bonjour', True),
        (ASSISTANT, 0, 'Salut.', False),
        (ASSISTANT, 0, 'Salut. Ça va ?', True)
    ], _messages(bot))
    asserts.assert_equal([(0, 'Salut.', 22050), (1, 'Ça va ?', 22050)], [
        (e.index, e.text, e.rate) for e in bot.of_type(Segment)
    ])
    # the audio travels as the payload of the segment
    assert all(payload is not None for _, event, payload in bot.events if isinstance(event, Segment))
    asserts.assert_equal(DONE, bot.statuses('v1')[-1])

    # committed once, at the first segment ; the language of the transcription is the answer's
    asserts.assert_equal(['r1'], llm.finalized)
    asserts.assert_equal(('Bonjour', 'fr', 'anna'), (llm.calls[0]['text'], llm.calls[0]['lang'], llm.calls[0]['user_id']))
    asserts.assert_equal({}, llm.calls[0]['attachments'])
    # the reading of a document is awaited shorter than in text (a silence)
    asserts.assert_equal(DOCUMENTS_MAX_WAIT, llm.calls[0]['documents_max_wait'])
    # the session boundary is announced at the time the model resolves the session with
    asserts.assert_equal(llm.boundaries, [llm.calls[0]['now']])

def test_the_voice_profile_is_loaded_first(asserts):
    bot = _bot(FakeLLM([('Salut.', END_OF_STREAM)]))
    asyncio.run(_voice(bot))

    asserts.assert_equal(['voice', 'text'], sorted(bot.resources.capabilities, reverse = True))

def test_every_stage_is_traced(asserts):
    bot = _bot(FakeLLM([('Salut.', END_OF_STREAM)]))
    asyncio.run(_voice(bot))

    names = [event.name for event in bot.of_type(Trace)]
    asserts.assert_equal(
        ['stt_start', 'stt_end', 'llm_start', 'first_segment', 'tts_start', 'tts_end', 'segment_sent', 'committed', 'llm_end'],
        names
    )
    assert all(event.exchange_id == 'v1' for event in bot.of_type(Trace))

def test_a_new_generation_is_a_new_message(asserts):
    bot = _bot(FakeLLM([('Je regarde.', END_OF_STREAM), ('Voilà.', END_OF_STREAM)]))
    asyncio.run(_voice(bot))

    asserts.assert_equal([(ASSISTANT, 0, 'Je regarde.', True), (ASSISTANT, 1, 'Voilà.', True)], _messages(bot)[1:])

def test_a_trailing_text_is_finalized(asserts):
    # the generation ends without a last speakable segment
    bot = _bot(FakeLLM([('Salut.', 'Salut. Ok')]))
    asyncio.run(_voice(bot))

    asserts.assert_equal([(ASSISTANT, 0, 'Salut.', False), (ASSISTANT, 0, 'Salut.', True)], _messages(bot)[1:])

def test_an_empty_transcription_is_an_error(asserts):
    llm = FakeLLM([('Salut.', END_OF_STREAM)])
    bot = _bot(llm, stt = FakeSTT(text = '  '))
    asyncio.run(_voice(bot))

    asserts.assert_equal(ERROR, bot.statuses('v1')[-1])
    asserts.assert_equal(EMPTY_INPUT, bot.exchanges.recent('anna', 'v1').error_code)
    asserts.assert_equal([], llm.calls)

def test_an_abort_cuts_the_llm_request(asserts):
    llm = FakeLLM([('Salut.', 'Salut. Long'), ('Long.', END_OF_STREAM)], block_after = 1)
    tts = FakeTTS()
    bot = _bot(llm, tts = tts)

    async def main():
        task = asyncio.ensure_future(_voice(bot))
        while not bot.of_type(Segment): await asyncio.sleep(0.001)
        await bot.exchanges.abort('anna', 'v1')
        await task

    asyncio.run(main())

    asserts.assert_equal(['r1'], llm.aborted)
    asserts.assert_equal(['Salut.'], tts.texts)
    asserts.assert_equal(ABORTED, bot.statuses('v1')[-1])
    # no final answer : the exchange was interrupted
    assert not any(final for role, _, _, final in _messages(bot) if role == ASSISTANT)

def test_attachments_are_given_to_the_llm(tmp_path, asserts):
    import hashlib

    photo = b'\xff\xd8 a jpeg'
    llm = FakeLLM([('Joli.', END_OF_STREAM)])
    bot = _bot(llm)
    bot.document_manager.path = str(tmp_path)

    async def main():
        file_id = hashlib.sha256(photo).hexdigest()
        path = await bot.save_upload(make_message(), file_id, photo, 'jpg')
        await _voice(bot, attachments = [file_id])
        return file_id, path

    file_id, path = asyncio.run(main())

    asserts.assert_equal({'image' : [path]}, llm.calls[0]['attachments'])
    asserts.assert_equal([file_id], bot.of_type(MessageEvent)[0].attachments)

def test_voice_resources(asserts):
    llm, stt, tts = FakeModel('llm'), FakeModel('stt'), FakeModel('tts')
    resources = voice_resources(llm, stt, tts, start_kwargs = {'stt' : {'model' : 'whisper'}})

    asserts.assert_equal(PROFILES, resources.profiles)
    asserts.assert_equal({'only_process_last' : False, 'save' : False, 'model' : 'whisper'}, resources.start_kwargs['stt'])
    asserts.assert_equal({'save' : False}, resources.start_kwargs['tts'])

def test_an_activity_of_the_assistant_is_relayed_in_voice():
    llm = FakeLLM([('Je regarde.', 'Je regarde.'), {'action' : READING, 'target' : 'rapport.pdf', 'done' : 0, 'total' : 3}, ('Voilà.', END_OF_STREAM)])
    bot = _bot(llm)

    asyncio.run(_voice(bot))

    (activity, ) = bot.of_type(Activity)
    assert (activity.exchange_id, activity.action, activity.target, activity.done, activity.total) == ('v1', READING, 'rapport.pdf', 0, 3)
