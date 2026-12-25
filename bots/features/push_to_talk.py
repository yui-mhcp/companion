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

import time
import logging

from contextlib import aclosing

from ..core.events import ASSISTANT, EMPTY_INPUT, INTERNAL_ERROR, VOICE, MessageEvent, Segment
from ..core.exchange import ExchangeError
from .conversation_mode import ConversationMode, refusal_error
from utils import time_to_string

logger = logging.getLogger(__name__)

DEFAULT_RATE    = 16000
# the seconds a tool of the agent may wait for the reading of a document in voice (a silence in the conversation)
DOCUMENTS_MAX_WAIT  = 20

class PushToTalk(ConversationMode):
    """
        The `voice` modality : a whole utterance recorded while a button is held (`exchange.data` : `audio`, `rate`),
        optionally with attachments. Its pipeline is STT -> LLM (streamed, split into speakable segments) -> TTS :
            - the transcription : the `message` of the user ;
            - each segment of the answer : a `Segment` (its audio as payload, for the client that spoke only), then the
              `message` of the assistant (the text spoken so far, `final` once a generation is over ; a new generation
              is a new `index`) ;
            - the `Activity` of the turn while the answer waits, and a `Trace` at each stage.

        The turn is committed to the conversation (`LLMFeature.finalize_request`) once its first segment is sent.

        Arguments :
            - models    : see `ConversationMode` (the roles `llm`, `stt`, `tts`)
            - documents_max_wait    : the seconds the tools of the agent may wait for the reading of a document
              (`None` : the agent's own)
    """
    modalities  = (VOICE, )
    roles   = ('llm', 'stt', 'tts')

    def __init__(self, *, models = None, documents_max_wait = DOCUMENTS_MAX_WAIT):
        super().__init__(models = models)
        self.documents_max_wait = documents_max_wait

    @property
    def stt(self):
        return self.model('stt')

    @property
    def tts(self):
        return self.model('tts')

    async def handle_exchange(self, exchange):
        transcription = await self._transcribe(exchange)
        if transcription is None: return

        now = await self.open_turn(exchange, transcription['text'])
        await self._answer(exchange, transcription, now)

    async def _transcribe(self, exchange):
        await self.trace(exchange, 'stt_start')
        transcription = await self.stt({
            'audio' : {
                'audio' : exchange.data['audio'],
                'rate'  : exchange.data.get('rate', None) or DEFAULT_RATE
            }
        }, loop = self.bot.loop).aget()
        await self.trace(exchange, 'stt_end')

        if not exchange.is_valid:
            logger.info('Exchange {} is over after its transcription'.format(exchange.id))
            return None
        elif transcription is None:
            # a cleared (or stopped) process resolves its pending results to `None`
            raise ExchangeError(INTERNAL_ERROR, 'The transcription has not been executed')
        elif not (transcription.get('text', None) or '').strip():
            raise ExchangeError(EMPTY_INPUT, 'Nothing was heard')

        logger.info('[STT] Exchange {} (latency : {}) : {}'.format(
            exchange.id, time_to_string(time.time() - exchange.created), transcription['text']
        ))
        return transcription

    async def _answer(self, exchange, transcription, now):
        from models.nlu.conversations import TurnRefused

        lang    = transcription.get('lang', None) or self.bot.lang
        config  = self.turn_config(exchange, now, exchange.files, lang = lang)
        if self.documents_max_wait is not None: config['documents_max_wait'] = self.documents_max_wait

        state = self.request_state(exchange)
        n_segments, index, spoken, committed = 0, 0, [], False

        on_event = self.activity_listener(exchange)

        if not exchange.is_valid: return
        await self.trace(exchange, 'llm_start')

        try:
            async with aclosing(self.llm.astream_sentences(
                transcription['text'], state = state, is_vocal = True, wait_finalization = True,
                on_event = on_event, ** config
            )) as stream:
                async for segment, out, request_id in stream:
                    if not exchange.is_valid: break
                    if n_segments == 0: await self.trace(exchange, 'first_segment')

                    if not await self._speak(exchange, segment, lang, n_segments): break
                    n_segments += 1

                    if not committed:
                        self.llm.finalize_request(request_id)
                        committed = True
                        await self.trace(exchange, 'committed')

                    spoken.append(segment.strip())
                    # `out` is a `str` while the generation runs : anything else ends it
                    final = not isinstance(out, str)
                    await self._emit_answer(exchange, spoken, index, final)
                    if final: index, spoken = index + 1, []
        except TurnRefused as e:
            raise refusal_error(e.code)

        await self.trace(exchange, 'llm_end', segments = n_segments)

        # the trailing text of a generation may have been too short to be spoken on its own
        if spoken and exchange.is_valid: await self._emit_answer(exchange, spoken, index, True)

    async def _speak(self, exchange, text, lang, index):
        """ Synthesize `text` and send it to the client. Return whether it was sent """
        await self.trace(exchange, 'tts_start', index = index)
        # `return_output` : the raw signal is streamed, not a saved file
        result = await self.tts({
            'text' : text, 'lang' : lang, 'return_output' : True
        }, loop = self.bot.loop).aget()
        await self.trace(exchange, 'tts_end', index = index)

        if not result:
            logger.info('TTS returned no result for exchange {}'.format(exchange.id))
            return False
        elif not exchange.is_valid:
            return False

        await self.bot.emit(
            exchange.origin,
            Segment(exchange.id, index, text, rate = result['rate']),
            payload = result['audio']
        )
        await self.trace(exchange, 'segment_sent', index = index)
        if index == 0:
            logger.info('[TTS] Exchange {} : first segment sent (end-to-end latency : {})'.format(
                exchange.id, time_to_string(time.time() - exchange.created)
            ))
        return True

    async def _emit_answer(self, exchange, spoken, index, final):
        await self.bot.emit(exchange.origin, MessageEvent(
            exchange.id, ASSISTANT, ' '.join(spoken), final = final, index = index
        ))
