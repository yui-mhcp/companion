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

import os
import time
import queue
import logging
import collections
import numpy as np

from datetime import datetime
from functools import partial
from threading import Thread, Lock, RLock

from ..core import Translation, command
from ..core.audio import to_float
from .conversation_mode import ConversationMode
from .llm_feature.streaming import END_OF_STREAM, get_new_text
from utils import run_in_thread, time_to_string, dump_json

logger = logging.getLogger(__name__)

MODELS_LOADING_MESSAGE  = "Chargement des modèles..."

JOIN_VOICE_CHANNEL_MESSAGE  = "Bonjour !"
LEAVE_VOICE_CHANNEL_MESSAGE = "Au revoir !"
NOT_IN_VOICE_CHANNEL_MESSAGE    = 'Je ne suis pas dans ce channel :)'
ALREADY_IN_VOICE_CHANNEL_MESSAGE    = 'Je suis déjà dans un autre channel vocal :)'
JOIN_VOICE_CHANNEL_ERROR_MESSAGE    = "Je n'ai pas réussi à rejoindre le vocal"
NO_VOICE_CHANNEL_MESSAGE    = "Je ne peux pas rejoindre d'appel vocal ici"

class VoiceCall(ConversationMode):
    """
        A voice call on a platform with voice channels (a `VoicePlatform`, e.g. Discord) : each speaker has its own thread
        (`_handle_speaker`) detecting its utterances by their energy (VAD), each utterance is transcribed (STT), answered
        (LLM, streamed into speakable segments, unless `llm_mode` is `None` : the transcription is repeated), then played
        (TTS). A speaker who starts speaking interrupts what is played and the transcriptions in progress.

        The models are those of the `ResourceManager` of the bot, by role : `join` loads them, `leave` releases the
        `voice` profile (the LLM of the `text` profile stays loaded). The platform of the call is the one of the `join`
        message (`platform`). The events and the audio of a call are saved in `media_dir`.

        Arguments :
            - models    : see `ConversationMode` (the roles `llm`, `stt`, `tts`)
            - llm_mode  : `stream` (the answer played sentence by sentence), `sync` (at once), `None` (no LLM)
            - warmup / max_silence / speaking_warmup / silence_offset / initial_silence : the VAD, in seconds
            - vad_threshold : the energy of a voice chunk, in dB
            - wait_before_finalizing    : the seconds of the first segment played before the turn is committed
            - save_events / save_audios : what is saved of a call
    """
    roles   = ('llm', 'stt', 'tts')

    def __init__(self,
                 *,
                 models = None,

                 llm_mode   = 'stream',
                 
                 warmup = 0.25,
                 
                 max_silence    = 1.,
                 vad_threshold  = -40,
                 speaking_warmup    = 0.25,
                 
                 silence_offset = 0.5,
                 initial_silence    = 0.5,
                 wait_before_finalizing = 1.,
                 
                 save_events    = True,
                 save_audios    = True
                ):
        super().__init__(models = models)
        
        self.save_events  = save_events
        self.save_audios    = save_audios
        
        self.llm_mode   = llm_mode

        # the durations of the VAD, in seconds : in chunks of the platform of a call (`_set_platform`)
        self.durations  = {
            'warmup'    : warmup,
            'max_silence'   : max_silence,
            'speaking_warmup'   : speaking_warmup,
            'silence_offset'    : silence_offset,
            'initial_silence'   : initial_silence
        }
        self.vad_threshold  = vad_threshold
        self.wait_before_finalizing = wait_before_finalizing

        # the `VoicePlatform` of the current call
        self.platform   = None
        
        self._events    = None
        self._join_message  = None
        self._attachments   = {}
    
    def _set_platform(self, platform):
        """ Run the next call on `platform` : the durations of the VAD in its chunks """
        self.platform = platform
        for name, seconds in self.durations.items(): setattr(self, name, int(seconds * platform.fps))

        self.mutex  = RLock()
        self.llm_mutex  = Lock()
        
        self._audios    = {}
        self._speaking  = set()
        self._voice_client  = None
        self.vad_threshold_amp  = 10 ** (self.vad_threshold / 20.0)

    @property
    def stt(self):
        return self.model('stt')

    @property
    def tts(self):
        return self.model('tts')

    @property
    def channel_id(self):
        return getattr(self._join_message, 'channel_id', None)
    
    @property
    def media_dir(self):
        """ The media of the current call (its events, the audio of each speaker) :
            `{bot.directory}/calls/{channel_id}/{start}` """
        return os.path.join(self.bot.directory, 'calls', str(self.channel_id), self._call_start)
    
    fps     = property(lambda self: self.platform.fps)
    rate    = property(lambda self: self.platform.rate)
    chunk_size  = property(lambda self: self.platform.chunk_size)
    chunk_time  = property(lambda self: self.platform.chunk_time)

    @property
    def use_llm(self):
        return self.llm_mode is not None
    
    @property
    def is_someone_speaking(self):
        with self.mutex: return bool(self._speaking)

    def _is_voice(self, chunk):
        """ Returns whether an audio chunk amplitude exceeds `vad_threshold_amp` """
        return np.max(np.abs(chunk)) > self.vad_threshold_amp
    
    def _set_speaking(self, member_id, speaking):
        """ Add or remove `member_id` from the speakers : a new speaker clears the pending transcriptions and
            syntheses, and stops what is played (the generation in progress is aborted by its stream, per request) """
        msg = None
        with self.mutex:
            if speaking and member_id not in self._speaking:
                self.stt.clear()
                self.tts.clear()
                
                self.platform.stop_playing()
                
                msg = 'Member {} is speaking'.format(member_id)
                self._speaking.add(member_id)
            elif not speaking and member_id in self._speaking:
                msg = 'Member {} is no more speaking'.format(member_id)
                self._speaking.remove(member_id)
        
        if msg is not None: logger.info(msg)

    def _validate_transcription(self, user_id, infos, index):
        with infos['mutex']:
            if infos['current_transcript_idx'] != index:
                logger.info('Aborting transcription {} as it is obsolete'.format(index))
                return False
            
            with self.mutex:
                if user_id in self._speaking:
                    logger.info('Transcription #{} is aborted as the user is speaking again'.format(index))
                    return False
                elif len(self._speaking):
                    logger.info('Transcription #{} is aborted as another user is speaking'.format(index))
                    return False
        
        return True
    
    def _voice_callback(self, audio):
        """
            Callback function called at each audio chunk reception.
            This function basically adds the audio chunk to the user's buffer that will be handled in its specific thread.
            
            If the user (`audio.user_id`) is not in `self._audios`, create a new instance
            
        """
        if audio.user_id not in self._audios:
            self.add_event('[CALL] User join', user_id = audio.user_id)
            self._audios[audio.user_id] = {
                'user'  : audio.user,
                
                'start' : time.time(),
                'thread'    : Thread(
                    target = self._handle_speaker, args = (audio.user_id, ), daemon = True
                ),
                'mutex'     : RLock(),
                'buffer'    : queue.Queue(),
                
                'chunks'    : [],
                'is_voice'  : [],
                'vad_infos' : {'count' : 0, 'start' : -1, 'last' : -1},
                'transcriptions'    : [],
                'current_transcript_idx'    : -1
            }
            self._audios[audio.user_id]['thread'].start()
        
        self._audios[audio.user_id]['buffer'].put(audio.audio)
    
    def _handle_speaker(self, member_id):
        """ This function handles user-specific information by iterating on its buffer. """
        infos   = self._audios[member_id]
        chunks  = infos['chunks']
        vad     = infos['vad_infos']
        user_mutex  = infos['mutex']
        
        last_show_time  = time.time()
        next_chunk_time = time.time() - self.chunk_time
        while member_id in self._audios:
            next_chunk_time += self.chunk_time
            try:
                wait_time = next_chunk_time - time.time()
                
                chunk = infos['buffer'].get(timeout = max(1e-3, wait_time + 5e-3))
                chunk = to_float(chunk)
                
                is_voice    = self._is_voice(chunk)
            except queue.Empty:
                chunk, is_voice = self._silence, False
            
            index = len(chunks)
            
            chunks.append(chunk)
            infos['is_voice'].append(is_voice)
            
            if index <= self.warmup:
                continue
            
            if logger.isEnabledFor(logging.DEBUG) and len(chunks) % self.fps == 0:
                logger.debug('Time {:.3f} sec - {}/{} chunks are voice - {} are generated silences'.format(
                    time.time() - last_show_time,
                    sum(infos['is_voice'][- self.fps :]),
                    sum([ch is not self._silence for ch in chunks[- self.fps :]]),
                    sum([ch is self._silence for ch in chunks[- self.fps :]])
                ))
                last_show_time = time.time()
            
            with user_mutex:
                if is_voice:
                    if vad['start'] == -1:
                        self.add_event('[CALL] Start VAD', user_id = member_id, index = index)
                        vad['start'] = index
                    vad.update({'last' : index, 'count' : vad['count'] + 1})
                    if vad['count'] == self.speaking_warmup:
                        self.add_event('[CALL] Start speaking', user_id = member_id, index = index)
                        self._set_speaking(member_id, True)
                elif vad['count'] < self.speaking_warmup and vad['last'] != -1 and index - vad['last'] >= self.max_silence:
                    is_generating = (
                        # no transcription started
                        infos['current_transcript_idx'] > 0
                        and (
                            # no transcription has been finalized, so it is still in process
                            len(infos['transcriptions']) == 0
                            # the current generation has not been finalized yet, so still in process
                            or infos['current_transcript_idx'] != infos['transcriptions'][-1]['index']
                        )
                    )
                    
                    vad.update({'last' : -1, 'count' : 0})
                    if not is_generating: vad['start'] = -1
                    
                    self._set_speaking(member_id, False)

                if vad['count'] < self.speaking_warmup or index - vad['last'] < self.silence_offset:
                    continue
                
                self.add_event('[CALL] End speaking', user_id = member_id, index = index)

                _count = vad['count']
                vad['count'] = 0
                self._set_speaking(member_id, False)
                
                last_transcript_idx = -1
                if infos['transcriptions']:
                    last_transcript_idx = infos['transcriptions'][-1]['index']
                infos['current_transcript_idx'] = index
            
            start_chunk_idx = max(0, max(
                last_transcript_idx - self.silence_offset, vad['start'] - self.initial_silence
            ))
            
            logger.info('Prediction at index {} ({} VAD) : [{:.3f} - {:.3f}]'.format(
                index, _count, start_chunk_idx * self.chunk_time, index * self.chunk_time
            ))

            audio = np.concatenate(chunks[start_chunk_idx :], axis = 0)
            if audio.ndim > 1: audio = audio[0]
            
            try:
                self.add_event(
                    '[STT] Start', user_id = member_id, index = index, start = start_chunk_idx
                )
                self.start_transcript(
                    audio, user_id = member_id, infos = infos, index = index
                )
            except RuntimeError:
                break

    def start_transcript(self, audio, user_id, infos, index):
        return self.stt({'audio' : {'audio' : audio, 'rate' : self.rate}}, callback = partial(
            self._handle_transcription, user_id, infos, index, time.time()
        ))

    @run_in_thread(daemon = True)
    def _handle_transcription(self, user_id, infos, index, start_time, transcription):
        if transcription is None:
            logger.info('Transcription {} has not been executed'.format(index))
            return
        
        self.add_event('[STT] End', user_id = user_id, index = index)

        logger.info('[STT] Start transcription #{} (latency: {}) : {}'.format(
            index, time_to_string(time.time() - start_time), transcription['text']
        ))
        
        if not self._validate_transcription(user_id, infos, index):
            return
        elif not self.use_llm:
            return self._handle_tts(
                user_id, infos, index, transcription, transcription['text'], start_time
            )
        else:
            return self._handle_llm(
                user_id, infos, index, transcription, start_time
            )
    
    def _handle_llm(self, user_id, infos, index, transcription, start_time):
        with self.llm_mutex:
            self.add_event('[LLM] Start', user_id = user_id, index = index)
            self._collect_attachments(user_id)

            if self.llm_mode == 'stream':
                res = self._handle_llm_stream(
                    user_id, infos, index, transcription, start_time
                )
            else:
                res = self._handle_llm_sync(
                    user_id, infos, index, transcription, start_time
                )
            self.add_event('[LLM] End', user_id = user_id, index = index)
            return res


    def _collect_attachments(self, user_id):
        """ Add the new files of `user_id` in the channel of the call to the attachments of the next turn """
        attachments = self.bot.document_manager.get_new_files(user_id, self.channel_id, return_dict = True)
        for k, v in attachments.items():
            self._attachments.setdefault(k, []).extend(v)

    def _handle_llm_sync(self, user_id, infos, index, transcription, start_time):
        t0 = time.time()
        llm_result = self.llm.generate(
            transcription['text'],
            lang    = transcription['lang'],
            user    = infos['user'],
            user_id = user_id,
            channel_id  = self.channel_id,
            attachments = self._attachments
        )

        if llm_result:
            logger.info('[LLM] Get result for transcription {} (latency: {})'.format(
                index, time_to_string(time.time() - t0),
            ))
            return self._handle_tts(user_id, infos, index, transcription, llm_result, start_time)

    def _handle_llm_stream(self, user_id, infos, index, transcription, start_time):
        state = {'first' : True, 'emitted' : [], 'first_token' : True}
        def callback(text, out, request_id):
            if state['first_token']:
                self.add_event('[LLM] First token', user_id = user_id, index = index)
                state['first_token'] = False

            # `out` is a `str` while the generation is running : anything else (END_OF_STREAM /
            # END_OF_REQUEST) means it is finished, so the trailing sentence is complete
            new_text = get_new_text(text, state['emitted'], final = not isinstance(out, str))
            if not new_text: return True

            tts_result = self._handle_tts(
                user_id, infos, index, transcription, new_text, start_time,
                finalize = state['first'], request_id = request_id
            )
            if not tts_result:
                return False
            elif isinstance(out, str) and not state['first']:
                time.sleep(max(tts_result['time'] - 1, 0.5))

            state['first'] = False
            if out is END_OF_STREAM:
                state['emitted'].clear()
            else:
                state['emitted'].extend(line.strip() for line in new_text.split('\n'))
            
            return True
        
        return self.llm.stream(
            transcription['text'],
            lang    = transcription['lang'],
            user    = infos['user'],
            user_id = user_id,
            channel_id  = self.channel_id,
            attachments = self._attachments,
            is_vocal    = True,
            callback    = callback,
            wait_finalization   = True
        )


    def _handle_tts(self, user_id, infos, index, transcription, text, start_time,
                    finalize = True, request_id = None
                   ):
        if not self._validate_transcription(user_id, infos, index):
            return False
        
        self.add_event('[TTS] Start', user_id = user_id, index = index, first = finalize)
        
        logger.info('Emitting new text to TTS: `{}`'.format(text))

        t0 = time.time()
        tts_result = self.tts({'text' : text, 'lang' : transcription['lang']}).get()
        
        self.add_event('[TTS] End', user_id = user_id, index = index, first = finalize)

        logger.info('[TTS] Get result for transcription {} (latency: {})'.format(
            index, time_to_string(time.time() - t0)
        ))
        
        if not tts_result or not self._validate_transcription(user_id, infos, index):
            return False

        logger.info('[TTS] Start playing{}'.format(
            '' if not finalize else ' - end-to-end latency: {}'.format(
                time_to_string(time.time() - start_time)
            )
        ))
        self.add_event('[TTS] Start playing', user_id = user_id, index = index)
        self.platform.play_audio(tts_result['audio'], tts_result['time'], rate = tts_result['rate'])
        self.add_event('[TTS] End playing', user_id = user_id, index = index)

        if finalize:
            if self.wait_before_finalizing:
                time.sleep(max(1, min(self.wait_before_finalizing, tts_result['time'] / 2.)))

            if self._validate_transcription(user_id, infos, index):
                self._finalize_transcription(user_id, infos, index, transcription, request_id)
            else:
                return False
        
        return tts_result

    def _finalize_transcription(self, user_id, infos, index, transcription, request_id = None):
        logger.info('Finalizing transcription #{}'.format(index))
        
        self.add_event('[LLM] Validation', index = index, user_id = user_id)
        
        if request_id is not None:
            self.llm.finalize_request(request_id)
        
        self._attachments = {}
        with infos['mutex']:
            infos['vad_infos'].update({'start' : -1, 'count' : 0, 'last' : -1})
            infos['transcriptions'].append({'index' : index, 'text' : transcription['text']})

    def add_event(self, event, ** kwargs):
        # events are only tracked during a call (`self._events` is initialized in `join`)
        if self._events is None: return
        kwargs.update({'event' : event, 'time' : time.time()})
        self._events.append(kwargs)
    
    @command(description = Translation(
        en  = 'Join a voice call', fr = 'Rejoind un appel vocal'
    ))
    async def join(self, message):
        if self._voice_client is not None:
            return ALREADY_IN_VOICE_CHANNEL_MESSAGE

        platform = self.bot.platform_of(message)
        if not callable(getattr(platform, 'connect_voice', None)):
            return NO_VOICE_CHANNEL_MESSAGE
        self._set_platform(platform)

        self._audios    = {}
        self._events    = collections.deque()
        self._speaking  = set()
        self._silence   = np.zeros((self.chunk_size, ), dtype = 'float32')
        
        self._join_message  = message
        self._call_start    = datetime.now().strftime('%Y-%m-%d %H %M')
        
        self.add_event('[CALL] Start')
        
        response = await self.bot.reply(message, MODELS_LOADING_MESSAGE)
        for role in ('stt', 'tts', 'llm') if self.use_llm else ('stt', 'tts'):
            # the call loads its models whatever the profiles its author may load (a call is a command of the bot)
            if not await self.bot.resources.load_model(self.model_names[role]):
                return await self.bot.edit(message, response, JOIN_VOICE_CHANNEL_ERROR_MESSAGE)
            self.add_event('[{}] started'.format(role.upper()))

        self._voice_client = await self.platform.connect_voice(message, callback = self._voice_callback)
        self.add_event('[CALL] Joined')

        if self._voice_client is None:
            await self.leave(message)
            return await self.bot.edit(message, response, JOIN_VOICE_CHANNEL_ERROR_MESSAGE)

        return await self.bot.edit(message, response, JOIN_VOICE_CHANNEL_MESSAGE)

    @command(description = Translation(
        en  = 'Leave a voice call', fr = 'Quitte un appel vocal'
    ))
    async def leave(self, message):
        """ Leave the call : its models released (the `voice` profile), its media saved """
        client = await self.platform.disconnect_voice(message) if self.platform is not None else None
        if client is None: return NOT_IN_VOICE_CHANNEL_MESSAGE

        self.add_event('[CALL] End')
        
        audios = self._audios
        self._audios    = {}
        
        # the profile of the speech models : the LLM, used by the `text` profile as well, stays loaded
        await self.bot.resources.release(self.bot.resources.profile_of(self.model_names['stt']))

        media_dir = self.media_dir
        os.makedirs(media_dir, exist_ok = True)
        if self.save_events:
            dump_json(os.path.join(media_dir, 'events.json'), list(self._events), indent = 1)
        if self.save_audios:
            for user_id, infos in audios.items():
                np.save(
                    os.path.join(media_dir, '{}.npy'.format(user_id)),
                    np.concatenate(infos['chunks'])
                )
        
        self._voice_client = None
        
        return LEAVE_VOICE_CHANNEL_MESSAGE