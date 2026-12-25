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

"""
    The profiles of the conversational modes, and the `ResourceManager` that loads them.

    A mode needs a profile : the text (`TextChat`) the LLM alone, the push-to-talk (`PushToTalk`)
    the LLM + the STT + the TTS. The profiles are a property of the bot, not of a mode : several
    modes share the same model processes.
"""

from ..core.events import TEXT, VOICE

# the LLM alone answers a text, the voice adds the STT / TTS
PROFILES    = {TEXT : ['llm'], VOICE : ['llm', 'stt', 'tts']}

def voice_resources(llm, stt = None, tts = None, *, start_kwargs = None, ** kwargs):
    """
        The `ResourceManager` of a voice bot : the profiles `text` (the LLM) and `voice` (+ STT
        and TTS), with the fixed configuration the voice modes need (a model process is shared,
        whatever the mode that started it)
            - the STT transcribes every submitted input (`only_process_last = False`) : each push
              must be transcribed, including the pushes of the other users ;
            - the TTS does not save its outputs (the audio is streamed)

        Arguments :
            - llm / stt / tts   : the model features (default : a new `STTFeature` / `TTSFeature`, whose start
                                  needs a `model` : give `tts = TTSFeature(model = ...)`)
            - start_kwargs  : `{name : kwargs}`, merged over these defaults
            - kwargs    : forwarded to `ResourceManager` (`public`, `timeout`, ...)
    """
    from ..core.resources import ResourceManager
    from .stt_feature import STTFeature
    from .tts_feature import TTSFeature

    defaults = {'stt' : {'only_process_last' : False, 'save' : False}, 'tts' : {'save' : False}}
    for name, config in (start_kwargs or {}).items():
        defaults[name] = {** defaults.get(name, {}), ** config}

    return ResourceManager(
        {'llm' : llm, 'stt' : stt or STTFeature(), 'tts' : tts or TTSFeature()},
        PROFILES,
        start_kwargs    = defaults,
        ** kwargs
    )
