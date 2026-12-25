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

from .process_feature import ProcessFeature

FP16    = True
USE_TRT = True

DEFAULT_CONFIG  = {
    'gpu'   : 0,
    'device'    : 0,
    'gpu_memory'    : 4096,
    
    'vocoder'   : 'WaveGlow',
    
    'save'  : True,
    'save_mel'  : False,
    'display'   : False,
    
    'win_len'   : 1024,
    'max_text_length'   : 150,
    'to_expand_acronyms'    : True
}

class TTSFeature(ProcessFeature):
    """ The TTS of a bot, in a sub-process : `model` (the name of a TTS model) is required by its start, the other
        kwargs complete `DEFAULT_CONFIG` """
    def __init__(self, *, use_trt = USE_TRT, fp16 = FP16, ** kwargs):
        super().__init__()

        self.fp16   = fp16
        self.use_trt    = use_trt

        self.config = {** DEFAULT_CONFIG, ** kwargs}

    @property
    def fn(self):
        from models.tts import stream
        
        return stream
    
    def get_config(self, ** kwargs):
        config = {** self.config, 'directory' : self.directory, ** kwargs}
        if not config.get('model'):
            raise ValueError('The TTS has no `model` : give the name of a TTS model (`TTSFeature(model = ...)`)')
        if self.use_trt:
            from utils import get_module_version
            
            config.update({
                'vocoder' : 'trt-{}_waveglow-original-fp{}-notransposed'.format(
                    get_module_version('tensorrt'), 16 if self.fp16 else 32
                ),
                'gpu_memory'    : 1024
            })
        
        return config