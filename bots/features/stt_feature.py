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

INT8    = True
USE_TRTLLM  = True

DEFAULT_CONFIG  = {
    'model' : 'whisper_large_v3_french',
    'save'  : False,
    'display'   : False,
    'trim_silence'  : False,
    'max_new_tokens'    : 256,
    'condition_on_previous_text'    : False
}

class STTFeature(ProcessFeature):
    def __init__(self, *, use_trtllm = USE_TRTLLM, int8 = INT8, ** kwargs):
        super().__init__()
        
        self.config = {** DEFAULT_CONFIG, ** kwargs}
        
        self.int8   = int8
        self.use_trtllm = use_trtllm
    
    @property
    def fn(self):
        from models.stt import stream
        return stream
    
    def get_config(self, ** kwargs):
        config = {** self.config, 'directory' : self.directory, 'only_process_last' : True, ** kwargs}
        if self.use_trtllm:
            from utils import get_module_version
            
            config.update({
                'model' : {
                    'name'  : 'trtllm-{}_{}'.format(
                        get_module_version('tensorrt_llm'), config['model']
                    ),
                    'device_ids'    : [0],
                    'kv_cache_free_gpu_memory'  : 512
                },
                'gpu'   : 0,
                'gpu_memory'    : 128
            })
            if self.int8: config['model']['name'] += '_int8'
        
        return config