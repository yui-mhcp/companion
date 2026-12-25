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
import numpy as np

from utils import resolve_hf_snapshot
from utils.keras import ops
from .base_llm import BaseLLM
from .multimodal import MultimodalMixin
from ..core import ImageModelMixin

# the files read from the checkpoint by `Mistral3.__init__` (the image processor and its config)
_processor_files    = ('preprocessor_config.json', 'processor_config.json')

def _missing_processor_files(path):
    """ What the snapshot `path` lacks for `Mistral3.__init__` (see `resolve_hf_snapshot`) """
    missing = [] if os.path.exists(os.path.join(path, 'config.json')) else ['config.json']
    if not any(os.path.exists(os.path.join(path, f)) for f in _processor_files):
        missing.append('a processor file ({})'.format(' / '.join(_processor_files)))
    return missing

class Mistral3(ImageModelMixin, MultimodalMixin, BaseLLM):
    def __init__(self,
                 * args,

                 max_shape  = 1540,
                 patch_size = None,
                 spatial_merge_size = None,

                 init_keras = True,

                 ** kwargs
                ):
        if patch_size is None and kwargs.get('pretrained', None):
            from transformers import AutoConfig, AutoProcessor

            # a cached repo id is read from disk : given as is, `transformers` checks each file
            # against the hub
            path      = resolve_hf_snapshot(kwargs['pretrained'], validate = _missing_processor_files)
            hf_config = AutoConfig.from_pretrained(path)
            processor = AutoProcessor.from_pretrained(path).image_processor

            kwargs['input_size'] = (None, None, 3)
            patch_size = processor.patch_size
            spatial_merge_size  = hf_config.spatial_merge_size

            kwargs.setdefault('resize_kwargs', {}).update({
                'multiples' : patch_size * spatial_merge_size,
                'max_shape' : max_shape,
                'interpolation' : 'bicubic',
                'preserve_aspect_ratio' : True
            })
            kwargs['image_normalization']   = {
                'means' : processor.image_mean,
                'std'   : processor.image_std
            }

        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size

        self._init_image(** kwargs)

        super().__init__(* args, ** kwargs)

        # forces the keras backend initialization eagerly (instead of lazily, on 1st call)
        if init_keras: ops.zeros(())

    @property
    def image_dtype(self):
        return 'float32'

    @property
    def image_token(self):
        return '[IMG]'

    @property
    def image_break_token(self):
        return '[IMG_BREAK]'

    @property
    def image_end_token(self):
        return '[IMG_END]'

    @property
    def image_token_idx(self):
        return self.tokenizer[self.image_token]

    @property
    def image_end_token_idx(self):
        return self.tokenizer[self.image_end_token]

    @property
    def image_break_token_idx(self):
        return self.tokenizer[self.image_break_token]

    def prepare_multimodal_data(self, tokens, ** data):
        if not data.get('image', None): return tokens, {}
        return super().prepare_multimodal_data(tokens, ** data)

    def insert_multimodal_tokens(self, tokens, multimodal_inputs):
        indexes = np.where(tokens == self.image_token_idx)[0]
        images  = multimodal_inputs['image']

        if len(indexes) != len(images):
            raise RuntimeError('There is {} image tokens for {} images'.format(
                len(indexes), len(images)
            ))

        last_idx  = 0
        mm_tokens = []
        for i, idx in enumerate(indexes):
            patch_h = images[i].shape[-3] // (self.patch_size * self.spatial_merge_size)
            patch_w = images[i].shape[-2] // (self.patch_size * self.spatial_merge_size)

            row = [self.image_token_idx] * patch_w + [self.image_break_token_idx]
            image_tokens = row * patch_h

            mm_tokens.append(tokens[last_idx : idx])
            mm_tokens.append(image_tokens[:-1] + [self.image_end_token_idx])

            last_idx = idx + 1

        mm_tokens.append(tokens[last_idx :])
        return np.concatenate(mm_tokens, axis = 0)

    def get_config(self):
        config = super().get_config()
        config.update(self.get_config_image())
        config.update({
            'patch_size'    : self.patch_size,
            'spatial_merge_size'    : self.spatial_merge_size
        })
        return config
