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
import json
import math
import logging

from functools import cached_property

from .base_llm import BaseLLM
from .multimodal import MultimodalMixin, image_size

logger = logging.getLogger(__name__)

# the image geometry of the Qwen-VL processors (`Qwen2VLImageProcessor`) when the checkpoint has no
# `preprocessor_config.json` : patch size, merge size, pixel bounds
_DEFAULT_IMAGE_GEOMETRY = {'patch_size' : 16, 'merge_size' : 2, 'min_pixels' : 65536, 'max_pixels' : 16777216}

class Qwen3_5(MultimodalMixin, BaseLLM):
    """
        Qwen3.5 / Qwen3.8 family (HF `model_type = qwen3_5`), e.g. `nvidia/Qwen3.8-27B-NVFP4` :
        a hybrid (gated-delta-net + attention) decoder with a Qwen3-VL vision tower.

        The images go through the **native** multimodal path (see `MultimodalMixin`) : the chat
        template renders one `<|vision_start|><|image_pad|><|vision_end|>` per image, and the
        runtime (`trt_llm_api`) expands each `<|image_pad|>` to the image's patch count and runs
        the vision tower itself, from the raw pixels, normalized and resized by the checkpoint's own
        HF processor (`smart_resize` within its `[min_pixels, max_pixels]` bounds).

        **Reasoning** (see `BaseLLM.infer(reasoning = ...)`, disabled by default) : the chat
        template opens the `<think>` block in the generation prompt, and supports three effort
        levels through its `reasoning_effort` kwarg (`low` / `medium` / `xhigh`, the latter being
        its default, i.e. `reasoning = True`). `low` and `xhigh` inject an instruction in the
        system prompt, `medium` none. The reasoning of an assistant message is rendered from its
        `reasoning_content` (see `PromptFormatter.flatten_message_content`).

        **Tools** (see `BaseLLM.infer(tools = ...)`) : the native format is the one of the chat
        template — the tools rendered as JSON schemas at the top of the system prompt, a call as a
        `<tool_call><function=name><parameter=x>...</parameter></function></tool_call>` block
        (single tokens `<tool_call>` / `</tool_call>`), its result as a `tool` message
        (`<tool_response>` blocks in a user turn).

        The video modality is not supported yet (`video_token = None`).

        The prompt cost of an image (`image_tokens`) is the number of placeholders the runtime expands
        it to : the `smart_resize` of the processor of the checkpoint (its `preprocessor_config.json`),
        `height * width / (patch_size * merge_size) ** 2`. An item bounded by its prompt cost
        (`max_tokens`, see `BaseLLM._add_query`) is reduced before the runtime (`image_target`) to the
        grid of patches of at most `max_tokens` cells closest to its aspect ratio (`fit_patches`) : a size
        the processor keeps as it is, so the count and the runtime agree.
    """
    reasoning_tokens    = ('<think>', '</think>')
    tool_call_tokens    = ('<tool_call>', '</tool_call>')
    tool_response_token = '<tool_response>'
    # `infer(reasoning = ...)` effort -> the template's `reasoning_effort`
    reasoning_efforts   = {'low' : 'low', 'medium' : 'medium', 'high' : 'xhigh'}

    def get_reasoning_kwargs(self, reasoning):
        kwargs = super().get_reasoning_kwargs(reasoning)
        if isinstance(reasoning, str):
            kwargs['reasoning_effort'] = self.reasoning_efforts[reasoning]
        return kwargs

    @property
    def image_token(self):
        return '<|image_pad|>'

    @property
    def image_token_idx(self):
        return self.tokenizer[self.image_token]

    @cached_property
    def image_geometry(self):
        """ The patch / merge sizes and pixel bounds of the image processor of the checkpoint """
        geometry = dict(_DEFAULT_IMAGE_GEOMETRY)
        try:
            checkpoint = getattr(self.model, 'checkpoint', None)
        except Exception as e:
            logger.warning('The checkpoint of {} could not be resolved : {}'.format(self.name, e))
            checkpoint = None
        if not checkpoint or not os.path.isdir(str(checkpoint)): return geometry

        config = {}
        for filename in ('processor_config.json', 'preprocessor_config.json'):
            path = os.path.join(checkpoint, filename)
            if not os.path.isfile(path): continue
            with open(path, 'r', encoding = 'utf-8') as f: data = json.load(f)
            # `processor_config.json` nests the image processor, `preprocessor_config.json` is it
            config.update((data.get('image_processor', None) or {}) if filename == 'processor_config.json' else data)

        size = config.get('size', None) or {}
        geometry.update({k : config[k] for k in ('patch_size', 'merge_size') if config.get(k, None)})
        if size.get('shortest_edge', None): geometry['min_pixels'] = size['shortest_edge']
        if size.get('longest_edge', None):  geometry['max_pixels'] = size['longest_edge']
        return geometry

    @property
    def _image_factor(self):
        """ The side of the square of pixels of one prompt token of an image """
        return self.image_geometry['patch_size'] * self.image_geometry['merge_size']

    def image_tokens(self, image):
        """ The number of prompt tokens of `image` once expanded by the runtime (see the class docstring) """
        sizes = self._image_sizes(image)
        if sizes is None: return 1
        height, width = sizes[1]
        return (height * width) // (self._image_factor ** 2)

    def image_target(self, image):
        """ The size `image` is reduced to before the runtime : the one of its `max_tokens` when it is smaller than the
            one the processor gives it (`None` : given as it is, see the class docstring) """
        sizes = self._image_sizes(image)
        if sizes is None or sizes[0] is None: return None
        return sizes[0]

    def _image_sizes(self, image):
        """ `(target, processed)` of the image item `image` (`None` : its size is unknown) : the size it is reduced to
            within its `max_tokens` (`None` : not reduced), and the size the processor of the runtime gives it then """
        size = image_size(image)
        if size is None: return None

        geometry, factor = self.image_geometry, self._image_factor
        resize   = lambda height, width: smart_resize(
            height, width, factor = factor, min_pixels = geometry['min_pixels'], max_pixels = geometry['max_pixels']
        )
        processed  = resize(* size)
        max_tokens = image.get('max_tokens', None) if isinstance(image, dict) else None
        if not max_tokens: return None, processed

        cell   = factor ** 2
        rows, cols = fit_patches(
            * size,
            max_patches = max(1, min(geometry['max_pixels'] // cell, int(max_tokens))),
            min_patches = math.ceil(geometry['min_pixels'] / cell)
        )
        target = (rows * factor, cols * factor)
        if target[0] * target[1] >= processed[0] * processed[1]: return None, processed
        return target, resize(* target)

def smart_resize(height, width, *, factor, min_pixels, max_pixels):
    """ The `(height, width)` an image is resized to by the Qwen-VL processors : both multiples of `factor`, the
        aspect ratio kept, the area within `[min_pixels, max_pixels]` (`transformers` `smart_resize`) """
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta  = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta  = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar

def fit_patches(height, width, *, max_patches, min_patches = 1):
    """
        The `(rows, cols)` grid of patches a `height x width` image is reduced to within `max_patches` cells : the
        closest to its aspect ratio (each side rounded on its own, as `smart_resize` does, distorts a reduced image by
        up to ~25 %), then the largest. A grid of `min_patches` cells at least comes first (the processor would enlarge a
        smaller one, rounding its sides on their own) : a bound close to `min_patches` keeps the ratio less well
    """
    ratio = width / height
    rows0 = math.sqrt(max_patches / ratio)
    best, best_key = (1, 1), None
    for rows in {min(max_patches, max(1, rows)) for rows in (math.floor(rows0) - 1, math.floor(rows0), math.ceil(rows0))}:
        cols = max(1, min(max_patches // rows, round(rows * ratio)))
        if rows * cols > max_patches: continue
        key = (rows * cols < min_patches, round(abs(cols / rows / ratio - 1), 3), - rows * cols)
        if best_key is None or key < best_key: best, best_key = (rows, cols), key
    return best
