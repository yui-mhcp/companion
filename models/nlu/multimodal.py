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
import logging
import numpy as np

from utils.keras import ops
from utils.threading import SizedLRUCache

logger = logging.getLogger(__name__)

# the EXIF tag of the orientation of a photo (e.g. a phone held upright stores its pixels sideways, with this tag)
_EXIF_ORIENTATION   = 0x0112

class MultimodalMixin:
    """
        Generic multimodal handling for a `BaseLLM`. Two generic paths, selected on the runtime
        capability (`Runtime.supports_multimodal_data`) :
            - **native path** (e.g. `trt_llm_api`) : the runtime consumes the raw items itself —
              it expands each placeholder token and runs the vision tower. The tokens are left
              untouched (one `{k}_token` per item, as rendered by the chat template) and each item
              is loaded through `self.load_{k}_for_runtime` (see `_prepare_native_multimodal_data`)
            - **keras path** : each modality `k` (image / audio / video) found in `data` is
              prepared through `self.prepare_{k}` when the model defines the associated
              `{k}_token`, then inserted in the token sequence (`insert_multimodal_tokens`)

        Any other runtime-specific handling is implemented by the model overrides.
    """
    # the image files decoded for the native path, shared by every model : a conversation sends the
    # images of its whole history at every turn, whose decoding (~13 ms for a 1440x1080 JPEG, ~100 ms
    # for 12 Mpx) would otherwise be paid each time. Bounded in bytes (`0` disables it)
    decoded_images  = SizedLRUCache(256 * 1024 ** 2, sizeof = lambda image: image.nbytes)

    def multimodal_tokens(self, kind, item):
        """
            The number of prompt tokens of the multimodal `item` (of type `kind`, e.g. `image`) : on the native
            path, what the runtime expands its placeholder to (`self.{kind}_tokens(item)` when the model defines
            it), else its single placeholder
        """
        if not getattr(self.model, 'supports_multimodal_data', False): return 1
        count = getattr(self, '{}_tokens'.format(kind), None)
        if count is None: return 1
        try:
            return max(1, int(count(item)))
        except Exception as e:
            logger.warning('The prompt cost of a {} could not be measured : {}'.format(kind, e))
            return 1

    def insert_multimodal_tokens(self, tokens, multimodal_inputs):
        raise NotImplementedError('{} does not support multimodal token insertion'.format(
            self.__class__.__name__
        ))

    def image_target(self, image):
        """ The `(height, width)` the image item `image` is reduced to before the runtime (`None` : given as it is) — a
            model whose images have a prompt cost (`image_tokens`) bounds it there (the `max_tokens` of the item) """
        return None

    def load_image_for_runtime(self, image):
        """
            Loads an image item for a native-multimodal runtime : a `(H, W, 3)` `np.uint8` RGB
            array, **without** normalization — the job of the runtime's own (HF) processor, which
            is what keeps the pixels identical to what the model was trained on —, and without
            resize unless the item is bounded by its prompt cost (`image_target` : a bicubic
            reduction to a size the processor then keeps). A float image is assumed to be in `[0, 1]`.

            A file (or a PIL image) is turned upright by its EXIF orientation, as a viewer shows it (see
            `image_size`).

            PIL / numpy only : `utils.image.load_image` decodes through tensorflow under the default
            keras backend, which a runtime-only environment does not have.

            A file is decoded once per target size (`decoded_images`, keyed by its path,
            modification time, size and target) : the returned array is **shared** by the requests,
            and must not be modified.
        """
        from PIL import Image

        raw    = _image_source(image)
        target = self.image_target(image)

        if isinstance(raw, str):
            stat = os.stat(raw)
            return self.decoded_images.get_or_compute(
                (os.path.abspath(raw), stat.st_mtime_ns, stat.st_size, target), lambda: _reduce(_decode_image(raw), target)
            )
        if isinstance(raw, Image.Image):
            return _reduce(_decode_image(raw), target)

        image = ops.convert_to_numpy(raw)
        if image.dtype != np.uint8:
            image = np.clip(np.round(image.astype('float32') * 255.), 0, 255).astype(np.uint8)
        if image.ndim == 2: image = image[:, :, None]
        if image.shape[-1] == 1: image = np.repeat(image, 3, axis = -1)
        return _reduce(image, target)

    def prepare_multimodal_data(self, tokens, *, directory = None, ** data):
        if getattr(self.model, 'supports_multimodal_data', False):
            return self._prepare_native_multimodal_data(tokens, ** data)

        multimodal_inputs = {
            k : getattr(self, 'prepare_{}'.format(k))(v)
            for k, v in data.items()
            if getattr(self, '{}_token'.format(k), None) is not None
        }

        if multimodal_inputs:
            tokens = self.insert_multimodal_tokens(tokens, multimodal_inputs)

        return tokens, multimodal_inputs

    def _prepare_native_multimodal_data(self, tokens, ** data):
        """
            Native path (see the class docstring) : returns `tokens` unchanged, and the
            `{'multi_modal_data' : {k : [items]}}` runtime kwargs.

            The items are listed in prompt order by `PromptFormatter.get_prompt`, which is the
            order in which the runtime matches them against the placeholders : the number of
            `{k}_token` in `tokens` is therefore checked against the number of items, a mismatch
            meaning that some item would be silently bound to the wrong placeholder (or dropped)
        """
        multimodal_data = {}
        for k, items in data.items():
            token = getattr(self, '{}_token'.format(k), None)
            if token is None or not items: continue
            if not isinstance(items, (list, tuple)): items = [items]

            loader = getattr(self, 'load_{}_for_runtime'.format(k), None)
            if loader is None:
                raise NotImplementedError('{} does not support {} inputs on runtime `{}`'.format(
                    self.__class__.__name__, k, self.runtime
                ))

            n_tokens = int(np.sum(np.asarray(tokens) == self.tokenizer[token]))
            if n_tokens != len(items):
                raise RuntimeError('There is {} {} tokens (`{}`) for {} {}(s)'.format(
                    n_tokens, k, token, len(items), k
                ))

            multimodal_data[k] = [loader(item) for item in items]

        return tokens, ({'multi_modal_data' : multimodal_data} if multimodal_data else {})

def _decode_image(image):
    """ `(H, W, 3)` `np.uint8` RGB array of a PIL image (or of an image file), upright (its EXIF orientation applied) """
    from PIL import Image, ImageOps

    if isinstance(image, str): image = Image.open(image)
    # `np.array` (a writable copy) : torch warns on the read-only `np.asarray` view
    return np.array(ImageOps.exif_transpose(image).convert('RGB'))

def bound_images(images, max_tokens = None, max_total = None):
    """
        The image items `images` (files or content items) bounded by their prompt cost : `max_tokens` each, and
        `max_total` shared equally by them — their `max_tokens`, the lowest bound kept (an item bounded already keeps a
        lower bound of its own). The model reduces them to it (`image_target`) ; unchanged without bound
    """
    if not isinstance(images, (list, tuple)): images = [images]
    images = list(images)
    bounds = [bound for bound in (max_tokens, max_total // len(images) if max_total and images else None) if bound]
    if not bounds: return images

    bound = max(1, int(min(bounds)))
    items = []
    for item in images:
        item = dict(item) if isinstance(item, dict) else {'type' : 'image', 'image' : item}
        item['max_tokens'] = min(item.get('max_tokens', None) or bound, bound)
        items.append(item)
    return items

def _reduce(image, target):
    """ The `(H, W, 3)` `np.uint8` array `image` resized to `target` (`(height, width)`, bicubic : antialiased when it
        reduces), unchanged when `target` is `None` or its size """
    from PIL import Image

    if target is None or tuple(image.shape[:2]) == tuple(target): return image
    return np.array(Image.fromarray(image).resize((int(target[1]), int(target[0])), Image.BICUBIC))

def image_size(image):
    """ The `(height, width)` of an image item (a file, a PIL image or an array, see `unpack_multimodal_item`),
        without decoding a file (its header only) : `None` when unknown. The size of a file or a PIL image is the
        upright one, its EXIF orientation applied (as `_decode_image`) """
    from PIL import Image

    raw = _image_source(image)
    if isinstance(raw, str):
        if not os.path.isfile(raw): return None
        with Image.open(raw) as img: return _upright_size(img)
    if isinstance(raw, Image.Image):
        return _upright_size(raw)

    shape = getattr(raw, 'shape', None)
    return (int(shape[0]), int(shape[1])) if shape is not None and len(shape) >= 2 else None

def _upright_size(image):
    """ The `(height, width)` of a PIL image once turned upright : a rotation by a quarter turn (EXIF orientations 5 to
        8) swaps its sides """
    width, height = image.size
    if image.getexif().get(_EXIF_ORIENTATION, 1) in (5, 6, 7, 8): width, height = height, width
    return height, width

def _image_source(item):
    """ What an image item is read from : its raw data, else its file """
    filename, raw = unpack_multimodal_item(item, 'image')
    return filename if raw is None else raw

def unpack_multimodal_item(item, key = 'image'):
    """
        Splits a multimodal item into `(filename, raw)` (without mutating it). Supported :
            - a message content part    : `{'type' : key, key : filename}` (or `{key}_url`)
            - a pre-loaded entry        : `{key : filename, 'raw' : data}`
            - the filename / data itself
    """
    if isinstance(item, dict):
        filename = item[key] if key in item else item.get('{}_url'.format(key), None)
        return filename, item.get('raw', None)
    return item, None
