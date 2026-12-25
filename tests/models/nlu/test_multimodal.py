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

""" `MultimodalMixin.load_image_for_runtime` : the raw RGB arrays of the native multimodal path, and
the cache of the decoded files (the images of a conversation history are sent at every turn). """

import os

import numpy as np
import pytest

from PIL import Image

from models.nlu.multimodal import MultimodalMixin
from utils.threading import SizedLRUCache


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(MultimodalMixin, 'decoded_images', SizedLRUCache(1 << 20, sizeof = lambda a: a.nbytes))
    return MultimodalMixin()

def _save(path, value, mtime = None):
    Image.fromarray(np.full((8, 6, 3), value, np.uint8)).save(path)
    if mtime is not None: os.utime(path, (mtime, mtime))
    return str(path)

def test_a_file_is_decoded_once(model, tmp_path):
    filename = _save(tmp_path / 'a.png', 10)
    image = model.load_image_for_runtime(filename)
    assert image.dtype == np.uint8 and image.shape == (8, 6, 3) and (image == 10).all()
    assert model.load_image_for_runtime({'type' : 'image', 'image' : filename}) is image

def test_a_modified_file_is_decoded_again(model, tmp_path):
    filename = _save(tmp_path / 'a.png', 10, mtime = 1_000_000)
    first = model.load_image_for_runtime(filename)
    _save(tmp_path / 'a.png', 20, mtime = 2_000_000)
    second = model.load_image_for_runtime(filename)
    assert second is not first and (second == 20).all()

def test_raw_items_are_not_cached(model):
    raw = np.zeros((4, 4), np.float32) + 1.
    image = model.load_image_for_runtime({'image' : 'unused.png', 'raw' : raw})
    assert image.shape == (4, 4, 3) and (image == 255).all()
    assert len(model.decoded_images) == 0


# --- the prompt cost of an image ----------------------------------------------------

def test_image_size_reads_the_header(tmp_path):
    from models.nlu.multimodal import image_size

    filename = _save(tmp_path / 'a.png', 10)
    assert image_size(filename) == (8, 6) and image_size({'type' : 'image', 'image' : filename}) == (8, 6)
    assert image_size(np.zeros((5, 7, 3), np.uint8)) == (5, 7)
    assert image_size(str(tmp_path / 'missing.png')) is None

def test_multimodal_tokens_on_the_native_path_only():
    from types import SimpleNamespace

    class Model(MultimodalMixin):
        def image_tokens(self, item): return 768

    model = Model()
    model.model = SimpleNamespace(supports_multimodal_data = True)
    assert model.multimodal_tokens('image', 'x.png') == 768
    # no expansion by the runtime, or no measure : the placeholder
    assert model.multimodal_tokens('audio', 'x.wav') == 1
    model.model = SimpleNamespace(supports_multimodal_data = False)
    assert model.multimodal_tokens('image', 'x.png') == 1

@pytest.mark.parametrize('size', [
    (1024, 768),        # the images of the PWA : 768 tokens
    (32, 32),           # below `min_pixels` : scaled up
    (4000, 3000),       # a 12 Mpx photo
    (8000, 6000),       # over `max_pixels` : scaled down
    (31, 4000)
])
def test_qwen_image_tokens(size):
    """ The `smart_resize` of the Qwen-VL processors, as `transformers` computes it """
    hf = pytest.importorskip('transformers.models.qwen2_vl.image_processing_qwen2_vl')
    from models.nlu.qwen3_5 import Qwen3_5, smart_resize, _DEFAULT_IMAGE_GEOMETRY

    g = _DEFAULT_IMAGE_GEOMETRY
    factor  = g['patch_size'] * g['merge_size']
    bounds  = {'factor' : factor, 'min_pixels' : g['min_pixels'], 'max_pixels' : g['max_pixels']}
    assert smart_resize(* size, ** bounds) == tuple(hf.smart_resize(* size, ** bounds))

    h, w  = smart_resize(* size, ** bounds)
    model = object.__new__(Qwen3_5)
    model.__dict__['image_geometry'] = dict(g)
    assert model.image_tokens(np.zeros(size + (3, ), np.uint8)) == h * w // factor ** 2
    if size == (1024, 768): assert h * w // factor ** 2 == 768

def _qwen():
    from models.nlu.qwen3_5 import Qwen3_5, _DEFAULT_IMAGE_GEOMETRY

    model = object.__new__(Qwen3_5)
    model.__dict__['image_geometry'] = dict(_DEFAULT_IMAGE_GEOMETRY)
    return model

def test_an_image_bounded_by_its_prompt_cost():
    """ `max_tokens` : the image reduced to a size its processor keeps (the count and the runtime agree), never enlarged
        nor below the bounds of the processor ; an unbounded item given as it is """
    from models.nlu.qwen3_5 import smart_resize, _DEFAULT_IMAGE_GEOMETRY

    g, model = _DEFAULT_IMAGE_GEOMETRY, _qwen()
    photo = np.zeros((2160, 2880, 3), np.uint8)
    assert model.image_target(photo) is None and model.image_tokens(photo) == 6120
    item  = {'type' : 'image', 'image' : photo, 'max_tokens' : 1024}
    target = model.image_target(item)
    assert target is not None and model.image_tokens(item) <= 1024
    assert all(side % 32 == 0 for side in target)
    assert smart_resize(* target, factor = 32, min_pixels = g['min_pixels'], max_pixels = g['max_pixels']) == target
    # an image under its bound, a bound below the minimum of the processor
    assert model.image_target({'image' : np.zeros((768, 1024, 3), np.uint8), 'max_tokens' : 1024}) is None
    assert model.image_tokens({'image' : photo, 'max_tokens' : 1}) * 32 ** 2 >= g['min_pixels']

def test_the_images_of_a_message_share_their_bound():
    from models.nlu.multimodal import bound_images

    assert bound_images(['a.jpg', 'b.jpg']) == ['a.jpg', 'b.jpg']
    assert bound_images(['a.jpg', 'b.jpg'], 1024, 3072) == [
        {'type' : 'image', 'image' : 'a.jpg', 'max_tokens' : 1024}, {'type' : 'image', 'image' : 'b.jpg', 'max_tokens' : 1024}
    ]
    assert [item['max_tokens'] for item in bound_images(['x'] * 10, 1024, 3072)] == [307] * 10
    # an item bounded lower keeps its bound
    assert bound_images([{'type' : 'image', 'image' : 'a.jpg', 'max_tokens' : 100}], 1024)[0]['max_tokens'] == 100

def test_a_bounded_image_is_loaded_reduced(monkeypatch, tmp_path):
    monkeypatch.setattr(MultimodalMixin, 'decoded_images', SizedLRUCache(64 << 20, sizeof = lambda a: a.nbytes))
    model    = _qwen()
    filename = str(tmp_path / 'photo.png')
    Image.fromarray(np.full((2160, 2880, 3), 50, np.uint8)).save(filename)

    full    = model.load_image_for_runtime(filename)
    item    = {'type' : 'image', 'image' : filename, 'max_tokens' : 1024}
    reduced = model.load_image_for_runtime(item)
    assert full.shape == (2160, 2880, 3) and reduced.shape[:2] == model.image_target(item) and (reduced == 50).all()
    # cached per target size
    assert model.load_image_for_runtime(dict(item)) is reduced and model.load_image_for_runtime(filename) is full

@pytest.mark.parametrize('size', [
    (1080, 1440), (1440, 1080), (1080, 1920), (2340, 1080), (3024, 4032), (600, 800), (300, 1200), (200, 2000)
])
@pytest.mark.parametrize('max_tokens', [1024, 512, 256, 128])
def test_a_reduced_image_keeps_its_aspect_ratio(size, max_tokens):
    """ The reduction of a bounded image keeps its aspect ratio (each side a multiple of the patch), within its bound
        (above the minimum of the processor, 64 tokens, which wins over the ratio) """
    model  = _qwen()
    item   = {'type' : 'image', 'image' : np.zeros(size + (3, ), np.uint8), 'max_tokens' : max_tokens}
    target = model.image_target(item)
    if target is None: return

    assert all(side % 32 == 0 for side in target) and model.image_tokens(item) <= max_tokens
    assert abs((target[1] / target[0]) / (size[1] / size[0]) - 1) < 0.025

def test_fit_patches_bounds():
    from models.nlu.qwen3_5 import fit_patches

    assert fit_patches(768, 1024, max_patches = 12) == (3, 4)
    # a very elongated image : one row, within the bound
    rows, cols = fit_patches(100, 100_000, max_patches = 64)
    assert rows == 1 and cols <= 64
    rows, cols = fit_patches(100_000, 100, max_patches = 64)
    assert cols == 1 and rows <= 64


# --- the EXIF orientation ---------------------------------------------------------------

def _save_rotated(path):
    """ A photo stored sideways (8 x 6 pixels) with the EXIF tag of a quarter turn : upright, it is 6 x 8 """
    pixels = np.zeros((8, 6, 3), np.uint8)
    pixels[0, :] = 255          # the first stored row
    image  = Image.fromarray(pixels)
    exif   = image.getexif()
    exif[0x0112] = 6            # rotate by 90° clockwise to display
    image.save(path, exif = exif)
    return str(path)

def test_the_exif_orientation_is_applied(model, tmp_path):
    from models.nlu.multimodal import image_size

    filename = _save_rotated(tmp_path / 'photo.jpg')
    assert image_size(filename) == (6, 8)
    image = model.load_image_for_runtime(filename)
    assert image.shape == (6, 8, 3)
    # the first stored row is now the last column
    assert image[:, -1].mean() > 200 and image[:, 0].mean() < 50
    with Image.open(filename) as pil: assert image_size(pil) == (6, 8)
