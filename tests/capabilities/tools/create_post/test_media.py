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

""" The image of a post : the last one a person sent in the inner conversation (never a copy of the parent, nor a file
gone since), prepared before it is sent (upright, without its metadata, within the bytes of a platform). """

import io

import pytest

from PIL import Image

from models.nlu.conversations import InnerConversation
from capabilities.tools.create_post.media import ImageError, last_image, prepare_image


def _image(path, size = (64, 32), ** save_kwargs):
    Image.new('RGB', size, (200, 30, 30)).save(path, ** save_kwargs)
    return str(path)

def _inner():
    inner = InnerConversation(
        parent = 'dm', inner_id = 'create_post-1', opener = {'kind' : 'tool', 'tool' : 'create_post', 'arguments' : {}}
    )
    session, _ = inner.resolve_session(1000., new_session = True)
    return inner, session


def test_the_last_image_sent_in_the_inner_conversation(tmp_path):
    inner, session = _inner()
    assert last_image(inner) is None
    first, second = _image(tmp_path / 'a.png'), _image(tmp_path / 'b.png')
    session.add_message(text = 'one', image = [first], role = 'user', time = 1001.)
    session.add_message(text = 'two', image = [second], role = 'user', time = 1002.)
    session.add_message(text = 'nice', role = 'assistant', time = 1003.)
    assert last_image(inner) == second

def test_the_image_of_the_message_of_the_turn_counts_before_it_is_added(tmp_path):
    """ While the tools of a turn and what its agent sees are made, its message is not in its session yet : its images
        are the last ones sent (as items or paths) — once the message is added, the session alone is read """
    from types import SimpleNamespace

    inner, session = _inner()
    first, second = _image(tmp_path / 'a.png'), _image(tmp_path / 'b.png')
    session.add_message(text = 'one', image = [first], role = 'user', time = 1001.)
    pending = SimpleNamespace(message = None, scripted = False, kwargs = {'image' : [{'type' : 'image', 'image' : second}]})
    assert last_image(inner, pending) == second
    assert last_image(inner, SimpleNamespace(message = None, scripted = False, kwargs = {'image' : second})) == second
    assert last_image(inner, SimpleNamespace(message = None, scripted = False, kwargs = {})) == first
    assert last_image(inner, SimpleNamespace(message = object(), scripted = False, kwargs = {'image' : [second]})) == first
    assert last_image(inner, SimpleNamespace(message = None, scripted = False, kwargs = {'image' : [str(tmp_path / 'gone.png')]})) == first

def test_a_copy_of_the_parent_is_never_the_image(tmp_path):
    inner, session = _inner()
    parent = InnerConversation(parent = 'x', inner_id = 'y')
    source, _ = parent.resolve_session(900., new_session = True)
    message = source.add_message(text = 'look', image = [_image(tmp_path / 'a.png')], role = 'user', time = 901.)
    session.add_copies([message])
    assert last_image(inner) is None

def test_a_missing_file_is_skipped(tmp_path):
    inner, session = _inner()
    kept = _image(tmp_path / 'a.png')
    session.add_message(text = 'one', image = [kept], role = 'user', time = 1001.)
    session.add_message(text = 'two', image = [str(tmp_path / 'gone.png')], role = 'user', time = 1002.)
    assert last_image(inner) == kept

def test_an_image_is_turned_upright_and_loses_its_metadata(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6        # rotated 90° : shown upright as 32 x 64
    exif[0x010F] = 'Camera'
    path = _image(tmp_path / 'a.jpg', size = (64, 32), exif = exif)
    image = prepare_image(path, alt = 'a red square')
    assert (image.width, image.height) == (32, 64)
    assert image.alt == 'a red square' and image.mime_type == 'image/jpeg'
    with Image.open(io.BytesIO(image.data)) as reloaded:
        assert reloaded.size == (32, 64)
        assert not reloaded.getexif()

def test_an_image_fits_in_the_bytes_of_a_platform(tmp_path):
    noise = Image.effect_noise((800, 800), 100).convert('RGB')
    path  = str(tmp_path / 'noise.png')
    noise.save(path)
    image = prepare_image(path, max_bytes = 30000, max_side = 600)
    assert len(image.data) <= 30000 and max(image.width, image.height) <= 600

def test_a_transparent_image_gets_a_background(tmp_path):
    path = str(tmp_path / 'a.png')
    Image.new('RGBA', (10, 10), (0, 0, 0, 0)).save(path)
    with Image.open(io.BytesIO(prepare_image(path).data)) as reloaded:
        assert reloaded.mode == 'RGB' and reloaded.getpixel((5, 5))[0] > 240

def test_an_unreadable_image(tmp_path):
    path = tmp_path / 'a.png'
    path.write_bytes(b'not an image')
    with pytest.raises(ImageError):
        prepare_image(str(path))
