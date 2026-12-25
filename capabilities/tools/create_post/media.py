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
    The **images** of a post : the last image sent in its inner conversation (`last_image` : by a person, never a copy
    of the parent — the message of the turn included before it is added), and its preparation before it is sent (`prepare_image`) — turned upright (its EXIF orientation),
    its metadata removed (re-encoded : nothing of the file is kept but its pixels), within `MAX_SIDE` pixels and the
    bytes a platform takes.
"""

import io
import os

from .targets import PostImage

# the longest side of a published image, in pixels
MAX_SIDE    = 2000
# the qualities tried, in order, before the image is reduced further
QUALITIES   = (90, 82, 74, 66)

class ImageError(Exception):
    """ An image that cannot be prepared (unreadable, or too large even reduced) """

def last_image(inner, turn = None):
    """ The path of the last image a person sent in the inner conversation `inner` (all its sessions, never the copies
        of the messages of its parent, nor a file gone since), `None` : none. `turn` : the turn being played in it (its
        message, not added yet while its tools and what the agent sees are made, is the last one sent) """
    for path in reversed(_pending_images(turn)):
        if os.path.isfile(path): return path
    for session in inner.iter_sessions():
        for message in reversed(session.messages):
            if message.role != 'user' or message.copied_from is not None or not isinstance(message.content, list):
                continue
            for item in reversed(message.content):
                if not isinstance(item, dict) or item.get('type', None) != 'image': continue
                path = item.get('image', None)
                if isinstance(path, str) and os.path.isfile(path): return path
    return None

def _pending_images(turn):
    """ The paths of the images of the message of `turn` when it is not in its session yet (`[]` : none) """
    if turn is None or getattr(turn, 'message', None) is not None or getattr(turn, 'scripted', False): return []
    images = (getattr(turn, 'kwargs', None) or {}).get('image', None)
    if images is None: return []
    if not isinstance(images, (list, tuple)): images = [images]
    paths = [item.get('image', None) if isinstance(item, dict) else item for item in images]
    return [path for path in paths if isinstance(path, str)]

def prepare_image(path, *, alt = '', max_bytes = None, max_side = MAX_SIDE):
    """
        The image `path` ready to be sent (a `PostImage`, JPEG) : upright, without metadata, within `max_side` pixels and
        `max_bytes` bytes (`None` : unbounded), lowered in quality then in size until it fits — an `ImageError` when it
        cannot be read, or never fits
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            image.load()
    except (OSError, UnidentifiedImageError) as e:
        raise ImageError('the image {} cannot be read : {}'.format(os.path.basename(path), e)) from None

    if image.mode in ('RGBA', 'LA', 'P'):
        image = image.convert('RGBA')
        background = Image.new('RGB', image.size, (255, 255, 255))
        background.paste(image, mask = image.getchannel('A'))
        image = background
    elif image.mode != 'RGB':
        image = image.convert('RGB')

    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.LANCZOS)

    while True:
        for quality in QUALITIES:
            buffer = io.BytesIO()
            image.save(buffer, format = 'JPEG', quality = quality, optimize = True)
            data = buffer.getvalue()
            if max_bytes is None or len(data) <= max_bytes:
                return PostImage(data, 'image/jpeg', alt = alt or '', width = image.width, height = image.height)
        if min(image.size) <= 64:
            raise ImageError('the image {} does not fit in {} bytes'.format(os.path.basename(path), max_bytes))
        image = image.resize((max(1, int(image.width * 0.8)), max(1, int(image.height * 0.8))), Image.LANCZOS)
