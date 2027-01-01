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
    The files of the PWA : the icon and the theme of a deployment, the static files, and how they are sent.

    An `Asset` is a content to send with its digest (`etag`) and its compressed form : a client that has it already gets an
    empty 304 (`respond`). `StaticFiles` holds those of `static/` in memory, read again when a file changes.
"""

import os
import re
import gzip
import hashlib
import mimetypes

from html import escape

STATIC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), 'static'))
THEMES_DIR = os.path.join(STATIC_DIR, 'themes')
VENDOR_DIR = os.path.join(STATIC_DIR, 'vendor')

DEFAULT_ICON    = 'icon.svg'
DEFAULT_ACCENT  = '#E8663C'
# the app is dark by default : the browser chrome and the splash screen match its background
DEFAULT_THEME_COLOR = '#0F1316'

# the formats every platform takes as a home screen icon (iOS ignores a webp `apple-touch-icon`)
ICON_TYPES  = {'.png' : 'image/png', '.jpg' : 'image/jpeg', '.jpeg' : 'image/jpeg', '.svg' : 'image/svg+xml'}
JAVASCRIPT  = 'application/javascript'
# ES modules must be served as javascript and the fonts as fonts, whatever the local mime database says (an old one does
# not know `.woff2`)
STATIC_TYPES    = {'.js' : JAVASCRIPT, '.css' : 'text/css', '.html' : 'text/html', '.woff2' : 'font/woff2', ** ICON_TYPES}
# the types worth compressing (the fonts and the images are)
COMPRESSED_TYPES    = ('text/', JAVASCRIPT, 'application/manifest+json', 'image/svg+xml')
MIN_COMPRESSED      = 512

# kept by the client, asked again at each use (a 304 while it did not change)
REVALIDATED = {'Cache-Control' : 'no-cache', 'Vary' : 'Accept-Encoding'}
# never changing under its url, and private to the browser of an account
IMMUTABLE   = {'Cache-Control' : 'private, max-age=31536000, immutable', 'Vary' : 'Accept-Encoding'}

_THEME_RE   = re.compile(r'^[a-z0-9][a-z0-9-]*$')
_IMPORT_RE  = re.compile(r'^(?:import|export)\b[^;"]*?"(\.[^"]+)"', re.M)

class Asset:
    """ A `content` (bytes or text) of the type `media_type`, ready to be sent """
    def __init__(self, content, media_type):
        self.content    = content.encode('utf-8') if isinstance(content, str) else content
        self.media_type = media_type
        self.digest     = hashlib.sha256(self.content).hexdigest()[:16]
        self._gzip      = None

    @property
    def etag(self):
        # weak : the same for its compressed form
        return 'W/"{}"'.format(self.digest)

    @property
    def gzip(self):
        """ Its compressed form, made once (`None` : not worth it) """
        if self._gzip is None and self.media_type.startswith(COMPRESSED_TYPES) and len(self.content) >= MIN_COMPRESSED:
            self._gzip = gzip.compress(self.content, 9, mtime = 0)
        return self._gzip

class StaticFiles:
    """ The files of `static/`, by their path in it (`js/main.js`) """
    def __init__(self, root = STATIC_DIR):
        self.root   = root
        self._files = {}

    def get(self, path):
        """ The `Asset` of the file `path`, `None` when it is not a file of `static/` """
        full = os.path.normpath(os.path.join(self.root, path))
        if not full.startswith(self.root + os.sep) or not os.path.isfile(full): return None

        stat = os.stat(full)
        known, state = self._files.get(full, None), (stat.st_mtime_ns, stat.st_size)
        if known is None or known[0] != state:
            with open(full, 'rb') as file: content = file.read()
            media_type = STATIC_TYPES.get(os.path.splitext(full)[1].lower()) or mimetypes.guess_type(full)[0]
            known = self._files[full] = (state, Asset(content, media_type or 'application/octet-stream'))
        return known[1]

    def text(self, path):
        return self.get(path).content.decode('utf-8')

    def list(self, folder, ext):
        """ The paths of the files `ext` under `folder`, sorted """
        return sorted(
            os.path.relpath(os.path.join(root, name), self.root).replace(os.sep, '/')
            for root, _, files in os.walk(os.path.join(self.root, folder)) for name in files if name.endswith(ext)
        )

    def modules(self, entry):
        """ The module `entry` and those it imports, directly or not (never what it imports on demand) """
        found, waiting = [], [entry]
        while waiting:
            path = waiting.pop(0)
            if path in found: continue
            found.append(path)
            folder = os.path.dirname(path)
            waiting.extend(os.path.normpath(os.path.join(folder, name)).replace(os.sep, '/') for name in _IMPORT_RE.findall(self.text(path)))
        return found

def accepts_gzip(request):
    """ Whether the client of `request` takes a gzip answer """
    return any(
        part.split(';')[0].strip() == 'gzip' and 'q=0' not in part.replace(' ', '').split(';')[1 :]
        for part in request.headers.get('accept-encoding', '').lower().split(',')
    )

def respond(request, asset, headers = REVALIDATED):
    """ The answer sending `asset` : empty (304) when the client has it, compressed when it takes it """
    from fastapi import Response

    headers = {** headers, 'ETag' : asset.etag}
    known = [tag.strip() for tag in request.headers.get('if-none-match', '').split(',')]
    if asset.etag in known or '*' in known: return Response(status_code = 304, headers = headers)

    content = asset.gzip if accepts_gzip(request) else None
    if content is not None: headers['Content-Encoding'] = 'gzip'
    return Response(asset.content if content is None else content, media_type = asset.media_type, headers = headers)

def icon_asset(icon = None):
    """
        The icon of a deployment : `{file, path, url, type}`, `path` the route serving it (`/icon.<ext>`, public on
        the gateway) and `url` that route versioned by its content

        `icon` is the name of a file of `static/` (default : the generic one) or an absolute path : a png, a jpeg
        (square, at least 512 px : the home screen icon) or an svg. Raises a `ValueError` for a missing file or
        another format
    """
    icon = icon or DEFAULT_ICON
    file = icon if os.path.isabs(icon) else os.path.join(STATIC_DIR, icon)
    if not os.path.isfile(file):
        raise ValueError('The icon {} is not a file (a file of {} or an absolute path)'.format(icon, STATIC_DIR))

    ext = os.path.splitext(file)[1].lower()
    if ext not in ICON_TYPES:
        raise ValueError('The icon {} is not one of {}'.format(icon, ', '.join(sorted(ICON_TYPES))))

    path = '/icon' + ext
    return {'file' : file, 'path' : path, 'url' : '{}?v={}'.format(path, version_of(file)), 'type' : ICON_TYPES[ext]}

def theme_asset(theme = None):
    """
        The stylesheet of the theme `theme` (a file `static/themes/<theme>.css`) : `{file, path, url}`, `path` its
        route (public on the gateway : the login form uses it) and `url` that route versioned by its content.
        `None` without theme, a `ValueError` for an unknown one
    """
    if not theme: return None
    file = os.path.join(THEMES_DIR, '{}.css'.format(theme))
    if not _THEME_RE.match(theme) or not os.path.isfile(file):
        available = sorted(os.path.splitext(name)[0] for name in os.listdir(THEMES_DIR) if name.endswith('.css'))
        raise ValueError('Unknown theme {!r} (available : {})'.format(theme, ', '.join(available)))

    path = '/static/themes/{}.css'.format(theme)
    return {'file' : file, 'path' : path, 'url' : '{}?v={}'.format(path, version_of(file))}

def theme_link(theme):
    """ The `<link>` of a `theme_asset` (an empty string without theme) """
    return '<link rel="stylesheet" href="{}">'.format(escape(theme['url'])) if theme else ''

def version_of(file):
    """ The version of a served file : a digest of its content """
    with open(file, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]

def fill(page, ** values):
    """ Replace the `{key}` placeholders of `page` (html-escaped values) """
    for key, value in values.items():
        page = page.replace('{' + key + '}', escape(str(value)))
    return page

def slug(name):
    """ `name` as an identifier (e.g. the prefix of the keys of the app in the storage of the browser) """
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-') or 'app'
