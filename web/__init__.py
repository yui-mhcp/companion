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
    Standalone PWA front-end for a bot on the `WebPlatform` (see `bots.platforms.web.protocol`).

    This package is deliberately self-contained : it ships a single-screen web app (one
    `index.html` + a handful of static assets, vanilla ES modules, no build step) and exposes it
    as a plain `fastapi.APIRouter`. It also ships `gateway.py`, the always-on front door that
    serves this router, authenticates the clients and wakes the GPU machine up (see its own
    docstring), and `local.py`, which serves it from the bot itself on a single machine.

    The front-end is generic : the name of the assistant, its icon, its accent, its theme and the
    prefix of the local storage keys come from the deployment (`create_router`), so that every bot
    (Kiki, Totoro) serves the same files, and renaming a bot never breaks an installed PWA. So does
    its language (`lang`, English by default) : its texts are those of `locales/<lang>.json` (see
    `i18n.py`), filled in the pages at startup and given to the scripts by `/locale.js`.

    The icon is a file of `static/` or any file of the machine (an absolute path, e.g. in
    `/etc/bots/<name>/`) : it stays out of the repository. A theme is a stylesheet of
    `static/themes/`, loaded after the base one : it redefines its tokens and adds its decorations.
    Both are served under a url versioned by their content (`?v=<hash>`), read once at startup.

    The router serves everything itself (no `StaticFiles` mount) :
        - ``GET /``                     the app shell (index.html, with the name and the icon)
        - ``GET /config.js``            the per-deployment config (`window.APP_CONFIG`)
        - ``GET /locale.js``            the texts of its language (`window.APP_LOCALE`)
        - ``GET /sw.js``                the service worker, served at the root so its scope is ``/``
        - ``GET /manifest.webmanifest`` the PWA manifest ("Add to Home Screen"), generated
        - ``GET /icon.<ext>``           the icon of the deployment (wherever its file lives)
        - ``GET /static/{path}``        css / js / themes / fonts, path-traversal guarded

    Where it runs : the router is mounted on the **gateway**, not on the bot. The bot machine is
    powered off most of the time, so the app shell has to be served by something that is always
    up ; everything the router serves is static, which makes the split free. The bot is left with
    its API only (``/events``, ``/health``), and the two halves are stitched back together by
    the reverse proxy under a single origin.

    Security posture : nothing served here is a secret. Authentication is the gateway's job (a
    login form and a signed cookie), and the token the bot expects is injected as an
    ``X-Token`` header by the reverse proxy — it never reaches the browser.

    TLS : `getUserMedia` (mic + camera), `crypto.subtle` (the ids of the uploads) and the service
    worker require a secure context. This is provided by the reverse proxy in front of the
    gateway — nothing to configure here.

    Dependencies : the standard library and `fastapi` only, never `bots` (the front-end knows the
    version of the protocol it speaks itself : `PROTOCOL_VERSION` of `static/js/protocol.js`).
"""

import os
import re
import json
import hashlib

from .i18n import Locale

STATIC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), 'static'))
THEMES_DIR = os.path.join(STATIC_DIR, 'themes')

DEFAULT_ICON    = 'icon.svg'
DEFAULT_ACCENT  = '#E8663C'
# the app is dark by default : the browser chrome and the splash screen match its background
DEFAULT_THEME_COLOR = '#0F1316'
DEFAULT_BACKGROUND  = '#0F1316'

# the formats every platform takes as a home screen icon (iOS ignores a webp `apple-touch-icon`)
ICON_TYPES  = {'.png' : 'image/png', '.jpg' : 'image/jpeg', '.jpeg' : 'image/jpeg', '.svg' : 'image/svg+xml'}

_COLOR_RE   = re.compile(r'^#[0-9a-fA-F]{3}([0-9a-fA-F]{3})?$')
_THEME_RE   = re.compile(r'^[a-z0-9][a-z0-9-]*$')
_STATIC_TYPES   = {'.js' : 'application/javascript', '.woff2' : 'font/woff2'}

def create_router(*,
                  name  = 'Assistant',
                  icon  = None,
                  accent    = None,
                  theme = None,
                  description   = None,
                  theme_color   = DEFAULT_THEME_COLOR,
                  lang  = None,
                  local = False
                 ):
    """
        Build the PWA `APIRouter`.

        Arguments :
            - name  : the assistant name, shown by the page and the manifest
            - icon  : its icon, a file of `static/` or an absolute path (see `icon_asset`, default : a generic one)
            - accent    : the color of the assistant (`#rgb` / `#rrggbb`), the accent of the page
            - theme : a theme of `static/themes/` (see `theme_asset`), `None` : the base one alone
            - description   : the description of the manifest
            - theme_color   : the color of the browser chrome
            - lang  : the language of the interface (`web/locales/`, default : English)
            - local : whether the bot serves the page itself, to the only user of its machine (`web/local.py`) : no
              login, no room, no power-off
    """
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

    router = APIRouter(include_in_schema = False)

    icon    = icon_asset(icon)
    theme   = theme_asset(theme)
    icon_url, icon_type = icon['url'], icon['type']
    locale  = Locale(lang)

    accent = accent or DEFAULT_ACCENT
    for color in (accent, theme_color):
        # injected in a stylesheet / a meta : only a plain color goes through
        if not _COLOR_RE.match(color):
            raise ValueError('Invalid color : {!r} (expected #rgb or #rrggbb)'.format(color))

    # `config.js` is generated so the deployment specifics stay out of the static files. It
    # carries no secret : the bot token is added by the reverse proxy, server-side
    config_js = 'window.APP_CONFIG = {};\n'.format(json.dumps({
        'name'      : name,
        'icon'      : icon_url,
        # the prefix of the `localStorage` keys : the bots live on distinct origins anyway, the
        # prefix only keeps the keys readable
        'storage_prefix'    : _slug(name),
        'local'     : bool(local)
    }, ensure_ascii = False))
    locale_js = 'window.APP_LOCALE = {};\n'.format(json.dumps(
        {'lang' : locale.lang, 'texts' : locale.texts}, ensure_ascii = False, separators = (',', ':')
    ))

    manifest = {
        'name'      : name,
        'short_name'    : name,
        'description'   : description or locale.t('app.description', agent = name),
        'lang'      : locale.lang,
        'start_url' : '/',
        'scope'     : '/',
        'display'   : 'standalone',
        'orientation'   : 'portrait',
        'background_color'  : DEFAULT_BACKGROUND,
        'theme_color'   : theme_color,
        'icons'     : [
            {'src' : icon_url, 'sizes' : size, 'type' : icon_type, 'purpose' : 'any'}
            for size in (('any', ) if icon_type == 'image/svg+xml' else ('192x192', '512x512'))
        ]
    }

    with open(os.path.join(STATIC_DIR, 'index.html'), 'r', encoding = 'utf-8') as file:
        index_html = _fill(
            locale.fill(file.read(), agent = name, value = 100).replace('{theme}', theme_link(theme)),
            lang = locale.lang, name = name, icon = icon_url, accent = accent, theme_color = theme_color
        )

    def script(content):
        # asked again at each load (a new deployment), but kept by the service worker : the app needs both offline
        return Response(content, media_type = 'application/javascript', headers = {'Cache-Control' : 'no-cache'})

    @router.get('/', response_class = HTMLResponse)
    async def index():
        return HTMLResponse(index_html)

    @router.get('/config.js')
    async def config():
        return script(config_js)

    @router.get('/locale.js')
    async def texts():
        return script(locale_js)

    @router.get('/sw.js')
    async def service_worker():
        # served from the root so the worker can control the whole origin (scope ``/``)
        return FileResponse(
            os.path.join(STATIC_DIR, 'sw.js'),
            media_type = 'application/javascript',
            headers = {'Service-Worker-Allowed' : '/', 'Cache-Control' : 'no-store'},
        )

    @router.get('/manifest.webmanifest')
    async def manifest_file():
        return JSONResponse(manifest, media_type = 'application/manifest+json')

    @router.get(icon['path'])
    async def icon_file():
        # its url is versioned, but a client may ask it without the version : revalidated (etag) at each use
        return FileResponse(icon['file'], media_type = icon_type, headers = {'Cache-Control' : 'no-cache'})

    @router.get('/static/{path:path}')
    async def static_files(path : str):
        # path-traversal guard : the resolved file must stay inside STATIC_DIR
        full = os.path.normpath(os.path.join(STATIC_DIR, path))
        if not full.startswith(STATIC_DIR + os.sep) or not os.path.isfile(full):
            raise HTTPException(status_code = 404)
        # ES modules must be served as javascript and the fonts as fonts, whatever the local mime
        # database says (an old one does not know `.woff2`)
        return FileResponse(full, media_type = _STATIC_TYPES.get(os.path.splitext(full)[1], None))

    return router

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
    return {'file' : file, 'path' : path, 'url' : '{}?v={}'.format(path, _version(file)), 'type' : ICON_TYPES[ext]}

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
    return {'file' : file, 'path' : path, 'url' : '{}?v={}'.format(path, _version(file))}

def theme_link(theme):
    """ The `<link>` of a `theme_asset` (an empty string without theme) """
    from html import escape

    return '<link rel="stylesheet" href="{}">'.format(escape(theme['url'])) if theme else ''

def _version(file):
    """ The version of a served file : a digest of its content """
    with open(file, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]

def _fill(page, ** values):
    """ Replace the `{key}` placeholders of `page` (html-escaped values) """
    from html import escape

    for key, value in values.items():
        page = page.replace('{' + key + '}', escape(str(value)))
    return page

def _slug(name):
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-') or 'app'
