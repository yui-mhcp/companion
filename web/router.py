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

""" The routes of the PWA (see the docstring of the package) : the page of a deployment, its scripts, its static files. """

import os
import re
import json
import hashlib

from .assets import (
    DEFAULT_ACCENT, DEFAULT_THEME_COLOR, IMMUTABLE, JAVASCRIPT, REVALIDATED, Asset, StaticFiles, accepts_gzip, fill, icon_asset,
    respond, slug, theme_asset, theme_link
)
from .avatar import PREFIX as AVATAR_PREFIX, TYPES as AVATAR_TYPES, load_avatar
from .i18n import Locale

ENTRY   = 'js/main.js'

_COLOR_RE   = re.compile(r'^#[0-9a-fA-F]{3}([0-9a-fA-F]{3})?$')

def create_router(*,
                  name  = 'Assistant',
                  icon  = None,
                  accent    = None,
                  theme = None,
                  description   = None,
                  theme_color   = DEFAULT_THEME_COLOR,
                  lang  = None,
                  avatar    = None,
                  local = False
                 ):
    """
        Build the PWA `APIRouter`.

        Arguments :
            - name  : the assistant name, shown by the page and the manifest
            - icon  : its icon, a file of `static/` or an absolute path (see `icon_asset`, default : the one of its avatar,
              else a generic one)
            - accent    : the color of the assistant (`#rgb` / `#rrggbb`), the accent of the page
            - theme : a theme of `static/themes/` (see `theme_asset`), `None` : the base one alone
            - description   : the description of the manifest
            - theme_color   : the color of the browser chrome
            - lang  : the language of the interface (`web/locales/`, default : English)
            - avatar    : the folder of its 3D avatar (see `web/avatar.py`, `None` : no avatar)
            - local : whether the bot serves the page itself, to the only user of its machine (`web/local.py`) : no
              login, no room, no power-off
    """
    from fastapi import APIRouter, HTTPException, Request, Response
    from fastapi.responses import FileResponse

    router = APIRouter(include_in_schema = False)
    static = StaticFiles()

    locale  = Locale(lang)
    avatar  = load_avatar(avatar, locale.lang) or {'config' : None, 'files' : {}, 'icon' : None}
    icon    = icon_asset(icon or avatar['icon'])
    theme   = theme_asset(theme)

    accent = accent or DEFAULT_ACCENT
    for color in (accent, theme_color):
        # injected in a stylesheet / a meta : only a plain color goes through
        if not _COLOR_RE.match(color):
            raise ValueError('Invalid color : {!r} (expected #rgb or #rrggbb)'.format(color))

    # what is generated from the deployment, read once at startup
    pages   = {
        '/'     : Asset(_index(
            static, locale, theme, name = name, icon = icon['url'], accent = accent, theme_color = theme_color
        ), 'text/html'),
        # the deployment specifics stay out of the static files. No secret : the bot token is added by the reverse proxy,
        # server-side
        '/config.js'    : _script('APP_CONFIG', {
            'name'      : name,
            'icon'      : icon['url'],
            # the prefix of the `localStorage` keys : the bots live on distinct origins anyway, the
            # prefix only keeps the keys readable
            'storage_prefix'    : slug(name),
            'local'     : bool(local),
            'avatar'    : avatar['config']
        }),
        '/locale.js'    : _script('APP_LOCALE', {'lang' : locale.lang, 'texts' : locale.texts}),
        '/manifest.webmanifest' : Asset(json.dumps(_manifest(
            name, icon, theme_color, locale, description or locale.t('app.description', agent = name)
        ), ensure_ascii = False), 'application/manifest+json')
    }

    def add_page(path, asset):
        @router.get(path)
        async def page(request : Request):
            return respond(request, asset)

    for path, asset in pages.items(): add_page(path, asset)

    @router.get('/sw.js')
    async def service_worker():
        # served from the root so the worker can control the whole origin (scope ``/``)
        return Response(
            _service_worker(static, pages, theme, with_avatar = avatar['config'] is not None), media_type = JAVASCRIPT,
            headers = {'Service-Worker-Allowed' : '/', 'Cache-Control' : 'no-store'}
        )

    @router.get(icon['path'])
    async def icon_file():
        # its url is versioned, but a client may ask it without the version : never kept without asking again
        return FileResponse(icon['file'], media_type = icon['type'], headers = {'Cache-Control' : 'no-cache'})

    @router.get(AVATAR_PREFIX + '{path:path}')
    async def avatar_file(path : str, request : Request):
        # only the files the avatar names, under their current url
        file = avatar['files'].get(AVATAR_PREFIX + path, None)
        if file is None: raise HTTPException(status_code = 404)
        headers = dict(IMMUTABLE)
        media_type = AVATAR_TYPES[os.path.splitext(file)[1].lower()]
        if os.path.isfile(file + '.gz') and accepts_gzip(request):
            file, headers['Content-Encoding'] = file + '.gz', 'gzip'
        return FileResponse(file, media_type = media_type, headers = headers)

    @router.get('/static/{path:path}')
    async def static_file(path : str, request : Request):
        asset = static.get(path)
        if asset is None: raise HTTPException(status_code = 404)
        # the libraries hold their version in their name
        is_library = path.startswith('vendor/') and path.endswith('.js')
        return respond(request, asset, IMMUTABLE if is_library else REVALIDATED)

    return router

def _index(static, locale, theme, ** values):
    """ The page of the app : its texts, its deployment, and the modules it needs, asked at once (they are otherwise found
        one import after the other) """
    preload = '\n    '.join(
        '<link rel="modulepreload" href="/static/{}">'.format(path) for path in static.modules(ENTRY)
    )
    page = locale.fill(static.text('index.html'), agent = values['name'], value = 100)
    page = page.replace('{theme}', theme_link(theme)).replace('{modules}', preload)
    return fill(page, lang = locale.lang, ** values)

def _script(variable, value):
    """ The script giving `value` to the page as `window.<variable>` """
    return Asset('window.{} = {};\n'.format(variable, json.dumps(value, ensure_ascii = False, separators = (',', ':'))), JAVASCRIPT)

def _manifest(name, icon, theme_color, locale, description):
    sizes = ('any', ) if icon['type'] == 'image/svg+xml' else ('192x192', '512x512')
    return {
        'name'      : name,
        'short_name'    : name,
        'description'   : description,
        'lang'      : locale.lang,
        'start_url' : '/',
        'scope'     : '/',
        'display'   : 'standalone',
        'orientation'   : 'portrait',
        'background_color'  : DEFAULT_THEME_COLOR,
        'theme_color'   : theme_color,
        'icons'     : [{'src' : icon['url'], 'sizes' : size, 'type' : icon['type'], 'purpose' : 'any'} for size in sizes]
    }

def _service_worker(static, pages, theme, with_avatar):
    """ The service worker, told the files the app needs offline (`self.APP_SHELL`) and their version : another content is
        another version, hence another cache """
    paths = ['theme-init.js', 'recorder-worklet.js', * static.list('css', '.css'), * static.list('fonts', '.woff2'), * (
        path for path in static.list('js', '.js') if with_avatar or not path.startswith('js/avatar/')
    )]
    files = {** pages, ** {'/static/' + path : static.get(path) for path in paths}}
    if theme: files[theme['url']] = static.get(theme['path'][len('/static/') :])

    digest = hashlib.sha256(''.join(path + asset.digest for path, asset in files.items()).encode()).hexdigest()[:12]
    shell  = json.dumps({'version' : digest, 'files' : list(files)}, indent = 2)
    return 'self.APP_SHELL = {};\n\n{}'.format(shell, static.text('sw.js'))
