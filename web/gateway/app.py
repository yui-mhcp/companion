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

""" The application of a gateway : its policy (who reaches what), its routes, the state of the machine of the bot. """

import asyncio
import logging
import contextlib
import urllib.parse

from ..assets import icon_asset, theme_asset
from ..router import create_router
from ..security import security_headers
from ..sync import AccountsSync
from .accounts import add_account_routes
from .invitations import add_invitation_routes
from .machine import DEFAULT_BOOT_TIMEOUT, BotMachine
from .pages import auth_page
from .session import add_session_routes
from .state import DEFAULT_COOKIE_MAX_AGE, GatewayState, Refused, username_of

logger = logging.getLogger(__name__)

# who may wake the machine up (`create_gateway(wake = …)`)
WAKE_ALL    = 'all'
WAKE_ADMINS = 'admins'
WAKE_POLICIES   = (WAKE_ALL, WAKE_ADMINS)

# the routes the authentication lets through (the login, an invitation, or a route doing its own check). The icon and
# the theme of the deployment are public too (see `create_gateway`)
PUBLIC_PATHS    = (
    '/login', '/logout', '/auth/verify', '/invite', '/invite/check', '/static/auth.js', '/static/invite.js'
)
# where iOS looks for the home screen icon when the page declares none (e.g. the login form)
APPLE_TOUCH_ICONS   = ('/apple-touch-icon.png', '/apple-touch-icon-precomposed.png')
# the methods that never change anything : every other one must come from this origin
SAFE_METHODS    = ('GET', 'HEAD', 'OPTIONS')
# the answers never kept by a cache (the browser, the service worker)
PRIVATE_PREFIXES    = ('/accounts', '/admin', '/invite', '/status', '/wake', '/login', '/logout', '/auth')

def create_gateway(users,
                   *,
                   cookie_secret,
                   bot_url,

                   name = 'Assistant',
                   icon = None,
                   accent   = None,
                   theme    = None,
                   avatar   = None,
                   lang = None,
                   mac  = None,
                   broadcast    = '255.255.255.255',
                   wake = WAKE_ALL,

                   store    = None,
                   accounts_secret  = None,

                   boot_timeout = DEFAULT_BOOT_TIMEOUT,
                   cookie_max_age   = DEFAULT_COOKIE_MAX_AGE,
                   cookie_secure    = True
                  ):
    """
        Build the gateway `FastAPI` app.

        Arguments :
            - users     : the registry (`web.users.load_users`), or a `UsersFile` (read again when its file changes)
            - cookie_secret : the key of the cookies (rotating it logs every client out)
            - bot_url   : the base url of the bot, as reachable from here (e.g. `http://192.168.1.50:8001`)
            - name / icon / accent  : the assistant (its icon a file of `web/static/` or an absolute path, its color
                                      `#rrggbb`, see `create_router`)
            - theme     : a theme of `web/static/themes/` (`None` : the base one alone)
            - avatar    : the folder of the 3D avatar (`web/avatar.py`, `None` : none), behind the login
            - lang      : the language of the interface, its forms included (`web/locales/`, `None` : English)
            - mac / broadcast / boot_timeout    : the Wake-on-LAN of the bot machine (see `BotMachine`), `/wake`
                                                  answers 503 without MAC address
            - wake      : who may wake it : `all` (every account) or `admins` (the accounts with `is_admin`)
            - store     : the `UsersStore` of the users file (`None` : the accounts are read only, no invitation)
            - accounts_secret   : the secret shared with the bot (`None` : the accounts are not pushed to it)
            - cookie_max_age    : the lifetime of a session, in seconds
            - cookie_secure : the `Secure` flag (and the `__Host-` prefix) of the cookies (off only to test over plain
                              http)
    """
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

    if wake not in WAKE_POLICIES: raise ValueError('`wake` is one of {}, got {!r}'.format(WAKE_POLICIES, wake))

    # both read (and checked) once : a new icon or theme takes a restart
    icon_infos  = icon_asset(icon)
    theme_infos = theme_asset(theme)

    state = GatewayState(
        users, store = store, lang = lang, cookie_secret = cookie_secret, cookie_max_age = cookie_max_age, cookie_secure = cookie_secure
    )
    sync    = state.sync = AccountsSync(bot_url, accounts_secret, state.get_users)
    machine = BotMachine(bot_url, mac = mac, broadcast = broadcast, boot_timeout = boot_timeout)
    page    = auth_page(name, accent, icon = icon_infos, theme = theme_infos, locale = state.locale)

    # the icon is public : the browsers fetch the home screen icon without the cookie (iOS for its
    # `apple-touch-icon`) and fall back to a generic one on a 401. The login form shows it, with the stylesheet of the
    # theme. Only these files : the rest of `/static` stays gated
    public_paths    = PUBLIC_PATHS + (icon_infos['path'], ) + APPLE_TOUCH_ICONS
    if theme_infos is not None: public_paths += (theme_infos['path'], )

    def may_wake(request):
        return wake == WAKE_ALL or state.is_admin(username_of(request))

    @contextlib.asynccontextmanager
    async def lifespan(app):
        task = asyncio.ensure_future(sync.run()) if sync.enabled else None
        try:
            yield
        finally:
            if task is not None: task.cancel()

    app = FastAPI(title = '{} gateway'.format(name), docs_url = None, redoc_url = None, openapi_url = None, lifespan = lifespan)

    @app.middleware('http')
    async def guard(request, call_next):
        """ Every request : a change comes from this origin, everything but the public routes needs a session (the
            reverse proxy gates what it forwards to the bot, the PWA is served from here and a direct LAN access must
            not bypass the login either), every answer carries the policy of the gateway """
        path = request.url.path
        if request.method not in SAFE_METHODS and not same_origin(request):
            logger.warning('Refused a {} {} from another origin ({})'.format(request.method, path, request.headers.get('origin')))
            response = JSONResponse({'error' : 'forbidden_origin'}, status_code = 403)
        elif path in public_paths:
            response = await call_next(request)
        else:
            username = state.session_user(request)
            if username is None:
                # a navigation goes to the login form, an API call gets a status the client acts on
                if request.method == 'GET' and 'text/html' in request.headers.get('accept', ''):
                    response = RedirectResponse('/login', status_code = 303)
                else:
                    response = JSONResponse({'error' : 'unauthenticated'}, status_code = 401)
            else:
                request.state.username = username
                response = await call_next(request)
        return secure(request, response)

    @app.exception_handler(Refused)
    async def refused(request, error):
        content = {'error' : error.code}
        if error.detail: content['detail'] = state.locale.tell(error.detail)
        return JSONResponse(content, status_code = error.status)

    add_session_routes(app, state, page)
    add_invitation_routes(app, state, page)
    add_account_routes(app, state, name)

    @app.get('/status')
    async def status(request : Request):
        """ The state of the bot machine (see `BotMachine`), `can_wake` (whether the user may wake it up) and `is_admin`
            (whether it manages the accounts) """
        result = await machine.status()
        # the bot just came up : its copy of the accounts is checked at once
        if result['state'] == 'ready' and sync.enabled and sync.state['state'] != 'ok': sync.schedule()
        return {** result, 'can_wake' : may_wake(request), 'is_admin' : state.is_admin(username_of(request))}

    @app.post('/wake')
    async def wake_up(request : Request):
        """ Send the Wake-on-LAN magic packet, unless the bot is already up (403 : the user may not) """
        if not may_wake(request): raise Refused('forbidden', 403)
        result = await machine.wake(username_of(request))
        if result is None: return JSONResponse({'error' : 'no MAC address configured'}, status_code = 503)
        return result

    @app.get('/apple-touch-icon.png')
    @app.get('/apple-touch-icon-precomposed.png')
    async def apple_touch_icon():
        """ The icon of the deployment, where iOS looks for it by default """
        return FileResponse(
            icon_infos['file'], media_type = icon_infos['type'], headers = {'Cache-Control' : 'no-cache'}
        )

    app.include_router(create_router(name = name, icon = icon, accent = accent, theme = theme, lang = lang, avatar = avatar))
    app.state.sync = sync
    return app

def same_origin(request):
    """ Whether a request comes from a page of this origin : its `Origin` (the host of the request), else its
        `Sec-Fetch-Site` — a request with neither is refused """
    site = request.headers.get('sec-fetch-site', None)
    if site is not None and site != 'same-origin': return False
    origin = request.headers.get('origin', None)
    if origin is None: return site == 'same-origin'
    host = urllib.parse.urlsplit(origin).netloc if origin != 'null' else None
    return bool(host) and host == request.headers.get('host', None)

def secure(request, response):
    """ The headers of the policy of the gateway on `response` (and `no-store` on what is private) """
    for header, value in security_headers(request.headers.get('host', '')).items(): response.headers[header] = value
    if request.url.path.startswith(PRIVATE_PREFIXES): response.headers['Cache-Control'] = 'no-store'
    return response
