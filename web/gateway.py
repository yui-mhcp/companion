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
    Always-on front door for a bot on the `WebPlatform`.

    The bot runs on a GPU machine that is powered off most of the time, so everything that must
    answer *even then* is hosted here (typically a raspberry pi on the same LAN) :

        - the PWA itself (the `web` router : app shell, service worker, manifest, static assets) ;
        - the authentication : a login form and a signed, `HttpOnly` session cookie ;
        - the accounts : the only writer of the users file. Its admins create guest accounts from the app (an
          invitation link, the person choosing its own password), give a new link (which revokes the previous
          password) or delete an account ; the bot receives a copy of the accounts without passwords nor tokens
          (`web.sync`, pushed by the gateway : only the gateway knows where the bot is) ;
        - ``POST /wake``, which sends the Wake-on-LAN magic packet to the GPU machine (to every account, or
          to the admins only : `wake`) ;
        - ``GET /status``, which tells the client whether the bot is `off` / `booting` / `ready`, whether its user
          may wake it (`can_wake`) and whether it is an admin of the accounts (`is_admin`).

    This app is **never in the data path** : ``/events`` (the WebSocket, which carries the
    inputs, the audio included) and ``/files/*`` (the images of the thread) are proxied straight
    to the bot by the reverse proxy sitting in front, which only asks `GET /auth/verify` whether a
    request may go through. Nothing heavy therefore transits through this process. The magic
    packet, on the other hand, is a layer-2 broadcast : it cannot be routed through a VPN, hence
    the need for a machine on the bot's own LAN.

    Expected reverse-proxy setup (Caddy, on the same machine) :

        handle /auth/* {
            respond 404                             # forward_auth calls the gateway directly
        }
        @bot path /events /files/*
        handle @bot {
            @foreign {                              # a WebSocket opened by another page
                path /events
                not header Origin https://<the domain>
            }
            route {
                request_header -X-Token             # never the client's own
                forward_auth 127.0.0.1:<gateway port> {
                    uri /auth/verify
                    copy_headers X-Token            # injected on the request sent to the bot
                }
                respond @foreign 403
                reverse_proxy <bot>
            }
        }
        handle {
            reverse_proxy 127.0.0.1:<gateway port> {  # the PWA, /login, /invite, /accounts, /status, /wake
                header_up X-Forwarded-For {client_ip}
            }
        }

    Only `/events` and `/files/*` reach the bot : its route `/internal/accounts` (the accounts pushed by this gateway)
    must never be routed. `/auth/verify` must not be routed publicly either : it answers with the token of the bot,
    which therefore never reaches the browser.

    Security :
        - the only client-side secrets are cookies, `HttpOnly` (out of reach of any script), `__Host-` (never set nor
          overwritten by a sibling domain, e.g. the gateway of another bot), bound to the password of their account
          (changing it, or removing the account, revokes them) and signed with a key derived from `COOKIE_SECRET`
          (rotating it revokes every cookie) ;
        - every request changing something (`POST`, `PUT`, `DELETE`) must come from a page of this origin (its
          `Origin`, else `Sec-Fetch-Site`) : the sibling domains are the same « site », `SameSite` alone lets them in ;
        - every page is served with a strict policy (`web/security.py` : no inline script, no frame) ;
        - an action on the accounts asks the password of the admin again, at most every `ELEVATION_TTL` seconds (the
          elevation cookie) : a stolen session or an injected script never creates an access of its own ;
        - an invitation code is shown once to its admin, in the fragment of its link, valid `INVITE_TTL` seconds and
          used once (only its digest is stored) ;
        - the logins are limited per client (`LoginAttempts`) and slowed down per account (`AccountThrottle`), the
          hashes computed `MAX_HASHING` at a time.

    The login rate limit counts the clients by their address : behind another proxy (e.g. a VPS
    terminating TLS), declare it in Caddy's `trusted_proxies`, so that `{client_ip}` is the real
    client, and keep `FORWARDED_ALLOW_IPS` to the local Caddy (`127.0.0.1`, the default).

    Standard library + `fastapi` / `uvicorn` only, like the whole `web` package (never `bots`, `utils` nor
    `models`) : the installation on the pi stays minimal.
"""

import os
import sys
import json
import time
import hmac
import socket
import asyncio
import logging
import contextlib
import urllib.error
import urllib.parse
import urllib.request

from . import DEFAULT_ACCENT, STATIC_DIR, _fill, _slug, create_router, icon_asset, theme_asset, theme_link
from .auth import (
    TOKEN_HEADER, AccountThrottle, LoginAttempts, derive_key, generate_invite, generate_token, hash_password,
    invite_digest, make_cookie, password_fingerprint, password_problem, read_cookie, verify_login, verify_password
)
from .i18n import Locale, Problem
from .security import security_headers
from .sync import AccountsSync
from .users import (
    DEFAULT_USERS_FILE, INVITE_TTL, MAX_ACCOUNTS, MAX_INVITES, UsersFile, UsersStore, account_problem, clean_name,
    load_users, new_account
)

logger = logging.getLogger(__name__)

SESSION_COOKIE      = 'session'
ELEVATION_COOKIE    = 'elevation'
DEFAULT_PORT    = 8080

DEFAULT_COOKIE_MAX_AGE  = 365 * 24 * 3600
# how long a proof of the password of an admin opens the actions on the accounts
ELEVATION_TTL   = 600
# how long `/status` keeps reporting `booting` after a magic packet, before giving up on it
DEFAULT_BOOT_TIMEOUT    = 300
# who may wake the machine up (`create_gateway(wake = …)`)
WAKE_ALL    = 'all'
WAKE_ADMINS = 'admins'
WAKE_POLICIES   = (WAKE_ALL, WAKE_ADMINS)
# the bot is one LAN hop away : a health check that does not answer in a second is down
PROBE_TIMEOUT   = 1.5
MAX_PROBE   = 64 * 1024
# the hashes computed at once (16 MB each on a pi)
MAX_HASHING = 2
# the largest json body of a form
MAX_BODY    = 8 * 1024
MAX_CODE_LENGTH = 128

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

# the forms, their texts filled in the language of the deployment (`Locale.fill`)
LOGIN_FORM  = '''<form method="post" action="/login">
        <label for="username">{t:login.username}</label>
        <input id="username" name="username" type="text" autocomplete="username"
               autocapitalize="none" autocorrect="off" required autofocus>

        <label for="password">{t:login.password}</label>
        <input id="password" name="password" type="password" autocomplete="current-password" required>

        <button type="submit">{t:login.submit}</button>
      </form>'''
# `{texts}` : those `invite.js` shows
INVITE_FORM = '''<p class="error" id="invite-error" role="alert" hidden></p>
      <form id="invite-form" data-texts="{texts}" hidden>
        <label for="invite-username">{t:invite.username}</label>
        <input id="invite-username" name="username" type="text" autocomplete="username" readonly>

        <label for="invite-password">{t:invite.password}</label>
        <input id="invite-password" name="password" type="password" autocomplete="new-password" minlength="12" required>

        <label for="invite-confirm">{t:invite.confirm}</label>
        <input id="invite-confirm" name="confirm" type="password" autocomplete="new-password" minlength="12" required>

        <button type="submit" id="invite-submit">{t:invite.submit}</button>
      </form>
      <script src="/static/invite.js"></script>'''

class BotMachine:
    """
        The GPU machine of the bot, as the power button of the client sees it : `ready` (its `/health` answers),
        `booting` (a magic packet was sent less than `boot_timeout` seconds ago) or `off`

        Arguments :
            - bot_url   : the base url of the bot, as reachable from the gateway
            - mac / broadcast   : the MAC address of the machine (`None` : it is never woken up) and the LAN
                                  broadcast address of its magic packet
            - boot_timeout  : how long a wake-up is given before the machine is reported `off` again
    """
    def __init__(self, bot_url, *, mac = None, broadcast = '255.255.255.255', boot_timeout = DEFAULT_BOOT_TIMEOUT):
        self.bot_url    = bot_url.rstrip('/')
        self.mac    = mac
        self.broadcast  = broadcast
        self.boot_timeout   = boot_timeout
        # the only state of the gateway : what tells a booting machine from one that is off
        self.wake_time  = None

    async def status(self):
        """ `{state, bot, elapsed?}` : `bot` the `/health` of the bot when it is `ready` """
        health = await self.probe()
        if health is not None:
            self.wake_time = None
            return {'state' : 'ready', 'bot' : health}

        elapsed = None if self.wake_time is None else time.time() - self.wake_time
        if elapsed is not None and elapsed > self.boot_timeout:
            logger.warning('The bot did not answer {}s after the magic packet'.format(self.boot_timeout))
            self.wake_time, elapsed = None, None
        return {'state' : 'booting' if elapsed is not None else 'off', 'bot' : None, 'elapsed' : elapsed}

    async def wake(self, username = None):
        """ Send the magic packet unless the bot is up : the new status, `None` without MAC address """
        health = await self.probe()
        if health is not None:
            self.wake_time = None
            return {'state' : 'ready', 'bot' : health}
        if not self.mac: return None

        send_magic_packet(self.mac, self.broadcast)
        self.wake_time = time.time()
        logger.info('Magic packet sent to {} (broadcast {}) by `{}`'.format(self.mac, self.broadcast, username))
        return {'state' : 'booting', 'elapsed' : 0}

    async def probe(self):
        """ The `/health` of the bot, `None` when it does not answer """
        return await asyncio.get_running_loop().run_in_executor(None, _get_json, self.bot_url + '/health')

class Refused(Exception):
    """ A change of the accounts refused : its `code` (the client knows it), its `status` and its `detail` (a
        `Problem`, told in the language of the interface) """
    def __init__(self, code, status = 400, detail = None):
        super().__init__(str(detail or code))
        self.code   = code
        self.status = status
        self.detail = detail

def cookie_name(kind, secure = True):
    """ The name of a cookie : `__Host-` (bound to the host, `Secure`, path `/`) unless it is served over plain http """
    return '__Host-{}'.format(kind) if secure else kind

def create_gateway(users,
                   *,
                   cookie_secret,
                   bot_url,

                   name = 'Assistant',
                   icon = None,
                   accent   = None,
                   theme    = None,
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
    from fastapi import FastAPI, Form, Request, Response
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

    if wake not in WAKE_POLICIES: raise ValueError('`wake` is one of {}, got {!r}'.format(WAKE_POLICIES, wake))
    get_users = users.get if isinstance(users, UsersFile) else (lambda: users)

    session_key     = derive_key(cookie_secret, 'session')
    elevation_key   = derive_key(cookie_secret, 'elevation')
    fingerprint_key = derive_key(cookie_secret, 'fingerprint')
    session_cookie  = cookie_name(SESSION_COOKIE, cookie_secure)
    elevation_cookie    = cookie_name(ELEVATION_COOKIE, cookie_secure)

    # both read (and checked) once : a new icon or theme takes a restart
    icon_infos  = icon_asset(icon)
    theme_infos = theme_asset(theme)
    locale      = Locale(lang)

    machine  = BotMachine(bot_url, mac = mac, broadcast = broadcast, boot_timeout = boot_timeout)
    sync     = AccountsSync(bot_url, accounts_secret, get_users)
    attempts = LoginAttempts()
    throttle = AccountThrottle()
    page     = _auth_page(name, accent, icon = icon_infos, theme = theme_infos, locale = locale)
    login_content   = locale.fill(LOGIN_FORM)
    invite_content  = locale.fill(INVITE_FORM).replace('{texts}', _escape(json.dumps(locale.get('invite'), ensure_ascii = False)))
    hashing  = asyncio.Semaphore(MAX_HASHING)

    # the icon is public : the browsers fetch the home screen icon without the cookie (iOS for its
    # `apple-touch-icon`) and fall back to a generic one on a 401. The login form shows it, with the stylesheet of the
    # theme. Only these files : the rest of `/static` stays gated
    public_paths    = PUBLIC_PATHS + (icon_infos['path'], ) + APPLE_TOUCH_ICONS
    if theme_infos is not None: public_paths += (theme_infos['path'], )

    def fingerprint(infos):
        return password_fingerprint(fingerprint_key, infos)

    def cookie_user(request, cookie, key):
        """ The username of a valid cookie `cookie` : its account still exists, with the password it was issued for """
        content = read_cookie(key, request.cookies.get(cookie, None))
        if content is None: return None
        username, proof = content
        infos = get_users().get(username, None)
        if infos is None or not infos.get('password', None) or not hmac.compare_digest(proof, fingerprint(infos)):
            return None
        return username

    def session_user(request):
        return cookie_user(request, session_cookie, session_key)

    def is_admin(username):
        return bool((get_users().get(username, None) or {}).get('is_admin', False))

    def may_wake(request):
        return wake == WAKE_ALL or is_admin(getattr(request.state, 'username', None))

    def set_cookie(response, cookie, value, max_age, samesite = 'lax'):
        response.set_cookie(
            cookie, value, max_age = max_age, path = '/', secure = cookie_secure, httponly = True, samesite = samesite
        )

    def client_of(request):
        return request.client.host if request.client else '?'

    async def hash_in_executor(fn, * args):
        """ A (deliberately expensive) hash off the event loop, `MAX_HASHING` at a time """
        async with hashing:
            return await asyncio.get_running_loop().run_in_executor(None, fn, * args)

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
        if request.method not in SAFE_METHODS and not _same_origin(request):
            logger.warning('Refused a {} {} from another origin ({})'.format(request.method, path, request.headers.get('origin')))
            response = JSONResponse({'error' : 'forbidden_origin'}, status_code = 403)
        elif path in public_paths:
            response = await call_next(request)
        else:
            username = session_user(request)
            if username is None:
                # a navigation goes to the login form, an API call gets a status the client acts on
                if request.method == 'GET' and 'text/html' in request.headers.get('accept', ''):
                    response = RedirectResponse('/login', status_code = 303)
                else:
                    response = JSONResponse({'error' : 'unauthenticated'}, status_code = 401)
            else:
                request.state.username = username
                response = await call_next(request)
        return _secure(request, response)

    async def json_body(request):
        """ The json object of a request (a `Refused` for anything else : another type, too large, malformed) """
        if request.headers.get('content-type', '').split(';')[0].strip() != 'application/json':
            raise Refused('invalid_request', 415)
        body = b''
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY: raise Refused('invalid_request', 413)
        try:
            data = json.loads(body.decode('utf-8'))
        except ValueError:
            raise Refused('invalid_request') from None
        if not isinstance(data, dict): raise Refused('invalid_request')
        return data

    def refused(error):
        content = {'error' : error.code}
        if error.detail: content['detail'] = locale.tell(error.detail)
        return JSONResponse(content, status_code = error.status)

    """ Authentication """

    @app.get('/login', response_class = HTMLResponse)
    async def login_form(request : Request):
        if session_user(request) is not None: return RedirectResponse('/', status_code = 303)
        return HTMLResponse(page('login.subtitle', login_content))

    @app.post('/login')
    async def login(request : Request, username : str = Form(...), password : str = Form(...)):
        client = client_of(request)
        if attempts.is_limited(client) or throttle.wait(username) > 0:
            logger.warning('Too many login attempts from {} (account `{}`)'.format(client, username))
            return HTMLResponse(page('login.subtitle', login_content, 'login.too_many_attempts'), status_code = 429)

        infos = await hash_in_executor(verify_login, get_users(), username, password)
        if infos is None:
            attempts.failed(client)
            throttle.failed(username)
            logger.info('Failed login for `{}` from {}'.format(username, client))
            return HTMLResponse(page('login.subtitle', login_content, 'login.invalid'), status_code = 401)

        throttle.succeeded(username)
        logger.info('User `{}` logged in from {}'.format(username, client))
        response = RedirectResponse('/', status_code = 303)
        set_cookie(response, session_cookie, make_cookie(session_key, username, cookie_max_age, fingerprint(infos)), cookie_max_age)
        return response

    @app.post('/logout')
    async def logout():
        response = RedirectResponse('/login', status_code = 303)
        for cookie in (session_cookie, elevation_cookie):
            response.delete_cookie(cookie, path = '/', secure = cookie_secure, httponly = True)
        return response

    @app.get('/auth/verify')
    async def verify(request : Request):
        """ The `forward_auth` target of the reverse proxy : 204 with the `X-Token` header to copy onto the request
            forwarded to the bot, or 401 """
        username = session_user(request)
        if username is None: return JSONResponse({'error' : 'unauthenticated'}, status_code = 401)
        return Response(status_code = 204, headers = {TOKEN_HEADER : get_users()[username]['token']})

    """ Invitations """

    def find_invite(code):
        """ `(username, infos, expired)` of the invitation `code`, `None` when it is no invitation """
        if not isinstance(code, str) or not 0 < len(code) <= MAX_CODE_LENGTH: return None
        digest, found = invite_digest(code), None
        for username, infos in get_users().items():
            invite = infos.get('invite', None)
            # every pending invitation is compared, in constant time
            if invite and hmac.compare_digest(str(invite.get('hash', '')), digest): found = (username, infos)
        if found is None: return None
        return found + (found[1]['invite']['expires'] <= time.time(), )

    def checked_invite(request, code):
        """ The invitation `code` of a client : `(username, infos)`, else a `Refused` (counted as a failure) """
        client = client_of(request)
        if attempts.is_limited(client): raise Refused('too_many_attempts', 429)
        found = find_invite(code)
        if found is None or found[2]:
            attempts.failed(client)
            logger.info('Refused an invitation from {} ({})'.format(client, 'expired' if found else 'unknown'))
            raise Refused('expired_invite' if found else 'invalid_invite', 410 if found else 404)
        return found[:2]

    @app.get('/invite', response_class = HTMLResponse)
    async def invite_form():
        """ The page of an invitation : its code is in the fragment of the link, read by the page (`invite.js`) """
        return HTMLResponse(page('invite.subtitle', invite_content))

    @app.post('/invite/check')
    async def invite_check(request : Request):
        """ Whose invitation a code is : `{username, name}` """
        try:
            username, infos = checked_invite(request, (await json_body(request)).get('code', None))
        except Refused as e:
            return refused(e)
        return {'username' : username, 'name' : infos.get('name', username)}

    @app.post('/invite')
    async def invite_accept(request : Request):
        """ Choose the password of an invitation : the account is activated, its person logged in """
        if store is None: return refused(Refused('unavailable', 503))
        try:
            data = await json_body(request)
            code, password = data.get('code', None), data.get('password', None)
            username, infos = checked_invite(request, code)
            problem = password_problem(password, username, infos.get('name', None))
            if problem: raise Refused('weak_password', 400, problem)
        except Refused as e:
            return refused(e)

        stored = await hash_in_executor(hash_password, password)
        client = client_of(request)

        def accept(users, retired):
            # read again under the lock : the invitation may have been used or replaced meanwhile
            infos = users.get(username, None)
            invite = (infos or {}).get('invite', None)
            if not invite or not hmac.compare_digest(str(invite.get('hash', '')), invite_digest(code)) or invite['expires'] <= time.time():
                raise Refused('invalid_invite', 404)
            infos.pop('invite')
            infos['password']   = stored
            infos['activated']  = {'at' : int(time.time()), 'ip' : client}
            return infos

        try:
            infos = await asyncio.get_running_loop().run_in_executor(None, store.update, accept)
        except Refused as e:
            return refused(e)
        logger.info('Invitation of `{}` accepted from {}'.format(username, client))

        response = JSONResponse({'ok' : True})
        set_cookie(response, session_cookie, make_cookie(session_key, username, cookie_max_age, fingerprint(infos)), cookie_max_age)
        return response

    """ The accounts (the admins) """

    def admin_request(request, *, elevated = False):
        """ The username of the admin of `request` (a `Refused` for another one, or without a recent proof of its
            password when `elevated`) """
        username = getattr(request.state, 'username', None)
        if not is_admin(username): raise Refused('forbidden', 403)
        if elevated and cookie_user(request, elevation_cookie, elevation_key) != username:
            raise Refused('elevation_required', 403)
        if store is None: raise Refused('unavailable', 503)
        return username

    async def change(fn):
        """ Run `fn(users, retired)` under the lock of the users file, then push the accounts to the bot """
        result = await asyncio.get_running_loop().run_in_executor(None, store.update, fn)
        sync.schedule(force = True)
        return result

    def guest_of(users, username, admin):
        """ The infos of the guest account `username` : never an admin, never the account of the admin itself """
        infos = users.get(username, None)
        if infos is None: raise Refused('unknown_account', 404)
        if infos.get('is_admin', False) or username == admin:
            raise Refused('forbidden', 403, Problem('problems.guests_only'))
        return infos

    def invite_of(infos, admin):
        """ A new invitation of `infos` : its code (shown once) """
        code, digest = generate_invite()
        infos['invite'] = {'hash' : digest, 'expires' : int(time.time()) + INVITE_TTL, 'by' : admin}
        return code

    @app.post('/admin/elevate')
    async def elevate(request : Request):
        """ A proof of the password of the admin : the actions on the accounts are open for `ELEVATION_TTL` seconds """
        client = client_of(request)
        try:
            username = admin_request(request)
            password = (await json_body(request)).get('password', None)
            if attempts.is_limited(client) or throttle.wait(username) > 0: raise Refused('too_many_attempts', 429)
        except Refused as e:
            return refused(e)

        infos = get_users().get(username, None) or {}
        if not isinstance(password, str) or not await hash_in_executor(verify_password, infos.get('password', ''), password):
            attempts.failed(client)
            throttle.failed(username)
            logger.warning('Failed elevation of `{}` from {}'.format(username, client))
            return refused(Refused('wrong_password', 403))

        throttle.succeeded(username)
        logger.info('Elevation of `{}` from {}'.format(username, client))
        response = JSONResponse({'until' : int(time.time()) + ELEVATION_TTL})
        set_cookie(
            response, elevation_cookie, make_cookie(elevation_key, username, ELEVATION_TTL, fingerprint(infos)),
            ELEVATION_TTL, samesite = 'strict'
        )
        return response

    @app.get('/accounts')
    async def accounts(request : Request):
        """ The accounts, as their admins see them (never a password, a token nor an invitation code) """
        try:
            admin = admin_request(request)
        except Refused as e:
            return refused(e)

        refusals, names, now = sync.state.get('refused', {}), set(sync.state.get('names', ())), time.time()
        listed = []
        for username, infos in get_users().items():
            invite = infos.get('invite', None)
            status = 'invited' if invite and invite['expires'] > now else 'expired' if invite else (
                'active' if infos.get('password', None) else 'inactive'
            )
            listed.append({
                'username'  : username,
                'user_id'   : infos['user_id'],
                'name'      : infos.get('name', username),
                'is_admin'  : bool(infos.get('is_admin', False)),
                'me'        : username == admin,
                'status'    : status,
                'expires'   : invite['expires'] if invite else None,
                'activated' : infos.get('activated', None),
                'created'   : infos.get('created', None),
                'person'    : infos.get('person', None),
                'refused'   : refusals.get(str(infos['user_id']), None),
                'name_skipped'  : str(infos['user_id']) in names
            })
        listed.sort(key = lambda account: (not account['is_admin'], account['name'].lower()))
        return {
            'accounts'  : listed,
            'sync'      : {'state' : sync.state['state'], 'at' : sync.state.get('at', None)},
            'elevated'  : cookie_user(request, elevation_cookie, elevation_key) == admin,
            'limits'    : {'accounts' : MAX_ACCOUNTS, 'invites' : MAX_INVITES, 'invite_ttl' : INVITE_TTL}
        }

    @app.post('/accounts')
    async def create_account(request : Request):
        """ A new guest account `{user_id, name, person?}` and its invitation : `{username, code, expires}` """
        try:
            admin = admin_request(request, elevated = True)
            data = await json_body(request)
        except Refused as e:
            return refused(e)
        user_id, person = data.get('user_id', None), data.get('person', None) or None
        display = clean_name(data.get('name', None)) or data.get('name', None)

        def create(users, retired):
            problem = account_problem(user_id, display, users, retired, person = person, reserved = (name, ))
            if problem: raise Refused('invalid_account', 400, problem)
            # a person already reached by an account of the app is never given another one (the bot checks it too)
            if person and any(str(infos['user_id']) == person for infos in users.values()):
                raise Refused('invalid_account', 400, Problem('problems.person_has_account'))
            now = time.time()
            if len(users) >= MAX_ACCOUNTS:
                raise Refused('too_many_accounts', 409, Problem('problems.too_many_accounts', max = MAX_ACCOUNTS))
            if sum(1 for infos in users.values() if (infos.get('invite') or {}).get('expires', 0) > now) >= MAX_INVITES:
                raise Refused('too_many_invites', 409, Problem('problems.too_many_invites', max = MAX_INVITES))
            users[user_id] = new_account(user_id, display, token = generate_token(), by = admin, person = person)
            return invite_of(users[user_id], admin), users[user_id]['invite']['expires']

        try:
            code, expires = await change(create)
        except Refused as e:
            return refused(e)
        logger.info('Account `{}` created by `{}`{}'.format(user_id, admin, ' for the person `{}`'.format(person) if person else ''))
        return {'username' : user_id, 'code' : code, 'expires' : expires}

    @app.post('/accounts/{username}/invite')
    async def renew_account(username : str, request : Request):
        """ A new invitation for a guest : its password, its sessions and its token are revoked at once """
        try:
            admin = admin_request(request, elevated = True)
        except Refused as e:
            return refused(e)

        def renew(users, retired):
            infos = guest_of(users, username, admin)
            for key in ('password', 'activated'): infos.pop(key, None)
            infos['token'] = generate_token()
            return invite_of(infos, admin), infos['invite']['expires']

        try:
            code, expires = await change(renew)
        except Refused as e:
            return refused(e)
        logger.info('New invitation of `{}` by `{}` (its access revoked)'.format(username, admin))
        return {'username' : username, 'code' : code, 'expires' : expires}

    @app.delete('/accounts/{username}')
    async def delete_account(username : str, request : Request):
        """ Delete a guest account : its id is retired (never given to another account) """
        try:
            admin = admin_request(request, elevated = True)
        except Refused as e:
            return refused(e)

        def delete(users, retired):
            infos = guest_of(users, username, admin)
            del users[username]
            if not any(other['user_id'] == infos['user_id'] for other in users.values()):
                retired.append(infos['user_id'])

        try:
            await change(delete)
        except Refused as e:
            return refused(e)
        logger.info('Account `{}` deleted by `{}`'.format(username, admin))
        return {'username' : username}

    """ Bot machine """

    @app.get('/status')
    async def status(request : Request):
        """ The state of the bot machine (see `BotMachine`), `can_wake` (whether the user may wake it up) and `is_admin`
            (whether it manages the accounts) """
        result = await machine.status()
        # the bot just came up : its copy of the accounts is checked at once
        if result['state'] == 'ready' and sync.enabled and sync.state['state'] != 'ok': sync.schedule()
        username = getattr(request.state, 'username', None)
        return {** result, 'can_wake' : may_wake(request), 'is_admin' : is_admin(username)}

    @app.post('/wake')
    async def wake_up(request : Request):
        """ Send the Wake-on-LAN magic packet, unless the bot is already up (403 : the user may not) """
        if not may_wake(request): return JSONResponse({'error' : 'forbidden'}, status_code = 403)
        result = await machine.wake(getattr(request.state, 'username', None))
        if result is None: return JSONResponse({'error' : 'no MAC address configured'}, status_code = 503)
        return result

    """ Home screen icon """

    @app.get('/apple-touch-icon.png')
    @app.get('/apple-touch-icon-precomposed.png')
    async def apple_touch_icon():
        """ The icon of the deployment, where iOS looks for it by default """
        return FileResponse(
            icon_infos['file'], media_type = icon_infos['type'], headers = {'Cache-Control' : 'no-cache'}
        )

    app.include_router(create_router(name = name, icon = icon, accent = accent, theme = theme, lang = lang))
    app.state.sync = sync
    return app

def main(name, *, icon = None, accent = None, lang = None, wake = WAKE_ALL, argv = None):
    """
        The command line of a gateway (see the `{name}_gateway.py` entry points), `wake` the default of `WAKE` :
            - `--new-user <username> [--name N] [--admin] [--person P] [--invite] [--reuse]` adds an account to
              `USERS_FILE` : its password asked here, or an invitation link printed (`--invite`, a guest only). An
              admin may load the voice and power the machine off. `--person` : the person of the bot it is created for
              (mapped once by the bot). `--reuse` : the id of a deleted account (its rooms and its memory come back) ;
            - `--set-password <username>` changes the password of an existing account (its token is kept : nothing to
              change on the bot side) ;
            - `--delete-user <username>` deletes an account (its id retired) ;
            - otherwise, run the gateway of the bot `name`, configured by the environment :
              `USERS_FILE`, `COOKIE_SECRET`, `BOT_URL`, `BOT_MAC`, `BROADCAST`, `WAKE` (`all` by default,
              `admins`), `NAME` / `ICON` / `ACCENT` (override `name` / `icon` / `accent`, `ICON` a file of
              `web/static/` or an absolute path), `THEME` (a theme of `web/static/themes/`), `APP_LANG` (overrides
              `lang`, the language of the interface : `web/locales/`, English by default), `ACCOUNTS_SECRET` (the
              secret shared with the bot : the accounts are pushed to it), `COOKIE_SECURE`, `HOST`, `PORT`,
              `FORWARDED_ALLOW_IPS`. `PUBLIC_URL` (e.g. `https://companion.example.org`) completes the links the command
              line prints
    """
    import argparse

    parser = argparse.ArgumentParser(description = 'The gateway of {}'.format(name))
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--new-user', metavar = 'USERNAME')
    action.add_argument('--set-password', metavar = 'USERNAME')
    action.add_argument('--delete-user', metavar = 'USERNAME')
    parser.add_argument('--name', default = None)
    parser.add_argument('--admin', action = 'store_true')
    parser.add_argument('--person', default = None)
    parser.add_argument('--invite', action = 'store_true')
    parser.add_argument('--reuse', action = 'store_true')
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.new_user:
        return add_user(
            args.new_user, display = args.name, is_admin = args.admin, person = args.person, invite = args.invite,
            reuse = args.reuse, reserved = (os.environ.get('NAME') or name, )
        )
    elif args.set_password:
        return set_password(args.set_password)
    elif args.delete_user:
        return delete_user(args.delete_user)

    import uvicorn

    _setup_logging()

    secret = os.environ.get('COOKIE_SECRET', None)
    if not secret:
        raise ValueError('You should provide the cookie signing key as `COOKIE_SECRET` variable !')

    bot_url = os.environ.get('BOT_URL', None)
    if not bot_url:
        raise ValueError('You should provide the bot url as `BOT_URL` variable !')

    accounts_secret = os.environ.get('ACCOUNTS_SECRET') or None
    if not accounts_secret:
        logger.warning('No `ACCOUNTS_SECRET` : the accounts are not pushed to the bot')

    users_file = UsersFile(os.environ.get('USERS_FILE', None))
    app = create_gateway(
        users_file,

        name    = os.environ.get('NAME') or name,
        icon    = os.environ.get('ICON') or icon,
        accent  = os.environ.get('ACCENT') or accent,
        theme   = os.environ.get('THEME') or None,
        # never `LANG`, the locale of the system
        lang    = os.environ.get('APP_LANG') or lang,
        bot_url = bot_url.rstrip('/'),
        cookie_secret   = secret,

        mac = os.environ.get('BOT_MAC', None),
        broadcast   = os.environ.get('BROADCAST', '255.255.255.255'),
        wake    = os.environ.get('WAKE') or wake,

        store   = UsersStore(users_file.filename),
        accounts_secret = accounts_secret,

        # only relevant to test over plain http : the PWA needs a secure context anyway
        cookie_secure   = os.environ.get('COOKIE_SECURE', '1') not in ('0', 'false', 'False')
    )

    uvicorn.run(
        app,
        # `or` (not `.get`'s default) so that a present-but-empty env var falls back to the
        # default instead of reaching uvicorn as '' (an empty host crashes in `create_server`)
        host    = os.environ.get('HOST') or '0.0.0.0',
        port    = int(os.environ.get('PORT') or DEFAULT_PORT),
        # the reverse proxy is the only client : trust the forwarded client address so that the
        # login rate limit counts real clients instead of the proxy itself
        proxy_headers   = True,
        forwarded_allow_ips = os.environ.get('FORWARDED_ALLOW_IPS', '127.0.0.1')
    )

def add_user(username, *, display = None, is_admin = False, person = None, invite = False, reuse = False,
             reserved = (), filename = None):
    """
        Add the account `username` to the users file (`filename`, default : `USERS_FILE`) : its password asked twice,
        or an invitation (`invite`, a guest only) whose link is printed. Its name is `display` (default : the username
        capitalized). The running gateway takes it at once, and pushes it to the bot
    """
    if invite and is_admin: raise ValueError('An admin account is created with its password, never by an invitation')
    display = clean_name(display or username.capitalize()) or display
    password = None if invite else hash_password(_ask_password(username, display))
    store = UsersStore(filename)

    def add(users, retired):
        problem = account_problem(
            username, display, users, retired, person = person, reserved = reserved, guest = False, reuse = reuse
        )
        if problem: raise ValueError(problem)
        users[username] = new_account(username, display, token = generate_token(), by = 'cli', person = person,
                                      is_admin = is_admin, password = password)
        if not invite: return None
        code, digest = generate_invite()
        users[username]['invite'] = {'hash' : digest, 'expires' : int(time.time()) + INVITE_TTL, 'by' : 'cli'}
        return code

    if reuse and username in store.retired():
        print('`{}` was the id of a deleted account : this account takes its rooms and its memory back'.format(username))
    code = store.update(add)
    print('Account `{}` added to {}{}'.format(username, store.filename, ' (admin)' if is_admin else ''))
    if code:
        url = (os.environ.get('PUBLIC_URL') or '').rstrip('/')
        print('Its invitation (valid {} h, used once) : {}/invite#{}'.format(INVITE_TTL // 3600, url, code))

def set_password(username, filename = None):
    """
        Change the password of the existing account `username` in the users file (`filename`, default : `USERS_FILE`).
        Only its hash changes : its token (what the bot knows the account by) and the other accounts are kept as they
        are. Every session cookie of the account is revoked (it is bound to the password). A gateway reading the file
        through a `UsersFile` sees the change at once, an older one at its next restart.
    """
    store = UsersStore(filename)
    users = load_users(store.filename)
    if username not in users:
        raise ValueError('No account `{}` in {} (see `--new-user`)'.format(username, store.filename))
    stored = hash_password(_ask_password(username, users[username].get('name', None)))

    def change(users, retired):
        if username not in users: raise ValueError('No account `{}` in {}'.format(username, store.filename))
        users[username]['password'] = stored
        users[username].pop('invite', None)

    store.update(change)
    print('Password of `{}` changed in {}'.format(username, store.filename))

def delete_user(username, filename = None):
    """ Delete the account `username` of the users file (`filename`, default : `USERS_FILE`) : its id is retired """
    store = UsersStore(filename)

    def delete(users, retired):
        infos = users.pop(username, None)
        if infos is None: raise ValueError('No account `{}` in {}'.format(username, store.filename))
        if not users: raise ValueError('The last account of {} is never deleted'.format(store.filename))
        if not any(other['user_id'] == infos['user_id'] for other in users.values()): retired.append(infos['user_id'])

    store.update(delete)
    print('Account `{}` deleted from {}'.format(username, store.filename))

def _ask_password(username, display = None):
    """ Ask the password of `username` twice, without echoing it """
    import getpass

    password = getpass.getpass('Password for `{}` : '.format(username))
    if password != getpass.getpass('Confirm : '):
        raise ValueError('The passwords do not match !')
    problem = password_problem(password, username, display)
    if problem: raise ValueError(problem)
    return password

def send_magic_packet(mac, broadcast = '255.255.255.255', ports = (7, 9)):
    """
        Send a Wake-on-LAN magic packet : six `0xff` bytes followed by the target MAC repeated
        sixteen times, broadcast on the LAN (ports 7 and 9 are both commonly listened to)
    """
    address = mac.replace(':', '').replace('-', '').replace('.', '')
    if len(address) != 12:
        raise ValueError('Invalid MAC address : {}'.format(mac))

    packet = b'\xff' * 6 + bytes.fromhex(address) * 16

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        for port in ports: sock.sendto(packet, (broadcast, port))


""" Helpers """

def _same_origin(request):
    """ Whether a request comes from a page of this origin : its `Origin` (the host of the request), else its
        `Sec-Fetch-Site` — a request with neither is refused """
    site = request.headers.get('sec-fetch-site', None)
    if site is not None and site != 'same-origin': return False
    origin = request.headers.get('origin', None)
    if origin is None: return site == 'same-origin'
    host = urllib.parse.urlsplit(origin).netloc if origin != 'null' else None
    return bool(host) and host == request.headers.get('host', None)

def _secure(request, response):
    """ The headers of the policy of the gateway on `response` (and `no-store` on what is private) """
    for header, value in security_headers(request.headers.get('host', '')).items(): response.headers[header] = value
    if request.url.path.startswith(PRIVATE_PREFIXES): response.headers['Cache-Control'] = 'no-store'
    return response

def _setup_logging(level = logging.INFO):
    """ Show the messages of the `web` package (logins, wake-ups, reloads of the users file) in the logs of the
        service, formatted like the lines of uvicorn, which only configures its own loggers """
    package = logging.getLogger(__name__.rpartition('.')[0])
    if not package.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(levelname)s:     %(message)s'))
        package.addHandler(handler)
    package.setLevel(level)
    # the handler above is the only one : never printed twice if the root logger gets one
    package.propagate = False

def _get_json(url, timeout = PROBE_TIMEOUT):
    try:
        with urllib.request.urlopen(url, timeout = timeout) as response:
            return json.loads(response.read(MAX_PROBE).decode('utf-8'))
    except (urllib.error.URLError, OSError, ValueError):
        # unreachable (powered off), refusing the connection (booting) or answering garbage
        return None

def _auth_page(name, accent = None, *, icon = None, theme = None, locale = None):
    """ `page(subtitle, content, error = None)` : a form of `name` (the login, an invitation), served before the
        session, its `error` shown as an alert (announced by the screen readers as soon as the page shows it).
        `subtitle` and `error` are keys of `locale`, the texts of the deployment, `icon` / `theme` its `icon_asset` /
        `theme_asset` """
    icon    = icon or icon_asset()
    locale  = locale or Locale()
    with open(os.path.join(STATIC_DIR, 'login.html'), 'r', encoding = 'utf-8') as file:
        # the storage prefix of the preferences of the app (its theme) : the one of its `config.js`
        template = _fill(
            file.read().replace('{theme}', theme_link(theme)),
            lang = locale.lang, storage_prefix = _slug(name), name = name, accent = accent or DEFAULT_ACCENT, icon = icon['url']
        )

    def render(subtitle, content, error = None):
        alert = '<p class="error" role="alert">{}</p>'.format(_escape(locale.t(error))) if error else ''
        return template.replace('{subtitle}', _escape(locale.t(subtitle))).replace('{error}', alert).replace('{content}', content)
    return render

def _escape(text):
    from html import escape
    return escape(text)
