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
    What the routes of a gateway share (`GatewayState`) : its accounts, its cookies, the limits of its logins, and the reading
    of a request. A route refuses one by raising a `Refused`.
"""

import hmac
import json
import asyncio

from ..auth import (
    AccountThrottle, LoginAttempts, derive_key, make_cookie, password_fingerprint, read_cookie
)
from ..i18n import Locale
from ..users import UsersFile

SESSION_COOKIE      = 'session'
ELEVATION_COOKIE    = 'elevation'

DEFAULT_COOKIE_MAX_AGE  = 365 * 24 * 3600
# how long a proof of the password of an admin opens the actions on the accounts
ELEVATION_TTL   = 600
# the hashes computed at once (16 MB each on a pi)
MAX_HASHING = 2
# the largest json body of a form
MAX_BODY    = 8 * 1024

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

class GatewayState:
    """
        Arguments :
            - users : the registry (`web.users.load_users`), or a `UsersFile`
            - store : the `UsersStore` of the accounts, `None` : they are read only
            - lang / cookie_secret / cookie_max_age / cookie_secure : see `create_gateway`
    """
    def __init__(self, users, *, cookie_secret, store = None, lang = None, cookie_max_age = DEFAULT_COOKIE_MAX_AGE, cookie_secure = True):
        self.get_users  = users.get if isinstance(users, UsersFile) else (lambda: users)
        self.store      = store
        # the `AccountsSync` pushing the accounts to the bot, set by `create_gateway` (it reads `get_users`)
        self.sync       = None
        self.locale     = Locale(lang)
        self.attempts   = LoginAttempts()
        self.throttle   = AccountThrottle()

        self.cookie_max_age = cookie_max_age
        self.cookie_secure  = cookie_secure
        self.session_cookie     = cookie_name(SESSION_COOKIE, cookie_secure)
        self.elevation_cookie   = cookie_name(ELEVATION_COOKIE, cookie_secure)
        self._keys  = {
            self.session_cookie     : derive_key(cookie_secret, 'session'),
            self.elevation_cookie   : derive_key(cookie_secret, 'elevation')
        }
        self._fingerprint_key   = derive_key(cookie_secret, 'fingerprint')
        self._hashing   = asyncio.Semaphore(MAX_HASHING)

    def account(self, username):
        """ The infos of the account `username`, an empty dict when there is none """
        return self.get_users().get(username, None) or {}

    def is_admin(self, username):
        return bool(self.account(username).get('is_admin', False))

    def cookie_user(self, request, cookie):
        """ The username of a valid cookie `cookie` : its account still exists, with the password it was issued for """
        content = read_cookie(self._keys[cookie], request.cookies.get(cookie, None))
        if content is None: return None
        username, proof = content
        infos = self.account(username)
        if not infos.get('password', None) or not hmac.compare_digest(proof, self._fingerprint(infos)): return None
        return username

    def session_user(self, request):
        return self.cookie_user(request, self.session_cookie)

    def open_session(self, response, username, infos):
        """ Log `username` (its `infos`) in with the cookie of `response` """
        self._set_cookie(response, self.session_cookie, username, infos, self.cookie_max_age, 'lax')

    def elevate(self, response, username, infos):
        """ Open the actions on the accounts to the admin `username`, for `ELEVATION_TTL` seconds """
        self._set_cookie(response, self.elevation_cookie, username, infos, ELEVATION_TTL, 'strict')

    def close_session(self, response):
        for cookie in self._keys: response.delete_cookie(cookie, path = '/', secure = self.cookie_secure, httponly = True)

    def _set_cookie(self, response, cookie, username, infos, max_age, samesite):
        value = make_cookie(self._keys[cookie], username, max_age, self._fingerprint(infos))
        response.set_cookie(
            cookie, value, max_age = max_age, path = '/', secure = self.cookie_secure, httponly = True, samesite = samesite
        )

    def _fingerprint(self, infos):
        return password_fingerprint(self._fingerprint_key, infos)

    def admin(self, request, *, elevated = False):
        """ The username of the admin of `request` (a `Refused` for another one, or without a recent proof of its
            password when `elevated`) """
        username = username_of(request)
        if not self.is_admin(username): raise Refused('forbidden', 403)
        if elevated and self.cookie_user(request, self.elevation_cookie) != username:
            raise Refused('elevation_required', 403)
        if self.store is None: raise Refused('unavailable', 503)
        return username

    async def hash(self, fn, * args):
        """ A (deliberately expensive) hash off the event loop, `MAX_HASHING` at a time """
        async with self._hashing:
            return await asyncio.get_running_loop().run_in_executor(None, fn, * args)

    async def update(self, fn):
        """ Run `fn(users, retired)` under the lock of the users file """
        return await asyncio.get_running_loop().run_in_executor(None, self.store.update, fn)

    async def change(self, fn):
        """ `update`, then push the accounts to the bot """
        result = await self.update(fn)
        self.sync.schedule(force = True)
        return result

def username_of(request):
    """ The account of the session of `request`, `None` for a public route """
    return getattr(request.state, 'username', None)

def client_of(request):
    return request.client.host if request.client else '?'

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
