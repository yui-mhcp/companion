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
    The authentication of the gateway, standard library only : the password hashes (`scrypt`), the bot tokens, the
    signed cookies, the invitation codes and the rate limits of the forms.

    A cookie is `payload.signature` : the payload `username:expires:fingerprint` (the fingerprint of the stored password
    hash, keyed by the secret : changing the password, or removing the account, revokes the cookie) signed with a key of
    the gateway (rotating its secret revokes every cookie). Each kind of cookie has its own key (`derive_key`) : the
    session cookie never stands for the cookie of the elevation (a recent proof of the password of an admin).

    An invitation code is a random secret given once to its admin (in the fragment of a link : never sent to a server,
    never in a log) : only its digest is stored.
"""

import hmac
import time
import base64
import hashlib
import secrets
import collections

from .i18n import Problem

# the header the reverse proxy injects on the requests it sends to the bot (`bots.platforms.web.protocol.TOKEN_HEADER`,
# the same)
TOKEN_HEADER    = 'X-Token'

# ~16 MB and a few tens of ms per hash on a pi 5 : plenty for a rate-limited login form, below the 32 MB `maxmem` of
# `hashlib.scrypt`
SCRYPT_N, SCRYPT_R, SCRYPT_P    = 2 ** 14, 8, 1
SCRYPT_DKLEN    = 32

MAX_LOGIN_ATTEMPTS  = 10
LOGIN_WINDOW    = 300

# the failures of an account (any client) before its attempts are slowed down : then one attempt per `2 ** n` seconds
# (n the failures past the threshold), at most `MAX_ACCOUNT_DELAY` — slowed, never locked (anyone could lock anyone)
ACCOUNT_FAILURES    = 5
ACCOUNT_WINDOW      = 3600
MAX_ACCOUNT_DELAY   = 300
# the accounts the throttle remembers at most (a flood of usernames never grows it without bound)
MAX_THROTTLED       = 10000

# a password chosen from now on (a new account, an invitation, a change) : an older one still logs in
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 1024

INVITE_BYTES    = 32

""" Passwords and tokens """

def generate_token(nbytes = 32):
    """ A new random token (the `token` of an account) """
    return secrets.token_hex(nbytes)

def hash_password(password, salt = None):
    """ Hash `password` into the self-describing `scrypt$n$r$p$salt$key` format """
    if salt is None: salt = secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode('utf-8'), salt = salt, n = SCRYPT_N, r = SCRYPT_R, p = SCRYPT_P, dklen = SCRYPT_DKLEN)
    return 'scrypt${}${}${}${}${}'.format(SCRYPT_N, SCRYPT_R, SCRYPT_P, b64encode(salt), b64encode(key))

def verify_password(stored, password):
    """ Whether `password` matches the `stored` hash (see `hash_password`) """
    try:
        scheme, n, r, p, salt, key = stored.split('$')
        if scheme != 'scrypt': return False
        salt, key = b64decode(salt), b64decode(key)
        candidate = hashlib.scrypt(password.encode('utf-8'), salt = salt, n = int(n), r = int(r), p = int(p), dklen = len(key))
    except Exception:
        return False
    return hmac.compare_digest(candidate, key)

def password_problem(password, * forbidden):
    """ Why `password` may not be chosen (a `Problem`), `None` when it may : its length, or one of the `forbidden` words (the
        username, the name of the account) """
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        return Problem('problems.password_short', min = MIN_PASSWORD_LENGTH)
    elif len(password) > MAX_PASSWORD_LENGTH:
        return Problem('problems.password_long')
    lowered = password.strip().lower()
    if any(word and lowered == str(word).strip().lower() for word in forbidden):
        return Problem('problems.password_name')
    return None

def verify_login(users, username, password):
    """ The infos of the account `username` of the registry `users` when `password` is its own, else `None`. An
        unknown username spends the time of a hash too : the response time never tells whether an account exists """
    infos = users.get(username, None) if username else None
    if infos is None or not infos.get('password', None):
        verify_password(_dummy_hash(), password or '')
        return None
    return infos if verify_password(infos['password'], password or '') else None

def password_fingerprint(secret, infos):
    """ A short digest of the stored password hash of an account, keyed by `secret` (bound to its session cookie) """
    stored = (infos or {}).get('password', None) or ''
    return hmac.new(secret, stored.encode('utf-8'), hashlib.sha256).digest()[:12]

def generate_invite():
    """ A new invitation code : `(code, digest)`, the code given once, its digest stored """
    code = secrets.token_urlsafe(INVITE_BYTES)
    return code, invite_digest(code)

def invite_digest(code):
    """ The stored form of an invitation code (a random secret : a plain digest is enough) """
    return hashlib.sha256(str(code).encode('utf-8')).hexdigest()

def derive_key(secret, purpose):
    """ The key of `purpose` (a kind of cookie), derived from the secret of the gateway """
    if isinstance(secret, str): secret = secret.encode('utf-8')
    return hmac.new(secret, 'gateway:{}'.format(purpose).encode('utf-8'), hashlib.sha256).digest()

""" Session cookies """

def make_cookie(secret, username, max_age, fingerprint):
    """ The session cookie of `username`, valid `max_age` seconds, bound to the `fingerprint` of its password """
    payload = '{}:{}:{}'.format(username, int(time.time()) + max_age, b64encode(fingerprint))
    return '{}.{}'.format(b64encode(payload.encode('utf-8')), b64encode(_sign(secret, payload)))

def read_cookie(secret, cookie):
    """ `(username, fingerprint)` of `cookie`, `None` when it is absent, forged or expired """
    if not cookie: return None
    try:
        raw, signature = cookie.split('.')
        payload = b64decode(raw).decode('utf-8')
        if not hmac.compare_digest(b64decode(signature), _sign(secret, payload)): return None

        username, expires, fingerprint = payload.rsplit(':', 2)
        if int(expires) <= time.time(): return None
        return username, b64decode(fingerprint)
    except Exception:
        return None

""" Rate limit """

class LoginAttempts:
    """ The failed logins of each client within the last `window` seconds : at most `limit` of them """
    def __init__(self, limit = MAX_LOGIN_ATTEMPTS, window = LOGIN_WINDOW):
        self.limit  = limit
        self.window = window
        self.failures   = collections.defaultdict(list)

    def failed(self, client):
        self.failures[client].append(time.time())

    def is_limited(self, client):
        """ Whether `client` failed too often lately. The older failures are forgotten, for every client """
        now = time.time()
        for other in list(self.failures):
            recent = [t for t in self.failures[other] if now - t < self.window]
            if recent: self.failures[other] = recent
            else: del self.failures[other]
        return len(self.failures.get(client, ())) >= self.limit

class AccountThrottle:
    """
        The failed logins of each account, whatever the client : past `threshold` failures within `window` seconds, an
        attempt is refused until `2 ** n` seconds (`n` the failures past the threshold, at most `max_delay`) passed since
        the last failure. A success forgets them. The table keeps at most `max_size` accounts (the oldest forgotten)
    """
    def __init__(self, threshold = ACCOUNT_FAILURES, window = ACCOUNT_WINDOW, max_delay = MAX_ACCOUNT_DELAY,
                 max_size = MAX_THROTTLED):
        self.threshold  = threshold
        self.window = window
        self.max_delay  = max_delay
        self.max_size   = max_size
        self.failures   = collections.OrderedDict()

    def wait(self, username):
        """ The seconds before `username` may be tried again (0 : now) """
        failures = self._recent(username)
        if len(failures) < self.threshold: return 0
        delay = min(2 ** (len(failures) - self.threshold), self.max_delay)
        return max(0, failures[-1] + delay - time.time())

    def failed(self, username):
        key = self._key(username)
        failures = self._recent(username) + [time.time()]
        self.failures.pop(key, None)
        self.failures[key] = failures
        while len(self.failures) > self.max_size: self.failures.popitem(last = False)

    def succeeded(self, username):
        self.failures.pop(self._key(username), None)

    def _recent(self, username):
        now = time.time()
        return [t for t in self.failures.get(self._key(username), ()) if now - t < self.window]

    @staticmethod
    def _key(username):
        return str(username or '').strip().lower()[:256]

""" Helpers """

def b64encode(data):
    return base64.urlsafe_b64encode(data).decode('ascii').rstrip('=')

def b64decode(data):
    return base64.urlsafe_b64decode(data + '=' * (-len(data) % 4))

def _sign(secret, payload):
    return hmac.new(secret, payload.encode('utf-8'), hashlib.sha256).digest()

# a hash of a random secret, built at first use (hashing is expensive by design, and the bot imports `web.users`
# without ever authenticating a human) : the time an unknown username spends
_DUMMY_HASH = None

def _dummy_hash():
    global _DUMMY_HASH
    if _DUMMY_HASH is None: _DUMMY_HASH = hash_password(secrets.token_hex(16))
    return _DUMMY_HASH
