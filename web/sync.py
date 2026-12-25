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
    The accounts of the gateway, pushed to its bot (`AccountsSync`) : the gateway is the only source of the accounts, the
    bot keeps a copy without passwords nor tokens (`web.users.public_accounts` : the digests of the tokens), received on
    its route `/internal/accounts` (`bots.platforms.web.accounts`, never routed by the reverse proxy).

    Only the gateway knows where the bot is (`BOT_URL`) : it asks, the bot answers. Both share a secret (`ACCOUNTS_SECRET`,
    at least `MIN_SECRET_LENGTH` characters), which never travels : every message is signed (HMAC-SHA256) with a label of
    its own, so that no message stands for another one.

        1. `GET /internal/accounts?challenge=<c>` : the bot answers `{nonce, digest, refused, names}` (the digest of its
           copy, the accounts it refuses and the names it skipped), signed over `state | c | body` — a fresh answer,
           never one replayed by the network ;
        2. when its digest is not the one of the gateway : `PUT /internal/accounts` `{nonce, accounts}`, signed over
           `push | body`. The nonce, given by the bot a moment before, is used once : a push is never replayed (e.g. an
           old registry bringing a deleted account back) ;
        3. the bot answers `{digest, refused, names}`, signed over `reply | nonce | body`.

    The trust goes one way : what the bot answers is only shown to the admins (the accounts it refused), the gateway
    never takes an account from it. A sniffer of the LAN reads ids, names and digests of tokens, nothing it could use.

    Standard library only, like the whole `web` package.
"""

import hmac
import json
import time
import asyncio
import hashlib
import logging
import secrets
import urllib.error
import urllib.parse
import urllib.request

from .users import public_accounts, registry_digest

logger = logging.getLogger(__name__)

# the header of the signatures (`bots.platforms.web.accounts.SIGNATURE_HEADER`, the same)
SIGNATURE_HEADER    = 'X-Accounts-Signature'
ACCOUNTS_PATH   = '/internal/accounts'
# the labels of the signed messages (`bots.platforms.web.accounts`, the same)
STATE, PUSH, REPLY  = 'accounts-state', 'accounts-push', 'accounts-reply'

MIN_SECRET_LENGTH   = 32
# the largest answer read from the bot
MAX_ANSWER  = 64 * 1024
DEFAULT_INTERVAL    = 60
# the least seconds between two checks a client may trigger (`schedule` without `force`)
MIN_INTERVAL    = 15
TIMEOUT     = 5

# the states of the synchronization
DISABLED, OFF, OK, ERROR = 'disabled', 'off', 'ok', 'error'

def check_secret(secret):
    """ The key of `secret` (bytes), a `ValueError` when it is too short """
    if not isinstance(secret, (str, bytes)) or len(secret) < MIN_SECRET_LENGTH:
        raise ValueError('`ACCOUNTS_SECRET` must be at least {} characters long'.format(MIN_SECRET_LENGTH))
    return secret.encode('utf-8') if isinstance(secret, str) else secret

def signature(key, label, * parts):
    """ The signature (hex) of the message `label` made of `parts` (bytes or str) """
    message = '\n'.join([label] + ['{}'.format(len(part)) for part in parts]).encode('utf-8')
    mac = hmac.new(key, message, hashlib.sha256)
    for part in parts: mac.update(b'\n' + (part.encode('utf-8') if isinstance(part, str) else part))
    return mac.hexdigest()

def verify(key, value, label, * parts):
    """ Whether `value` is the signature of the message `label` made of `parts` """
    return isinstance(value, str) and hmac.compare_digest(value, signature(key, label, * parts))

class SyncError(Exception):
    """ The bot answered something unexpected (a wrong signature, a malformed body) """

class AccountsSync:
    """
        The push of the accounts of a gateway to its bot (see the module docstring)

        Arguments :
            - bot_url   : the base url of the bot, as reachable from the gateway
            - secret    : the shared secret (`None` : no synchronization, its state `disabled`)
            - users     : `users()` the current registry (`{username : infos}`)
            - interval  : the seconds between two checks of `run`
    """
    def __init__(self, bot_url, secret, users, *, interval = DEFAULT_INTERVAL):
        self.bot_url    = bot_url.rstrip('/')
        self.key    = check_secret(secret) if secret else None
        self.users  = users
        self.interval   = interval

        self.state  = {'state' : DISABLED if self.key is None else OFF, 'at' : None, 'refused' : {}, 'names' : []}
        self._lock  = None
        self._last  = None

    @property
    def enabled(self):
        return self.key is not None

    async def sync(self):
        """ Check the copy of the bot, pushed again when it differs : the new `state` """
        if not self.enabled: return self.state
        if self._lock is None: self._lock = asyncio.Lock()
        async with self._lock:
            self._last = time.monotonic()
            loop = asyncio.get_running_loop()
            try:
                result = await loop.run_in_executor(None, self._sync)
                self.state = {'state' : OK, 'at' : time.time(), ** result}
            except (urllib.error.URLError, OSError) as e:
                self.state = {** self.state, 'state' : OFF}
                logger.debug('The bot is unreachable for the accounts : {}'.format(e))
            except Exception as e:
                self.state = {** self.state, 'state' : ERROR}
                logger.error('The synchronization of the accounts failed : {}'.format(e))
            return self.state

    async def run(self):
        """ Check the copy of the bot every `interval` seconds (until cancelled) """
        while self.enabled:
            await self.sync()
            await asyncio.sleep(self.interval)

    def schedule(self, force = False):
        """ Check the copy of the bot in the background : at once after a change of the accounts (`force`), else not
            twice within `MIN_INTERVAL` seconds (e.g. the bot seen up by the polls of the clients) """
        if not self.enabled: return
        if not force and self._last is not None and time.monotonic() - self._last < MIN_INTERVAL: return
        self._last = time.monotonic()
        asyncio.get_running_loop().create_task(self.sync())

    def _sync(self):
        accounts = public_accounts(self.users())
        digest   = registry_digest(accounts)

        challenge = secrets.token_hex(16)
        body, headers = self._request('GET', '{}?{}'.format(ACCOUNTS_PATH, urllib.parse.urlencode({'challenge' : challenge})))
        if not verify(self.key, headers.get(SIGNATURE_HEADER, None), STATE, challenge, body):
            raise SyncError('the state of the bot is not signed with the shared secret')
        state = _parse(body, ('nonce', 'digest'))
        if state['digest'] == digest: return _result(state)

        push = json.dumps({'nonce' : state['nonce'], 'accounts' : accounts}, separators = (',', ':')).encode('utf-8')
        body, headers = self._request('PUT', ACCOUNTS_PATH, push, {SIGNATURE_HEADER : signature(self.key, PUSH, push)})
        if not verify(self.key, headers.get(SIGNATURE_HEADER, None), REPLY, state['nonce'], body):
            raise SyncError('the answer of the bot is not signed with the shared secret')
        reply = _parse(body, ('digest', ))
        if reply['digest'] != digest:
            raise SyncError('the bot kept another registry ({} instead of {})'.format(reply['digest'], digest))
        logger.info('Accounts pushed to the bot ({} accounts)'.format(len(accounts)))
        return _result(reply)

    def _request(self, method, path, data = None, headers = None):
        request = urllib.request.Request(self.bot_url + path, data = data, method = method, headers = {
            'Content-Type' : 'application/json', ** (headers or {})
        })
        try:
            with urllib.request.urlopen(request, timeout = TIMEOUT) as response:
                return response.read(MAX_ANSWER + 1)[: MAX_ANSWER + 1], response.headers
        except urllib.error.HTTPError as e:
            raise SyncError('the bot answered {} to {} {}'.format(e.code, method, path)) from None

def _parse(body, fields):
    if len(body) > MAX_ANSWER: raise SyncError('the answer of the bot is too large')
    try:
        data = json.loads(body.decode('utf-8'))
    except ValueError:
        raise SyncError('the answer of the bot is not json') from None
    if not isinstance(data, dict) or not all(isinstance(data.get(field, None), str) for field in fields):
        raise SyncError('the answer of the bot misses {}'.format(fields))
    return data

def _result(data):
    """ What the gateway shows of an answer of the bot : `{refused : {user_id : code}, names : [user_id]}` """
    refused = data.get('refused', None)
    names   = data.get('names', None)
    return {
        'refused'   : {
            str(item['user_id']) : str(item['code']) for item in (refused if isinstance(refused, list) else ())
            if isinstance(item, dict) and isinstance(item.get('user_id', None), str) and isinstance(item.get('code', None), str)
        },
        'names'     : [str(user_id) for user_id in (names if isinstance(names, list) else ()) if isinstance(user_id, str)]
    }
