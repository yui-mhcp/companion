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
    `WebAccounts` : the accounts of a `WebPlatform`, received from its gateway (`web/gateway/`, `web/sync.py`), the only
    source of the accounts. The bot keeps a copy without passwords nor tokens : `[{user_id, name, is_admin, token_sha256,
    person?}]` (a json file, `{accounts : [...]}`), a token known by its digest only (`token_digest`) — the copy is never
    a credential.

    **The reception** (route `/internal/accounts` of the platform, never routed by the reverse proxy : the LAN only).
    The gateway and the bot share a secret, which never travels : every message is signed (HMAC-SHA256, `signature`)
    with a label of its own (`STATE`, `PUSH`, `REPLY`).
        - `GET ?challenge=<c>` : `{nonce, digest, refused, names}`, signed over `state | c | body` (a fresh answer) ;
        - `PUT {nonce, accounts}`, signed over `push | body` : the nonce, given by a `GET` less than `NONCE_TTL` seconds
          ago, is used once (a push is never replayed, e.g. an old registry bringing a deleted account back). Answered
          `{digest, refused, names}`, signed over `reply | nonce | body`.
    The bot never sends an account to the gateway : the trust goes one way.

    **The people** (`bots.core.people`) : an account of the app is accepted once its `web:<id>` belongs to a person of
    the bot (when the bot has a table of accounts). A new account gets its person when it is received, once :
        - `person` given (chosen by its admin among `persons`) : the account joins that person, which must exist, be
          neither an admin nor a person of the presence, and have no other account of the app ;
        - else : a new person of its id — never an existing one (`taken`) : an id is never mistaken for someone else.
    An account that could not get its person is refused (its token rejected, its code shown to the admins of the
    gateway) until it is mapped by hand (the table `accounts`, then the command `accounts`). A mapping is never changed
    by a push. The name of a new person joins the table `names` when it is free (never overwritten).

    Standard library only : the values shared with `web` (the header, the labels, the digests) are duplicated on purpose,
    `tests/web/test_contract.py` keeps them equal.
"""

import re
import hmac
import json
import time
import hashlib
import logging
import secrets
import collections

from ...core.exchange import ExchangeError
from ...core.files import read_json, write_json
from ...core.names import name_key
from ...core.people import account_key
from .protocol import CHANNEL_RE, ROOM_PREFIX

logger = logging.getLogger(__name__)

PLATFORM    = 'web'
SIGNATURE_HEADER    = 'X-Accounts-Signature'
STATE, PUSH, REPLY  = 'accounts-state', 'accounts-push', 'accounts-reply'
MIN_SECRET_LENGTH   = 32

MAX_PUSH    = 256 * 1024
MAX_ACCOUNTS    = 500
MAX_NAME_LENGTH = 64
NONCE_TTL   = 60
MAX_NONCES  = 64

_DIGEST_RE  = re.compile(r'^[0-9a-f]{64}$')
_CHALLENGE_RE   = re.compile(r'^[0-9a-f]{16,64}$')
_PERSON_RE  = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}$')
_FIELDS     = {'user_id', 'name', 'is_admin', 'token_sha256', 'person'}

# why an account is refused
TAKEN   = 'taken'               # its id is a person of the bot, which does not hold this account
RESERVED    = 'reserved'        # its id is the name of the bot
PERSON_UNKNOWN  = 'person_unknown'
PERSON_PROTECTED    = 'person_protected'    # an admin, or a person of the presence
PERSON_HAS_ACCOUNT  = 'person_has_account'  # the person already has an account of the app
UNMAPPED    = 'unmapped'        # its account belongs to no person (e.g. removed by hand)

class Rejected(Exception):
    """ A request of the gateway refused : its HTTP `status` """
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status

def token_digest(token):
    """ What the bot knows of a token : its digest (`web.users.token_digest`, the same) """
    return hashlib.sha256(str(token).encode('utf-8')).hexdigest()

def registry_digest(accounts):
    """ The digest of a registry (`web.users.registry_digest`, the same) """
    data = json.dumps(accounts, sort_keys = True, separators = (',', ':'), ensure_ascii = True)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()

def signature(key, label, * parts):
    """ The signature (hex) of the message `label` made of `parts` (`web.sync.signature`, the same) """
    message = '\n'.join([label] + ['{}'.format(len(part)) for part in parts]).encode('utf-8')
    mac = hmac.new(key, message, hashlib.sha256)
    for part in parts: mac.update(b'\n' + (part.encode('utf-8') if isinstance(part, str) else part))
    return mac.hexdigest()

def check_secret(secret):
    """ The key of `secret` (bytes), a `ValueError` when it is too short """
    if not isinstance(secret, (str, bytes)) or len(secret) < MIN_SECRET_LENGTH:
        raise ValueError('`ACCOUNTS_SECRET` must be at least {} characters long'.format(MIN_SECRET_LENGTH))
    return secret.encode('utf-8') if isinstance(secret, str) else secret

class WebAccounts:
    """
        Arguments :
            - path  : the json file of the copy (written at each reception), `None` : in memory only
            - secret    : the secret shared with the gateway (`None` : nothing is received, the copy stays as it is)
            - initial   : the registry when the copy does not exist yet (e.g. the one of a users file, see
                          `web.users.public_accounts`)
    """
    def __init__(self, path = None, *, secret = None, initial = None):
        self.path   = path
        self.key    = check_secret(secret) if secret else None
        self.platform   = None

        self.accounts   = _load(path, initial)
        self.refused    = {}        # `{user_id : code}` : why the last mapping failed
        self.names  = []            # the ids whose name was not added to the table `names`
        self._nonces    = collections.OrderedDict()
        self._tokens    = (None, None, {})

    @property
    def bot(self):
        return self.platform.bot if self.platform is not None else None

    @property
    def receives(self):
        """ Whether the gateway may push its accounts (a shared secret) """
        return self.key is not None

    def __len__(self):
        return len(self.accounts)

    def __repr__(self):
        return '<WebAccounts accounts={} receives={}>'.format(len(self.accounts), self.receives)

    def set_bot(self, bot):
        """ The accounts of the copy get their people (the reception that wrote them may have stopped before) """
        try:
            self.refused, _ = self._map(self.accounts)
        except Exception as e:
            logger.error('The accounts of the app could not be mapped to their people : {}'.format(e))
        return self

    """ Reads """

    def digest(self):
        return registry_digest(self.accounts)

    def admin_accounts(self):
        """ The accounts (`web:{user_id}`) of the admins (see `bots.core.people.People`) """
        return [account_key(PLATFORM, account['user_id']) for account in self.accounts if account['is_admin']]

    def tokens(self):
        """ `{token_sha256 : {'user_id', 'user', 'is_admin'}}` : the accepted accounts (see `WebSessions`) """
        people = self.bot.people if self.bot is not None else None
        table  = people.accounts if people is not None else None
        if self._tokens[0] is not self.accounts or self._tokens[1] is not table:
            self._tokens = (self.accounts, table, {
                account['token_sha256'] : {
                    'user_id' : account['user_id'], 'user' : account['name'], 'is_admin' : account['is_admin']
                }
                for account in self.accounts if self.accepted(account)
            })
        return self._tokens[2]

    def accepted(self, account):
        """ Whether `account` is accepted : its account belongs to a person (always, without a table of accounts) """
        if self.bot is None: return False
        people = self.bot.people
        if not people.accounts: return True
        return people.person_of(PLATFORM, account['user_id']) is not None

    def refusals(self):
        """ `[{user_id, code}]` : the accounts refused, and why """
        return [
            {'user_id' : account['user_id'], 'code' : self.refused.get(account['user_id'], UNMAPPED)}
            for account in self.accounts if not self.accepted(account)
        ]

    def persons(self):
        """ `[{id, platforms, name}]` : the people an account of the app may be created for (neither an admin nor a person
            of the presence, without an account of the app), `name` the one the agent knows them by (by their person,
            else by one of their accounts, like the agent names a speaker), `None` when unknown """
        people = self.bot.people if self.bot is not None else None
        if people is None or not people.accounts: return []
        protected = set(people.admins) | set(people.presence)
        candidates = {}
        for person, keys in people.accounts.people.items():
            platforms = sorted({key.partition(':')[0] for key in keys})
            if person in protected or PLATFORM in platforms: continue
            candidates[person] = ([person] + [key.partition(':')[2] for key in keys], platforms)

        names = self.bot.known_names({id for ids, _ in candidates.values() for id in ids}) if candidates else {}
        persons = [
            {'id' : person, 'platforms' : platforms, 'name' : next((names[id] for id in ids if id in names), None)}
            for person, (ids, platforms) in candidates.items()
        ]
        return sorted(persons, key = lambda person: ((person['name'] or person['id']).lower(), person['id']))

    """ The reception """

    def challenge(self, challenge):
        """ The state of the copy for the gateway : `(body, signature)` """
        if not self.receives: raise Rejected(404, 'No reception of accounts')
        if not isinstance(challenge, str) or not _CHALLENGE_RE.match(challenge):
            raise Rejected(400, 'A challenge is 16 to 64 hexadecimal characters')
        nonce = secrets.token_hex(16)
        self._prune()
        self._nonces[nonce] = time.monotonic() + NONCE_TTL
        while len(self._nonces) > MAX_NONCES: self._nonces.popitem(last = False)

        body = self._state({'nonce' : nonce})
        return body, signature(self.key, STATE, challenge, body)

    async def receive(self, body, value):
        """ A push of the gateway (`body`, its signature `value`) : `(body, signature)` of the answer, else `Rejected` """
        if not self.receives: raise Rejected(404, 'No reception of accounts')
        if len(body) > MAX_PUSH: raise Rejected(413, 'The push is too large')
        if not isinstance(value, str) or not hmac.compare_digest(value, signature(self.key, PUSH, body)):
            logger.warning('Refused a push of accounts : it is not signed with the shared secret')
            raise Rejected(403, 'Invalid signature')
        try:
            data = json.loads(body.decode('utf-8'))
        except ValueError:
            raise Rejected(400, 'The push is not json') from None
        nonce = data.get('nonce', None) if isinstance(data, dict) else None
        self._prune()
        if not isinstance(nonce, str) or self._nonces.pop(nonce, None) is None:
            logger.warning('Refused a push of accounts : its nonce is unknown, used or expired')
            raise Rejected(409, 'Unknown nonce')
        accounts = _checked(data.get('accounts', None))

        mapped = await self._execute(self._store, accounts)
        await self._name(accounts, mapped)
        logger.info('Accounts received from the gateway ({} accounts, {} refused)'.format(len(accounts), len(self.refusals())))
        answer = self._state()
        return answer, signature(self.key, REPLY, nonce, answer)

    def _store(self, accounts):
        """ Keep the registry `accounts`, then map its new accounts to their people : `{user_id : person}` of
            these. Blocking """
        if self.path: write_json(self.path, {'accounts' : accounts})
        self.accounts = accounts
        self.refused, mapped = self._map(accounts)
        return mapped

    def _map(self, accounts):
        """ Give their person to the accounts of `accounts` that have none (see the module docstring) : `(refused,
            mapped)`, `{user_id : code}` of those that cannot get one and `{user_id : person}` of the others. Blocking
            (the table of the accounts written) """
        people = self.bot.people if self.bot is not None else None
        if people is None or not people.accounts: return {}, {}

        table, protected = people.accounts, set(people.admins) | set(people.presence)
        additions, refused, mapped = {}, {}, {}
        for account in accounts:
            user_id = account['user_id']
            if table.person_of(PLATFORM, user_id) is not None: continue
            person, key = account.get('person', None), account_key(PLATFORM, user_id)
            if person:
                if person not in table:
                    refused[user_id] = PERSON_UNKNOWN
                elif person in protected:
                    refused[user_id] = PERSON_PROTECTED
                elif table.accounts_of(person, PLATFORM) or person in additions:
                    refused[user_id] = PERSON_HAS_ACCOUNT
                else:
                    additions[person] = [key]
            elif name_key(user_id) == name_key(self.bot.name):
                refused[user_id] = RESERVED
            elif user_id in table or user_id in additions:
                refused[user_id] = TAKEN
            else:
                additions[user_id] = [key]
            if user_id not in refused: mapped[user_id] = person or user_id

        if additions:
            people.add_accounts(additions)
            logger.info('New people of the app : {}'.format(
                ', '.join('{} -> {}'.format(keys[0], person) for person, keys in additions.items())
            ))
        for user_id, code in refused.items():
            logger.warning('The account `{}` of the app is refused : {}'.format(user_id, code))
        return refused, mapped

    async def _name(self, accounts, mapped):
        """ The names of the people `mapped` (`_store`) join the table `names` when they are free """
        names  = {mapped[account['user_id']] : account['name'] for account in accounts if account['user_id'] in mapped}
        self.names = []
        if not names or self.bot is None: return
        try:
            result = await self.bot.update_tables(names = names, overwrite = False)
        except (ExchangeError, ValueError) as e:
            logger.info('The names of the new people are not kept : {}'.format(e))
            return
        skipped = set((result or {}).get('skipped', {}))
        self.names = [user_id for user_id, person in mapped.items() if person in skipped]

    async def _execute(self, fn, * args):
        if self.bot is not None: return await self.bot._execute(fn, * args)
        return fn(* args)

    def _state(self, extra = None):
        return json.dumps({
            ** (extra or {}), 'digest' : self.digest(), 'refused' : self.refusals(), 'names' : list(self.names)
        }, separators = (',', ':')).encode('utf-8')

    def _prune(self):
        now = time.monotonic()
        for nonce in [nonce for nonce, expires in self._nonces.items() if expires <= now]: del self._nonces[nonce]

def _load(path, initial):
    if path:
        data = read_json(path, 'accounts of the app', default = {})
        if data: return _checked(data.get('accounts', None) if isinstance(data, dict) else None)
    if initial is None: return []
    return _checked(initial() if callable(initial) else initial)

def _checked(accounts):
    """ `accounts` when it is a valid registry, else `Rejected` (400) """
    if not isinstance(accounts, list) or len(accounts) > MAX_ACCOUNTS:
        raise Rejected(400, 'The accounts are a list of at most {} accounts'.format(MAX_ACCOUNTS))
    tokens, checked = set(), []
    for account in accounts:
        if not isinstance(account, dict) or not set(account) <= _FIELDS:
            raise Rejected(400, 'An account is `{}`'.format(sorted(_FIELDS)))
        user_id, name, person = account.get('user_id', None), account.get('name', None), account.get('person', None)
        token = account.get('token_sha256', None)
        if not isinstance(user_id, str) or not CHANNEL_RE.match(user_id) or user_id.startswith(ROOM_PREFIX):
            raise Rejected(400, 'Invalid account id : {!r}'.format(user_id))
        if not isinstance(name, str) or not 0 < len(name) <= MAX_NAME_LENGTH or not name.isprintable():
            raise Rejected(400, 'Invalid name of {}'.format(user_id))
        if not isinstance(account.get('is_admin', None), bool):
            raise Rejected(400, 'Invalid `is_admin` of {}'.format(user_id))
        if not isinstance(token, str) or not _DIGEST_RE.match(token) or token in tokens:
            raise Rejected(400, 'Invalid (or repeated) token digest of {}'.format(user_id))
        if person is not None and (not isinstance(person, str) or not _PERSON_RE.match(person)):
            raise Rejected(400, 'Invalid person of {}'.format(user_id))
        tokens.add(token)
        checked.append(dict(account))
    return checked
