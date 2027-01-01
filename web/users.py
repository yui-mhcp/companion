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
    The accounts of the front-end : a single json file, on the machine of the gateway.

    The gateway is its only writer (`UsersStore` : the accounts panel of its admins and its command line). It needs
    `password` to validate a login form, and `token` to inject the `X-Token` header on the requests it lets through. The
    bot (`WebPlatform`, on the GPU machine) receives a copy without passwords nor tokens (`public_accounts` : the digests
    of the tokens, pushed by the gateway, see `web.sync`). A bot without that push reads a copy of the file itself (the
    `USERS_FILE` variable) and ignores the passwords.

        {
            "<username>" : {
                "name"      : "Anna",
                "user_id"   : "anna",
                "is_admin"  : true,
                "password"  : "scrypt$16384$8$1$<salt>$<hash>",
                "token"     : "<64 hex chars>"
            }
        }

    `user_id` is what the bot derives the conversation, the documents and the RAG directories
    from (see `WebPlatform.to_message`) : two accounts sharing a `user_id` share their conversation,
    which is the point of a per-user (rather than per-device) login. It is a channel of the
    protocol (`USER_ID_RE`), never starting with `room-` (the ids of the rooms) : a file breaking
    this is refused (`load_users`).

    An account may also carry :

        - `invite`  : `{hash, expires, by}`, a pending invitation (the digest of its code, see `web.auth.generate_invite`) ;
        - `activated` / `created`   : `{at, ip}` / `{at, by}`, what its admins see in their panel ;
        - `person`  : the person of the bot it was created for (its mapping, applied once by the bot).

    The ids of the deleted accounts are kept aside (`<name>.retired.json`) : a new account never takes the id of an old
    one (its rooms, its memory).

    Standard library only, like the whole `web` package : the gateway runs on a small machine with
    `fastapi` / `uvicorn` only. The passwords and the cookies are handled by `web.auth`.
"""

import os
import re
import json
import time
import errno
import hashlib
import logging
import tempfile
import threading
import contextlib
import unicodedata

try:
    import fcntl
except ImportError:
    # Windows
    import msvcrt
    fcntl = None

from .auth import generate_invite
from .i18n import Problem

logger = logging.getLogger(__name__)

DEFAULT_USERS_FILE  = '/etc/bots/users.json'

# Windows : the interval between two tries to take the lock of a file, and how long the replacement of a file is tried
# again (refused while another process reads it)
LOCK_INTERVAL   = 0.02
REPLACE_TIMEOUT = 2.

REQUIRED_FIELDS = ('user_id', 'token')

# the id of an account : a channel of the protocol, never the id of a room (`bots.platforms.web.protocol.CHANNEL_RE` /
# `ROOM_PREFIX`, the same : `web` never imports `bots`)
USER_ID_RE      = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}$')
RESERVED_PREFIX = 'room-'

# the id of an account its admins create from the app : lower case (never `Pazu` beside `pazu`), a letter first (never
# the numeric id of an account of another platform)
GUEST_ID_RE     = re.compile(r'^[a-z][a-z0-9_-]{2,31}$')
# the ids no account takes (what a speaker could be mistaken for)
RESERVED_IDS    = ('admin', 'root', 'system', 'assistant', 'user', 'bot', 'agent', 'everyone', 'tous')
# the name of an account (shown to the members of its rooms, given to the assistant) : latin letters, spaces, `'` and
# `-`, 1 to 32 characters
NAME_RE         = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ](?:[A-Za-zÀ-ÖØ-öø-ÿ'-]| (?! ))*$")
MAX_NAME_LENGTH = 32
# the id of a person of the bot (`bots.core.people._PERSON`, the same)
PERSON_RE       = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}$')

# the bounds of the registry its admins fill from the app
MAX_ACCOUNTS    = 50
MAX_INVITES     = 10
INVITE_TTL      = 48 * 3600

RETIRED_SUFFIX  = '.retired.json'

def token_digest(token):
    """ What the bot knows of a token : its digest (`bots.platforms.web.accounts.token_digest`, the same) """
    return hashlib.sha256(str(token).encode('utf-8')).hexdigest()

def name_key(name):
    """ `name` without case, accents nor punctuation : two names of the same key are the same name """
    text = unicodedata.normalize('NFKD', str(name or '').lower())
    return re.sub(r'[\W_]+', '', ''.join(c for c in text if not unicodedata.combining(c)))

def clean_name(name):
    """ `name` normalized (NFC, its spaces collapsed), `None` when it is not a valid name (`NAME_RE`) """
    if not isinstance(name, str): return None
    name = ' '.join(unicodedata.normalize('NFC', name).split())
    if not name or len(name) > MAX_NAME_LENGTH or not NAME_RE.match(name): return None
    return name

def public_accounts(users):
    """
        The registry the bot receives (see `web.sync`) : `[{user_id, name, is_admin, token_sha256, person?}]`, sorted
        by the digest of their token. Neither the passwords, nor the tokens (their digests only), nor the usernames
    """
    accounts = []
    for username, infos in users.items():
        account = {
            'user_id'   : str(infos['user_id']),
            'name'      : str(infos.get('name', None) or username),
            'is_admin'  : bool(infos.get('is_admin', False)),
            'token_sha256'  : token_digest(infos['token'])
        }
        if infos.get('person', None): account['person'] = str(infos['person'])
        accounts.append(account)
    return sorted(accounts, key = lambda account: account['token_sha256'])

def registry_digest(accounts):
    """ The digest of a registry of `public_accounts` (`bots.platforms.web.accounts.registry_digest`, the same) """
    data = json.dumps(accounts, sort_keys = True, separators = (',', ':'), ensure_ascii = True)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()

def load_users(filename = None):
    """
        Load the user registry, raising if it is missing or malformed.

        Arguments :
            - filename  : the json file, defaulting to `$USERS_FILE` then `DEFAULT_USERS_FILE`
        Return :
            - users : a `{username : infos}` mapping (see the module docstring)
    """
    filename = filename or os.environ.get('USERS_FILE', DEFAULT_USERS_FILE)

    with open(filename, 'r', encoding = 'utf-8') as file:
        users = json.load(file)
    return check_users(users, filename)

def check_users(users, filename = 'the users file'):
    """ `users` when it is a valid registry (see the module docstring), else a `ValueError` naming `filename` """

    if not isinstance(users, dict) or not users:
        raise ValueError('{} should contain a non-empty {{username : infos}} mapping'.format(
            filename
        ))

    tokens = set()
    for username, infos in users.items():
        if not isinstance(infos, dict):
            raise ValueError('The user `{}` should be a mapping of its infos'.format(username))
        missing = [field for field in REQUIRED_FIELDS if not infos.get(field, None)]
        if missing:
            raise ValueError('The user `{}` is missing the required field(s) {}'.format(
                username, missing
            ))

        user_id = infos['user_id']
        if not isinstance(user_id, str) or not USER_ID_RE.match(user_id) or user_id.startswith(RESERVED_PREFIX):
            raise ValueError('The `user_id` of `{}` must match {} without the prefix `{}` (the rooms), got {!r}'.format(
                username, USER_ID_RE.pattern, RESERVED_PREFIX, user_id
            ))
        person = infos.get('person', None)
        if person is not None and (not isinstance(person, str) or not PERSON_RE.match(person)):
            raise ValueError('The `person` of `{}` is the id of a person, got {!r}'.format(username, person))
        invite = infos.get('invite', None)
        if invite is not None and not (
            isinstance(invite, dict) and isinstance(invite.get('hash', None), str) and
            isinstance(invite.get('expires', None), (int, float))
        ):
            raise ValueError('The `invite` of `{}` is `{{hash, expires}}`, got {!r}'.format(username, invite))
        if infos['token'] in tokens:
            raise ValueError('The token of `{}` is already used by another user !'.format(username))
        tokens.add(infos['token'])

    return users

class UsersFile:
    """
        The registry of a users file, read again whenever the file changes (its modification
        time) : an account added, removed or whose password changed applies without restarting
        the gateway. A file that became invalid is ignored (the last valid registry is kept)

        Arguments :
            - filename  : the json file (see `load_users`)
    """
    def __init__(self, filename = None):
        self.filename   = filename or os.environ.get('USERS_FILE', DEFAULT_USERS_FILE)

        self._lock  = threading.Lock()
        self._mtime = None
        self._users = None
        self._tokens    = (None, None)
        self.get()  # a missing or invalid file is an error at startup

    def get(self):
        """ The current registry (`{username : infos}`) """
        with self._lock:
            try:
                stat = os.stat(self.filename)
                # an atomic write replaces the file : a new inode, whatever the precision of the times
                mtime = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
                if mtime != self._mtime:
                    self._users, self._mtime = load_users(self.filename), mtime
                    logger.info('Users loaded from {} ({} accounts)'.format(self.filename, len(self._users)))
            except (OSError, ValueError) as e:
                if self._users is None: raise
                logger.error('The users file {} is unusable, keeping the previous one : {}'.format(
                    self.filename, e
                ))
            return self._users

    def tokens(self):
        """ The `WebPlatform.tokens` mapping of the current registry (see `to_tokens`), built again when it changes """
        users = self.get()
        with self._lock:
            if self._tokens[0] is not users:
                try:
                    self._tokens = (users, to_tokens(users))
                except ValueError as e:
                    if self._tokens[1] is None: raise
                    logger.error('The users file {} is unusable, keeping the previous tokens : {}'.format(self.filename, e))
            return self._tokens[1]

def to_tokens(users):
    """
        Build the `WebPlatform.tokens` mapping (`{token : {'user_id', 'user', 'is_admin'}}`) from the
        registry. The passwords are deliberately not part of it : the bot never authenticates a
        human, only a token forwarded by the gateway
    """
    tokens = {}
    for username, infos in users.items():
        if infos['token'] in tokens:
            raise ValueError('The token of `{}` is already used by another user !'.format(username))

        tokens[infos['token']] = {
            'user_id'   : infos['user_id'],
            'user'      : infos.get('name', username),
            'is_admin'  : infos.get('is_admin', False)
        }

    return tokens

class UsersStore:
    """
        The writer of a users file (the gateway, its command line) : every change is made under a lock (`_lock`, shared
        by every process writing the file), checked (`load_users`), then written atomically (aside, synced, moved onto
        the file, its previous version kept as `<file>.bak`) — a crash never leaves a partial file, two writers never
        lose a change. Its folder must be writable (e.g. `/etc/bots/accounts/`, owned by the user of the gateway).

        Arguments :
            - filename  : the users file (see `load_users`), its link followed (the folder of the real file is written)
    """
    def __init__(self, filename = None):
        self.filename   = os.path.realpath(filename or os.environ.get('USERS_FILE', DEFAULT_USERS_FILE))
        self.directory  = os.path.dirname(self.filename)
        stem = self.filename[: -len('.json')] if self.filename.endswith('.json') else self.filename
        self.retired_file   = stem + RETIRED_SUFFIX
        self.lock_file  = self.filename + '.lock'

    def read(self):
        """ `(users, retired)` : the registry and the ids of the deleted accounts """
        return load_users(self.filename), self.retired()

    def retired(self):
        """ The ids of the deleted accounts (a list) """
        if not os.path.exists(self.retired_file): return []
        with open(self.retired_file, 'r', encoding = 'utf-8') as file:
            retired = json.load(file)
        if not isinstance(retired, list) or not all(isinstance(user_id, str) for user_id in retired):
            raise ValueError('{} should contain a list of ids'.format(self.retired_file))
        return retired

    def update(self, fn):
        """
            Change the file : `fn(users, retired)` changes the registry and the retired ids in place (under the lock,
            read just before), its result returned. Nothing is written when it raises, or when nothing changed
        """
        with self.locked():
            users, retired = self.read()
            before_users, before_retired = json.dumps(users, sort_keys = True), list(retired)
            result = fn(users, retired)
            changed = json.dumps(users, sort_keys = True) != before_users
            # the registry written is a valid one (a check of the change of `fn`), before anything is written
            if changed: check_users(users, self.filename)
            # the retired ids first : a crash in between retires an id early, never gives an old one back
            if retired != before_retired: self._write(self.retired_file, sorted(set(retired)))
            if changed: self._write(self.filename, users, backup = True)
            return result

    @contextlib.contextmanager
    def locked(self):
        """ The lock of the file, shared by every process writing it """
        with open(self.lock_file, 'a') as lock:
            _lock(lock)
            try:
                yield
            finally:
                _unlock(lock)

    def _write(self, path, data, *, backup = False):
        """ Write `data` to `path`, readable by its owner only (the hashes and the tokens of the accounts). Windows has no
            such mode : the file is as private as its folder """
        content = json.dumps(data, indent = 4, ensure_ascii = False) + '\n'
        if backup and os.path.exists(path):
            with open(path, 'r', encoding = 'utf-8') as file: previous = file.read()
            _atomic_write(path + '.bak', previous)
        _atomic_write(path, content)

def new_account(user_id, name, *, token, by = None, person = None, is_admin = False, password = None):
    """ The entry of a new account (see the module docstring), `password` its hash """
    infos = {
        'name'      : name,
        'user_id'   : user_id,
        'is_admin'  : bool(is_admin),
        'token'     : token,
        'created'   : {'at' : int(time.time()), 'by' : by}
    }
    if person:      infos['person'] = person
    if password:    infos['password'] = password
    return infos

def new_invite(infos, by):
    """ Give a new invitation to the account `infos` (it replaces the previous one) : its code, kept nowhere """
    code, digest = generate_invite()
    infos['invite'] = {'hash' : digest, 'expires' : int(time.time()) + INVITE_TTL, 'by' : by}
    return code

def retire(users, username, retired):
    """ Remove the account `username` of `users` : its id joins `retired` unless another account shares it """
    user_id = users.pop(username)['user_id']
    if not any(infos['user_id'] == user_id for infos in users.values()): retired.append(user_id)

def account_problem(user_id, name, users, retired, *, person = None, reserved = (), guest = True, reuse = False):
    """
        Why the account `user_id` named `name` may not be added to `users` (a `Problem`), `None` when it may :
            - its id : `GUEST_ID_RE` for a guest (else `USER_ID_RE`), never a reserved one (`RESERVED_IDS`, `reserved` :
              e.g. the name of the assistant), never the id or the username of another account, never a retired one
              (unless `reuse`) ;
            - its name : a `clean_name`, never the name of another account nor of the assistant ;
            - its person : the id of a person (`PERSON_RE`).
    """
    pattern = GUEST_ID_RE if guest else USER_ID_RE
    reserved = {key for key in map(name_key, tuple(RESERVED_IDS) + tuple(reserved)) if key}
    if not isinstance(user_id, str) or not pattern.match(user_id) or user_id.startswith(RESERVED_PREFIX):
        return Problem('problems.id_format')
    elif name_key(user_id) in reserved:
        return Problem('problems.id_reserved')
    elif user_id in users or any(str(infos.get('user_id')) == user_id for infos in users.values()):
        return Problem('problems.id_taken')
    elif user_id in retired and not reuse:
        return Problem('problems.id_retired')

    if clean_name(name) is None or clean_name(name) != name:
        return Problem('problems.name_format', max = MAX_NAME_LENGTH)
    key = name_key(name)
    if key in reserved or any(name_key(infos.get('name', other)) == key for other, infos in users.items()):
        return Problem('problems.name_taken')

    if person is not None and (not isinstance(person, str) or not PERSON_RE.match(person)):
        return Problem('problems.person_invalid')
    return None

def _lock(file):
    """ Take the exclusive lock of `file` (an open file), waiting for it """
    if fcntl is not None: return fcntl.flock(file.fileno(), fcntl.LOCK_EX)
    while True:
        # the lock is the one of a byte, at the current position
        file.seek(0)
        try:
            return msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            if e.errno not in (errno.EACCES, errno.EDEADLK): raise
        time.sleep(LOCK_INTERVAL)

def _unlock(file):
    """ Release the lock of `file` (see `_lock`) """
    if fcntl is not None: return fcntl.flock(file.fileno(), fcntl.LOCK_UN)
    file.seek(0)
    msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)

def _replace(source, path):
    """ Move `source` onto `path`. Windows refuses it while `path` is open : tried again for `REPLACE_TIMEOUT` seconds """
    end = time.monotonic() + REPLACE_TIMEOUT
    while True:
        try:
            return os.replace(source, path)
        except PermissionError:
            if fcntl is not None or time.monotonic() >= end: raise
        time.sleep(LOCK_INTERVAL)

def _atomic_write(path, content, mode = 0o600):
    """ Write `content` to `path` : aside (mode `mode`), synced, moved onto `path`, the folder synced """
    directory = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir = directory, prefix = '.' + os.path.basename(path) + '.', suffix = '.tmp')
    try:
        if fcntl is not None: os.fchmod(fd, mode)
        with os.fdopen(fd, 'w', encoding = 'utf-8') as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        _replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError): os.remove(tmp)
        raise
    # a folder cannot be opened on Windows
    if fcntl is None: return
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
