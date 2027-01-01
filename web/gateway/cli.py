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

""" The command line of a gateway : run it, or manage its accounts. """

import os
import sys
import logging

from ..auth import generate_token, hash_password, password_problem
from ..users import INVITE_TTL, UsersFile, UsersStore, account_problem, clean_name, load_users, new_account, new_invite, retire
from .app import WAKE_ALL, create_gateway

logger = logging.getLogger(__name__)

DEFAULT_PORT    = 8080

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
              `web/static/` or an absolute path), `THEME` (a theme of `web/static/themes/`), `AVATAR_DIR` (the folder
              of the 3D avatar, `web/avatar.py` : none by default), `APP_LANG` (overrides `lang`, the
              language of the interface : `web/locales/`, English by default), `ACCOUNTS_SECRET` (the secret
              shared with the bot : the accounts are pushed to it), `COOKIE_SECURE`, `HOST`, `PORT`,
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
        avatar  = os.environ.get('AVATAR_DIR') or None,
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
        return new_invite(users[username], 'cli') if invite else None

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
        are. Every session cookie of the account is revoked (it is bound to the password). The running gateway takes
        the change at once.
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
        if username not in users: raise ValueError('No account `{}` in {}'.format(username, store.filename))
        if len(users) == 1: raise ValueError('The last account of {} is never deleted'.format(store.filename))
        retire(users, username, retired)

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

def _setup_logging(level = logging.INFO):
    """ Show the messages of the `web` package (logins, wake-ups, reloads of the users file) in the logs of the
        service, formatted like the lines of uvicorn, which only configures its own loggers """
    package = logging.getLogger(__name__.partition('.')[0])
    if not package.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(levelname)s:     %(message)s'))
        package.addHandler(handler)
    package.setLevel(level)
    # the handler above is the only one : never printed twice if the root logger gets one
    package.propagate = False
