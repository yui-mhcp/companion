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

""" Tests for the users registry (:mod:`web.users`) : what the bot receives of it, the checks of a new account, and its
writer (atomic, locked, checked, private). """

import os
import json
import types
import errno
import threading

import pytest

from web import users as users_module
from web.users import (
    UsersFile, UsersStore, account_problem, check_users, clean_name, public_accounts, registry_digest, token_digest
)

USERS = {
    'anna' : {'user_id' : 'anna', 'name' : 'Anna', 'token' : 'token-anna', 'password' : 'scrypt$x', 'is_admin' : True},
    'pazu'   : {'user_id' : 'pazu', 'token' : 'token-pazu', 'invite' : {'hash' : 'h', 'expires' : 1}, 'person' : 'robert'}
}

def _path(tmp_path, users = USERS):
    path = tmp_path / 'users.json'
    path.write_text(json.dumps(users))
    return str(path)


def test_the_bot_receives_neither_passwords_nor_tokens():
    accounts = public_accounts(USERS)
    text = json.dumps(accounts)
    assert 'token-anna' not in text and 'scrypt' not in text and '"h"' not in text
    assert {account['user_id'] : account for account in accounts}['pazu'] == {
        'user_id' : 'pazu', 'name' : 'pazu', 'is_admin' : False, 'token_sha256' : token_digest('token-pazu'), 'person' : 'robert'
    }

def test_the_digest_of_a_registry_ignores_the_order_of_the_users():
    reversed_users = dict(reversed(list(USERS.items())))
    assert registry_digest(public_accounts(USERS)) == registry_digest(public_accounts(reversed_users))
    assert registry_digest(public_accounts(USERS)) != registry_digest(public_accounts({'anna' : USERS['anna']}))

@pytest.mark.parametrize('name, expected', (
    ('  Jean   Paul ', 'Jean Paul'), ("D'Artagnan-Élise", "D'Artagnan-Élise"), ('Ѕophie', None), ('Pazu<script>', None),
    ('', None), ('x' * 33, None), ('-Pazu', None), ('Pazu2', None)
))
def test_a_name_is_made_of_latin_letters(name, expected):
    assert clean_name(name) == expected

def test_a_new_account_is_checked():
    assert account_problem('sophie', 'Sophie', USERS, []) is None
    assert account_problem('sophie', 'Sophie', USERS, ['sophie']) is not None
    assert account_problem('sophie', 'Sophie', USERS, ['sophie'], reuse = True) is None
    assert account_problem('sophie', 'ANNA', USERS, []) is not None
    assert account_problem('sophie', 'Totoro', USERS, [], reserved = ('Totoro', )) is not None
    assert account_problem('Sophie', 'Sophie', USERS, [], guest = False) is None

@pytest.mark.parametrize('infos', (
    'not a mapping', {'user_id' : 'sophie'}, {'user_id' : 'sophie', 'token' : 'token-anna'},
    {'user_id' : 'sophie', 'token' : 't', 'person' : 'a person'}, {'user_id' : 'sophie', 'token' : 't', 'invite' : 'code'}
))
def test_an_invalid_registry_is_refused(infos):
    with pytest.raises(ValueError):
        check_users({** USERS, 'sophie' : infos})


def test_a_change_is_written_atomically_and_privately(tmp_path):
    path = _path(tmp_path)
    store = UsersStore(path)

    store.update(lambda users, retired: users['anna'].update(name = 'Marnie'))
    assert json.loads(open(path).read())['anna']['name'] == 'Marnie'
    assert json.loads(open(path + '.bak').read())['anna']['name'] == 'Anna'
    if os.name == 'posix':
        for file in (path, path + '.bak'): assert os.stat(file).st_mode & 0o077 == 0
    assert not [name for name in os.listdir(tmp_path) if name.endswith('.tmp')]

def test_an_invalid_change_writes_nothing(tmp_path):
    path = _path(tmp_path)
    before = open(path).read()

    def invalid(users, retired):
        users['sophie'] = {'user_id' : 'room-sophie', 'token' : 't'}
        retired.append('sophie')
    with pytest.raises(ValueError):
        UsersStore(path).update(invalid)
    assert open(path).read() == before and UsersStore(path).retired() == []

def test_the_writers_never_lose_a_change(tmp_path):
    store = UsersStore(_path(tmp_path))

    def add(i):
        store.update(lambda users, retired: users.__setitem__('user{}'.format(i), {'user_id' : 'user{}'.format(i), 'token' : 't{}'.format(i)}))
    threads = [threading.Thread(target = add, args = (i, )) for i in range(8)]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    assert {'user{}'.format(i) for i in range(8)} <= set(store.read()[0])

@pytest.mark.skipif(os.name != 'posix', reason = 'a fake of the module of Windows')
def test_the_writers_never_lose_a_change_on_windows(tmp_path, monkeypatch):
    """ The lock of a byte, without waiting, and a replacement refused while the file is read """
    guard, owners, refused = threading.Lock(), {}, []

    def locking(fd, mode, size):
        key = os.fstat(fd).st_ino
        with guard:
            if mode == 'unlock':
                assert owners.pop(key) == fd
            elif key in owners:
                raise OSError(errno.EACCES, 'locked')
            else:
                owners[key] = fd

    replace = os.replace
    def busy(source, path):
        if len(refused) < 3:
            refused.append(path)
            raise PermissionError(errno.EACCES, 'in use')
        return replace(source, path)

    monkeypatch.setattr(users_module, 'fcntl', None)
    monkeypatch.setattr(users_module, 'msvcrt', types.SimpleNamespace(
        locking = locking, LK_NBLCK = 'lock', LK_UNLCK = 'unlock'
    ), raising = False)
    monkeypatch.setattr(users_module.os, 'replace', busy)

    test_the_writers_never_lose_a_change(tmp_path)
    assert len(refused) == 3 and not owners

    # a file never released is an error, and nothing is left aside
    refused.clear()
    monkeypatch.setattr(users_module, 'REPLACE_TIMEOUT', 0.)
    with pytest.raises(PermissionError): UsersStore(str(tmp_path / 'users.json')).update(lambda users, retired: users.pop('pazu'))
    assert not owners and not [name for name in os.listdir(tmp_path) if name.endswith('.tmp')]

def test_the_store_writes_the_real_file_of_a_link(tmp_path):
    real = tmp_path / 'accounts'
    real.mkdir()
    path = _path(real)
    link = tmp_path / 'users.json'
    try:
        link.symlink_to(path)
    except OSError:
        pytest.skip('needs the right to create a link')

    UsersStore(str(link)).update(lambda users, retired: users['anna'].update(name = 'Marnie'))
    assert os.path.islink(link) and json.loads(open(link).read())['anna']['name'] == 'Marnie'

def test_a_reader_sees_an_atomic_change(tmp_path):
    path = _path(tmp_path)
    users = UsersFile(path)
    assert users.get()['anna']['name'] == 'Anna'
    UsersStore(path).update(lambda users, retired: users['anna'].update(name = 'Marnie'))
    assert users.get()['anna']['name'] == 'Marnie'
