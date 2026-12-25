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

""" Tests for the accounts of the web platform (:mod:`bots.platforms.web.accounts`) : the reception of the accounts pushed
by the gateway (signed, never replayed), the people of the new accounts (never someone else), the tokens known by their
digests only, the `persons` request of the admins, and the headers of the files of the threads. """

import json
import secrets

import pytest

pytest.importorskip('fastapi')
pytest.importorskip('httpx')

from fastapi.testclient import TestClient

from bots.core.bot import Bot
from bots.core.people import People
from bots.platforms.web import WebAccounts, WebPlatform, protocol
from bots.platforms.web.accounts import (
    PERSON_HAS_ACCOUNT, PERSON_PROTECTED, PERSON_UNKNOWN, PUSH, REPLY, SIGNATURE_HEADER, STATE, TAKEN, signature,
    token_digest
)

SECRET  = 'a shared secret of at least 32 characters'
KEY     = SECRET.encode('utf-8')

def _account(user_id, token, ** extra):
    return {'user_id' : user_id, 'name' : user_id.capitalize(), 'is_admin' : False, 'token_sha256' : token_digest(token), ** extra}

ROOT = {** _account('root', 'token-root'), 'is_admin' : True}

class Tables:
    """ The `update_tables` and `known_names` hooks of the agent : the names it was given, those it knew """
    def __init__(self, taken = (), known = None):
        self.names  = dict(known or {})
        self.taken  = set(taken)

    def known_names(self, ids):
        return {id : self.names[id] for id in ids if id in self.names}

    def set_bot(self, bot):
        self.bot = bot

    async def update_tables(self, names = None, channels = None, *, overwrite = True):
        skipped = {person : name for person, name in (names or {}).items() if name in self.taken}
        self.names.update({person : name for person, name in (names or {}).items() if person not in skipped})
        return {'added' : {'names' : list(self.names)}, 'skipped' : skipped}

def _bot(tmp_path, accounts = None, people = None, secret = SECRET, tables = None):
    """ `(bot, accounts, client)` : a bot whose people are `people` (a table `accounts` on disk) """
    table = tmp_path / 'accounts.json'
    table.write_text(json.dumps(people or {'root' : ['web:root'], 'pazu' : ['discord:123'], 'howl' : ['discord:9']}))
    registry = WebAccounts(str(tmp_path / 'web_accounts.json'), secret = secret, initial = accounts or [ROOT])
    platform = WebPlatform(accounts = registry)
    bot = Bot(
        name = 'Totoro', directory = str(tmp_path), platforms = [platform], features = [tables or Tables()],
        people = People(str(table), presence = ['howl'] if 'howl' in (people or {'howl' : 1}) else None,
                        admin_accounts = registry.admin_accounts())
    )
    return bot, registry, TestClient(platform.app)

def _state(client):
    challenge = secrets.token_hex(16)
    response = client.get('/internal/accounts', params = {'challenge' : challenge})
    assert response.headers[SIGNATURE_HEADER] == signature(KEY, STATE, challenge, response.content)
    return response.json()

def _push(client, accounts, nonce = None, key = KEY):
    nonce = nonce or _state(client)['nonce']
    body = json.dumps({'nonce' : nonce, 'accounts' : accounts}).encode('utf-8')
    response = client.put('/internal/accounts', content = body, headers = {SIGNATURE_HEADER : signature(key, PUSH, body)})
    if response.status_code == 200:
        assert response.headers[SIGNATURE_HEADER] == signature(KEY, REPLY, nonce, response.content)
    return response

def _refused(response):
    return {item['user_id'] : item['code'] for item in response.json()['refused']}


# --- the reception -------------------------------------------------------------------------------

def test_a_pushed_account_gets_its_person_and_its_token(tmp_path):
    tables = Tables()
    bot, registry, client = _bot(tmp_path, tables = tables)
    response = _push(client, [ROOT, _account('sophie', 'token-sophie')])

    assert response.status_code == 200 and response.json()['refused'] == []
    assert response.json()['digest'] == registry.digest() == _state(client)['digest']
    assert bot.people.person_of('web', 'sophie') == 'sophie' and tables.names == {'sophie' : 'Sophie'}
    assert json.loads((tmp_path / 'accounts.json').read_text())['sophie'] == ['web:sophie']
    # the copy keeps the digests only
    assert 'token-sophie' not in (tmp_path / 'web_accounts.json').read_text()
    with client.websocket_connect('/events', headers = {'x-token' : 'token-sophie'}) as ws:
        assert json.loads(ws.receive()['text'])['type'] == 'hello'

def test_a_token_is_known_by_its_digest_only(tmp_path):
    bot, registry, client = _bot(tmp_path)
    with client.websocket_connect('/events', headers = {'x-token' : token_digest('token-root')}) as ws:
        assert json.loads(ws.receive()['text'])['code'] == protocol.UNAUTHENTICATED

@pytest.mark.parametrize('key', (b'another secret of at least 32 characters', b''))
def test_a_push_not_signed_with_the_secret_is_refused(tmp_path, key):
    bot, registry, client = _bot(tmp_path)
    assert _push(client, [ROOT, _account('mallory', 'token-mallory')], key = key).status_code == 403
    assert bot.people.person_of('web', 'mallory') is None and len(registry) == 1

def test_a_push_is_never_replayed(tmp_path):
    bot, registry, client = _bot(tmp_path)
    nonce = _state(client)['nonce']
    assert _push(client, [ROOT, _account('sophie', 'token-sophie')], nonce = nonce).status_code == 200
    # the old registry (without sophie) sent again with its nonce : refused
    assert _push(client, [ROOT], nonce = nonce).status_code == 409
    assert _push(client, [ROOT], nonce = 'unknown').status_code == 409
    assert token_digest('token-sophie') in registry.tokens()

@pytest.mark.parametrize('accounts', (
    'not a list', [{'user_id' : 'room-x', 'name' : 'X', 'is_admin' : False, 'token_sha256' : '0' * 64}],
    [{** ROOT, 'token' : 'raw'}], [ROOT, ROOT], [{** ROOT, 'name' : 'Root\nSystem'}], [{** ROOT, 'is_admin' : 'yes'}]
))
def test_an_invalid_registry_is_refused(tmp_path, accounts):
    bot, registry, client = _bot(tmp_path)
    assert _push(client, accounts).status_code == 400
    assert registry.accounts == [ROOT]

def test_a_push_is_bounded(tmp_path):
    bot, registry, client = _bot(tmp_path)
    response = client.put('/internal/accounts', content = b'x' * (300 * 1024), headers = {SIGNATURE_HEADER : 'x'})
    assert response.status_code == 413

def test_without_secret_nothing_is_received(tmp_path):
    bot, registry, client = _bot(tmp_path, secret = None)
    assert client.get('/internal/accounts', params = {'challenge' : '0' * 32}).status_code == 404
    assert client.put('/internal/accounts', content = b'{}').status_code in (404, 405)

def test_a_short_secret_is_refused():
    with pytest.raises(ValueError):
        WebAccounts(None, secret = 'short')


# --- the people of the new accounts ----------------------------------------------------------------

def test_an_id_is_never_mistaken_for_an_existing_person(tmp_path):
    """ `pazu` is a person known on Discord : a new account `pazu` is refused until it is mapped by hand """
    bot, registry, client = _bot(tmp_path)
    response = _push(client, [ROOT, _account('pazu', 'token-pazu')])

    assert _refused(response) == {'pazu' : TAKEN}
    assert bot.people.person_of('web', 'pazu') is None and token_digest('token-pazu') not in registry.tokens()
    with client.websocket_connect('/events', headers = {'x-token' : 'token-pazu'}) as ws:
        assert json.loads(ws.receive()['text'])['code'] == protocol.UNAUTHENTICATED

def test_an_account_created_for_a_person_joins_it(tmp_path):
    bot, registry, client = _bot(tmp_path)
    response = _push(client, [ROOT, _account('bobby', 'token-bobby', person = 'pazu')])

    assert response.json()['refused'] == [] and bot.people.person_of('web', 'bobby') == 'pazu'
    assert token_digest('token-bobby') in registry.tokens()
    # a mapping is never changed by a push
    _push(client, [ROOT, _account('bobby', 'token-bobby', person = 'root')])
    assert bot.people.person_of('web', 'bobby') == 'pazu'

@pytest.mark.parametrize('person, code', (
    ('root', PERSON_PROTECTED), ('howl', PERSON_PROTECTED), ('nobody', PERSON_UNKNOWN)
))
def test_an_account_never_joins_a_protected_or_unknown_person(tmp_path, person, code):
    bot, registry, client = _bot(tmp_path)
    response = _push(client, [ROOT, _account('sophie', 'token-sophie', person = person)])
    assert _refused(response) == {'sophie' : code} and token_digest('token-sophie') not in registry.tokens()

def test_a_person_gets_one_account_of_the_app(tmp_path):
    bot, registry, client = _bot(tmp_path)
    accounts = [ROOT, _account('pazu1', 'token-1', person = 'pazu'), _account('pazu2', 'token-2', person = 'pazu')]
    assert _refused(_push(client, accounts)) == {'pazu2' : PERSON_HAS_ACCOUNT}

def test_a_taken_name_is_not_given(tmp_path):
    tables = Tables(taken = ('Sophie', ))
    bot, registry, client = _bot(tmp_path, tables = tables)
    response = _push(client, [ROOT, _account('sophie', 'token-sophie')])
    assert response.json()['names'] == ['sophie'] and tables.names == {}

def test_the_admins_ask_which_people_an_account_may_be_created_for(tmp_path):
    """ By the name the agent knows them by : the one of their person, else of one of their accounts """
    people = {'root' : ['web:root'], 'pazu' : ['discord:123'], 'mei' : ['discord:7'], 'howl' : ['discord:9']}
    tables = Tables(known = {'123' : 'Pazu', 'howl' : 'Howl'})
    bot, registry, client = _bot(tmp_path, accounts = [ROOT, _account('guest', 'token-guest')], people = people, tables = tables)
    with client.websocket_connect('/events', headers = {'x-token' : 'token-root'}) as ws:
        ws.receive()
        ws.send_text(json.dumps({'type' : 'accounts', 'action' : 'persons', 'ref' : 'q1'}))
        reply = json.loads(ws.receive()['text'])
    assert reply['type'] == 'reply' and reply['data'] == {'persons' : [
        {'id' : 'mei', 'platforms' : ['discord'], 'name' : None}, {'id' : 'pazu', 'platforms' : ['discord'], 'name' : 'Pazu'}
    ]}

    with client.websocket_connect('/events', headers = {'x-token' : 'token-guest'}) as ws:
        ws.receive()
        ws.send_text(json.dumps({'type' : 'accounts', 'action' : 'persons', 'ref' : 'q1'}))
        assert json.loads(ws.receive()['text'])['code'] == 'unauthorized'


# --- the files of the threads ----------------------------------------------------------------------

@pytest.mark.parametrize('extension, name, disposition, sandboxed', (
    ('html', 'page.html', 'attachment', True), ('png', None, 'inline', True), ('pdf', 'doc.pdf', 'inline', False),
    ('docx', 'doc.docx', 'attachment', True), ('txt', 'notes.txt', 'inline', True)
))
def test_a_file_is_served_passively(tmp_path, extension, name, disposition, sandboxed):
    """ A file written by a user never runs in the origin of the app (e.g. an html page opened by an admin) """
    bot, registry, client = _bot(tmp_path)
    content = b'<script>fetch("/accounts")</script>'
    file_id = protocol.upload_id(content)
    bot.document_manager.save_upload('root', 'root', file_id, content, extension, name = name)

    response = client.get('/files/{}'.format(file_id), headers = {'x-token' : 'token-root'})
    assert response.status_code == 200 and response.headers['content-disposition'].startswith(disposition)
    assert response.headers['x-content-type-options'] == 'nosniff'
    assert ('sandbox' in response.headers.get('content-security-policy', '')) is sandboxed
