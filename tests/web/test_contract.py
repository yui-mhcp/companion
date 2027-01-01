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

""" The contract between the bot (`bots.platforms.web`) and the web front-end (`web`) : the two packages never import each
other, the values they share are duplicated on purpose and kept equal here. """

import os
import re

from bots.core import events
from bots.platforms.web import protocol
from bots.platforms.web import rooms
from web import STATIC_DIR, auth, users
from web.i18n import Locale

def _js(name):
    with open(os.path.join(STATIC_DIR, 'js', name), 'r', encoding = 'utf-8') as file:
        return file.read()

def test_an_account_id_is_a_channel_and_never_a_room():
    assert users.USER_ID_RE.pattern == protocol.CHANNEL_RE.pattern
    assert users.RESERVED_PREFIX == protocol.ROOM_PREFIX

def test_the_token_header_of_the_proxy():
    assert auth.TOKEN_HEADER.lower() == protocol.TOKEN_HEADER.lower()

def test_the_front_end_speaks_the_protocol_of_the_bot():
    version = re.search(r'export const PROTOCOL_VERSION = (\d+);', _js('net/protocol.js'))
    assert version is not None and int(version.group(1)) == protocol.PROTOCOL_VERSION

def test_the_front_end_knows_the_close_of_an_inactive_session():
    reason = re.search(r'const INACTIVITY = "(\w+)";', _js('state/thread.js'))
    assert reason is not None and reason.group(1) == events.INACTIVITY

def test_every_error_code_has_a_text():
    codes = {
        events.INTERNAL_ERROR, events.QUOTA, events.EMPTY_INPUT, events.UNAUTHORIZED, events.LOADING_FAILED, events.DOWNLOAD_FAILED,
        events.UNKNOWN_PROFILE, events.INVALID_EXCHANGE, events.DUPLICATE_EXCHANGE, events.UNSUPPORTED_MODALITY,
        events.UNKNOWN_ATTACHMENT, events.UNAVAILABLE, events.TOO_LONG, events.LOCKED, events.ASLEEP,
        events.UNKNOWN_CONVERSATION, events.UNKNOWN_LINE, events.NOT_RETRACTABLE, events.NOT_SHAREABLE,
        events.INNER_CLOSED, events.INNER_STATUS, events.INNER_BUSY, events.INNER_EDITS, events.INNER_STALE,
        events.INNER_REVIEW,
        protocol.INVALID_FRAME, protocol.INVALID_MESSAGE, protocol.UNKNOWN_TYPE, protocol.UNAUTHENTICATED,
        protocol.UNSUPPORTED, protocol.INVALID_UPLOAD, protocol.INTERNAL, rooms.UNKNOWN_ROOM, rooms.UNKNOWN_ACCOUNT
    }
    texts = set(Locale().get('errors'))
    assert codes <= texts, sorted(codes - texts)

def test_the_stages_of_a_loading():
    from bots.core import resources
    from runtimes.runtime import DOWNLOAD

    assert resources.DOWNLOAD == DOWNLOAD
    for name in ('state/progress.js', 'app/header.js', 'views/thread/loading.js'):
        assert set(re.findall(r'stage [!=]== "(\w+)"', _js(name))) == {DOWNLOAD}, name

def test_the_accounts_are_signed_and_digested_alike():
    from bots.platforms.web import accounts as bot_accounts
    from web import sync

    assert sync.SIGNATURE_HEADER == bot_accounts.SIGNATURE_HEADER
    assert (sync.STATE, sync.PUSH, sync.REPLY) == (bot_accounts.STATE, bot_accounts.PUSH, bot_accounts.REPLY)
    assert sync.MIN_SECRET_LENGTH == bot_accounts.MIN_SECRET_LENGTH
    key = b'k' * 32
    assert sync.signature(key, sync.PUSH, b'body') == bot_accounts.signature(key, bot_accounts.PUSH, b'body')
    # the parts of a message are delimited : no two messages share a signature
    assert sync.signature(key, sync.STATE, 'ab', 'c') != sync.signature(key, sync.STATE, 'a', 'bc')
    assert users.token_digest('t') == bot_accounts.token_digest('t')
    registry = users.public_accounts({'anna' : {'user_id' : 'anna', 'token' : 't', 'person' : 'al'}})
    assert users.registry_digest(registry) == bot_accounts.registry_digest(registry)
    assert users.PERSON_RE.pattern == bot_accounts._PERSON_RE.pattern

def test_every_refusal_of_an_account_has_a_text():
    from bots.platforms.web import accounts as bot_accounts

    codes = {
        bot_accounts.TAKEN, bot_accounts.RESERVED, bot_accounts.PERSON_UNKNOWN, bot_accounts.PERSON_PROTECTED,
        bot_accounts.PERSON_HAS_ACCOUNT, bot_accounts.UNMAPPED
    }
    assert codes == set(Locale().get('accounts.refusals'))

def test_the_front_end_checks_the_accounts_like_the_gateway():
    from web import auth
    view = _js('views/panels/accounts.js')
    assert 'const ID_RE = /{}/;'.format(users.GUEST_ID_RE.pattern) in view
    with open(os.path.join(STATIC_DIR, 'invite.js'), 'r', encoding = 'utf-8') as file:
        assert 'const MIN_LENGTH = {};'.format(auth.MIN_PASSWORD_LENGTH) in file.read()

def test_the_gateway_pushes_its_accounts_to_the_bot(tmp_path):
    """ The client of the gateway (`web.sync`) and the reception of the bot (`bots.platforms.web.accounts`) """
    import json
    import asyncio

    from fastapi.testclient import TestClient

    from bots.core.bot import Bot
    from bots.core.people import People
    from bots.platforms.web import WebAccounts, WebPlatform
    from web.sync import AccountsSync

    secret = 'a shared secret of at least 32 characters'
    registry = {
        'root'  : {'user_id' : 'root', 'name' : 'Root', 'token' : 'token-root', 'is_admin' : True},
        'sophie' : {'user_id' : 'sophie', 'name' : 'Sophie', 'token' : 'token-sophie'}
    }
    table = tmp_path / 'accounts.json'
    table.write_text(json.dumps({'root' : ['web:root']}))
    received = WebAccounts(str(tmp_path / 'web_accounts.json'), secret = secret, initial = [])
    platform = WebPlatform(accounts = received)
    Bot(name = 'Totoro', directory = str(tmp_path), platforms = [platform], people = People(str(table)))
    bot = TestClient(platform.app)

    sync = AccountsSync('http://bot', secret, lambda: registry)
    def request(method, path, data = None, headers = None):
        response = bot.request(method, path, content = data, headers = headers)
        if response.status_code != 200: raise RuntimeError(response.status_code)
        return response.content, response.headers
    sync._request = request

    state = asyncio.run(sync.sync())
    assert state['state'] == 'ok' and state['refused'] == {}
    assert set(received.tokens()) == {users.token_digest('token-root'), users.token_digest('token-sophie')}

    # nothing changed : nothing pushed
    pushes = []
    sync._request = lambda method, path, data = None, headers = None: (pushes.append(method), request(method, path, data, headers))[1]
    assert asyncio.run(sync.sync())['state'] == 'ok' and pushes == ['GET']

    # a bot answering with another secret is never believed
    forged = AccountsSync('http://bot', 'another secret of at least 32 characters', lambda: registry)
    forged._request = request
    assert asyncio.run(forged.sync())['state'] == 'error'

def test_the_front_end_draws_every_block_and_every_icon_of_a_view():
    from models.nlu.tools import views

    blocks, icons = _js('views/blocks.js'), _js('core/icons.js')
    assert set(re.findall(r'^    case "(\w+)": return', blocks, re.M)) == set(views.BLOCK_TYPES)
    assert set(re.findall(r'^  (\w+): part\(', icons, re.M)) == set(views.ICONS)
    assert set(re.findall(r'"(\w+)"', re.search(r'const TONES = \[(.*?)\]', blocks).group(1))) == {tone for tone in views.TONES if tone}
