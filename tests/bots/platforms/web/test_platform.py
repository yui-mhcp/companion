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

""" Tests for :mod:`bots.platforms.web`, restricted to what needs no server.

`fastapi` / `uvicorn` are imported lazily (by `app` / `serve`), so the identity resolution and the `Message` mapping are
testable on their own. The served API is tested in `test_platform_api.py`.
"""

import pytest

from bots.core.bot import Bot
from bots.core.people import People
from bots.platforms.web.session import WebSession
from bots.platforms.web.platform import WebPlatform


TOKENS = {
    'secret-admin'  : {'user_id' : 'root',  'user' : 'Root', 'is_admin' : True},
    'secret-guest'  : {'user_id' : 'guest'}
}

@pytest.fixture(name = 'platform')
def _platform(tmp_path):
    platform = WebPlatform(tokens = TOKENS)
    Bot(name = 'test', directory = str(tmp_path), platforms = [platform])
    return platform


# --- identity ----------------------------------------------------------------------

def test_admin_ids_derived_from_tokens(platform):
    assert platform.admin_ids == ('root', )
    assert WebPlatform.admin_accounts(TOKENS) == ['web:root']

def test_authenticate_valid_token(platform, asserts):
    session = platform._open_session('secret-admin', ws = None)

    assert isinstance(session, WebSession)
    asserts.assert_equal('root', session.user_id)
    asserts.assert_equal('Root', session.user)
    assert session.is_admin

def test_authenticate_defaults_user_to_id(platform, asserts):
    session = platform._open_session('secret-guest', ws = None)
    asserts.assert_equal('guest', session.user)
    assert not session.is_admin

def test_an_admin_person_is_an_admin_session(tmp_path):
    platform = WebPlatform(tokens = TOKENS)
    people   = People({'anna' : ['web:guest', 'discord:7']}, admin_accounts = ['discord:7'])
    Bot(name = 'test', directory = str(tmp_path), people = people, platforms = [platform])
    assert platform._open_session('secret-guest', ws = None).is_admin

@pytest.mark.parametrize('token', ('unknown', '', None))
def test_authenticate_rejects(platform, token):
    assert platform._open_session(token, ws = None) is None

def test_sessions_get_distinct_ids(platform):
    a, b = platform._open_session('secret-admin', None), platform._open_session('secret-admin', None)
    assert a.id != b.id

def test_message_ids_are_sequential(platform, asserts):
    session = platform._open_session('secret-admin', ws = None)

    asserts.assert_equal([1, 2, 3], [session.next_message_id() for _ in range(3)])


# --- Message mapping ---------------------------------------------------------------

def test_to_message(platform, asserts):
    session = platform._open_session('secret-admin', ws = None)
    message = platform._to_message(session, '/talk', data = {'rate' : 16000})

    asserts.assert_equal('/talk', message.text)
    asserts.assert_equal('root', message.user_id)
    # one channel per user : conversation, documents and RAG directories are derived from it
    asserts.assert_equal('root', message.channel_id)
    asserts.assert_equal({'rate' : 16000}, message.data)
    assert message.context is session and message.platform == 'web'
    assert message.server_id is None
    assert message.is_dm

def test_to_message_defaults(platform, asserts):
    message = platform._to_message(platform._open_session('secret-guest', ws = None))

    asserts.assert_equal('', message.text)
    asserts.assert_equal([], message.files)
    asserts.assert_equal({}, message.data)

def test_message_data_is_per_instance(platform):
    # `data` uses a `default_factory` : two messages must not share the same dict
    a = platform._to_message(platform._open_session('secret-guest', ws = None), 'a')
    b = platform._to_message(platform._open_session('secret-guest', ws = None), 'b')

    a.data['k'] = 1
    assert 'k' not in b.data


# --- the conversations of the platform ------------------------------------------------

def test_every_account_is_a_known_conversation(platform):
    origins = platform.known_origins()
    assert [(o.platform, o.user_id, o.channel_id, o.is_dm) for o in origins] == [
        ('web', 'root', 'root', True), ('web', 'guest', 'guest', True)
    ]

def test_a_session_lives_as_long_as_its_token(platform):
    session = platform._open_session('secret-guest', ws = None)
    assert platform.sessions.is_valid(session)
    session.token = 'unknown'
    assert not platform.sessions.is_valid(session)

def test_the_tokens_may_be_read_again_at_each_use(tmp_path):
    tokens   = dict(TOKENS)
    platform = WebPlatform(tokens = lambda: tokens)
    Bot(name = 'test', directory = str(tmp_path), platforms = [platform])
    session  = platform._open_session('secret-guest', ws = None)
    del tokens['secret-guest']
    assert platform.sessions.account_of('secret-guest') is None and not platform.sessions.is_valid(session)
