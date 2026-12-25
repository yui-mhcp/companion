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

""" Tests for the PWA served by the bot itself on a single machine (:mod:`web.local`). """

import json

import pytest

pytest.importorskip('fastapi')
pytest.importorskip('httpx')

from fastapi import FastAPI, Request, Response, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from web.auth import TOKEN_HEADER
from web.local import mount_local

HOST    = 'localhost:8080'
ORIGIN  = 'http://' + HOST
TOKEN   = 'the-secret-token'

@pytest.fixture
def client():
    app = FastAPI()

    @app.api_route('/token', methods = ['GET', 'POST'])
    async def token(request : Request):
        return request.headers.getlist(TOKEN_HEADER)

    @app.get('/sandbox')
    async def sandbox():
        return Response(headers = {'Content-Security-Policy' : 'sandbox'})

    @app.websocket('/events')
    async def events(ws : WebSocket):
        await ws.accept()
        await ws.send_json(ws.headers.getlist(TOKEN_HEADER))

    mount_local(app, token = TOKEN, port = 8080, name = 'Totoro')
    return TestClient(app, base_url = ORIGIN)

def _open(client, ** headers):
    with client.websocket_connect('/events', headers = {'host' : HOST, ** headers}) as ws:
        return ws.receive_json()

def test_the_app_is_served_without_the_token(client):
    for path in ('/', '/config.js', '/status', '/sw.js', '/manifest.webmanifest', '/static/js/main.js'):
        response = client.get(path)
        assert response.status_code == 200, path
        assert TOKEN not in response.text and TOKEN not in str(response.headers), path

    config = client.get('/config.js').text
    assert json.loads(config[len('window.APP_CONFIG = '):].rstrip().rstrip(';'))['local'] is True
    assert client.get('/status').json() == {'state' : 'ready', 'can_wake' : False, 'is_admin' : False}

def test_the_token_is_added_to_the_requests_of_the_page(client):
    assert client.get('/token', headers = {'sec-fetch-site' : 'same-origin'}).json() == [TOKEN]
    # the one a client gives is replaced
    assert client.get('/token', headers = {TOKEN_HEADER : 'mine'}).json() == [TOKEN]
    assert _open(client, origin = ORIGIN) == [TOKEN]
    assert _open(client, host = '127.0.0.1:8080', origin = 'http://127.0.0.1:8080') == [TOKEN]

@pytest.mark.parametrize('headers', [
    {'host' : 'example.org:8080'}, {'host' : 'localhost'}, {'host' : 'localhost:9000'}, {'origin' : 'http://example.org'},
    {'origin' : 'http://localhost:9000'}, {'origin' : 'null'}, {'sec-fetch-site' : 'cross-site'},
    {'sec-fetch-site' : 'same-site'}
])
def test_another_site_is_refused(client, headers):
    assert client.get('/token', headers = headers).status_code == 403
    assert client.post('/token', headers = headers).status_code == 403

@pytest.mark.parametrize('headers', [
    {}, {'origin' : 'http://example.org'}, {'origin' : 'null'}, {'host' : 'example.org:8080', 'origin' : 'http://example.org:8080'}
])
def test_the_socket_of_another_site_is_refused(client, headers):
    with pytest.raises(WebSocketDisconnect): _open(client, ** headers)

def test_a_link_of_another_site_opens_the_page(client):
    headers = {'sec-fetch-site' : 'cross-site', 'sec-fetch-mode' : 'navigate', 'sec-fetch-dest' : 'document'}
    assert client.get('/', headers = headers).status_code == 200
    assert client.post('/token', headers = headers).status_code == 403
    assert client.get('/', headers = {** headers, 'sec-fetch-dest' : 'iframe'}).status_code == 403

def test_the_policy_of_the_pages(client):
    headers = client.get('/').headers
    assert "script-src 'self'" in headers['content-security-policy'] and 'ws://' + HOST in headers['content-security-policy']
    assert headers['x-frame-options'] == 'DENY'
    # the stricter policy of a route is kept
    assert client.get('/sandbox').headers.get_list('content-security-policy') == ['sandbox']
