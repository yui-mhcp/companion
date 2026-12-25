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

""" Tests for the local companion (`companion.py`) : a config, its bot and its page, without loading a model. """

import json

import pytest

pytest.importorskip('fastapi')
pytest.importorskip('httpx')

from fastapi.testclient import TestClient

import companion

from bots.platforms.web import protocol
from web.local import HOST

CONFIG = """
templates: persona.yaml
roles:
  conversation:
    model: {{name: tiny, runtime: llama_cpp, path: '{path}', lang: fr}}
    gen_params: {{task: companion, agent: Totoro}}
"""
URL     = 'http://127.0.0.1:9000'

@pytest.fixture
def config(tmp_path):
    def write(path = URL):
        file = tmp_path / 'config.yaml'
        file.write_text(CONFIG.format(path = path))
        return str(file)
    return write

def test_the_companion_of_a_config(config):
    bot = companion.build_companion(config(), port = 8123)
    web = bot.platforms['web']

    assert (bot.name, bot.lang, bot.directory) == ('Totoro', 'fr', 'data/totoro')
    # without login : never on the network
    assert (web.host, web.port) == (HOST, 8123) == ('127.0.0.1', 8123)

def test_its_page_talks_to_the_bot(config, tmp_path):
    bot     = companion.build_companion(config(), data = str(tmp_path / 'data'), user = 'Anna')
    origin  = 'http://localhost:{}'.format(companion.DEFAULT_PORT)
    with TestClient(bot.platforms['web'].app, base_url = origin) as client:
        # in the language of the companion (`model.lang`)
        assert '<title>Totoro</title>' in client.get('/').text and '<html lang="fr"' in client.get('/').text
        headers = {'host' : origin[len('http://') :], 'origin' : origin}
        with client.websocket_connect('/events', headers = headers) as ws:
            hello = json.loads(ws.receive_text())

    assert (hello['type'], hello['protocol'], hello['user']) == ('hello', protocol.PROTOCOL_VERSION, 'Anna')
    assert {name : infos['loadable'] for name, infos in hello['profiles'].items()} == {'text' : True}

def test_each_start_has_its_token(config):
    tokens = [set(companion.build_companion(config()).platforms['web'].tokens) for _ in range(2)]
    assert not tokens[0] & tokens[1]

def test_a_wrong_start_is_explained(config, monkeypatch, capsys):
    monkeypatch.setenv('LLAMA_SERVER', '/missing/llama-server')
    for path, reason in ((config('user/model'), 'llama-server'), ('missing.yaml', 'missing.yaml')):
        with pytest.raises(SystemExit): companion.main([path])
        assert reason in capsys.readouterr().err
