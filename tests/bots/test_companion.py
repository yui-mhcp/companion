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

import os
import json
import socket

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

    assert (bot.name, bot.lang, bot.directory) == ('Totoro', 'fr', os.path.join('data', 'totoro'))
    # without login : never on the network
    assert (web.host, web.port) == (HOST, 8123) == ('127.0.0.1', 8123)
    # its console keeps its address in sight : no line per request
    assert web.log_level == 'warning'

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

def test_its_avatar_is_served_to_its_page(config, tmp_path):
    for name in ('model.vrm', 'portrait.webp', 'motion.vrma'): (tmp_path / name).write_bytes(b'glTF')
    (tmp_path / 'avatar.json').write_text(json.dumps({
        'outfits'   : [{'id' : 'forest', 'model' : 'model.vrm', 'portrait' : 'portrait.webp'}],
        'motions'   : {'idle' : 'motion.vrma', 'talk' : 'motion.vrma'}
    }))
    def served(** kwargs):
        origin  = 'http://localhost:{}'.format(companion.DEFAULT_PORT)
        client  = TestClient(companion.build_companion(config(), ** kwargs).platforms['web'].app, base_url = origin)
        avatar  = json.loads(client.get('/config.js').text[len('window.APP_CONFIG = '):].rstrip().rstrip(';'))['avatar']
        return client, avatar

    client, avatar = served(avatar = str(tmp_path))
    assert client.get(avatar['outfits'][0]['model']).content == b'glTF'
    # optional
    assert served()[1] is None

    # the one of the config, next to it
    (tmp_path / 'look').mkdir()
    for name in ('model.vrm', 'portrait.webp', 'motion.vrma', 'avatar.json'): (tmp_path / name).rename(tmp_path / 'look' / name)
    path = config()
    with open(path, 'a') as file: file.write('bot: {avatar: look}\n')
    for kwargs in ({}, {'avatar' : str(tmp_path / 'look')}):
        origin  = 'http://localhost:{}'.format(companion.DEFAULT_PORT)
        client  = TestClient(companion.build_companion(path, ** kwargs).platforms['web'].app, base_url = origin)
        assert '"forest"' in client.get('/config.js').text

def test_a_wrong_avatar_is_explained(config, tmp_path, capsys):
    with pytest.raises(SystemExit): companion.main([config(), '--avatar', str(tmp_path)])
    assert 'avatar.json' in capsys.readouterr().err

    path = config()
    with open(path, 'a') as file: file.write('bot: {avatar: missing}\n')
    with pytest.raises(SystemExit): companion.main([path])
    assert 'missing' in capsys.readouterr().err

def test_a_used_port_is_explained(config, monkeypatch, capsys):
    started = []
    monkeypatch.setattr(companion.Bot, 'run', lambda bot: started.append(bot))
    with socket.socket() as other:
        other.bind((HOST, 0))
        other.listen()
        port = other.getsockname()[1]
        with pytest.raises(SystemExit) as error: companion.main([config(), '--port', str(port)])
    output = capsys.readouterr()
    # its address is told only once it can be served
    assert error.value.code and str(port) in output.err and not output.out and not started

    with pytest.raises(SystemExit): companion.main([config(), '--port', '70000'])
    companion.main([config(), '--port', str(port)])
    assert len(started) == 1 and str(port) in capsys.readouterr().out

def test_a_wrong_start_is_explained(config, monkeypatch, capsys):
    monkeypatch.setenv('LLAMA_SERVER', '/missing/llama-server')
    for path, reason in ((config('user/model'), 'llama-server'), ('missing.yaml', 'missing.yaml')):
        with pytest.raises(SystemExit): companion.main([path])
        assert reason in capsys.readouterr().err
