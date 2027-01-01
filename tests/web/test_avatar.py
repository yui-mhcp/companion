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

""" Tests for the 3D avatar of a deployment (:mod:`web.avatar`) : a folder out of the repository, only the files it names
served, each under the digest of its content, behind the login of the gateway. """

import os
import re
import gzip
import json

import pytest

pytest.importorskip('fastapi')
pytest.importorskip('httpx')

from fastapi import FastAPI
from fastapi.testclient import TestClient

from web import STATIC_DIR, VENDOR_DIR, create_router
from web.avatar import CONFIG, DECORS, load_avatar
from web.gateway import create_gateway

OUTFIT  = {
    'id' : 'forest', 'label' : {'en' : 'Forest', 'fr' : 'La forêt'}, 'model' : 'outfits/forest.vrm',
    'portrait' : 'portraits/forest.webp', 'arms' : 10
}
MOTIONS = {'idle' : 'motions/idle.vrma', 'talk' : 'motions/talk.vrma'}

def _avatar(root, ** infos):
    for name in (OUTFIT['model'], OUTFIT['portrait'], * MOTIONS.values(), 'secret.vrm'):
        path = root / name
        path.parent.mkdir(exist_ok = True)
        path.write_bytes(name.encode())
    (root / CONFIG).write_text(json.dumps({'outfits' : [OUTFIT], 'motions' : MOTIONS, ** infos}))
    return str(root)

def _client(** kwargs):
    app = FastAPI()
    app.include_router(create_router(** kwargs))
    return TestClient(app)

def _config(client):
    return json.loads(client.get('/config.js').text[len('window.APP_CONFIG = '):].rstrip().rstrip(';'))['avatar']


def test_without_folder_there_is_no_avatar():
    assert load_avatar(None) is None and load_avatar('') is None

def test_the_config_names_the_files_and_the_defaults(tmp_path):
    config = _config(_client(avatar = _avatar(tmp_path), lang = 'fr'))

    assert (config['outfit'], config['decor'], config['decors']) == ('forest', DECORS[0], list(DECORS))
    outfit, = config['outfits']
    assert (outfit['label'], outfit['arms'], outfit['headroom']) == ('La forêt', 10, 0)
    assert re.fullmatch('/avatar/[0-9a-f]{16}/outfits/forest.vrm', outfit['model'])
    assert set(config['motions']) == set(MOTIONS)

def test_a_file_is_kept_for_good_under_its_digest(tmp_path):
    folder = _avatar(tmp_path)
    client = _client(avatar = folder)
    url = _config(client)['outfits'][0]['model']

    response = client.get(url)
    assert response.status_code == 200 and response.content == OUTFIT['model'].encode()
    assert 'immutable' in response.headers['cache-control'] and 'private' in response.headers['cache-control']

    (tmp_path / OUTFIT['model']).write_bytes(b'another one')
    assert load_avatar(folder)['config']['outfits'][0]['model'] != url

def test_a_compressed_file_is_sent_to_who_takes_it(tmp_path):
    folder = _avatar(tmp_path)
    (tmp_path / (OUTFIT['model'] + '.gz')).write_bytes(gzip.compress(b'compressed'))
    client = _client(avatar = folder)
    url = _config(client)['outfits'][0]['model']

    response = client.get(url, headers = {'accept-encoding' : 'gzip, br'})
    assert response.headers['content-encoding'] == 'gzip' and response.content == b'compressed'
    assert response.headers['content-type'] == 'model/gltf-binary' and response.headers['vary'] == 'Accept-Encoding'
    for refused in ('identity', 'gzip;q=0'):
        response = client.get(url, headers = {'accept-encoding' : refused})
        assert 'content-encoding' not in response.headers and response.content == OUTFIT['model'].encode()

def test_only_the_named_files_are_served(tmp_path):
    client = _client(avatar = _avatar(tmp_path))
    digest = _config(client)['outfits'][0]['model'].split('/')[2]
    for path in ('secret.vrm', CONFIG, 'outfits/forest.vrm', digest + '/secret.vrm', digest + '/../secret.vrm'):
        assert client.get('/avatar/' + path).status_code == 404, path

@pytest.mark.parametrize('infos', (
    {'outfits' : []},
    {'outfits' : [OUTFIT, OUTFIT]},
    {'outfits' : [{** OUTFIT, 'id' : 'La Forêt'}]},
    {'outfits' : [{** OUTFIT, 'model' : 'missing.vrm'}]},
    {'outfits' : [{** OUTFIT, 'model' : '../forest.vrm'}]},
    {'outfits' : [{** OUTFIT, 'portrait' : OUTFIT['model']}]},
    {'outfits' : [{'id' : 'forest'}]},
    {'motions' : {'idle' : MOTIONS['idle']}},
    {'outfit' : 'winter'},
    {'decor' : 'moon'}
))
def test_an_invalid_avatar_is_refused_at_startup(tmp_path, infos):
    with pytest.raises(ValueError):
        create_router(avatar = _avatar(tmp_path, ** infos))

def test_its_icon_is_the_one_of_an_app_without_its_own(tmp_path):
    folder = _avatar(tmp_path, icon = 'icon.png')
    with pytest.raises(ValueError): _client(avatar = folder)    # named, but missing

    (tmp_path / 'icon.png').write_bytes(b'a face')
    client = _client(avatar = folder)
    assert client.get('/icon.png').content == b'a face' and 'src="/icon.png?v=' in client.get('/').text
    assert '/icon.svg' in _client(avatar = folder, icon = 'icon.svg').get('/').text
    assert '/icon.svg' in _client(avatar = _avatar(tmp_path)).get('/').text

def test_a_folder_without_config_is_refused(tmp_path):
    with pytest.raises(ValueError): load_avatar(str(tmp_path))

def test_the_avatar_is_behind_the_login(tmp_path):
    folder = _avatar(tmp_path)
    client = TestClient(create_gateway({}, cookie_secret = 'secret', bot_url = 'http://127.0.0.1:9', avatar = folder))
    for url in load_avatar(folder)['files']: assert client.get(url).status_code == 401

def test_the_library_is_versioned_by_its_name():
    """ Kept for good by the clients : its imports name the file, a new version is a new name """
    client  = _client()
    name,   = os.listdir(VENDOR_DIR)
    assert re.search(r'\d+\.\d+\.\d+', name)

    response = client.get('/static/vendor/' + name, headers = {'accept-encoding' : 'gzip'})
    assert response.headers['content-encoding'] == 'gzip' and 'immutable' in response.headers['cache-control']
    with open(os.path.join(VENDOR_DIR, name), 'rb') as file: assert response.content == file.read()
    assert client.get('/static/vendor/missing.js').status_code == 404

    folder = os.path.join(STATIC_DIR, 'js', 'avatar')
    for script in os.listdir(folder):
        with open(os.path.join(folder, script), encoding = 'utf-8') as file:
            assert set(re.findall(r'"/static/vendor/([^"]+)"', file.read())) <= {name}, script

def test_the_decors_are_the_ones_the_engine_draws():
    with open(os.path.join(STATIC_DIR, 'js', 'avatar', 'decors.js'), encoding = 'utf-8') as file: code = file.read()
    drawn = re.findall(r'^  (\w+): \(\) =>', code.split('const DECORS = {', 1)[1].split('\n};', 1)[0], re.M)
    assert set(drawn) == set(DECORS)
