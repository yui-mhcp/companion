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

""" Tests for the generic PWA router of :mod:`web` (served by the gateway). """

import os
import re
import json

from html import escape

import pytest

pytest.importorskip('fastapi')
pytest.importorskip('httpx')

from fastapi import FastAPI
from fastapi.testclient import TestClient

from web import THEMES_DIR, create_router, icon_asset, theme_asset
from web.assets import StaticFiles
from web.i18n import Locale

VERSIONED   = r'\?v=[0-9a-f]{12}'
# a jpeg icon given by its absolute path
JPEG_ICON   = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'lena.jpg')

def _client(** kwargs):
    app = FastAPI()
    app.include_router(create_router(** kwargs))
    return TestClient(app)

def _shell(client):
    """ The `{version, files}` the service worker is told """
    return json.loads(client.get('/sw.js').text.split('self.APP_SHELL = ', 1)[1].split(';\n', 1)[0])

def _locale(client):
    return json.loads(client.get('/locale.js').text[len('window.APP_LOCALE = ') :].rstrip().rstrip(';'))


def test_config_carries_the_deployment(asserts):
    text = _client(name = 'Totoro').get('/config.js').text

    assert text.startswith('window.APP_CONFIG = ')
    config = json.loads(text[len('window.APP_CONFIG = '):].rstrip().rstrip(';'))
    assert re.fullmatch('/icon.svg' + VERSIONED, config.pop('icon'))
    asserts.assert_equal({'name' : 'Totoro', 'storage_prefix' : 'totoro', 'local' : False, 'avatar' : None}, config)

def test_index_is_filled_with_the_name_and_the_icon():
    html = _client(name = 'Kiki', icon = JPEG_ICON).get('/').text

    assert '<title>Kiki</title>' in html and re.search('src="/icon.jpg' + VERSIONED + '"', html)
    assert '{name}' not in html and '{icon}' not in html and '{theme_color}' not in html and '{theme}' not in html
    assert 'type="module" src="/static/js/main.js"' in html

def test_the_language_is_english_by_default():
    client = _client(name = 'Totoro')
    html = client.get('/').text

    assert '<html lang="en"' in html and '{t:' not in html and '{lang}' not in html
    assert _locale(client)['lang'] == client.get('/manifest.webmanifest').json()['lang'] == 'en'

def test_the_language_of_the_deployment():
    """ The texts of its catalog, in the page and for the scripts, before the first of them """
    client, texts = _client(name = 'Totoro', lang = 'fr'), Locale('fr')
    html = client.get('/').text

    assert '<html lang="fr"' in html and '{t:' not in html
    assert escape(texts.t('menu.pause', agent = 'Totoro')) in html and escape(texts.t('menu.logout')) in html
    assert _locale(client) == {'lang' : 'fr', 'texts' : texts.texts}
    assert client.get('/manifest.webmanifest').json()['lang'] == 'fr'
    assert html.index('src="/config.js"') < html.index('src="/locale.js"') < html.index('src="/static/js/main.js"')

def test_the_config_and_the_texts_are_kept_offline():
    """ Without them the app would lose its name, its language and what it stored : cached with the shell """
    client = _client()
    shell  = _shell(client)['files']
    bypass = client.get('/sw.js').text.split('const BYPASS = [', 1)[1].split('];', 1)[0]
    for path in ('/config.js', '/locale.js'):
        assert path in shell and '"{}"'.format(path) not in bypass
        assert client.get(path).headers['cache-control'] == 'no-cache'

def test_the_name_is_escaped():
    assert '<title>A&lt;b&gt;</title>' in _client(name = 'A<b>').get('/').text

def test_manifest_is_generated(asserts):
    manifest = _client(name = 'Kiki', icon = JPEG_ICON).get('/manifest.webmanifest').json()

    asserts.assert_equal(('Kiki', 'Kiki'), (manifest['name'], manifest['short_name']))
    asserts.assert_equal([icon_asset(JPEG_ICON)['url']] * 2, [icon['src'] for icon in manifest['icons']])
    asserts.assert_equal('image/jpeg', manifest['icons'][0]['type'])

def test_modules_are_served_as_javascript():
    response = _client().get('/static/js/main.js')

    assert response.status_code == 200
    assert response.headers['content-type'].startswith('application/javascript')

def test_path_traversal_is_refused():
    assert _client().get('/static/../__init__.py').status_code == 404

def test_unknown_icon_is_refused(tmp_path):
    with pytest.raises(ValueError):
        create_router(name = 'X', icon = 'missing.png')
    with pytest.raises(ValueError):
        create_router(name = 'X', icon = str(tmp_path / 'missing.png'))

def test_an_icon_out_of_the_repository_is_served(tmp_path):
    """ An absolute path : the icon of a deployment lives out of the repository (e.g. `/etc/bots/<name>/`) """
    path = tmp_path / 'icon.png'
    path.write_bytes(b'\x89PNG a png')
    client = _client(name = 'Totoro', icon = str(path))

    url = icon_asset(str(path))['url']
    assert re.fullmatch('/icon.png' + VERSIONED, url)
    assert 'src="{}"'.format(url) in client.get('/').text
    response = client.get(url)
    assert response.status_code == 200 and response.content == b'\x89PNG a png'
    assert response.headers['content-type'] == 'image/png'

def test_the_version_of_the_icon_follows_its_content(tmp_path):
    path = tmp_path / 'icon.png'
    path.write_bytes(b'first')
    first = icon_asset(str(path))['url']
    path.write_bytes(b'second')
    assert icon_asset(str(path))['url'] != first

def test_an_icon_of_another_format_is_refused(tmp_path):
    """ iOS ignores a webp home screen icon """
    path = tmp_path / 'icon.webp'
    path.write_bytes(b'RIFF a webp')
    with pytest.raises(ValueError):
        create_router(name = 'X', icon = str(path))

def test_the_service_worker_keeps_every_file_of_the_app():
    client = _client(name = 'Totoro', theme = 'noel')
    files  = _shell(client)['files']
    static = StaticFiles()
    expected = static.list('css', '.css') + static.list('fonts', '.woff2') + [
        path for path in static.list('js', '.js') if not path.startswith('js/avatar/')
    ]
    assert {'/static/' + path for path in expected} | {'/', theme_asset('noel')['url']} <= set(files)
    # the scripts of the avatar only serve a deployment having one
    assert not any('/js/avatar/' in path for path in files)
    for path in files: assert client.get(path).status_code == 200, path

def test_the_version_of_the_service_worker_follows_the_app():
    first, same, other = (_shell(_client(name = name))['version'] for name in ('Totoro', 'Totoro', 'Kiki'))
    assert first == same != other

def test_the_modules_of_the_page_are_asked_at_once():
    """ Those it imports, directly or not : never the 3D engine, loaded on demand """
    client  = _client()
    modules = re.findall('<link rel="modulepreload" href="([^"]+)">', client.get('/').text)
    assert modules[0] == '/static/js/main.js' and len(modules) == len(set(modules))
    assert not any('/avatar/' in path or '/vendor/' in path for path in modules)

    expected = {'/static/' + path for path in StaticFiles().list('js', '.js') if not path.startswith('js/avatar/')}
    assert set(modules) == expected, set(modules) ^ expected

@pytest.mark.parametrize('path', ('/', '/locale.js', '/static/js/main.js', '/static/css/base.css'))
def test_a_text_is_compressed_and_sent_once(path):
    client = _client()
    plain  = client.get(path, headers = {'accept-encoding' : 'identity'})
    packed = client.get(path, headers = {'accept-encoding' : 'gzip'})
    assert 'content-encoding' not in plain.headers and packed.headers['content-encoding'] == 'gzip'
    assert plain.content == packed.content and int(packed.headers['content-length']) < len(plain.content)
    assert packed.headers['cache-control'] == 'no-cache' and packed.headers['vary'] == 'Accept-Encoding'

    etag = packed.headers['etag']
    known = client.get(path, headers = {'if-none-match' : etag})
    assert known.status_code == 304 and not known.content and known.headers['etag'] == etag
    assert client.get(path, headers = {'if-none-match' : 'W/"another"'}).status_code == 200

def test_a_changed_file_is_sent_again(tmp_path):
    path = tmp_path / 'main.js'
    path.write_text('first')
    static = StaticFiles(str(tmp_path))
    first  = static.get('main.js')
    assert static.get('main.js') is first
    path.write_text('the second')
    assert static.get('main.js').content == b'the second' and static.get('main.js').etag != first.etag
    assert static.get('missing.js') is None and static.get('../main.js') is None

def test_the_accent_of_the_deployment_is_injected():
    html = _client(name = 'Totoro', accent = '#3CC79B').get('/').text

    assert '--brand: #3CC79B;' in html and '{accent}' not in html

@pytest.mark.parametrize('accent', ('red', '#12', '#3CC79B; } body { x', '</style>'))
def test_an_invalid_accent_is_refused(accent):
    with pytest.raises(ValueError):
        create_router(name = 'X', accent = accent)

def test_the_app_is_dark_by_default():
    manifest = _client().get('/manifest.webmanifest').json()
    html = _client().get('/').text

    from web import DEFAULT_THEME_COLOR
    assert manifest['background_color'] == manifest['theme_color'] == DEFAULT_THEME_COLOR
    assert 'data-theme="dark"' in html

def test_the_fonts_are_served_by_the_gateway():
    """ No third-party font : they are static files of the PWA (cached for offline use) """
    client = _client(name = 'Totoro')
    assert 'googleapis' not in client.get('/').text

    css = client.get('/static/css/tokens.css').text
    for font in ('nunito-latin.woff2', 'playfair-display-700-latin.woff2'):
        assert 'fonts/' + font in css
        response = client.get('/static/fonts/' + font)
        assert response.status_code == 200 and response.headers['content-type'] == 'font/woff2'

# --- themes ----------------------------------------------------------------------------------

def test_without_theme_the_base_stylesheet_is_alone():
    html = _client(name = 'Totoro').get('/').text
    assert '/static/themes/' not in html

def test_a_theme_is_loaded_after_the_accent():
    """ Its stylesheet comes after the accent of the deployment, which it may redefine """
    client = _client(name = 'Totoro', accent = '#3CC79B', theme = 'noel')
    html = client.get('/').text

    url = theme_asset('noel')['url']
    assert re.fullmatch('/static/themes/noel.css' + VERSIONED, url)
    assert '<link rel="stylesheet" href="{}">'.format(url) in html
    assert html.index('--brand: #3CC79B;') < html.index(url) < html.index('/static/theme-init.js')
    assert client.get(url).status_code == 200

@pytest.mark.parametrize('theme', ('missing', '../styles', 'Noel', 'noel.css'))
def test_an_unknown_theme_is_refused(theme):
    with pytest.raises(ValueError):
        create_router(name = 'X', theme = theme)

def test_every_theme_redefines_both_themes():
    """ A theme of `static/themes/` covers the dark and the light tokens """
    themes = [name for name in os.listdir(THEMES_DIR) if name.endswith('.css')]
    assert themes
    for name in themes:
        with open(os.path.join(THEMES_DIR, name), encoding = 'utf-8') as file: css = file.read()
        assert ':root[data-theme="dark"]' in css and ':root[data-theme="light"]' in css, name
