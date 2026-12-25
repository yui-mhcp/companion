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

""" The targets of a post : built from a configuration, their limits and counters, the manual one (nothing sent), the
Bluesky one against a fake connector (its password from the environment, its failures as `TargetError`). """

import pytest

from capabilities.connectors import bluesky
from capabilities.tools.create_post.targets import (
    TARGETS, BlueskyTarget, ManualTarget, Post, PostImage, TargetError, target_from_spec
)


def test_a_target_of_a_configuration():
    target = target_from_spec({'target' : 'manual', 'name' : 'x', 'counter' : 'x', 'max_length' : 280})
    assert isinstance(target, ManualTarget) and target.name == 'x' and target.max_length == 280
    assert not target.visible and target.manual
    assert target.count('👋🏽') == 2
    assert target_from_spec('manual').name == 'manual'
    assert set(TARGETS) == {'manual', 'bluesky'}

def test_an_invalid_target():
    with pytest.raises(ValueError):
        target_from_spec({'target' : 'unknown'})
    with pytest.raises(ValueError):
        target_from_spec({'target' : 'manual', 'counter' : 'words'})
    with pytest.raises(ValueError):
        target_from_spec({'target' : 'bluesky'})

def test_a_manual_target_sends_nothing():
    assert ManualTarget(name = 'x').new_key() is None
    assert ManualTarget(name = 'x').publish(Post('Hi')) == {
        'target' : 'x', 'url' : None, 'id' : None, 'created_at' : None, 'manual' : True
    }

def test_the_bluesky_target(monkeypatch):
    calls = {}
    def login(handle, password, *, service = None):
        calls['login'] = (handle, password, service)
        return 'client'
    def post(client, text, *, images = (), langs = None, handle = None, rkey = None):
        calls['post'] = (client, text, images, langs, handle, rkey)
        return {'uri' : 'at://did/app.bsky.feed.post/1', 'cid' : 'c', 'url' : 'https://bsky.app/x', 'created_at' : 'now'}
    def find_post(client, rkey, *, handle = None):
        calls['find'] = rkey
        return None
    monkeypatch.setattr(bluesky, 'login', login)
    monkeypatch.setattr(bluesky, 'post', post)
    monkeypatch.setattr(bluesky, 'find_post', find_post)
    monkeypatch.setenv('TOTORO_PASSWORD', 'secret')

    target = target_from_spec({'target' : 'bluesky', 'handle' : '@totoro.bsky.social', 'password_env' : 'TOTORO_PASSWORD', 'langs' : ['fr']})
    assert target.visible and target.max_length == 300 and target.max_image_bytes == 1000000
    key    = target.new_key()
    assert isinstance(key, str) and len(key) == bluesky.client.TID_LENGTH
    image  = PostImage(b'jpeg', alt = 'A box', width = 4, height = 2)
    result = target.publish(Post('Hi', [image]), key = key)
    assert calls['login'] == ('totoro.bsky.social', 'secret', None) and 'find' not in calls
    assert calls['post'] == (
        'client', 'Hi', [{'data' : b'jpeg', 'alt' : 'A box', 'width' : 4, 'height' : 2}], ['fr'], 'totoro.bsky.social', key
    )
    assert result == {
        'target' : 'bluesky', 'url' : 'https://bsky.app/x', 'id' : 'at://did/app.bsky.feed.post/1', 'created_at' : 'now',
        'manual' : False
    }

def test_the_bluesky_target_attempted_again(monkeypatch):
    """ The post of the key of the earlier attempt found : never published twice, else published under that key """
    found, posted = {'uri' : 'at://did/app.bsky.feed.post/k', 'cid' : 'c', 'url' : 'https://bsky.app/k', 'created_at' : 't'}, []
    monkeypatch.setattr(bluesky, 'login', lambda handle, password, service = None: 'client')
    monkeypatch.setattr(bluesky, 'find_post', lambda client, rkey, handle = None: found if rkey == 'k1' else None)
    monkeypatch.setattr(bluesky, 'post', lambda client, text, ** kwargs: posted.append(kwargs['rkey']) or found)
    monkeypatch.setenv('TOTORO_PASSWORD', 'secret')
    target = BlueskyTarget(handle = 'totoro.bsky.social', password_env = 'TOTORO_PASSWORD')
    assert target.publish(Post('Hi'), key = 'k1', retry = True)['url'] == 'https://bsky.app/k' and posted == []
    target.publish(Post('Hi'), key = 'k2', retry = True)
    assert posted == ['k2']

def test_the_bluesky_target_without_password(monkeypatch):
    monkeypatch.delenv('TOTORO_PASSWORD', raising = False)
    target = BlueskyTarget(handle = 'totoro.bsky.social', password_env = 'TOTORO_PASSWORD')
    with pytest.raises(TargetError) as error:
        target.publish(Post('Hi'))
    assert 'TOTORO_PASSWORD' in error.value.reason

def test_a_failure_of_bluesky_is_a_target_error(monkeypatch):
    def login(handle, password, *, service = None):
        raise bluesky.BlueskyError('the login failed')
    monkeypatch.setattr(bluesky, 'login', login)
    monkeypatch.setenv('TOTORO_PASSWORD', 'secret')
    with pytest.raises(TargetError) as error:
        BlueskyTarget(handle = 'totoro.bsky.social', password_env = 'TOTORO_PASSWORD').publish(Post('Hi'))
    assert error.value.reason == 'the login failed'
