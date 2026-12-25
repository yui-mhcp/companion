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

""" The connector of Bluesky against a fake client (never the network) : the login, a record key (a TID), a post with
its facets (links, hashtags), with its images and their aspect ratios, under its key and found again by it, its link on
the profile, and the failures of the service. """

from types import SimpleNamespace

import pytest

atproto = pytest.importorskip('atproto')

from atproto_client.models.blob_ref import BlobRef
from atproto_client.models.string_formats import TID_RE

from capabilities.connectors import bluesky


class _Posts:
    """ The records of the posts of a fake account : `create` (a key given or drawn), `get` (a missing one : the error
        of the service) """
    def __init__(self, client):
        self.client  = client
        self.records = {}

    def create(self, repo, record, rkey = None):
        if self.client.fail: raise self.client.fail
        rkey = rkey or '3kxyz'
        self.client.calls.append(('create', repo, record, rkey))
        self.records[rkey] = record
        return SimpleNamespace(uri = 'at://{}/app.bsky.feed.post/{}'.format(repo, rkey), cid = 'bafy')

    def get(self, repo, rkey):
        if rkey not in self.records:
            raise RuntimeError('not found') if self.client.fail else _NotFound()
        return SimpleNamespace(uri = 'at://{}/app.bsky.feed.post/{}'.format(repo, rkey), cid = 'bafy', value = self.records[rkey])

class _NotFound(Exception):
    """ What the SDK raises for a record that does not exist """
    response = SimpleNamespace(content = SimpleNamespace(error = 'RecordNotFound', message = 'Could not locate record'))

class _Client:
    """ A fake client of the SDK : records its calls, fails while `fail` is set """
    def __init__(self, base_url = None):
        self.base_url   = base_url
        self.calls      = []
        self.fail       = None
        self.me         = SimpleNamespace(handle = None, did = 'did:plc:abc')
        self.app        = SimpleNamespace(bsky = SimpleNamespace(feed = SimpleNamespace(post = _Posts(self))))

    def login(self, handle, password):
        if password != 'secret': raise RuntimeError('Invalid identifier or password')
        self.me = SimpleNamespace(handle = handle, did = 'did:plc:abc')

    def upload_blob(self, data):
        self.calls.append(('upload', data))
        return SimpleNamespace(blob = BlobRef(mime_type = 'image/jpeg', size = len(data), ref = {'$link' : 'bafkrei'}))

    def get_current_time_iso(self):
        return '2026-12-22T14:05:00.000Z'

    def created(self):
        return [call for call in self.calls if call[0] == 'create']


def test_the_login(monkeypatch):
    monkeypatch.setattr(atproto, 'Client', _Client)
    client = bluesky.login('totoro.bsky.social', 'secret', service = 'https://pds.example')
    assert client.base_url == 'https://pds.example' and client.me.handle == 'totoro.bsky.social'
    with pytest.raises(bluesky.BlueskyError) as error:
        bluesky.login('totoro.bsky.social', 'wrong')
    assert 'totoro.bsky.social' in str(error.value)

def test_a_record_key():
    """ A TID : 13 characters the service accepts, sorted by time """
    keys = [bluesky.new_tid(), bluesky.new_tid(0, clock_id = 0), bluesky.new_tid(1, clock_id = 1023)]
    assert all(TID_RE.match(key) for key in keys)
    assert keys[1] == '2' * 13 and bluesky.new_tid(2) > bluesky.new_tid(1, clock_id = 1023)

def test_a_post_with_its_links_and_hashtags():
    client = _Client()
    result = bluesky.post(client, 'Bonjour ! Voir https://example.com #noel', langs = ['fr'], handle = 'totoro.bsky.social')
    _, repo, record, _ = client.created()[0]
    assert repo == 'did:plc:abc' and record.langs == ['fr'] and record.embed is None
    features = [facet.features[0].py_type for facet in record.facets]
    assert features == ['app.bsky.richtext.facet#link', 'app.bsky.richtext.facet#tag']
    # positions in bytes : the accented text before them counts its bytes
    link = record.facets[0]
    assert record.text.encode('utf-8')[link.index.byte_start : link.index.byte_end] == b'https://example.com'
    assert result['url'] == 'https://bsky.app/profile/totoro.bsky.social/post/3kxyz'
    assert result['uri'].startswith('at://') and result['created_at'] == '2026-12-22T14:05:00.000Z'

def test_a_post_without_facet_nor_language():
    client = _Client()
    bluesky.post(client, 'Bonjour')
    record = client.created()[0][2]
    assert record.facets is None and record.langs is None

def test_a_post_with_its_images():
    client = _Client()
    bluesky.post(client, 'Look', images = [{'data' : b'jpeg', 'alt' : 'A box', 'width' : 40, 'height' : 20}])
    assert client.calls[0] == ('upload', b'jpeg')
    image = client.created()[0][2].embed.images[0]
    assert image.alt == 'A box' and (image.aspect_ratio.width, image.aspect_ratio.height) == (40, 20)

def test_a_post_under_its_key_is_found_again():
    client = _Client()
    assert bluesky.find_post(client, '3abc') is None
    posted = bluesky.post(client, 'Hi', rkey = '3abc', handle = 'totoro.bsky.social')
    assert client.created()[0][3] == '3abc' and posted['url'].endswith('/post/3abc')
    found  = bluesky.find_post(client, '3abc', handle = 'totoro.bsky.social')
    assert found['uri'] == posted['uri'] and found['url'] == posted['url']
    assert found['created_at'] == '2026-12-22T14:05:00.000Z'

def test_a_post_cannot_be_read():
    client = _Client()
    client.fail = RuntimeError('down')
    with pytest.raises(bluesky.BlueskyError):
        bluesky.find_post(client, '3abc')

def test_the_link_of_a_post_falls_back_on_the_account():
    client = _Client()
    client.me = SimpleNamespace(handle = 'me.bsky.social', did = 'did:plc:abc')
    assert bluesky.post(client, 'Hi')['url'].startswith('https://bsky.app/profile/me.bsky.social/')
    client.me = SimpleNamespace(handle = None, did = 'did:plc:abc')
    assert bluesky.post(client, 'Hi')['url'].startswith('https://bsky.app/profile/did:plc:abc/')

def test_a_client_not_logged_in():
    client = _Client()
    client.me = None
    with pytest.raises(bluesky.BlueskyError):
        bluesky.post(client, 'Hi')

def test_a_failure_of_the_service():
    client = _Client()
    client.fail = RuntimeError('rate limited')
    with pytest.raises(bluesky.BlueskyError) as error:
        bluesky.post(client, 'Hi')
    assert 'rate limited' in str(error.value)
