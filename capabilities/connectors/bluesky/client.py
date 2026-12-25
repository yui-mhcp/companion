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

"""
    The client of Bluesky (the SDK `atproto`, imported when it is used) : `login` (an account and its app password, given
    as arguments), `post` (a text, its images, its languages, under a record key of its own), `find_post` (a post of the
    account by its record key), `new_tid` (a record key). The links and the hashtags of a text are made clickable
    (`client_utils.detect_facets`, in positions of bytes) ; a mention stays plain text. Every failure of the service is a
    `BlueskyError`.

    **A post never made twice** : its record key (a TID, `new_tid`) is drawn by the caller before its first attempt ; a
    later attempt asks first whether the post of that key exists (`find_post`) — e.g. a call that failed once the post
    was made.
"""

import time
import random
import datetime

# where a post is read, from the account and the key of its record
POST_URL    = 'https://bsky.app/profile/{actor}/post/{rkey}'
# the collection of the posts
POST_COLLECTION = 'app.bsky.feed.post'
# the alphabet of a TID (base 32, sortable), and its length
TID_ALPHABET    = '234567abcdefghijklmnopqrstuvwxyz'
TID_LENGTH      = 13
# what the service answers for a record that does not exist
_NOT_FOUND  = ('RecordNotFound', )

class BlueskyError(Exception):
    """ A call to Bluesky refused or failed (its message : what the service said) """

def new_tid(now = None, *, clock_id = None):
    """ A record key (a TID : the microseconds of `now` — `None` : the clock — then a `clock_id` of 10 bits, random by
        default, in 13 characters of `TID_ALPHABET`) """
    micros   = int((time.time() if now is None else now) * 1000000) & ((1 << 53) - 1)
    clock_id = random.getrandbits(10) if clock_id is None else int(clock_id) & 1023
    value    = (micros << 10) | clock_id
    return ''.join(TID_ALPHABET[(value >> (5 * index)) & 31] for index in reversed(range(TID_LENGTH)))

def login(handle, password, *, service = None):
    """ A client logged in the account `handle` with its app `password` (`service` : the url of its server, `None` : the
        default of the SDK). Raises a `BlueskyError` """
    from atproto import Client

    client = Client(base_url = service) if service else Client()
    try:
        client.login(handle, password)
    except Exception as e:
        raise BlueskyError('the login of {} failed : {}'.format(handle, _reason(e))) from None
    return client

def post(client, text, *, images = (), langs = None, handle = None, rkey = None):
    """
        Publishes `text` with its `images` (`[{data, alt, width, height}]`, `data` : the bytes of an image the service
        takes) in the account of `client`, in the languages `langs` (`None` : undeclared), under the record key `rkey`
        (`None` : drawn by the service). Returns `{uri, cid, url, created_at}` (`url` : on the profile `handle`, else the
        account of the client). Raises a `BlueskyError`
    """
    from atproto import client_utils, models

    facets = client_utils.detect_facets(text) or None
    try:
        embed = None
        if images:
            embed = models.AppBskyEmbedImages.Main(images = [
                models.AppBskyEmbedImages.Image(
                    alt = image.get('alt', None) or '', image = client.upload_blob(image['data']).blob,
                    aspect_ratio = models.AppBskyEmbedDefs.AspectRatio(width = image['width'], height = image['height'])
                    if image.get('width', None) and image.get('height', None) else None
                )
                for image in images
            ])
        created_at = client.get_current_time_iso()
        record = models.AppBskyFeedPost.Record(
            created_at = created_at, text = text, embed = embed, langs = list(langs) if langs else None, facets = facets
        )
        response = client.app.bsky.feed.post.create(_repo(client), record, rkey = rkey)
    except BlueskyError:
        raise
    except Exception as e:
        raise BlueskyError('the post failed : {}'.format(_reason(e))) from None
    return _published(client, response.uri, response.cid, created_at, handle)

def find_post(client, rkey, *, handle = None):
    """ The post of the account of `client` whose record key is `rkey` : `{uri, cid, url, created_at}` (see `post`),
        `None` : none. Raises a `BlueskyError` """
    try:
        response = client.app.bsky.feed.post.get(_repo(client), rkey)
    except BlueskyError:
        raise
    except Exception as e:
        if _error_code(e) in _NOT_FOUND: return None
        raise BlueskyError('the post {} cannot be read : {}'.format(rkey, _reason(e))) from None
    created_at = getattr(getattr(response, 'value', None), 'created_at', None)
    return _published(client, response.uri, response.cid, created_at, handle)

def _repo(client):
    """ The account of `client` (its DID) — a `BlueskyError` when it is not logged in """
    repo = getattr(getattr(client, 'me', None), 'did', None) or getattr(client, '_auth_session_did', None)
    if not repo: raise BlueskyError('the client is not logged in')
    return repo

def _published(client, uri, cid, created_at, handle):
    actor = handle or getattr(getattr(client, 'me', None), 'handle', None) or uri.split('/')[2]
    return {
        'uri' : uri, 'cid' : cid, 'url' : POST_URL.format(actor = actor, rkey = uri.rsplit('/', 1)[-1]),
        'created_at' : created_at or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec = 'seconds')
    }

def _error_code(error):
    """ The code of a failure the service answered (`None` : none) """
    content = getattr(getattr(error, 'response', None), 'content', None)
    return getattr(content, 'error', None)

def _reason(error):
    """ What the service said of a failure (the message of its response, else the error) """
    content = getattr(getattr(error, 'response', None), 'content', None)
    message = getattr(content, 'message', None) or getattr(content, 'error', None)
    return str(message) if message else '{} : {}'.format(type(error).__name__, error)
