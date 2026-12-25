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
    `BlueskyTarget` : a post published on a Bluesky account by its API (the connector `capabilities.connectors.bluesky`,
    imported when it publishes). Its password (an app password) is read from the environment (`password_env`), never
    from the configuration. The key of a publication is the record key of the post (a TID) : a later attempt finds the
    post of that key before it publishes, a post is never made twice.
"""

import os

from .base import PostTarget, TargetError

# the variable of the environment holding the app password of the account, by default
PASSWORD_ENV    = 'BLUESKY_APP_PASSWORD'

class BlueskyTarget(PostTarget):
    """
        Arguments (besides those of `PostTarget`) :
            - handle        : the account (e.g. `name.bsky.social`)
            - password_env  : the variable of the environment holding its app password (`PASSWORD_ENV`)
            - service       : the server of the account (`None` : the default of the connector)
            - langs         : the languages of its posts (e.g. `['fr']`, `None` : undeclared)
    """
    kind    = 'bluesky'
    counter = 'graphemes'
    max_length  = 300
    max_images  = 4
    max_alt_length  = 2000
    max_image_bytes = 1000000

    def __init__(self, *, handle = None, password_env = PASSWORD_ENV, service = None, langs = None, ** kwargs):
        super().__init__(** kwargs)
        if not handle: raise ValueError('A Bluesky target needs its `handle`')
        self.handle = str(handle).lstrip('@')
        self.password_env   = password_env
        self.service    = service
        self.langs  = list(langs) if langs else None

    def new_key(self):
        from capabilities.connectors import bluesky

        return bluesky.new_tid()

    def publish(self, post, *, key = None, retry = False):
        from capabilities.connectors import bluesky

        password = os.environ.get(self.password_env, None)
        if not password:
            raise TargetError('the password of {} is not set (`{}`)'.format(self.handle, self.password_env))
        try:
            client = bluesky.login(self.handle, password, service = self.service)
            result = bluesky.find_post(client, key, handle = self.handle) if retry and key else None
            if result is None:
                result = bluesky.post(client, post.text, images = [
                    {'data' : image.data, 'alt' : image.alt, 'width' : image.width, 'height' : image.height}
                    for image in post.images
                ], langs = self.langs, handle = self.handle, rkey = key)
        except bluesky.BlueskyError as e:
            raise TargetError(str(e)) from None
        return {
            'target' : self.name, 'url' : result['url'], 'id' : result['uri'], 'created_at' : result['created_at'],
            'manual' : False
        }
