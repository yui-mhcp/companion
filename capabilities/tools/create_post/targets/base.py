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
    `PostTarget` : where a post is published — an adapter between the draft of `create_post` and a platform (a connector,
    or nothing : `ManualTarget`). Small, so that a target holds in a file and its tests :
        - `name`        : its name in the review and in the publications (default : its `kind`) ;
        - `visible`     : whether the agent knows the post goes there (a manual mirror is not) ;
        - its limits    : `max_length` counted by `counter` (see `counting.py`), `max_images`, `max_alt_length`,
                          `max_image_bytes` (`None` : unbounded) ;
        - `new_key()`   : the key of a publication (json-able, `None` : none), drawn before its first attempt and kept by
                          the atelier : a target that can be asked whether a key is published makes a publication
                          whose call failed never twice ;
        - `publish(post, key, retry)` : the publication of `post` (a `Post`) under `key`, `retry` : an earlier attempt
          was made with it (the publication may exist already) — `{target, url, id, created_at, manual}`, raises a
          `TargetError` (its reason is read by the agent and the approvers).
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..counting import COUNTERS

@dataclass
class PostImage:
    """ An image of a post, ready to be sent : its `data` (bytes), its `mime_type`, its `alt`, its size """
    data    : bytes = field(repr = False)
    mime_type   : str   = 'image/jpeg'
    alt     : str   = ''
    width   : int   = None
    height  : int   = None

@dataclass
class Post:
    """ What a target publishes : its `text` and its `images` """
    text    : str
    images  : Sequence[PostImage]   = ()

class TargetError(Exception):
    """ A publication refused or failed : `reason` is told to the agent and to the approvers """
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason

class PostTarget:
    """
        Arguments (all optional, the class attributes otherwise) : `name`, `visible`, `max_length`, `counter`,
        `max_images`, `max_alt_length`, `max_image_bytes` (see the module docstring)
    """
    kind    = None
    visible = True
    counter = 'graphemes'
    max_length  = 300
    max_images  = 4
    max_alt_length  = 2000
    max_image_bytes = None

    def __init__(self, *, name = None, visible = None, counter = None, max_length = None, max_images = None,
                 max_alt_length = None, max_image_bytes = None):
        self.name = str(name or self.kind)
        for key, value in (
            ('visible', visible), ('counter', counter), ('max_length', max_length), ('max_images', max_images),
            ('max_alt_length', max_alt_length), ('max_image_bytes', max_image_bytes)
        ):
            if value is not None: setattr(self, key, value)
        if self.counter not in COUNTERS:
            raise ValueError('Unknown counter {!r} (one of {})'.format(self.counter, sorted(COUNTERS)))

    def __repr__(self):
        return '<{} {}>'.format(type(self).__name__, self.name)

    @property
    def manual(self):
        """ Whether a person publishes the post by hand (nothing is sent) """
        return False

    def count(self, text):
        """ The length of `text` as the platform counts it """
        return COUNTERS[self.counter](text)

    def new_key(self):
        """ The key of a new publication (`None` : the target has none, a failed call may have published) """
        return None

    def publish(self, post, *, key = None, retry = False):
        """ Publishes `post` under `key` (`retry` : already attempted with it) : `{target, url, id, created_at, manual}`
            (see the module docstring) """
        raise NotImplementedError()

class ManualTarget(PostTarget):
    """ A target a person publishes on by hand (e.g. a mirror on X), its text copied from the review : nothing is sent,
        the publication is marked `manual`. Hidden from the agent by default """
    kind    = 'manual'
    visible = False

    @property
    def manual(self):
        return True

    def publish(self, post, *, key = None, retry = False):
        return {'target' : self.name, 'url' : None, 'id' : None, 'created_at' : None, 'manual' : True}
