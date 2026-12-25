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
    The **targets** of a post (`PostTarget`, see `base.py`), by kind (`TARGETS`) : a target of a configuration is
    `{target : kind, ** kwargs}` (`target_from_spec`).

        - `manual`  : `ManualTarget`, published by hand (e.g. a mirror on X)
        - `bluesky` : `BlueskyTarget`, by the API of Bluesky
"""

from .base import ManualTarget, Post, PostImage, PostTarget, TargetError
from .bluesky import BlueskyTarget

TARGETS = {cls.kind : cls for cls in (ManualTarget, BlueskyTarget)}

def target_from_spec(spec):
    """ The target of `spec` : a `PostTarget`, a kind, or `{target : kind, ** kwargs}` (a `ValueError` otherwise) """
    if isinstance(spec, PostTarget): return spec
    if isinstance(spec, str): spec = {'target' : spec}
    if not isinstance(spec, dict) or spec.get('target', None) not in TARGETS:
        raise ValueError('A target is `{{target : kind, ...}}` with a kind among {}, got {!r}'.format(sorted(TARGETS), spec))
    return TARGETS[spec['target']](** {k : v for k, v in spec.items() if k != 'target'})
