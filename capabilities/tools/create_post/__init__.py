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
    `create_post` : the atelier writing a post in an inner conversation, then publishing it on the targets of its
    configuration (see `tool.py`).

        - `tool.py`     : `CreatePost` (the atelier), `WritePost` and `WriteImageDescription` (the tools of the agent in
                          it)
        - `targets/`    : where a post is published (`PostTarget` : `ManualTarget`, `BlueskyTarget`)
        - `checks.py`   : the checks of a post (its length per target, the description of its image)
        - `counting.py` : how a platform counts a text (graphemes, the weighted count of X)
        - `media.py`    : the image of a post (the last one sent in the inner conversation, prepared before it is sent)
"""

from .tool import CreatePost
