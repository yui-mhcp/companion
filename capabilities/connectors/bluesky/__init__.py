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
    `bluesky` : the connector of Bluesky — `login` an account (its app password given as an argument), `post` a text with
    its images under a record key (`new_tid`), `find_post` by its key (a post never made twice). Used by the target
    `bluesky` of `create_post` (see `capabilities/tools/create_post/targets/`).
"""

from .client import POST_URL, BlueskyError, find_post, login, new_tid, post
