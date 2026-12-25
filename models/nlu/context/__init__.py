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
    Context building : what a turn sees of the past. `get_context` (`builder.py`) runs one item
    selector (`selectors/`, auto-registered) per prompt key, each consuming a part of the token
    budget. The `messages` history has a `scope` (`'session'` by default, or `'conversation'`),
    the memories contribute their own selectors (e.g. `working_memory`).
"""

from .builder import get_context, filter_multimodal_content
from .selectors import get_selector, select_items
