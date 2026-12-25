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
    `user` : the profile of the user — pinned, created empty at its first need (shown to the writer
    with no line : an `edit(old = None)` fills it).
"""

from .base import SpecialCard
from ..card import USER, Card

class UserCard(SpecialCard):
    name    = USER
    pinned  = True

    def default(self, user_name, prompts):
        data = prompts.user_card
        return Card(name = self.name, kind = data['kind'], description = data['description'].format(user = user_name))
