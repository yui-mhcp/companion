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
    `ReorganizeLog` : the decisions of the reorganizer on the cards of a store (a `ThemeLog` in its own folder) :

        {store}/reorganizations/data.jsonl  one decision per card version (`reorganize:{name}@{version}`, see
                                            `ReorganizeResult`), its `outcome` (`themed` : back under its cap, or
                                            `unthemable`), the tokens of the card after its commit
"""

from ..themer.log import ThemeLog

class ReorganizeLog(ThemeLog):
    folder  = 'reorganizations'

    def __repr__(self):
        return '<ReorganizeLog decisions={} inflight={}>'.format(len(self.decisions), len(self._inflight))
