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
    `agenda` : the dated events to come — a **structured** card : its entries (`AgendaEntry`, ids
    `A{n}` pre-bound in the writer's programs) are handled by its own tools (`plan`, `reschedule`,
    `cancel` : `cards/tools/agenda.py`), never by a textual `write` / `edit` (the name is reserved).
"""

from utils.translation import Translation
from .base import SpecialCard
from ..card import AGENDA, CardError

class AgendaCard(SpecialCard):
    name    = AGENDA
    messages    = {
        'reserved'  : Translation(
            fr = "l'agenda se modifie avec `plan` / `reschedule` / `cancel`",
            en = 'the agenda is modified with `plan` / `reschedule` / `cancel`'
        )
    }

    def check(self, op, turns, toolkit):
        raise CardError('reserved', self.messages['reserved'])
