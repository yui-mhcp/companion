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
    `before(ref, unit, n = 1, *, at = None)` / `after(...)` : composable relative dates — **pure**
    (no operation, no side effect), hence also callable in the fields of a plain string read as an
    f-string (the `implicit_fstrings` of the `CardToolkit`). A week is rendered in the language of
    the prompts (« semaine du 2026-09-21 » / "week of 2026-09-21").
"""

from utils.translation import Translation
from ...utils import dates
from .base import CardTool

class RelativeDate(CardTool):
    """ The date `n` units before (`sign = -1`) / after (`sign = 1`) the day of the message `ref` """
    pure    = True
    sign    = 1

    def call(self, ref, unit: str, n: int = 1, *, at: str = None) -> str:
        toolkit = self.toolkit
        return dates.relative_date(ref, unit, self.sign * n, at = at, tz = toolkit.tz, lang = toolkit.lang)

class Before(RelativeDate):
    name    = 'before'
    order   = 40
    sign    = -1
    description = Translation(
        fr = 'La date `n` unités avant le jour du message `ref`. `unit` : un jour de la semaine, un mois, "jour", "semaine", "mois" ou "année". Le résultat est à sa précision ("2026-09-28", "2026-01", "semaine du 2026-09-21", "2026"). Ex. dit en T3 : « lundi dernier » `before(T3, "lundi")`, « il y a trois jours » `before(T3, "jour", 3)`, « la semaine dernière » `before(T3, "semaine")`.\nDans un texte, mets la préposition de la précision du résultat : « le {…} » pour un jour, « en {…} » pour un mois ou une année, « la {…} » pour une semaine.',
        en = 'The date `n` units before the day of the message `ref`. `unit`: a day of the week, a month, "day", "week", "month" or "year". The result is at its precision ("2026-09-28", "2026-01", "week of 2026-09-21", "2026"). E.g. said in T3: "last Monday" `before(T3, "monday")`, "three days ago" `before(T3, "day", 3)`, "last week" `before(T3, "week")`.\nIn a text, use the preposition of the precision of the result: "on {…}" for a day, "in {…}" for a month or a year, "the {…}" for a week.'
    )

class After(RelativeDate):
    name    = 'after'
    order   = 41
    sign    = 1
    description = Translation(
        fr = 'Pareil, après : « vendredi à 10h » `after(T3, "vendredi", at="10:00")`, « en janvier » `after(T3, "janvier")`, « le mois prochain » `after(T3, "mois")`, « dans dix jours » `after(T3, "jour", 10)`.',
        en = 'Same, after: "Friday at 10am" `after(T3, "friday", at="10:00")`, "in January" `after(T3, "january")`, "next month" `after(T3, "month")`, "in ten days" `after(T3, "day", 10)`.'
    )
