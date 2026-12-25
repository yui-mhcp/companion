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
    The **dates of the skills**, on the side of the model : a parameter of a skill annotated `datetime.date` (a day) or
    `tuple[date, date]` (a period, its first and last days) — the runner describes them with the format `date` /
    `period` (`runner.date_kind`). The model writes them as it speaks : « demain », « samedi », « samedi dernier »,
    « ce week-end », « la semaine prochaine », « le 30 décembre », or ISO days ; `resolve` reads them from the day of the
    turn in the calendar of the agent (`models.nlu.dates.soft_days`, never the clock) and gives the runner ISO days. With
    `soft = False`, only ISO days are accepted (the model computes them itself).

    The markers `SoftDate` / `SoftPeriod` are the annotations of these parameters in the signature rebuilt by `SkillTool`
    (rendered `date` / `period`) : the native value of the model, a text, is kept as is until `resolve`. Wherever calls
    are shown to the model, one sentence tells how these types are written (`types_note`, the types present only).
"""

import re

from utils.translation import Translation, get_translation
from ... import dates

DATE_FORMAT, PERIOD_FORMAT  = 'date', 'period'
# the parameter of a skill the engine fills with the day of the turn (`runner.TODAY`)
TODAY       = 'today'
_ISO_DAY    = re.compile(r'\d{4}-\d{2}-\d{2}')

class SoftDate(str):
    """ The annotation of a day of a skill : the text the model writes (see the module docstring) """

class SoftPeriod(str):
    """ The annotation of a period of a skill : the text the model writes, or a list of two days """

SoftDate.__name__   = DATE_FORMAT
SoftPeriod.__name__ = PERIOD_FORMAT

# the hint appended to the description of a parameter, by its kind and the mode (`soft`)
HINTS   = {
    (DATE_FORMAT, True)     : Translation(
        fr = 'un jour : « demain », « samedi », « samedi dernier », « dans 3 jours », « le 30 décembre » ou 2026-12-13',
        en = 'a day: "tomorrow", "Saturday", "last Saturday", "in 3 days", "December 30" or 2026-12-13'
    ),
    (PERIOD_FORMAT, True)   : Translation(
        fr = 'un jour ou une période : « demain », « ce week-end », « la semaine prochaine », « du lundi au mercredi », « hier » ou 2026-12-12/2026-12-13',
        en = 'a day or a period: "tomorrow", "this weekend", "next week", "from Monday to Wednesday", "yesterday" or 2026-12-12/2026-12-13'
    ),
    (DATE_FORMAT, False)    : Translation(fr = 'un jour AAAA-MM-JJ (ex. 2026-12-13)', en = 'a day YYYY-MM-DD (e.g. 2026-12-13)'),
    (PERIOD_FORMAT, False)  : Translation(
        fr = 'un jour AAAA-MM-JJ ou une période AAAA-MM-JJ/AAAA-MM-JJ (ex. 2026-12-12/2026-12-13)',
        en = 'a day YYYY-MM-DD or a period YYYY-MM-DD/YYYY-MM-DD (e.g. 2026-12-12/2026-12-13)'
    )
}

# the sentence telling how the types of the dates are written, once per rendering of calls (`types_note`) : by mode
# (`soft`), then the text of each type present
TYPES_NOTE  = {
    True    : Translation(
        fr = 'Les dates s\'écrivent en mots, comme tu parles : {types}.', en = 'Dates are written in words, as you speak: {types}.'
    ),
    False   : Translation(fr = 'Les dates s\'écrivent en chiffres : {types}.', en = 'Dates are written in digits: {types}.')
}
TYPE_TEXTS  = {
    (DATE_FORMAT, True)     : Translation(
        fr = 'un paramètre `date` est un jour (« demain », « samedi dernier », « le 25 décembre »)',
        en = 'a `date` parameter is a day ("tomorrow", "last Saturday", "December 25")'
    ),
    (PERIOD_FORMAT, True)   : Translation(
        fr = 'un paramètre `period` est un jour ou une période (« ce week-end », « du lundi au mercredi »)',
        en = 'a `period` parameter is a day or a period ("this weekend", "from Monday to Wednesday")'
    ),
    (DATE_FORMAT, False)    : Translation(
        fr = 'un paramètre `date` est un jour AAAA-MM-JJ', en = 'a `date` parameter is a day YYYY-MM-DD'
    ),
    (PERIOD_FORMAT, False)  : Translation(
        fr = 'un paramètre `period` est un jour AAAA-MM-JJ ou une période AAAA-MM-JJ/AAAA-MM-JJ',
        en = 'a `period` parameter is a day YYYY-MM-DD or a period YYYY-MM-DD/YYYY-MM-DD'
    )
}

def types_note(kinds, lang = 'en', *, soft = True):
    """ The sentence telling how the types `kinds` (`date` / `period`) are written in `lang`, the types present only
        (`None` : no date) """
    present = set(kinds or ())
    kinds   = [kind for kind in (DATE_FORMAT, PERIOD_FORMAT) if kind in present]
    if not kinds: return None
    types   = ', '.join(get_translation(TYPE_TEXTS[(kind, soft)], lang) for kind in kinds)
    return get_translation(TYPES_NOTE[soft], lang).format(types = types)

class DateError(ValueError):
    """ A date the model wrote that `resolve` cannot read : `code` (`invalid` / `not_a_day`) and its `value` """
    def __init__(self, code, value):
        super().__init__('{} : {!r}'.format(code, value))
        self.code, self.value = code, value

def date_format(schema):
    """ `'date'` / `'period'` for the JSON schema of a day / a period described by the runner (through `Optional`),
        else `None` """
    schema = schema if isinstance(schema, dict) else {}
    for item in [schema] + list(schema.get('anyOf', ())):
        if isinstance(item, dict) and item.get('format', None) in (DATE_FORMAT, PERIOD_FORMAT): return item['format']
    return None

def resolve(value, kind, *, now, tz = None, soft = True):
    """ The ISO value given to the runner for `value` written by the model : a day (`'2026-12-12'`) or a period
        (`['2026-12-12', '2026-12-13']`) — a `DateError` when it cannot be read, or when a day is given a period """
    if value is None: return None
    if isinstance(value, (list, tuple)):
        if kind != PERIOD_FORMAT or len(value) != 2: raise DateError('invalid', value)
        start, end = _days(value[0], now, tz, soft)[0], _days(value[1], now, tz, soft)[1]
        if end < start: raise DateError('invalid', value)
        return [start, end]
    start, end = _days(value, now, tz, soft)
    if kind == PERIOD_FORMAT: return [start, end]
    if start != end: raise DateError('not_a_day', value)
    return start

def _days(value, now, tz, soft):
    text = str(value).strip()
    if not soft:
        parts = [part.strip() for part in text.split('/')]
        if not 1 <= len(parts) <= 2 or not all(_ISO_DAY.fullmatch(part) for part in parts): raise DateError('invalid', value)
        text = '/'.join(parts)
    try:
        return dates.soft_days(text, now, tz = tz)
    except ValueError:
        raise DateError('invalid', value) from None
