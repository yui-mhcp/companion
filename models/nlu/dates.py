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
    Calendar dates of the agent (its memories, its prompts, its evaluation) : the conversion between
    the **calendar** (« 2023-05 », « 12 mai 2023 ») and timestamps, with the **precision** of a date
    (`year`, `month`, `day`, `minute`) and an optional **time zone**, and their rendering for the
    model (`format_human`, `format_datetime`, `relative_time`, `elapsed_time`). Pure code (stdlib only) : no
    clock — the time zone is never a source of time, it only says in which calendar a timestamp is
    read / written (`None` = the machine's, the repository convention).

    Precision : « 2023-05 » is a month, not the 1st of May at midnight — it is read as the start
    of the period and rendered back at the same precision, never as a made-up day. An **end**
    bound (`until = ...`) is **exclusive** : « until 2023 » is read as the start of the next period
    (2024-01-01), and an end bound is rendered from the last instant it covers (2024-01-01 at the
    `year` precision -> « 2023 »).

    Relative dates (`shift_days`, `weekday_date`, `relative_date`) are computed from a
    **reference** (a turn of an excerpt, a date), never from the clock : « il y a une semaine » at
    turn T4 is `shift_days(T4, -7)`, « lundi dernier » `relative_date(T4, 'lundi', -1)`. A week is no
    precision : it is rendered as text (« semaine du 2026-09-21 »), read back as its days by
    `parse_week`, and so is a weekend (« week-end du 2026-11-28 », its Saturday and its Sunday : `parse_weekend`).

    A **season** is a precision of its own, like a month : « été 2027 » is some time in the summer of 2027, never its
    three months. Written as text (« été 2027 », "summer 2027", « hiver 2026-2027 » : its name, then its year, two
    years for a winter, in French or English), read as the start of its (meteorological) period — the winter from
    December, the spring from March, the summer from June, the autumn from September — and rendered back at the same
    precision (`format_human`, `format_iso` in French).
"""

import re
import datetime
import unicodedata

PRECISIONS  = ('year', 'season', 'month', 'day', 'minute')
# the default precision of a date without one
DEFAULT_PRECISION   = 'day'
# the precisions of a period (an end bound covers the period, see the module docstring)
_PERIODS    = ('year', 'season', 'month', 'day')

# the accepted ISO formats (most precise first) and their precision
_FORMATS    = (
    ('%Y-%m-%d %H:%M:%S', 'minute'), ('%Y-%m-%dT%H:%M:%S', 'minute'),
    ('%Y-%m-%d %H:%M', 'minute'), ('%Y-%m-%dT%H:%M', 'minute'),
    ('%Y-%m-%d', 'day'), ('%Y-%m', 'month'), ('%Y', 'year')
)
_ISO_FORMATS    = {'year' : '%Y', 'month' : '%Y-%m', 'day' : '%Y-%m-%d', 'minute' : '%Y-%m-%d %H:%M'}

_MONTHS = {
    'fr' : ('janvier', 'février', 'mars', 'avril', 'mai', 'juin', 'juillet', 'août', 'septembre', 'octobre', 'novembre', 'décembre'),
    'en' : ('January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December')
}
# the seasons (meteorological : whole months), by their first month, and their names
_SEASONS    = {12 : 'winter', 3 : 'spring', 6 : 'summer', 9 : 'autumn'}
_SEASON_NAMES   = {
    'fr' : {'winter' : 'hiver', 'spring' : 'printemps', 'summer' : 'été', 'autumn' : 'automne'},
    'en' : {'winter' : 'winter', 'spring' : 'spring', 'summer' : 'summer', 'autumn' : 'autumn'}
}
# the names of a season a model may write (accents folded) : `season` -> its first month
_SEASON_KEYS    = {
    'hiver' : 12, 'printemps' : 3, 'ete' : 6, 'automne' : 9, 'winter' : 12, 'spring' : 3, 'summer' : 6, 'autumn' : 9,
    'fall' : 9
}
# the order of the seasons within the year of their first month (a winter starts in December)
_SEASON_ORDER   = (3, 6, 9, 12)
_SEASON_RE  = re.compile(r"\s*(?:l'|the\s+)?([^\W\d_]+)\s+(\d{4})(?:\s*[-/]\s*(\d{4}))?\s*", re.I)

_WEEKDAYS   = {
    'fr' : ('lundi', 'mardi', 'mercredi', 'jeudi', 'vendredi', 'samedi', 'dimanche'),
    'en' : ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
}

##############################
#        Time zones          #
##############################

def get_timezone(tz):
    """ A `tzinfo` from `tz` (an IANA name such as `'Europe/Brussels'`, a `tzinfo`, or `None` = the
        machine's local time) """
    if tz is None or isinstance(tz, datetime.tzinfo): return tz
    if isinstance(tz, str):
        from zoneinfo import ZoneInfo

        return ZoneInfo(tz)
    raise ValueError('Invalid time zone : {!r}'.format(tz))

def to_datetime(timestamp, tz = None):
    """ The calendar datetime of `timestamp` in `tz` (naive local time when `tz` is `None`) """
    tz = get_timezone(tz)
    if tz is None: return datetime.datetime.fromtimestamp(timestamp)
    return datetime.datetime.fromtimestamp(timestamp, tz)

def to_timestamp(date, tz = None):
    """ The timestamp of a **naive** calendar `date` read in `tz` (local time when `None`) """
    tz = get_timezone(tz)
    if tz is not None and date.tzinfo is None: date = date.replace(tzinfo = tz)
    return date.timestamp()

##############################
#          Parsing           #
##############################

def _next_period(date, precision):
    if precision == 'year':     return date.replace(year = date.year + 1, month = 1, day = 1)
    if precision == 'season':
        month = date.month + 3
        return date.replace(year = date.year + (month - 1) // 12, month = (month - 1) % 12 + 1, day = 1)
    if precision == 'month':
        return date.replace(year = date.year + 1, month = 1, day = 1) if date.month == 12 else date.replace(month = date.month + 1, day = 1)
    if precision == 'day':      return date + datetime.timedelta(days = 1)
    return date

def parse_iso(text, *, end = False, tz = None, what = 'date'):
    """
        `(timestamp, precision)` of an ISO date `text` (`"2023"`, `"2023-05"`, `"2023-05-12"`,
        `"2023-05-12 14:00"`) read in `tz`. An `end` bound is the start of the **next** period
        (exclusive, see the module docstring). Raises a `ValueError` on an invalid date
    """
    if not isinstance(text, str):
        raise ValueError('invalid {} : {!r} (expected an ISO date "YYYY-MM-DD")'.format(what, text))

    text = text.strip()
    season = parse_season(text)
    if season is not None:
        date = datetime.datetime(season[0], season[1], 1)
        if end: date = _next_period(date, 'season')
        return to_timestamp(date, tz), 'season'
    for fmt, precision in _FORMATS:
        try:
            date = datetime.datetime.strptime(text, fmt)
        except ValueError:
            continue
        if end: date = _next_period(date, precision)
        return to_timestamp(date, tz), precision
    raise ValueError('invalid {} : {!r} (expected an ISO date "YYYY-MM-DD", "YYYY-MM" or "YYYY")'.format(what, text))

def parse_season(text):
    """ `(year, month)` of the first month of the season written `text` (« été 2027 », "summer 2027", « l'hiver 2026-2027 »,
        « hiver 2027 » : the winter ending in 2027), `None` for any other text """
    match = _SEASON_RE.fullmatch(text) if isinstance(text, str) else None
    if match is None: return None
    month = _SEASON_KEYS.get(_fold(match.group(1)), None)
    if month is None: return None
    year, second = int(match.group(2)), match.group(3)
    if month == 12:
        if second is not None:
            if int(second) != year + 1: return None
            return year, 12
        return year - 1, 12
    return (year, month) if second is None else None

def season_text(year, month, lang = 'fr'):
    """ The text of the season starting in the month `month` of `year` (« été 2027 », « hiver 2026-2027 ») in `lang` """
    names = _SEASON_NAMES.get(lang, _SEASON_NAMES['en'])
    name  = names[_SEASONS[month]]
    return '{} {}-{}'.format(name, year, year + 1) if month == 12 else '{} {}'.format(name, year)

def _season_start(year, month):
    """ `(year, month)` : the first month of the season holding the month `month` of `year` """
    first = 12 if month in (12, 1, 2) else (month - 3) // 3 * 3 + 3
    return (year - 1 if month in (1, 2) else year), first

def parse_dated(value, *, what = 'date', end = False, tz = None):
    """
        `(timestamp, precision)` of a date given by a model : an ISO `str` (see `parse_iso`), a
        timestamp, or a **reference** with a `time` (a turn of an excerpt, `units.ExcerptTurn`) ;
        `(None, None)` for `None`. Raises a `ValueError` on an invalid value
    """
    if value is None:                   return None, None
    if isinstance(value, bool):         raise ValueError('invalid {} : {!r}'.format(what, value))
    if isinstance(value, (int, float)): return float(value), 'minute'
    if isinstance(getattr(value, 'time', None), (int, float)): return float(value.time), 'minute'
    return parse_iso(value, end = end, tz = tz, what = what)

##############################
#      Relative dates        #
##############################

def shift_days(ref, n, tz = None):
    """ The ISO day `n` days after `ref` (a date accepted by `parse_dated`), in the calendar of
        `tz` : `shift_days(T4, -7)` = « il y a une semaine » at turn T4 """
    if isinstance(n, bool) or not isinstance(n, (int, float)):
        raise ValueError('`n` must be a number of days, got {!r}'.format(n))
    timestamp = parse_dated(ref, what = '`ref`', tz = tz)[0]
    if timestamp is None: raise ValueError('`ref` is required')
    date = to_datetime(timestamp, tz) + datetime.timedelta(days = n)
    return date.strftime('%Y-%m-%d')

def weekday_date(ref, day, direction, tz = None):
    """ The ISO day of the closest `day` of the week (« lundi », `"Monday"`) strictly before
        (`direction = -1`) / after (`direction = 1`) the day of `ref`, in the calendar of `tz` """
    target    = weekday_index(day)
    timestamp = parse_dated(ref, what = '`ref`', tz = tz)[0]
    if timestamp is None: raise ValueError('`ref` is required')
    date  = to_datetime(timestamp, tz)
    delta = (target - date.weekday()) % 7 if direction > 0 else (date.weekday() - target) % 7
    date += datetime.timedelta(days = direction * (delta or 7))
    return date.strftime('%Y-%m-%d')

# the calendar units of `relative_date` (French and English names, accents folded)
_UNITS  = {
    'jour' : 'day', 'jours' : 'day', 'semaine' : 'week', 'semaines' : 'week', 'mois' : 'month',
    'an' : 'year', 'ans' : 'year', 'annee' : 'year', 'annees' : 'year',
    'day' : 'day', 'days' : 'day', 'week' : 'week', 'weeks' : 'week', 'month' : 'month', 'months' : 'month',
    'year' : 'year', 'years' : 'year'
}
# the rendering of a week (its Monday), of a weekend (its Saturday), and the units listed by an error, by language
_WEEK   = {'fr' : 'semaine du {}', 'en' : 'week of {}'}
_WEEKEND    = {'fr' : 'week-end du {}', 'en' : 'weekend of {}'}
_WEEKEND_KEYS   = ('week-end', 'weekend', 'week-ends', 'weekends', 'we')
_UNIT_NAMES = {'fr' : '"jour", "semaine", "mois" or "année"', 'en' : '"day", "week", "month" or "year"'}

def relative_date(ref, unit, n, *, at = None, tz = None, lang = 'fr'):
    """
        The date `n` units after (`n > 0`) / before (`n < 0`) the day of `ref` (a date accepted by
        `parse_dated`, e.g. a turn `T3`), in the calendar of `tz`, at the precision of the unit :
            - a day of the week (« lundi », `"monday"`) : its `|n|`-th occurrence strictly after /
              before the day of `ref` -> `"2026-09-28"` (« lundi dernier », « vendredi (prochain) »)
            - a month (« janvier », `"january"`) : its `|n|`-th occurrence strictly after / before the
              month of `ref` -> `"2027-01"` (« en janvier », said in October)
            - a season (« été », `"summer"`) : its `|n|`-th occurrence strictly after / before the season of
              `ref` -> `"été 2027"` (`n = 0` : the current one, « cet été » said in July), a precision of its own
              (see the module docstring), rendered in `lang`
            - `jour` / `day` -> `"2026-09-02"` ; `semaine` / `week` -> `"semaine du 2026-09-21"` (its
              Monday, rendered in `lang` : `"week of 2026-09-21"` in English ; for a text, not a
              parsable date) ; `week-end` / `weekend` -> `"week-end du 2026-11-28"` (its Saturday, `"weekend of
              2026-11-28"` in English ; `n = 0` : the weekend of `ref`, or the next one) ; `mois` / `month` ->
              `"2026-11"` ; `année` / `year` -> `"2027"` (`n = 0` : the current one)
        The units are accepted in French and in English whatever `lang` (the language of a rendered
        week and of the errors, French by default : the writer's reference prompts). `at`
        (`"14:30"`) adds a time to a day (see `with_time`). Raises a `ValueError` on an invalid
        argument
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError('`n` must be an integer, got {!r}'.format(n))
    timestamp = parse_dated(ref, what = '`ref`', tz = tz)[0]
    if timestamp is None: raise ValueError('`ref` is required')
    day  = to_datetime(timestamp, tz).date()
    key  = _fold(str(unit))
    step = 1 if n >= 0 else -1

    if key in _SEASON_KEYS:
        if at is not None: raise ValueError('`at` only applies to a day, not to {!r}'.format(unit))
        year, first = _season_start(day.year, day.month)
        index = year * 4 + _SEASON_ORDER.index(first)
        target = _SEASON_ORDER.index(_SEASON_KEYS[key])
        if n == 0:
            if target != index % 4: raise ValueError('{!r} is not the current season'.format(unit))
        else:
            for _ in range(abs(n)):
                index += step
                while index % 4 != target: index += step
        year, quarter = divmod(index, 4)
        return season_text(year, _SEASON_ORDER[quarter], lang)
    if key in _WEEKEND_KEYS:
        if at is not None: raise ValueError('`at` only applies to a day, not to {!r}'.format(unit))
        weekday = day.weekday()
        current = day - datetime.timedelta(days = weekday - 5) if weekday >= 5 else None
        if n == 0:
            saturday = current or day + datetime.timedelta(days = 5 - weekday)
        elif step > 0:
            first = current + datetime.timedelta(weeks = 1) if current else day + datetime.timedelta(days = 5 - weekday)
            saturday = first + datetime.timedelta(weeks = abs(n) - 1)
        else:
            first = current - datetime.timedelta(weeks = 1) if current else day - datetime.timedelta(days = (weekday - 5) % 7)
            saturday = first - datetime.timedelta(weeks = abs(n) - 1)
        return _WEEKEND.get(lang, _WEEKEND['en']).format(saturday.isoformat())

    months = {_fold(month) : i + 1 for names in _MONTHS.values() for i, month in enumerate(names)}
    if key in months or (key not in _UNITS and _is_weekday(key)):
        if n == 0: raise ValueError('`n` must not be 0 for {!r}'.format(unit))
        if key in months:
            month = months[key]
            year  = day.year + (1 if step > 0 and month <= day.month else -1 if step < 0 and month >= day.month else 0)
            return '{:04d}-{:02d}'.format(year + step * (abs(n) - 1), month)
        for _ in range(abs(n)):
            day = datetime.date.fromisoformat(weekday_date(day.isoformat(), key, step))
        return with_time(day.isoformat(), at)

    kind = _UNITS.get(key)
    if kind is None:
        raise ValueError('unknown unit {!r} (expected a day of the week, a month, {})'.format(
            unit, _UNIT_NAMES.get(lang, _UNIT_NAMES['en'])
        ))
    if at is not None and kind != 'day':
        raise ValueError('`at` only applies to a day, not to {!r}'.format(unit))
    if kind == 'day':
        return with_time((day + datetime.timedelta(days = n)).isoformat(), at)
    if kind == 'week':
        monday = day - datetime.timedelta(days = day.weekday()) + datetime.timedelta(weeks = n)
        return _WEEK.get(lang, _WEEK['en']).format(monday.isoformat())
    if kind == 'month':
        year, index = divmod(day.year * 12 + day.month - 1 + n, 12)
        return '{:04d}-{:02d}'.format(year, index + 1)
    return str(day.year + n)

_WEEK_RE    = re.compile(r'\s*(?:semaine du|week of)\s+(\d{4}-\d{2}-\d{2})\s*', re.I)

def parse_week(text):
    """ `(monday, sunday)` ISO days of a week rendered by `relative_date` (« semaine du 2026-11-09 » /
        "week of 2026-11-09", any language), the week of the given day ; `None` for any other value """
    match = _WEEK_RE.fullmatch(text) if isinstance(text, str) else None
    if match is None: return None
    try:
        day = datetime.date.fromisoformat(match.group(1))
    except ValueError:
        return None
    monday = day - datetime.timedelta(days = day.weekday())
    return monday.isoformat(), (monday + datetime.timedelta(days = 6)).isoformat()

_WEEKEND_RE = re.compile(r'\s*(?:le\s+|the\s+)?(?:week-?end du|weekend of)\s+(\d{4}-\d{2}-\d{2})\s*', re.I)

def parse_weekend(text):
    """ `(saturday, sunday)` ISO days of a weekend rendered by `relative_date` (« week-end du 2026-11-28 » / "weekend of
        2026-11-28"), the weekend of the given day (its Saturday, or the next one) ; `None` for any other value """
    match = _WEEKEND_RE.fullmatch(text) if isinstance(text, str) else None
    if match is None: return None
    try:
        day = datetime.date.fromisoformat(match.group(1))
    except ValueError:
        return None
    saturday = day + datetime.timedelta(days = (5 - day.weekday()) % 7) if day.weekday() != 6 else day - datetime.timedelta(days = 1)
    return saturday.isoformat(), (saturday + datetime.timedelta(days = 1)).isoformat()

# the words of `soft_days` (accents folded) : the days around `ref`, the small numbers, the words of direction
_SOFT_DAYS  = {
    'aujourd hui' : 0, 'aujourdhui' : 0, 'today' : 0, 'demain' : 1, 'tomorrow' : 1, 'apres-demain' : 2,
    'apres demain' : 2, 'the day after tomorrow' : 2, 'day after tomorrow' : 2, 'hier' : -1, 'yesterday' : -1,
    'avant-hier' : -2, 'avant hier' : -2, 'the day before yesterday' : -2, 'day before yesterday' : -2
}
_SOFT_NUMBERS   = {
    'un' : 1, 'une' : 1, 'deux' : 2, 'trois' : 3, 'quatre' : 4, 'cinq' : 5, 'six' : 6, 'sept' : 7, 'huit' : 8,
    'neuf' : 9, 'dix' : 10, 'quinze' : 15, 'one' : 1, 'a' : 1, 'two' : 2, 'three' : 3, 'four' : 4, 'five' : 5,
    'seven' : 7, 'eight' : 8, 'nine' : 9, 'ten' : 10, 'fifteen' : 15
}
_SOFT_NEXT  = ('prochain', 'prochaine', 'next', 'qui vient', 'a venir')
_SOFT_LAST  = ('dernier', 'derniere', 'passe', 'passee', 'last', 'previous')
_SOFT_THIS  = ('ce', 'cet', 'cette', 'this', 'le', 'la', 'les', 'l', 'the', 'du', 'de')
_SOFT_RANGE_RE  = re.compile(r'^(?:du|from|entre|between)\s+(.+?)\s+(?:au|a|jusqu au|to|until|and|et)\s+(.+)$')
_SOFT_ISO_RANGE_RE  = re.compile(r'^(\d{4}-\d{2}-\d{2})\s*(?:/|\.\.|au|to|->)\s*(\d{4}-\d{2}-\d{2})$')
_SOFT_IN_RE     = re.compile(r'^(?:dans|in)\s+(\S+)\s+(?:jours?|days?)$')
_SOFT_AGO_RE    = re.compile(r'^(?:il y a\s+(\S+)\s+jours?|(\S+)\s+days?\s+ago)$')
_SOFT_DAY_MONTH_RE  = re.compile(r'^(?:(\d{1,2})(?:er)?\s+([a-z]+)|([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?)(?:\s+(\d{4}))?$')

def soft_days(text, ref, *, tz = None):
    """
        The days a **soft date** designates, from the day of `ref` (a date accepted by `parse_dated`, e.g. the time of a
        turn) in the calendar of `tz` : `(start, end)`, two ISO days (inclusive, a single day : twice the same). In
        French or English, case and accents ignored :
            - an ISO day (« 2026-12-13 »), two ISO days (« 2026-12-12/2026-12-13 »)
            - « aujourd'hui », « demain », « après-demain », « hier », « avant-hier »
            - « dans 4 jours », « il y a deux jours » (« in 4 days », « 2 days ago »)
            - a day of the week : the next one (« samedi », « jeudi prochain »), the last one (« samedi dernier »)
            - « ce week-end » / « le week-end prochain » (its Saturday and Sunday : the coming one), « le week-end
              dernier » ; « cette semaine », « la semaine prochaine », « la semaine dernière » (Monday to Sunday)
            - a day of a month (« le 30 décembre », « 5 janvier 2027 », « December 30 ») : its year given, else the
              occurrence closest to `ref`
            - a period between two of them : « du lundi au mercredi », « from today to Sunday »
        Raises a `ValueError` for anything else
    """
    timestamp = parse_dated(ref, what = '`ref`', tz = tz)[0]
    if timestamp is None: raise ValueError('`ref` is required')
    day = to_datetime(timestamp, tz).date()
    key = re.sub(r"[\s,;!?'’]+", ' ', _fold(str(text))).strip(' .')
    if not key: raise ValueError('an empty date')

    match = _SOFT_ISO_RANGE_RE.match(key)
    if match: return _soft_period(match.group(1), match.group(2))
    match = _SOFT_RANGE_RE.match(key)
    if match:
        first, last = match.group(1), match.group(2)
        # « du 12 au 14 décembre » : the first day takes the month (and the year) of the last one
        tail = _SOFT_DAY_MONTH_RE.match(re.sub(r'^(?:le|the)\s+', '', last))
        if re.fullmatch(r'\d{1,2}(?:er)?', first) and tail and tail.group(1):
            first = '{} {}{}'.format(first, tail.group(2), ' ' + tail.group(5) if tail.group(5) else '')
        start, end = soft_days(first, ref, tz = tz)[0], soft_days(last, ref, tz = tz)[1]
        return _soft_period(start, end)
    return _soft_single(key, day)

def _soft_single(key, day):
    """ `(start, end)` of a folded soft date without a range (see `soft_days`) """
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', key): return _soft_period(key, key)
    if key in _SOFT_DAYS:
        value = (day + datetime.timedelta(days = _SOFT_DAYS[key])).isoformat()
        return value, value

    for pattern, sign in ((_SOFT_IN_RE, 1), (_SOFT_AGO_RE, -1)):
        match = pattern.match(key)
        if match:
            n = _soft_number(next(group for group in match.groups() if group))
            value = (day + datetime.timedelta(days = sign * n)).isoformat()
            return value, value

    words = key.replace("'", ' ').split()
    direction = 1
    if words and words[-1] in _SOFT_NEXT:   words = words[: -1]
    elif words and words[-1] in _SOFT_LAST: direction, words = -1, words[: -1]
    elif len(words) > 1 and ' '.join(words[-2 :]) in _SOFT_NEXT: words = words[: -2]
    if words and words[0] in ('next', 'prochain', 'prochaine'): words = words[1 :]
    elif words and words[0] in ('last', 'dernier', 'derniere'): direction, words = -1, words[1 :]
    while words and words[0] in _SOFT_THIS: words = words[1 :]
    core = ' '.join(words)

    if core in _WEEKEND_KEYS:
        return parse_weekend(relative_date(day.isoformat(), 'week-end', 0 if direction > 0 else -1, lang = 'fr'))
    if core in ('semaine', 'week'):
        n = 0 if key.split()[0] in ('cette', 'this') else direction
        return parse_week(relative_date(day.isoformat(), 'semaine', n, lang = 'fr'))
    if _is_weekday(core):
        value = relative_date(day.isoformat(), core, direction)
        return value, value

    match = _SOFT_DAY_MONTH_RE.match(core)
    if match: return _soft_day_month(match, day)
    raise ValueError('unknown date {!r}'.format(key))

def _soft_day_month(match, day):
    """ A day of a month (« 30 décembre », « december 30 », a year or not) : its year given, else the occurrence of the
        day closest to `day` """
    number, name, other_name, other_number, year = match.groups()
    months = {_fold(month) : i + 1 for names in _MONTHS.values() for i, month in enumerate(names)}
    month  = months.get(name or other_name, None)
    if month is None: raise ValueError('unknown month {!r}'.format(name or other_name))
    number = int(number or other_number)
    years  = [int(year)] if year else [day.year - 1, day.year, day.year + 1]
    candidates = []
    for value in years:
        try:
            candidates.append(datetime.date(value, month, number))
        except ValueError:
            continue
    if not candidates: raise ValueError('invalid day {} of {}'.format(number, name or other_name))
    value = min(candidates, key = lambda date: abs((date - day).days)).isoformat()
    return value, value

def _soft_number(word):
    if word.isdigit(): return int(word)
    if word in _SOFT_NUMBERS: return _SOFT_NUMBERS[word]
    raise ValueError('unknown number {!r}'.format(word))

def _soft_period(start, end):
    start, end = datetime.date.fromisoformat(start), datetime.date.fromisoformat(end)
    if end < start: raise ValueError('a period ends after it starts, got {} to {}'.format(start, end))
    return start.isoformat(), end.isoformat()

def with_time(day, at):
    """ The ISO `day` at the time `at` (`"14:30"`, `"14h30"`, `"14h"`) : `"2026-09-02 14:30"` (`day`
        unchanged when `at` is `None`) """
    if at is None: return day
    match = re.fullmatch(r'\s*(\d{1,2})\s*[:h]\s*(\d{2})?\s*', str(at))
    if not match: raise ValueError('invalid time `at` : {!r} (expected "HH:MM")'.format(at))
    return '{} {:02d}:{}'.format(day, int(match.group(1)), match.group(2) or '00')

def _is_weekday(key):
    try:
        weekday_index(key)
        return True
    except ValueError:
        return False

##############################
#         Rendering          #
##############################

def _instant(timestamp, precision, end):
    """ The instant rendered for a bound : the last one an exclusive `end` bound covers """
    return timestamp - 1. if end and (precision or DEFAULT_PRECISION) in _PERIODS else timestamp

def format_iso(timestamp, precision = None, *, end = False, tz = None):
    """ The ISO date of `timestamp` at its `precision` (`"2023-05"`), `None` kept """
    if timestamp is None: return None
    precision = precision or DEFAULT_PRECISION
    date = to_datetime(_instant(timestamp, precision, end), tz)
    if precision == 'season': return season_text(* _season_start(date.year, date.month), 'fr')
    return date.strftime(_ISO_FORMATS[precision])

def format_human(timestamp, precision = None, lang = 'en', *, end = False, tz = None, with_weekday = False):
    """ The date of `timestamp` for a reader, at its `precision` (« 12 mai 2023 », « mai 2023 »,
        « 2023 » ; a `minute` is rendered as its day) ; `with_weekday` : a day is prefixed by its day
        of the week (« mardi 21 avril 2026 » : what a relative day of the conversation — « le resto
        de mardi » — is matched against) """
    if timestamp is None: return None
    precision = precision or DEFAULT_PRECISION
    date   = to_datetime(_instant(timestamp, precision, end), tz)
    months = _MONTHS[lang if lang in _MONTHS else 'en']
    if precision == 'year':     return str(date.year)
    if precision == 'season':   return season_text(* _season_start(date.year, date.month), lang if lang in _SEASON_NAMES else 'en')
    if precision == 'month':    return '{} {}'.format(months[date.month - 1], date.year)
    day = _WEEKDAYS[lang if lang in _WEEKDAYS else 'en'][date.weekday()] + ' ' if with_weekday else ''
    if lang == 'fr':            return '{}{} {} {}'.format(day, '1er' if date.day == 1 else date.day, months[date.month - 1], date.year)
    return '{}{} {} {}'.format(day, date.day, months[date.month - 1], date.year)

def format_datetime(timestamp, lang = 'en', *, tz = None):
    """ The date and time of `timestamp` for a reader, in the calendar of `tz` : its day with its day
        of the week, then its time (« mardi 11 novembre 2026, 15 h 20 », "Tuesday 11 November 2026,
        15:20") ; `None` kept """
    if timestamp is None: return None
    date = to_datetime(timestamp, tz)
    day  = format_human(timestamp, 'day', lang, tz = tz, with_weekday = True)
    if lang == 'fr': return '{}, {} h {:02d}'.format(day, date.hour, date.minute)
    return '{}, {:02d}:{:02d}'.format(day, date.hour, date.minute)

_RELATIVE_TIME  = {
    'fr'    : {
        'today' : "aujourd'hui", 'yesterday' : 'hier',
        'day' : 'il y a {} jours', 'week' : ('il y a 1 semaine', 'il y a {} semaines'),
        'month' : ('il y a 1 mois', 'il y a {} mois'), 'year' : ('il y a 1 an', 'il y a {} ans')
    },
    'en'    : {
        'today' : 'today', 'yesterday' : 'yesterday',
        'day' : '{} days ago', 'week' : ('1 week ago', '{} weeks ago'),
        'month' : ('1 month ago', '{} months ago'), 'year' : ('1 year ago', '{} years ago')
    }
}

def relative_time(timestamp, now, lang = 'en', tz = None):
    """
        The date of `timestamp` relative to `now`, in calendar days (in the time zone `tz`, `None`
        = local time) : "today", "yesterday", "3 days ago", "2 weeks ago", "4 months ago", "1 year
        ago" (in `lang`)
    """
    words = _RELATIVE_TIME.get(lang, _RELATIVE_TIME['en'])
    days  = (to_datetime(now, tz).date() - to_datetime(timestamp, tz).date()).days

    if days <= 0:   return words['today']
    elif days == 1: return words['yesterday']
    elif days < 7:  return words['day'].format(days)

    for unit, size, limit in (('week', 7, 30), ('month', 30, 365), ('year', 365, None)):
        if limit is None or days < limit:
            n = max(1, days // size)
            return words[unit][0] if n == 1 else words[unit][1].format(n)

_ELAPSED_TIME   = {
    'fr'    : {
        'now' : "à l'instant", 'minutes' : 'il y a {m} min', 'hours' : 'il y a {h} h', 'hours_minutes' : 'il y a {h} h {m:02d}',
        'today' : "aujourd'hui à {time}", 'yesterday' : 'hier à {time}', 'weekday' : '{day} à {time}'
    },
    'en'    : {
        'now' : 'just now', 'minutes' : '{m} min ago', 'hours' : '{h} h ago', 'hours_minutes' : '{h} h {m} min ago',
        'today' : 'today at {time}', 'yesterday' : 'yesterday at {time}', 'weekday' : '{day} at {time}'
    }
}
# below `_ELAPSED_HOURS` hours, a time is rendered as a duration (« il y a 2 h 05 »), beyond as a moment of a day
_ELAPSED_HOURS  = 6

def elapsed_time(timestamp, now, lang = 'en', tz = None):
    """
        How long ago `timestamp` was, at `now`, for a reader : a duration when recent (« à l'instant »,
        « il y a 12 min », « il y a 2 h 05 »), then the moment in the calendar of `tz` (« aujourd'hui à
        9 h 10 », « hier à 22 h 10 », « lundi à 9 h 10 » within a week), then `relative_time` (« il y a
        2 semaines »). A `timestamp` after `now` is « à l'instant »
    """
    words   = _ELAPSED_TIME.get(lang, _ELAPSED_TIME['en'])
    minutes = int(max(0., now - timestamp) // 60)
    if minutes < 1:     return words['now']
    if minutes < 60:    return words['minutes'].format(m = minutes)

    hours, rest = divmod(minutes, 60)
    if hours < _ELAPSED_HOURS:
        return words['hours'].format(h = hours) if not rest else words['hours_minutes'].format(h = hours, m = rest)

    date = to_datetime(timestamp, tz)
    days = (to_datetime(now, tz).date() - date.date()).days
    time = '{} h {:02d}'.format(date.hour, date.minute) if lang == 'fr' else '{:02d}:{:02d}'.format(date.hour, date.minute)
    if days <= 0:   return words['today'].format(time = time)
    if days == 1:   return words['yesterday'].format(time = time)
    if days < 7:    return words['weekday'].format(day = weekday(timestamp, lang, tz = tz), time = time)
    return relative_time(timestamp, now, lang, tz)

_DURATION   = {
    'fr'    : {
        'short' : "moins d'une minute", 'minutes' : '{m} min', 'hours' : '{h} h', 'hours_minutes' : '{h} h {m} min',
        'days' : '{d} j', 'days_hours' : '{d} j {h} h'
    },
    'en'    : {
        'short' : 'less than a minute', 'minutes' : '{m} min', 'hours' : '{h} h', 'hours_minutes' : '{h} h {m} min',
        'days' : '{d} d', 'days_hours' : '{d} d {h} h'
    }
}

def format_duration(seconds, lang = 'en'):
    """ A duration of `seconds` for a reader : « moins d'une minute », « 40 min », « 1 h 5 min », « 2 h », « 1 j 3 h »
        (the minutes dropped beyond a day) """
    words   = _DURATION.get(lang, _DURATION['en'])
    minutes = int(max(0., seconds) // 60)
    if minutes < 1:     return words['short']
    if minutes < 60:    return words['minutes'].format(m = minutes)
    hours, rest = divmod(minutes, 60)
    if hours < 24:
        return words['hours'].format(h = hours) if not rest else words['hours_minutes'].format(h = hours, m = rest)
    days, hours = divmod(hours, 24)
    return words['days'].format(d = days) if not hours else words['days_hours'].format(d = days, h = hours)

def weekday(timestamp, lang = 'en', *, tz = None):
    """ The day of the week of `timestamp` in `lang` (« vendredi ») : what a relative day of an
        excerpt (« lundi », « last Friday ») is computed from """
    if timestamp is None: return None
    return _WEEKDAYS[lang if lang in _WEEKDAYS else 'en'][to_datetime(timestamp, tz).weekday()]

def weekday_index(name):
    """ The index (Monday = 0) of a day of the week named in any supported language (« lundi »,
        `"Monday"`, case and accents ignored) ; raises a `ValueError` otherwise """
    if isinstance(name, str):
        key = _fold(name)
        for days in _WEEKDAYS.values():
            for i, day in enumerate(days):
                if _fold(day) == key: return i
    raise ValueError('invalid day of the week : {!r} (expected e.g. "lundi" / "Monday")'.format(name))

def _fold(text):
    text = unicodedata.normalize('NFKD', text.strip().lower())
    return ''.join(c for c in text if not unicodedata.combining(c))
