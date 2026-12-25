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
    The dates of the agenda entries (pure code), shared by the writer (`render.py`, `tools/agenda.py`) and
    the agent (`reader/render.py`) : their period (`entry_bounds`), the entries to come or close to a time
    (`upcoming`, `agenda_window`) and their date in words (`format_entry_date`). The dates are those of
    the calendar `tz` of the agent, never of the clock : `now` is the time of the turn.
"""

import datetime

from ..utils import dates

def entry_bounds(entry, *, tz = None):
    """ `(start, end, precision)` of an agenda entry : the timestamps of its first instant and of the
        end of its last period (exclusive) — an entry at a time of day covers that whole day """
    start, precision = dates.parse_iso(entry.when, tz = tz)
    if entry.until:
        end = dates.parse_iso(entry.until, end = True, tz = tz)[0]
    else:
        when = entry.when.strip()[: 10] if precision == 'minute' else entry.when
        end  = dates.parse_iso(when, end = True, tz = tz)[0]
    return start, max(start, end), precision

def upcoming(entries, now, *, tz = None):
    """ The planned entries not over at `now` (an entry of the day included), chronological """
    return _sorted([entry for entry in entries if entry.is_planned and entry_bounds(entry, tz = tz)[1] > now], tz)

def agenda_window(entries, now, *, tz = None, horizon = 7, past = 1):
    """
        The planned entries whose period meets the calendar days `[today - past, today + horizon]`
        (`today` = the day of `now` in `tz`), chronological : what is close to `now`, a past day
        included (« c'était hier »)
    """
    today = dates.to_datetime(now, tz).date()
    lower = _day_start(today - datetime.timedelta(days = past), tz)
    upper = _day_start(today + datetime.timedelta(days = horizon + 1), tz)
    selected = []
    for entry in entries:
        if not entry.is_planned: continue
        start, end, _ = entry_bounds(entry, tz = tz)
        if start < upper and end > lower: selected.append(entry)
    return _sorted(selected, tz)

def recent_entries(entries, now, *, past, tz = None):
    """
        `(kept, hidden)` : the planned entries of `entries` whose period ends after the start of the calendar day
        `past` days before the day of `now` (in `tz`) — those to come and the recent past ones —, in their order,
        and the number of the planned entries over before it
    """
    today = dates.to_datetime(now, tz).date()
    lower = _day_start(today - datetime.timedelta(days = past), tz)
    kept, hidden = [], 0
    for entry in entries:
        if not entry.is_planned: continue
        if entry_bounds(entry, tz = tz)[1] > lower: kept.append(entry)
        else: hidden += 1
    return kept, hidden

def format_when(when, lang, *, at_time, tz = None, end = False):
    """ « jeudi 11 juin 2026 à 14:00 » / « avril 2027 » : a date of the agenda at its precision, in
        `lang` ; `at_time` : the template of a time of day (« à {time} ») """
    timestamp, precision = dates.parse_iso(when, tz = tz, end = end)
    text = dates.format_human(
        timestamp, precision, lang, tz = tz, end = end, with_weekday = precision in ('day', 'minute')
    )
    if precision == 'minute':
        text += at_time.format(time = dates.to_datetime(timestamp, tz).strftime('%H:%M'))
    return text

def format_entry_date(entry, lang, *, at_time, tz = None):
    """ « jeudi 15 octobre 2026 à 09:00 », « novembre 2026 », with its end (` → …`) if any """
    text = format_when(entry.when, lang, at_time = at_time, tz = tz)
    if entry.until: text += ' → ' + format_when(entry.until, lang, at_time = at_time, tz = tz, end = True)
    return text

def _day_start(day, tz):
    return dates.to_timestamp(datetime.datetime(day.year, day.month, day.day), tz)

def _sorted(entries, tz):
    return sorted(entries, key = lambda entry: (entry_bounds(entry, tz = tz)[0], entry.id))
