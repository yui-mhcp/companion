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

""" The dates of the agenda (`cards/agenda.py`, pure code) : the bounds of an entry (a time of day covers
its whole day, `until` covers its last period), the entries to come (`upcoming`), the window of the
`agenda` block (calendar days `[today - past, today + horizon]` in the time zone of the agent, planned
entries only) and the date of an entry in words. `now` is always given : no clock. """

import pytest

from models.nlu.memory.cards import CANCELLED, AgendaEntry
from models.nlu.memory.cards.agenda import agenda_window, entry_bounds, format_entry_date, format_when, upcoming
from models.nlu.memory.utils import dates

TZ  = 'Europe/Paris'
NOW = 1_800_000_000.0           # vendredi 15 janvier 2027, 09:00 à Paris (08:00 UTC)

def at(iso, tz = TZ):
    return dates.parse_iso(iso, tz = tz)[0]

def ids(entries):
    return [entry.id for entry in entries]

ENTRIES = [
    AgendaEntry('A1', '2027-01-15T14:30', 'Dentiste'),
    AgendaEntry('A2', '2027-01-16', 'Cinéma'),
    AgendaEntry('A3', '2027-01-14', 'Resto'),
    AgendaEntry('A4', '2027-01-20', 'Garage'),
    AgendaEntry('A5', '2027-01-10', 'Vacances', until = '2027-01-18'),
    AgendaEntry('A6', '2027-01', 'Déménagement'),
    AgendaEntry('A7', '2027-01-13', 'Coiffeur'),
    AgendaEntry('A8', '2027-01-23', 'Trop loin'),
    AgendaEntry('A9', '2027-01-22', 'Dernier jour'),
    AgendaEntry('A10', '2027-01-17', 'Annulé', status = CANCELLED),
    AgendaEntry('A11', '2026-12', 'Mois passé')
]
BY_ID = {entry.id : entry for entry in ENTRIES}

def test_entry_bounds():
    # a time of day : from that minute to the end of its day
    assert entry_bounds(BY_ID['A1'], tz = TZ) == (at('2027-01-15T14:30'), at('2027-01-16'), 'minute')
    # a day / a month : the whole period
    assert entry_bounds(BY_ID['A2'], tz = TZ) == (at('2027-01-16'), at('2027-01-17'), 'day')
    assert entry_bounds(BY_ID['A6'], tz = TZ) == (at('2027-01'), at('2027-02'), 'month')
    # `until` covers its last day
    assert entry_bounds(BY_ID['A5'], tz = TZ) == (at('2027-01-10'), at('2027-01-19'), 'day')
    # an `until` before `when` never gives a negative period
    start, end, _ = entry_bounds(AgendaEntry('X', '2027-01-10', 'x', until = '2027-01-01'), tz = TZ)
    assert end == start

def test_upcoming_keeps_the_planned_entries_not_over():
    """ The entries of the day stay (A1 later today), the past ones and the cancelled one go """
    assert ids(upcoming(ENTRIES, NOW, tz = TZ)) == ['A6', 'A5', 'A1', 'A2', 'A4', 'A9', 'A8']
    # the appointment of 14:30 is still « to come » at 20:00 (its day is not over)
    assert 'A1' in ids(upcoming(ENTRIES, at('2027-01-15T20:00'), tz = TZ))
    assert 'A1' not in ids(upcoming(ENTRIES, at('2027-01-16T00:30'), tz = TZ))

def test_agenda_window_default():
    """ `[today - 1, today + 7]` : yesterday (A3) in, the day before (A7) out, today + 7 (A9) in,
        today + 8 (A8) out ; a period meeting the window (A5, the month A6) in ; cancelled out """
    assert ids(agenda_window(ENTRIES, NOW, tz = TZ)) == ['A6', 'A5', 'A3', 'A1', 'A2', 'A4', 'A9']

@pytest.mark.parametrize('horizon, past, expected', [
    (0, 0, ['A6', 'A5', 'A1']),
    (1, 0, ['A6', 'A5', 'A1', 'A2']),
    (7, 2, ['A6', 'A5', 'A7', 'A3', 'A1', 'A2', 'A4', 'A9']),
    (8, 1, ['A6', 'A5', 'A3', 'A1', 'A2', 'A4', 'A9', 'A8'])
])
def test_agenda_window_bounds(horizon, past, expected):
    assert ids(agenda_window(ENTRIES, NOW, tz = TZ, horizon = horizon, past = past)) == expected

def test_agenda_window_reads_today_in_the_time_zone_of_the_agent():
    """ 23:30 UTC on the 14th is already the 15th in Paris : the day of `now` depends on `tz` only """
    late    = at('2027-01-14T23:30', tz = 'UTC')
    entries = [AgendaEntry('A1', '2027-01-23', 'x')]
    assert ids(agenda_window(entries, late, tz = 'UTC')) == []                     # today + 9 in UTC
    assert ids(agenda_window(entries, late, tz = TZ, horizon = 8)) == ['A1']       # today + 8 in Paris

def test_the_date_of_an_entry_in_words():
    assert format_when('2027-01-15 14:30', 'fr', at_time = ' à {time}', tz = TZ) == 'vendredi 15 janvier 2027 à 14:30'
    assert format_when('2027-01', 'en', at_time = ' at {time}', tz = TZ) == 'January 2027'
    assert format_entry_date(BY_ID['A5'], 'fr', at_time = ' à {time}', tz = TZ) == 'dimanche 10 janvier 2027 → lundi 18 janvier 2027'

def test_a_season_in_the_agenda():
    """ A season is a date at its own precision : its whole period for the bounds, rendered as a season, never as days """
    entry = AgendaEntry('S1', 'été 2027', 'Partira en France')
    start, end, precision = entry_bounds(entry, tz = TZ)
    assert precision == 'season' and (start, end) == (at('2027-06-01'), at('2027-09-01'))
    assert format_entry_date(entry, 'fr', at_time = ' à {time}', tz = TZ) == 'été 2027'
    assert format_entry_date(AgendaEntry('S2', 'hiver 2026-2027', 'Ski'), 'en', at_time = ' at {time}', tz = TZ) == 'winter 2026-2027'
    assert ids(upcoming([entry], NOW, tz = TZ)) == ['S1']
