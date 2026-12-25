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

""" Calendar dates of the agent (``models.nlu.dates``) : precision, exclusive end bounds, rendering
(ISO / human, fr / en), time zones and relative dates. """

import typing
import datetime

import pytest

from models.nlu import dates

class Ref(typing.NamedTuple):
    """ A reference with a `time` (e.g. a turn of an excerpt) : what `parse_dated` accepts """
    time : float

def ts(text, tz = None):
    date = datetime.datetime.fromisoformat(text)
    return dates.to_timestamp(date, tz)

@pytest.mark.parametrize('text, precision, start, end', [
    ('2023',             'year',   '2023-01-01T00:00:00', '2024-01-01T00:00:00'),
    ('2023-12',          'month',  '2023-12-01T00:00:00', '2024-01-01T00:00:00'),
    ('2023-05',          'month',  '2023-05-01T00:00:00', '2023-06-01T00:00:00'),
    ('2023-05-12',       'day',    '2023-05-12T00:00:00', '2023-05-13T00:00:00'),
    ('2023-05-12 14:03', 'minute', '2023-05-12T14:03:00', '2023-05-12T14:03:00'),
])
def test_parse_iso(text, precision, start, end):
    assert dates.parse_iso(text) == (ts(start), precision)
    assert dates.parse_iso(text, end = True) == (ts(end), precision)

def test_parse_iso_rejects_invalid_dates():
    for bad in ('hier', '2023-13', '12/05/2023', None, 2023):
        with pytest.raises(ValueError):
            dates.parse_iso(bad)

def test_parse_dated_accepts_iso_timestamps_and_turns():
    turn = Ref(time = ts('2026-09-02T14:03:00'))
    assert dates.parse_dated('2026-09') == (ts('2026-09-01T00:00:00'), 'month')
    assert dates.parse_dated('2026-09-01', end = True) == (ts('2026-09-02T00:00:00'), 'day')
    assert dates.parse_dated(turn) == (turn.time, 'minute')
    assert dates.parse_dated(1000) == (1000., 'minute') and dates.parse_dated(None) == (None, None)
    for bad in ('hier', '01/09/2026', True, ['2026']):
        with pytest.raises(ValueError):
            dates.parse_dated(bad)

def test_format_iso_round_trip_of_end_bounds():
    for text in ('2023', '2023-05', '2023-05-12'):
        start, precision = dates.parse_iso(text)
        end, _ = dates.parse_iso(text, end = True)
        assert dates.format_iso(start, precision) == text
        assert dates.format_iso(end, precision, end = True) == text
    assert dates.format_iso(ts('2023-05-12T14:03:00'), 'minute', end = True) == '2023-05-12 14:03'
    assert dates.format_iso(None) is None and dates.format_iso(ts('2023-05-12T14:03:00')) == '2023-05-12'

@pytest.mark.parametrize('lang, precision, expected', [
    ('fr', 'day', '1er mai 2023'), ('fr', 'month', 'mai 2023'), ('fr', 'year', '2023'), ('fr', 'minute', '1er mai 2023'),
    ('en', 'day', '1 May 2023'), ('en', 'month', 'May 2023'), (None, None, '1 May 2023')
])
def test_format_human(lang, precision, expected):
    assert dates.format_human(ts('2023-05-01T10:00:00'), precision, lang) == expected

def test_format_human_with_weekday_and_end_bound():
    assert dates.format_human(ts('2026-04-21T10:00:00'), 'day', 'fr', with_weekday = True) == 'mardi 21 avril 2026'
    # an exclusive end bound is rendered as the last period it covers
    assert dates.format_human(ts('2024-01-01T00:00:00'), 'year', 'fr', end = True) == '2023'

@pytest.mark.parametrize('lang, expected', [
    ('fr', 'mardi 21 avril 2026, 9 h 05'), ('en', 'Tuesday 21 April 2026, 09:05'), (None, 'Tuesday 21 April 2026, 09:05')
])
def test_format_datetime(lang, expected):
    assert dates.format_datetime(ts('2026-04-21T09:05:00'), lang) == expected
    assert dates.format_datetime(None, lang) is None

def test_format_datetime_in_a_time_zone():
    """ The day and the time are read in the calendar of `tz` : 23:30 UTC is already the next day in Brussels """
    instant = ts('2026-10-31T23:30:00', 'UTC')
    assert dates.format_datetime(instant, 'fr', tz = 'Europe/Brussels') == 'dimanche 1er novembre 2026, 0 h 30'
    assert dates.format_datetime(instant, 'en', tz = 'UTC') == 'Saturday 31 October 2026, 23:30'

_DAY = 24 * 3600.

@pytest.mark.parametrize('days, lang, expected', [
    (0, 'fr', "aujourd'hui"), (1, 'fr', 'hier'), (3, 'fr', 'il y a 3 jours'), (7, 'fr', 'il y a 1 semaine'),
    (20, 'fr', 'il y a 2 semaines'), (45, 'fr', 'il y a 1 mois'), (400, 'fr', 'il y a 1 an'),
    (800, 'en', '2 years ago'), (1, 'en', 'yesterday'), (100, 'en', '3 months ago'), (-1, 'en', 'today')
])
def test_relative_time(days, lang, expected):
    t0 = ts('2026-04-21T12:00:00')
    assert dates.relative_time(t0, t0 + days * _DAY, lang) == expected

def test_relative_time_counts_calendar_days_of_the_time_zone():
    """ 23:30 → 00:30 the next day is « yesterday » in calendar days, whatever the elapsed hour """
    before, now = ts('2026-10-31T22:30:00', 'UTC'), ts('2026-10-31T23:30:00', 'UTC')
    assert dates.relative_time(before, now, 'en', tz = 'UTC') == 'today'
    assert dates.relative_time(before, now, 'en', tz = 'Europe/Brussels') == 'yesterday'

_MINUTE = 60.

@pytest.mark.parametrize('minutes, lang, expected', [
    (0, 'fr', "à l'instant"), (-5, 'fr', "à l'instant"), (12, 'fr', 'il y a 12 min'), (120, 'fr', 'il y a 2 h'),
    (125, 'fr', 'il y a 2 h 05'), (12, 'en', '12 min ago'), (125, 'en', '2 h 5 min ago'), (0.5, 'en', 'just now')
])
def test_elapsed_time_as_a_duration(minutes, lang, expected):
    now = ts('2026-04-21T20:00:00')
    assert dates.elapsed_time(now - minutes * _MINUTE, now, lang) == expected

@pytest.mark.parametrize('when, lang, expected', [
    ('2026-04-21T09:10:00', 'fr', "aujourd'hui à 9 h 10"), ('2026-04-20T22:10:00', 'fr', 'hier à 22 h 10'),
    ('2026-04-18T09:10:00', 'fr', 'samedi à 9 h 10'), ('2026-04-01T09:10:00', 'fr', 'il y a 2 semaines'),
    ('2026-04-20T22:10:00', 'en', 'yesterday at 22:10'), ('2026-04-18T09:10:00', 'en', 'Saturday at 09:10')
])
def test_elapsed_time_as_a_moment(when, lang, expected):
    """ Beyond a few hours, the moment in the calendar (a night is « hier soir », not « il y a 10 h ») """
    assert dates.elapsed_time(ts(when), ts('2026-04-21T20:00:00'), lang) == expected

def test_elapsed_time_in_a_time_zone():
    before, now = ts('2026-10-31T16:30:00', 'UTC'), ts('2026-10-31T23:30:00', 'UTC')
    assert dates.elapsed_time(before, now, 'fr', tz = 'UTC') == "aujourd'hui à 16 h 30"
    assert dates.elapsed_time(before, now, 'fr', tz = 'Europe/Brussels') == 'hier à 17 h 30'

def test_time_zone_is_only_a_calendar():
    """ The same calendar date is another instant in another zone ; the zone never reads a clock """
    tokyo, _    = dates.parse_iso('2023-05-12', tz = 'Asia/Tokyo')
    brussels, _ = dates.parse_iso('2023-05-12', tz = 'Europe/Brussels')
    assert brussels - tokyo == 7 * 3600.
    assert dates.format_iso(tokyo, 'day', tz = 'Asia/Tokyo') == '2023-05-12'
    assert dates.format_iso(tokyo, 'minute', tz = 'Europe/Brussels') == '2023-05-11 17:00'
    # a DST change inside a period : the end of the day is still the next midnight
    start, _ = dates.parse_iso('2023-03-26', tz = 'Europe/Brussels')
    end, _   = dates.parse_iso('2023-03-26', end = True, tz = 'Europe/Brussels')
    assert end - start == 23 * 3600.
    assert dates.get_timezone(None) is None and dates.get_timezone(dates.get_timezone('UTC')).key == 'UTC'
    with pytest.raises(ValueError): dates.get_timezone(3)

def test_weekday():
    t = dates.to_timestamp(datetime.datetime(2026, 10, 2, 23, 30), 'Europe/Paris')
    assert dates.weekday(t, 'fr', tz = 'Europe/Paris') == 'vendredi'
    # the same instant is already Saturday in Tokyo : the calendar of the agent decides
    assert dates.weekday(t, 'en', tz = 'Asia/Tokyo') == 'Saturday'
    assert dates.weekday(None) is None

def test_weekday_index():
    assert dates.weekday_index('lundi') == 0 and dates.weekday_index(' Dimanche ') == 6
    assert dates.weekday_index('FRIDAY') == 4 and dates.weekday_index('Mercredi') == 2
    for bad in ('lundo', '', None, 3):
        with pytest.raises(ValueError):
            dates.weekday_index(bad)

def test_shift_days():
    turn = Ref(time = ts('2026-09-02T14:03:00'))
    assert dates.shift_days(turn, -3) == '2026-08-30' and dates.shift_days('2026-09-01', 1) == '2026-09-02'
    for ref, n in ((None, 1), ('2026-09-01', 'un'), ('2026-09-01', True)):
        with pytest.raises(ValueError):
            dates.shift_days(ref, n)

@pytest.mark.parametrize('day, expected_last, expected_next', [
    ('lundi', '2026-09-28', '2026-10-05'), ('Friday', '2026-09-25', '2026-10-09'), ('Mercredi', '2026-09-30', '2026-10-07'),
    ('dimanche', '2026-09-27', '2026-10-04'), ('Thursday', '2026-10-01', '2026-10-08')
])
def test_weekday_date(day, expected_last, expected_next):
    """ « depuis lundi » said on Friday 2 October 2026 : the closest day strictly before / after """
    friday = Ref(time = ts('2026-10-02T18:30:00'))
    assert dates.weekday_date(friday, day, -1) == expected_last
    assert dates.weekday_date(friday, day, 1) == expected_next

def test_weekday_date_errors_and_time_zone():
    with pytest.raises(ValueError):
        dates.weekday_date('2026-10-02', 'lundo', -1)
    with pytest.raises(ValueError):
        dates.weekday_date(None, 'lundi', 1)
    # 23:30 on Friday in Paris is already Saturday in Tokyo : the previous Saturday is a week before
    late = dates.to_timestamp(datetime.datetime(2026, 10, 2, 23, 30), 'Europe/Paris')
    assert dates.weekday_date(late, 'samedi', -1, tz = 'Europe/Paris') == '2026-09-26'
    assert dates.weekday_date(late, 'samedi', -1, tz = 'Asia/Tokyo') == '2026-09-26'
    assert dates.weekday_date(late, 'vendredi', -1, tz = 'Asia/Tokyo') == '2026-10-02'
    assert dates.weekday_date(late, 'vendredi', -1, tz = 'Europe/Paris') == '2026-09-25'

# « dit en T3 » : vendredi 2026-10-02 18:30, Europe/Paris
_SAID   = Ref(time = ts('2026-10-02T18:30:00'))

@pytest.mark.parametrize('unit, n, expected', [
    ('lundi',    -1, '2026-09-28'),      # lundi dernier
    ('vendredi', -1, '2026-09-25'),      # strictly before the day of the turn
    ('vendredi',  1, '2026-10-09'),
    ('samedi',    2, '2026-10-10'),
    ('janvier',   1, '2027-01'),         # « en janvier », said in October
    ('octobre',  -1, '2025-10'),
    ('jour',     -1, '2026-10-01'),
    ('jours',    10, '2026-10-12'),
    ('semaine',  -1, 'semaine du 2026-09-21'),
    ('mois',      1, '2026-11'),
    ('Année',     0, '2026'),
])
def test_relative_date(unit, n, expected):
    assert dates.relative_date(_SAID, unit, n) == expected

@pytest.mark.parametrize('unit, n, expected', [
    ('monday',   -1, '2026-09-28'),      # last Monday
    ('Friday',    1, '2026-10-09'),
    ('January',   1, '2027-01'),         # « in January », said in October
    ('march',    -1, '2026-03'),
    ('day',      -3, '2026-09-29'),
    ('days',     10, '2026-10-12'),
    ('week',     -1, 'week of 2026-09-21'),
    ('weeks',     2, 'week of 2026-10-12'),
    ('semaine',  -1, 'week of 2026-09-21'),  # the units of every language, a week rendered in `lang`
    ('month',     1, '2026-11'),
    ('Years',    -2, '2024'),
])
def test_relative_date_in_english(unit, n, expected):
    assert dates.relative_date(_SAID, unit, n, lang = 'en') == expected

def test_relative_date_language_of_a_week_and_of_the_errors():
    assert dates.relative_date(_SAID, 'week', -1) == 'semaine du 2026-09-21'      # French by default
    assert dates.relative_date(_SAID, 'janvier', 1, lang = 'en') == '2027-01'
    with pytest.raises(ValueError, match = '"jour", "semaine", "mois" or "année"'):
        dates.relative_date(_SAID, 'century', 1)
    with pytest.raises(ValueError, match = '"day", "week", "month" or "year"'):
        dates.relative_date(_SAID, 'century', 1, lang = 'en')

def test_parse_week():
    # a rendered week is read back as its days (Monday -> Sunday), whatever its language and its day
    for text in ('semaine du 2026-11-09', 'week of 2026-11-09', ' Semaine du 2026-11-11 '):
        assert dates.parse_week(text) == ('2026-11-09', '2026-11-15')
    assert dates.parse_week(dates.relative_date(_SAID, 'semaine', 1)) is not None
    for other in ('2026-11-09', 'semaine du 2026-13-01', 'la semaine du 2026-11-09', None, 2026):
        assert dates.parse_week(other) is None

def test_relative_date_time_and_errors():
    assert dates.relative_date(_SAID, 'vendredi', 1, at = '10h') == '2026-10-09 10:00'
    assert dates.with_time('2026-10-09', '9:30') == '2026-10-09 09:30'
    for args, kwargs in ((('mois', 1), {'at' : '10:00'}), (('lundi', 0), {}), (('siècle', 1), {}), (('jour', 1.5), {})):
        with pytest.raises(ValueError):
            dates.relative_date(_SAID, * args, ** kwargs)

@pytest.mark.parametrize('unit, n, lang, expected', [
    ('été',       -1, 'fr', 'été 2026'),          # « cet été », said in October
    ('ete',        1, 'fr', 'été 2027'),
    ('hiver',      1, 'fr', 'hiver 2026-2027'),   # a winter starts in December : two years
    ('hiver',     -1, 'fr', 'hiver 2025-2026'),
    ('automne',    0, 'fr', 'automne 2026'),      # the current one
    ('automne',    1, 'fr', 'automne 2027'),      # strictly after the season of the turn
    ('printemps',  2, 'fr', 'printemps 2028'),
    ('summer',    -1, 'en', 'summer 2026'),
    ('fall',       1, 'en', 'autumn 2027'),
    ('Winter',     1, 'en', 'winter 2026-2027'),
])
def test_relative_date_of_a_season(unit, n, lang, expected):
    assert dates.relative_date(_SAID, unit, n, lang = lang) == expected

def test_a_season_is_a_precision():
    # « été 2027 » : some time in the summer, read as the start of its period and rendered back as a season
    start, precision = dates.parse_iso('été 2027')
    assert precision == 'season' and start == ts('2027-06-01T00:00:00')
    assert dates.parse_iso('summer 2027', end = True)[0] == ts('2027-09-01T00:00:00')
    for text in ("l'hiver 2026-2027", 'hiver 2027', 'winter 2026-2027'):
        assert dates.parse_iso(text) == (ts('2026-12-01T00:00:00'), 'season'), text
    assert dates.parse_iso('hiver 2026-2027', end = True)[0] == ts('2027-03-01T00:00:00')
    assert dates.format_iso(start, 'season') == 'été 2027' and dates.format_human(start, 'season', 'en') == 'summer 2027'
    assert dates.format_iso(dates.parse_iso('été 2027', end = True)[0], 'season', end = True) == 'été 2027'
    assert dates.format_human(ts('2027-01-10T12:00:00'), 'season', 'fr') == 'hiver 2026-2027'
    for other in ('été 2027-2028', 'mai 2027', 'saison 2027', 'été'):
        assert dates.parse_season(other) is None
        with pytest.raises(ValueError):
            dates.parse_iso(other)
    with pytest.raises(ValueError):
        dates.relative_date(_SAID, 'été', 0)           # not the current season
    with pytest.raises(ValueError):
        dates.relative_date(_SAID, 'été', 1, at = '10:00')

@pytest.mark.parametrize('ref, unit, n, expected', [
    (_SAID, 'week-end', -1, 'week-end du 2026-09-26'),      # said on a Friday
    (_SAID, 'week-end',  1, 'week-end du 2026-10-03'),
    (_SAID, 'weekend',   0, 'week-end du 2026-10-03'),      # « ce week-end » : the next one
    (_SAID, 'week-end',  2, 'week-end du 2026-10-10'),
    (Ref(time = ts('2026-10-04T11:00:00')), 'week-end',  0, 'week-end du 2026-10-03'),   # said on a Sunday : this one
    (Ref(time = ts('2026-10-04T11:00:00')), 'week-end', -1, 'week-end du 2026-09-26'),
    (Ref(time = ts('2026-10-03T11:00:00')), 'week-end',  1, 'week-end du 2026-10-10'),
])
def test_relative_date_of_a_weekend(ref, unit, n, expected):
    assert dates.relative_date(ref, unit, n) == expected

def test_parse_weekend():
    # a rendered weekend is read back as its Saturday and its Sunday, whatever its language and its day
    for text in ('week-end du 2026-10-03', 'weekend of 2026-10-04', 'le week-end du 2026-10-03'):
        assert dates.parse_weekend(text) == ('2026-10-03', '2026-10-04'), text
    assert dates.relative_date(_SAID, 'weekend', 1, lang = 'en') == 'weekend of 2026-10-03'
    for other in ('2026-10-03', 'semaine du 2026-09-28', 'week-end du 2026-13-01', None):
        assert dates.parse_weekend(other) is None


# --- soft dates : the days a date written as spoken designates, from a Thursday ----------------------------------------

THURSDAY = '2026-12-10 19:30'

@pytest.mark.parametrize('text, start, end', [
    ("aujourd'hui", '2026-12-10', '2026-12-10'), ('Aujourd’hui', '2026-12-10', '2026-12-10'), ('today', '2026-12-10', '2026-12-10'),
    ('demain', '2026-12-11', '2026-12-11'), ('après-demain', '2026-12-12', '2026-12-12'), ('hier', '2026-12-09', '2026-12-09'),
    ('avant-hier', '2026-12-08', '2026-12-08'), ('dans 4 jours', '2026-12-14', '2026-12-14'),
    ('dans quatre jours', '2026-12-14', '2026-12-14'), ('il y a 2 jours', '2026-12-08', '2026-12-08'),
    ('in 3 days', '2026-12-13', '2026-12-13'), ('2 days ago', '2026-12-08', '2026-12-08'),
    ('samedi', '2026-12-12', '2026-12-12'), ('jeudi prochain', '2026-12-17', '2026-12-17'),
    ('samedi dernier', '2026-12-05', '2026-12-05'), ('next thursday', '2026-12-17', '2026-12-17'),
    ('last Sunday', '2026-12-06', '2026-12-06'), ('ce week-end', '2026-12-12', '2026-12-13'),
    ('le week-end dernier', '2026-12-05', '2026-12-06'), ('this weekend', '2026-12-12', '2026-12-13'),
    ('cette semaine', '2026-12-07', '2026-12-13'), ('la semaine prochaine', '2026-12-14', '2026-12-20'),
    ('la semaine dernière', '2026-11-30', '2026-12-06'), ('next week', '2026-12-14', '2026-12-20'),
    ('le 30 décembre', '2026-12-30', '2026-12-30'), ('5 janvier', '2027-01-05', '2027-01-05'),
    ('December 30', '2026-12-30', '2026-12-30'), ('le 1er janvier 2027', '2027-01-01', '2027-01-01'),
    ('2026-12-13', '2026-12-13', '2026-12-13'), ('2026-12-12/2026-12-13', '2026-12-12', '2026-12-13'),
    ('du lundi au mercredi', '2026-12-14', '2026-12-16'), ('du 12 au 14 décembre', '2026-12-12', '2026-12-14'),
    ('from today to Sunday', '2026-12-10', '2026-12-13'), ('entre demain et samedi', '2026-12-11', '2026-12-12')
])
def test_soft_days(text, start, end):
    assert dates.soft_days(text, THURSDAY) == (start, end)

@pytest.mark.parametrize('text', ['bientôt', '', 'du 14 au 20', '2026-13-40', 'du samedi au jeudi dernier', 'le 31 février'])
def test_soft_days_refuses_what_it_cannot_read(text):
    with pytest.raises(ValueError): dates.soft_days(text, THURSDAY)

def test_soft_days_reads_the_day_in_the_calendar_of_the_time_zone():
    # 23:30 in Paris is already the next day in Tokyo
    late = datetime.datetime(2026, 12, 10, 23, 30, tzinfo = __import__('zoneinfo').ZoneInfo('Europe/Paris')).timestamp()
    assert dates.soft_days('demain', late, tz = 'Europe/Paris') == ('2026-12-11', '2026-12-11')
    assert dates.soft_days('demain', late, tz = 'Asia/Tokyo') == ('2026-12-12', '2026-12-12')


def test_format_duration():
    assert dates.format_duration(20, 'fr') == dates._DURATION['fr']['short']
    assert dates.format_duration(40 * 60, 'fr') == '40 min'
    assert dates.format_duration(3600 + 5 * 60, 'fr') == '1 h 5 min' and dates.format_duration(7200, 'en') == '2 h'
    assert dates.format_duration(86400 + 3 * 3600 + 120, 'fr') == '1 j 3 h' and dates.format_duration(-5, 'en') == \
        dates._DURATION['en']['short']
