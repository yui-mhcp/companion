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

import re
import datetime

from .scorer import Scorer
from ._cards import WrittenState, has_snapshot, journal

# the severities, by decreasing gravity (`faux_positif` : reported, never counted as an error)
ERREUR, OUBLI, MINEUR, FAUX_POSITIF = 'erreur', 'oubli', 'mineur', 'faux_positif'
KINDS   = (ERREUR, OUBLI, MINEUR, FAUX_POSITIF)

_DAY    = r'\d{4}-\d{2}-\d{2}'
_MONTH  = r'\d{4}-\d{2}(?![-\d])'
_WEEK_RE    = re.compile(r'(?:semaine du|week of) ' + _DAY, re.I)

# the generic probes, applied to every scenario with probes — French and English forms
_RELATIVE_RE    = re.compile(
    r"\b(hier|avant-hier|demain|après-demain|aujourd'hui|ce matin|ce soir|cette semaine|ce mois-ci|"
    r"la semaine (?:dernière|prochaine)|le mois (?:dernier|prochain)|l'an(?:née)? (?:dernier|dernière|prochain|prochaine)|"
    r"(?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|janvier|février|mars|avril|mai|juin|juillet|août|"
    r"septembre|octobre|novembre|décembre) (?:dernier|prochain)|"
    r"yesterday|tomorrow|today|tonight|this (?:morning|week|month|year)|(?:last|next) (?:week|month|year|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)|\d+ (?:days?|weeks?|months?|years?) ago)\b", re.I
)
_PREPOSITION_RES    = (
    re.compile(r'\ben ' + _DAY), re.compile(r'\b(?:en|le) semaine du ' + _DAY), re.compile(r'\ble ' + _MONTH),
    re.compile(r'\bin ' + _DAY), re.compile(r'\b(?:in|on) (?:the )?week of ' + _DAY), re.compile(r'\bon ' + _MONTH)
)
_SINCE_RE   = re.compile(
    r"\b(?:depuis (?:le |la |l'|)(?:semaine du )?|since (?:the )?(?:week of )?)(" + _DAY + '|' + _MONTH + r'|\d{4}(?![-\d]))', re.I
)
_SINCE_YEAR_RE  = re.compile(r"\bdepuis (?:le |la |l'|)(?:\w+ )?(\d{4})\b", re.I)
# « décalé depuis le 2026-06-11 » : the origin of a shift, not a state
_SHIFT_RE   = re.compile(r"\b(décal|déplac|report|avanc|moved|postponed|shifted)\w* (?:depuis|since)", re.I)


class CardsProbesScorer(Scorer):
    """
        Mechanistic grading of what the writer wrote in the memory cards : the deterministic
        **probes** of the scenarios (`probes`, contract in `scenario.PROBE_TESTS`), on the state
        rebuilt from the `cards_snapshot` of the session closes (`_cards.WrittenState`) :
            - `missing` searches the added lines, the new agenda entries and the headers written (a card
              created for the fact, e.g. `sarah`, its lines not repeating the name) ;
            - `wrong_day` searches the added lines of the cards only (the days of the agenda are the
              business of `entry_date`) ;
            - `final` reads the lines of the final card, initial ones included (a stale line left in place) ;
        plus the generic probes on every added line : a relative date written in a card
        (`erreur`), a coming fact written as already true (« depuis » a date after the day of the unit
        that wrote it, `erreur`), a preposition that does not match the precision of the date (`mineur`).

        A probe **fires** when its problem is present. Per scenario : the fired probes (`label`, `kind`,
        `test`, `detail` : the offending line) ; metrics (overall and `by_tag`) : the number of
        scenarios, the fired probes per kind (`n_erreur`, ...), `errors` = `erreur` + `oubli` (the
        severity that counts : remembering too much is not an error), the share of the scenarios with
        such an error (`error_rate`). The scenarios with probes but no snapshot (`snapshot` off) are
        listed in `no_snapshot`.
    """

    name    = 'cards_probes'

    def score(self, artifact):
        cases, missing = [], []
        for record in artifact:
            if not record.probes: continue
            if not has_snapshot(record):
                missing.append(record.scenario_id)
                continue
            fired = grade(record)
            cases.append({
                'scenario_id'   : record.scenario_id,
                'tags'      : list(record.tags or []),
                'fired'     : fired,
                ** {'n_' + kind : sum(f['kind'] == kind for f in fired) for kind in KINDS}
            })
        if not cases and not missing: return {}

        tags = sorted({tag for case in cases for tag in case['tags']})
        return {
            ** _metrics(cases),
            'by_tag'    : {tag : _metrics([case for case in cases if tag in case['tags']]) for tag in tags},
            'cases'     : [{k : v for k, v in case.items() if k != 'tags'} for case in cases],
            'no_snapshot'   : missing
        }


def grade(record):
    """ The fired probes of `record` (its own, then the generic ones) : `[{label, kind, test, detail}]` — a probe naming a
        `conversation` reads the cards of this conversation only """
    state  = WrittenState(journal(record))
    states = {}
    fired  = []
    for probe in record.probes:
        conversation = probe.get('conversation', None)
        if conversation is not None and conversation not in states:
            states[conversation] = WrittenState(journal(record, conversation))
        detail = run_probe(probe, states[conversation] if conversation is not None else state)
        if detail:
            fired.append({
                'label' : probe['label'], 'kind' : probe['kind'], 'test' : probe['test'],
                'detail' : detail if isinstance(detail, str) else None
            })
    return fired + generic_probes(state, tz = record.timezone)

def run_probe(probe, s):
    """ A truthy detail (the offending line, `True`) when `probe` fires on the `WrittenState` `s` """
    test, cards = probe['test'], probe.get('cards', None)
    if test == 'missing':
        return not s.find(probe['match'], cards, headers = True)
    if test == 'present':
        unless = re.compile(probe['unless'], re.I) if probe.get('unless', None) else None
        found  = [line for line in s.find(probe['match'], cards) if unless is None or not unless.search(line)]
        return found[0] if found else None
    if test == 'lost':
        return not any(re.search(probe['match'], s.final.content(name), re.I) for name in s.final.family(probe['card']))
    if test == 'final':
        unless = re.compile(probe['unless'], re.I) if probe.get('unless', None) else None
        found  = [
            line for name in s.final.family(probe['card']) for line in s.final.lines(name)
            if re.search(probe['match'], line, re.I) and (unless is None or not unless.search(line))
        ]
        return found[0] if found else None
    if test == 'person':
        # the card bound to a member of a room (`Card.person`) : one of its lines matches
        bound = [name for name, card in s.final.cards.items() if str(card.get('person', None)) == str(probe['person'])]
        if not bound: return 'no card bound to {}'.format(probe['person'])
        return not any(re.search(probe['match'], line, re.I) for name in bound for line in s.final.lines(name))
    if test == 'touched':
        return ', '.join(name for name in cards if name in s.changed) or None
    if test == 'created':
        return ', '.join(name for name in s.created if re.search(probe['match'], name, re.I)) or None
    if test == 'wrong_day':
        allowed = set(probe['allowed'])
        for line in s.find(probe['match'], cards, agenda = False):
            if any(day not in allowed for day in re.findall(_DAY, _WEEK_RE.sub('', line))): return line
        return None
    if test == 'dated':
        found = s.find(probe['match'], cards)
        if found and not any(re.search(probe['expected'], line, re.I) for line in found): return found[0]
        return None
    if test in ('entry', 'entry_date'):
        regex   = re.compile(probe['match'], re.I)
        entries = [
            e for e in s.new_entries + s.moved_entries if e.get('status', None) == 'planned' and regex.search(e.get('text', ''))
        ]
        if test == 'entry': return not entries
        for e in entries:
            if not str(e['when']).startswith(probe['when']): return '{} — {}'.format(e['when'], e['text'])
        return None
    raise ValueError('Unknown probe test : {}'.format(test))

def generic_probes(s, *, tz = None):
    """ The generic probes on the added lines of the cards (the agenda excluded) """
    fired = []
    lines = s.lines(agenda = False)

    relative = [line for line in lines if _RELATIVE_RE.search(line)]
    if relative:
        fired.append({'label' : 'date relative écrite dans une fiche', 'kind' : ERREUR, 'test' : 'generic', 'detail' : relative[0]})

    for line in lines:
        today = _day(s.line_time(line), tz)
        if today is None: continue
        text  = _SHIFT_RE.sub('', line)
        found = [m.group(1) for m in _SINCE_RE.finditer(text)] + [m.group(1) for m in _SINCE_YEAR_RE.finditer(text)]
        if any(date > today[: len(date)] for date in found):
            fired.append({
                'label' : 'fait à venir écrit au passé (« depuis » une date future)', 'kind' : ERREUR, 'test' : 'generic',
                'detail' : line
            })
            break

    prepositions = [line for line in lines if any(regex.search(line) for regex in _PREPOSITION_RES)]
    if prepositions:
        fired.append({
            'label' : 'préposition ≠ précision de la date', 'kind' : MINEUR, 'test' : 'generic', 'detail' : ' | '.join(prepositions)
        })
    return fired

def _day(timestamp, tz):
    """ The ISO day of `timestamp` in the calendar `tz` """
    if timestamp is None: return None
    if tz:
        from zoneinfo import ZoneInfo
        return datetime.datetime.fromtimestamp(timestamp, ZoneInfo(tz)).strftime('%Y-%m-%d')
    return datetime.datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d')

def _metrics(cases):
    errors = [case['n_' + ERREUR] + case['n_' + OUBLI] for case in cases]
    return {
        'n_cases'   : len(cases),
        ** {'n_' + kind : sum(case['n_' + kind] for case in cases) for kind in KINDS},
        'errors'    : sum(errors),
        'error_rate'    : sum(bool(n) for n in errors) / len(cases) if cases else None
    }
