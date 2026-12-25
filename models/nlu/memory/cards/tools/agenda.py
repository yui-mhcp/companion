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
    The tools of the **agenda** (the special card `agenda`, its structured entries `AgendaEntry`, ids
    `A{n}` pre-bound in the programs as `AgendaRef`s) — never a textual `write` / `edit` (the name is
    reserved, see `special/agenda.py`) :
        plan(on, text, *, until = None, evidence)       a new entry (`on` / `until` : ISO dates at
                                                        their precision, or a call of `after` — a week
                                                        being its days, see `AgendaTool.period`)
        reschedule(entry, on, *, until = None, evidence)    moves an entry
        cancel(entry, *, reason = None, evidence)       cancels an entry
"""

from contextlib import contextmanager

from utils.translation import Translation
from ...utils import dates
from ..card import AGENDA, CANCELLED, AgendaEntry, CardError
from ..render import render_entry
from .base import CardTool

PLAN        = 'plan'
RESCHEDULE  = 'reschedule'
CANCEL      = 'cancel'

_UNKNOWN_ENTRY  = Translation(fr = "entrée d'agenda inconnue : {entry!r}", en = 'unknown agenda entry: {entry!r}')

class AgendaTool(CardTool):
    """ The shared checks of the agenda tools and the application of their operations """
    messages    = {'unknown_entry' : _UNKNOWN_ENTRY}

    @contextmanager
    def operation(self, target, ** args):
        """ The shared pipeline (`CardTool.operation`), the agenda being in the scope of the pass
            (`CardToolkit.check_owned`) """
        with super().operation(target, ** args) as op:
            self.toolkit.check_owned(AGENDA)
            yield op

    @classmethod
    def card_of(cls, op):
        return AGENDA

    def iso_date(self, value, what):
        """ The ISO date of a date argument (`None` kept) at its precision — a turn is its minute ;
            an invalid one is a `bad_date` """
        if value is None: return None
        tz = self.toolkit.tz
        try:
            timestamp, precision = dates.parse_dated(value, what = what, tz = tz)
        except ValueError as error:
            raise CardError('bad_date', str(error)) from None
        if isinstance(value, str): return value.strip().replace('T', ' ')
        return dates.format_iso(timestamp, precision, tz = tz)

    def period(self, on, until):
        """ `(when, until)` : the ISO dates of the `on` / `until` arguments (see `iso_date`) — a week
            (« semaine du 2026-11-09 », e.g. `after(T1, 'semaine')`) is read as its days : `on` from its
            Monday, `until` to its Sunday, the week of `on` ending the entry when `until` is not given ; so is a
            weekend (« week-end du 2026-11-28 », its Saturday and its Sunday). A season (« été 2027 ») is a date at its
            own precision, kept as written (see `models.nlu.dates`) """
        week = dates.parse_week(on) or dates.parse_weekend(on)
        if week is not None:
            on = week[0]
            if until is None: until = week[1]
        week = dates.parse_week(until) or dates.parse_weekend(until)
        if week is not None: until = week[1]
        return self.iso_date(on, '`on`'), self.iso_date(until, '`until`')

    def entry(self, ref):
        """ The `AgendaEntry` of `ref` (an `AgendaRef` or its name) ; `unknown_entry` otherwise """
        entry_id = getattr(ref, 'var', None) or str(ref)
        entry    = self.toolkit.state.agenda.get(entry_id, None)
        if entry is None: raise self.error('unknown_entry', entry = ref)
        return entry

    def render(self, entry):
        return render_entry(entry, self.toolkit.prompts, tz = self.toolkit.tz)

    @staticmethod
    def apply(state, op, *, t, source, base = None, ids = None):
        data = op.data
        if op.op == PLAN:
            entry = AgendaEntry.new(
                t = t, source = source, id = state.next_entry_id(), when = data['when'], text = data['text'], until = data['until']
            )
            if ids is not None and op.target: ids[op.target] = entry.id
        else:
            entry_id = (ids or {}).get(data['entry'], data['entry'])
            entry    = state.agenda.get(entry_id, None)
            if entry is None:
                raise CardError('unknown_entry', _UNKNOWN_ENTRY.format(entry = entry_id))

            changes = {'status' : CANCELLED} if op.op == CANCEL else {'when' : data['when'], 'until' : data['until']}
            entry = entry.next(t = t, source = source, ** changes)

        state.agenda[entry.id] = entry
        return entry, None

class Plan(AgendaTool):
    name    = PLAN
    order   = 30
    description = Translation(
        fr = 'Ajoute un événement à venir à l\'agenda. `on` : sa date ISO à sa précision ("2026-10-21", "2026-10-21 14:30", "2026-11") ou un appel de `after`. `until` : la fin (exclue) d\'un événement sur plusieurs jours.',
        en = 'Adds an event to come to the agenda. `on`: its ISO date at its precision ("2026-10-21", "2026-10-21 14:30", "2026-11") or a call of `after`. `until`: the end (excluded) of an event over several days.'
    )
    messages    = {
        ** AgendaTool.messages,
        'planned'   : Translation(fr = "{id} ajoutée à l'agenda : {line}", en = '{id} added to the agenda: {line}')
    }

    def call(self, on: str, text: str, *, until: str = None, evidence: list):
        with self.operation(None) as op:
            when, until = self.period(on, until)
            op.data = {'when' : when, 'until' : until, 'text' : text}
        entry, _ = self.toolkit.apply(op)
        op.target = entry.id
        self.log('planned', id = entry.id, line = self.render(entry))

class Reschedule(AgendaTool):
    name    = RESCHEDULE
    order   = 31
    target  = 'entry'
    description = Translation(
        fr = "Déplace l'entrée d'agenda `entry` (ex. A2) à la date `on`.",
        en = 'Moves the agenda entry `entry` (e.g. A2) to the date `on`.'
    )
    messages    = {
        ** AgendaTool.messages,
        'rescheduled'   : Translation(fr = '{id} déplacée : {line}', en = '{id} moved: {line}')
    }

    def call(self, entry, on: str, *, until: str = None, evidence: list):
        with self.operation(repr(entry)) as op:
            when, until = self.period(on, until)
            op.data = {'entry' : self.entry(entry).id, 'when' : when, 'until' : until}
        moved, _ = self.toolkit.apply(op)
        op.target = moved.id
        self.log('rescheduled', id = moved.id, line = self.render(moved))

class Cancel(AgendaTool):
    name    = CANCEL
    order   = 32
    target  = 'entry'
    description = Translation(
        fr = "Annule l'entrée d'agenda `entry` (ex. A2).",
        en = 'Cancels the agenda entry `entry` (e.g. A2).'
    )
    messages    = {
        ** AgendaTool.messages,
        'cancelled' : Translation(fr = '{id} annulée', en = '{id} cancelled')
    }

    def call(self, entry, *, reason: str = None, evidence: list):
        with self.operation(repr(entry)) as op:
            op.data = {'entry' : self.entry(entry).id}
        cancelled, _ = self.toolkit.apply(op)
        op.target = cancelled.id
        self.log('cancelled', id = cancelled.id)
