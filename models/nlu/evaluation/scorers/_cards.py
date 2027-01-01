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
    The state of the memory cards of a played scenario, rebuilt from its artifact (the shared helpers of
    the `cards_write` / `cards_probes` scorers) : the `cards_snapshot` of every session close (the
    `cards` memory with `snapshot = True`) holds the journal records and the writer's decisions since
    the previous close — the cards are their projection (a record holds the whole state of its card /
    agenda entry). A scorer only ever reads the artifact.

    The identity card of the agent is stored as `agent` ; a run that stored it under the slug of the
    agent's name has it read as `agent` by `journal` (`legacy_identity`), so that such a run still scores
    its identity (protection, probes).

    The **themes** ending the lines (`#totoro-tenues`, `memory.cards.themes`) are not scored : the lines are
    read without them (`lines_of`), and a probe on a card covers its sub-cards — the lines of a theme
    grouped at the commit (`memory.cards.store.grouping`, `WrittenState.family`).

    With shared layers, the journal is the one of the conversation only : a line the gate publishes leaves it for its
    layer, while the agent still reads it. `journal` keeps such a line in its card (`with_published`).
"""

import re
import fnmatch

from dataclasses import dataclass, field

SEED    = 'seed'
# the operation of the commit grouping a theme into a sub-card (`memory.cards.store.grouping.GROUP`) : not the writer's
GROUP   = 'group'
# the theme ending a line (`memory.cards.themes.THEME_RE`)
_THEME  = re.compile(r'[ \t]+#[^\s#]+[ \t]*$', re.M)
# the prefix of the units of the gate (`memory.cards.gate.face.GATE_PREFIX`), publishing lines into the shared layers
GATE    = 'gate:'
# the names in the store of the pinned cards (`memory.cards.card.AGENT` / `USER`)
AGENT   = 'agent'
USER    = 'user'

def snapshots(record, conversation = None):
    """ The `cards_snapshot` of the session closes of `record` (a `ScenarioRecord`), in order — those of the sessions of
        the conversation `conversation` only when given (`SessionRecord.conversation`, a scenario of several
        conversations : each one has its own store) """
    return [
        session.close_surface['memory']['cards_snapshot'] for session in record.sessions
        if ((session.close_surface or {}).get('memory', None) or {}).get('cards_snapshot', None) is not None
        and (conversation is None or getattr(session, 'conversation', None) == conversation)
    ]

def has_snapshot(record):
    return bool(snapshots(record))

def journal(record, conversation = None):
    """ Every journal record of the scenario (seeds included), in order — of the conversation `conversation` only when
        given (see `snapshots`) — an identity card stored under another name read as `agent`, the lines published by the
        gate kept in their card (`with_published`) """
    entries = with_published(snapshots(record, conversation))
    legacy  = legacy_identity(record, entries)
    if legacy is None: return entries
    return [{** entry, 'card' : AGENT} if entry.get('card', None) == legacy else entry for entry in entries]

def with_published(snapshots):
    """ The journal records of `snapshots`, in order, each card with its lines published into a shared layer : those a unit
        of the gate removed from it, at its end, until an operation of the writer replaces them (the `old` text of an
        `edit`, a line of the layer hidden by the conversation) """
    replaced = {}
    for snapshot in snapshots:
        for decision in snapshot.get('decisions', None) or []:
            for op in decision.get('operations', None) or []:
                old = (op.get('args', None) or {}).get('old', None)
                if old and op.get('status', None) == 'ok':
                    replaced.setdefault((decision.get('unit', None), op.get('target', None)), []).extend(lines_of(old))

    entries, contents, published = [], {}, {}
    for snapshot in snapshots:
        for entry in snapshot.get('journal', None) or []:
            name = entry.get('card', None)
            if entry.get('entry', None) or name is None:
                entries.append(entry)
                continue
            content = entry['state'].get('content', None) or ''
            lines   = [line for line in content.split('\n') if line.strip()]
            shared  = published.setdefault(name, [])
            if str(entry.get('unit', None) or '').startswith(GATE):
                shared.extend(line for line in contents.get(name, []) if line not in lines and line not in shared)
            olds    = replaced.get((entry.get('unit', None), name), ())
            shared[:] = [
                line for line in shared if line not in lines and not any(old in line for old in olds)
            ]
            contents[name] = lines
            if shared: entry = {** entry, 'state' : {** entry['state'], 'content' : '\n'.join(lines + shared)}}
            entries.append(entry)
    return entries

def legacy_identity(record, entries):
    """ The name the identity card was stored under, when it is not `agent` (a run that stored it
        under the slug of the agent's name), else `None` : the writer shows the pinned cards first,
        the identity card leading (`CardWriter.select`), so it is the first card shown of a decision when it is not `user` (always
        shown : the writer adds the default special cards, `base_state`). Only the decisions of the main pass count : another
        pass (a lens) shows the root of its own family first """
    cards = {entry['card'] for entry in entries if entry.get('card', None)}
    if AGENT in cards: return None
    for decision in decisions(record):
        if decision.get('pass_name', None) is not None: continue
        shown = list(decision.get('shown', None) or ())
        if shown and shown[0] != USER and shown[0] in cards: return shown[0]
    return None

def decisions(record):
    """ Every decision of the writer (one per written unit), in order """
    return [decision for snapshot in snapshots(record) for decision in snapshot.get('decisions', None) or []]

def lines_of(content):
    """ The non-blank lines of a card content (as `Card.lines`), without their theme """
    return [line for line in _THEME.sub('', content or '').split('\n') if line.strip()]

@dataclass
class CardsState:
    """ The cards (`{name : state}`, `state` = the journaled card state : `description`, `kind`,
        `aliases`, `content`, `status`) and the agenda (`{id : state}` : `when`, `until`, `text`,
        `status`) after a sequence of journal records, and the cards / entries the non-seed records
        touched """
    cards   : dict  = field(default_factory = dict)
    agenda  : dict  = field(default_factory = dict)
    touched : set   = field(default_factory = set)
    moved   : set   = field(default_factory = set)

    def content(self, name):
        """ The content of the card `name`, without the themes of its lines """
        state = self.cards.get(name, None)
        return _THEME.sub('', state.get('content', '') or '') if state is not None else ''

    def lines(self, name):
        return lines_of(self.content(name))

    def family(self, name):
        """ `name` and its sub-cards (their journaled `parent`) """
        return [name] + [other for other, state in self.cards.items() if state.get('parent', None) == name]

def project(records):
    """ The `CardsState` after `records` (journal records, in order) """
    state = CardsState()
    for record in records:
        seeded = record.get('op', None) == SEED
        if record.get('entry', None):
            if not seeded and record['entry'] in state.agenda: state.moved.add(record['entry'])
            state.agenda[record['entry']] = dict(record['state'])
        else:
            if not seeded: state.touched.add(record['card'])
            state.cards[record['card']] = dict(record['state'])
    return state

class WrittenState:
    """
        What the writer did to the cards of a scenario : the `initial` state (the seeds) and the `final`
        one, the **added lines** of each card (lines of the final card absent from the initial one,
        with the time of the record that wrote them last : `added_at`), the created cards, the **headers**
        the writer wrote (`headers` : the name, description and aliases of a created card, the new
        description of an existing one), the new and moved agenda entries — what the probes read
    """
    def __init__(self, records):
        self.records    = list(records)
        self.initial    = project([r for r in self.records if r.get('op', None) == SEED])
        self.final      = project(self.records)

        self.added_at   = {}        # {name : {line : t}}
        current = {}
        for record in self.records:
            if record.get('entry', None): continue
            name  = record['card']
            lines = lines_of(record['state'].get('content', ''))
            if record.get('op', None) != SEED:
                previous = set(current.get(name, []))
                for line in lines:
                    if line not in previous: self.added_at.setdefault(name, {})[line] = record.get('t', None)
            current[name] = lines

        self.added = {}
        for name in self.final.touched:
            old   = set(self.initial.lines(name))
            added = [line for line in self.final.lines(name) if line not in old]
            if added: self.added[name] = added

        self.created    = [name for name in self.final.cards if name not in self.initial.cards]
        self.changed    = [name for name in self.final.cards if name in self.final.touched]
        self.headers    = {}
        for name in self.changed:
            card = self.final.cards[name]
            if name in self.created:
                self.headers[name] = ' — '.join([name, card.get('description', None) or ''] + list(card.get('aliases', None) or []))
            elif card.get('description', None) != self.initial.cards[name].get('description', None):
                self.headers[name] = card.get('description', None) or ''
        self.new_entries    = [
            {'id' : entry_id, ** entry} for entry_id, entry in self.final.agenda.items() if entry_id not in self.initial.agenda
        ]
        self.moved_entries  = [
            {'id' : entry_id, ** entry} for entry_id, entry in self.final.agenda.items()
            if entry_id in self.initial.agenda and entry != self.initial.agenda[entry_id]
        ]

    def family(self, cards):
        """ The names of `cards` and of their sub-cards in the final state (`None` : all) — a name with `*` : the cards
            it matches (`fnmatch`, e.g. `skill-*`) """
        if cards is None: return None
        names = [name for card in cards for name in (fnmatch.filter(self.final.cards, card) if '*' in card else [card])]
        return {name for card in names for name in self.final.family(card)}

    def lines(self, cards = None, *, agenda = True):
        """ The added lines (of `cards` and their sub-cards : default all), + the new planned agenda
            entries (`when — text`) when `cards` is `None` """
        family = self.family(cards)
        lines  = [line for name, added in self.added.items() if family is None or name in family for line in added]
        if agenda and cards is None:
            lines += [
                '{} — {}'.format(entry['when'], entry['text']) for entry in self.new_entries if entry.get('status', None) == 'planned'
            ]
        return lines

    def find(self, pattern, cards = None, *, agenda = True, headers = False):
        """ The added lines matching `pattern` (see `lines`), + the `headers` written (of `cards`) """
        lines = self.lines(cards, agenda = agenda)
        if headers:
            family = self.family(cards)
            lines += [header for name, header in self.headers.items() if family is None or name in family]
        regex = re.compile(pattern, re.I)
        return [line for line in lines if regex.search(line)]

    def line_time(self, line):
        """ The time of the (last) record that added `line` (`None` : unknown) """
        for name, lines in self.added_at.items():
            if line in lines: return lines[line]
        return None
