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
    `CardStore` : the cards of an owner (an agent, a conversation, a shared layer), shared by the `cards` memory of every
    conversation reading them.

        {owner}/memory/cards/
            journal/data.jsonl      the truth : one record per applied operation
            index/                  the derived `CardIndex` (the embeddings of the lines)

    **Journal** (append-only, see `apply.record`) : each record holds the **complete** state of its card (or agenda
    entry) after the operation, so the current state is the last record of each card. `id = {unit}#{rank}` : committing
    a unit again writes nothing (idempotence). `t` is the time of the unit, never the clock. The seeds are
    `seed:{name}` / `seed:agenda:{id}`.

    **Commit** (`commit`, under `lock`, see `apply.py`) : the accepted operations of a unit applied in order to the
    current state. An operation out of the scope of its pass is rejected (`owned`), a `write` on a card changed since
    the pass was shown it too (`stale_write`), an `edit` applies on the current content. The rejections are returned,
    never shown to the model. Then the cards the unit changed are grouped (`grouping.py`).

    The current state (`state`) is a `CardState` **replaced as a whole** at each commit : a reader (a pass in a worker)
    never sees a half-applied unit and needs no lock. The index is read and written under the lock.

    **Line ids** (`line_ids`, the store of a shared layer) : every line gets a stable id (`Card.ids = {line : [id,
    version]}`, `S{n}`), assigned before it is journaled (`_identify`). A line kept or moved word for word keeps its id,
    a line whose theme alone changes keeps its id and its version, a line replacing a single line of its card keeps the
    id of that line with its version incremented, any other line gets a new id. A layer is written by `seed` and `put` (an admin, a publication).

    `CardStore.open(directory)` : the store of a directory, one instance per directory (an in-memory owner gets a new
    store).
"""

import os
import threading

from ...utils import MEMORY_DIR, get_memory_log
from ..card import AGENDA, Card, AgendaEntry, CardState
from ..themes import strip_theme
from .apply import accepted, commit_records, group_cards, log_commit, record as _record, regroup_records
from .grouping import GROUP
from .index import CardIndex, card_lines

# `{directory}/memory/{STORE_DIR}`
STORE_DIR   = 'cards'
SEED        = 'seed'

_stores         = {}
_stores_lock    = threading.Lock()

# the operation of a card written as a whole by `put` (an admin, a publication)
PUT         = 'put'

class CardStore:
    """
        Arguments :
            - path  : the directory of the store (`{owner}/memory/cards`), `None` = in memory
            - line_ids  : whether its lines get ids (the store of a shared layer, see the module docstring)
            - index : whether its index is opened from the disk (`False` : an empty in-memory index, the reader of a
                      store another process writes — an index read while it is saved would look corrupted, and be
                      rebuilt)
    """
    def __init__(self, path = None, *, line_ids = False, index = True):
        self.path   = path
        self.line_ids   = line_ids
        self.lock   = threading.RLock()
        self._next_id   = 1

        self.journal    = get_memory_log(self._sub('journal'))
        self.index      = CardIndex(self._sub('index') if index else None)

        self._state     = CardState()
        self._units     = set()
        self._pending   = set()     # keys of the lines whose vector is being computed
        self._project(self.journal)

    @property
    def state(self):
        """ The current `CardState` (never mutated : a snapshot as is) """
        return self._state

    @property
    def journal_file(self):
        """ The file of the journal on disk (`None` : in memory) """
        return getattr(self.journal, 'data_file', None) if self.path else None

    @property
    def own(self):
        """ The store a conversation writes (itself : the interface shared with a composite store, `space/space.py`) """
        return self

    def __repr__(self):
        return '<CardStore path={} cards={} agenda={} records={}>'.format(
            self.path, len(self._state.cards), len(self._state.agenda), len(self.journal)
        )

    ##############################
    #            Read            #
    ##############################

    def get(self, name):
        return self._state.cards.get(name, None)

    def agenda(self):
        """ The agenda entries (cancelled ones included), in id order """
        return list(self._state.agenda.values())

    def history(self, name):
        """ Every version of the card `name`, oldest first """
        history = []
        for record in self.journal:
            if record['card'] != name or record.get('entry', None): continue
            history.append(Card.from_journal(history[-1] if history else None, record, name = name))
        return history

    def unit_changes(self, unit, *, exclude = ()):
        """ `[(before, after)]` : the cards changed by the operations of `unit` (those of `exclude`, e.g. the
            groups, left out), in the order of their first change — `before` : the card before the first
            record of the unit (`None` : created by it), `after` : the card after its last one. Derived from
            the journal : identical after a restart """
        unit, current, changes = str(unit), {}, {}
        with self.lock: records = list(self.journal)
        for record in records:
            if record.get('entry', None): continue
            name = record['card']
            card = Card.from_journal(current.get(name, None), record, name = name)
            if str(record.get('unit', None)) == unit and record['op'] not in exclude:
                changes.setdefault(name, [current.get(name, None), card])[1] = card
            current[name] = card
        return [tuple(change) for change in changes.values()]

    def records(self, start = 0):
        """ The journal records from the `start`-th one, in order (copies) """
        with self.lock:
            return [dict(record) for i, record in enumerate(self.journal) if i >= start]

    def nearest(self, name):
        """ `(other, score)` : the card nearest to the card `name` by embedding (its duplicate candidate :
            the centroids of their lines), `None` without vector """
        with self.lock:
            card = self._state.cards.get(name, None)
            return self.index.nearest(card, self._state.cards.values()) if card is not None else None

    def is_consolidated(self, unit):
        """ Whether an operation of `unit` is in the journal (the unit is committed) """
        return str(unit) in self._units

    ##############################
    #           Write            #
    ##############################

    def seed(self, cards = (), agenda = (), *, t = None):
        """
            The initial state (an evaluation scenario, the seed of an agent) : `cards` (`Card`s or
            dicts `{name, kind, description, content, aliases, updated}`) and `agenda` (`AgendaEntry`s or
            dicts `{id, when, until, text}` ; an entry without `id` gets the first free `A{n}` from its rank on, a
            duplicate id raises a `ValueError`), journaled as `seed` operations at the time `t` (or their
            own `updated`) — idempotent (a seeded name is never seeded again)
        """
        records = []
        for card in cards:
            if isinstance(card, dict): card = Card(** {k : v for k, v in card.items() if k in Card.__dataclass_fields__})
            records.append(_record(
                'seed:{}'.format(card.name), SEED, card.name, None, card.state(), version = 1,
                t = card.updated if card.updated is not None else t
            ))
        for entry in _agenda_ids(agenda):
            if isinstance(entry, dict):
                entry = AgendaEntry(** {k : v for k, v in entry.items() if k in AgendaEntry.__dataclass_fields__})
            records.append(_record(
                'seed:{}:{}'.format(AGENDA, entry.id), SEED, AGENDA, entry.id, entry.state(), version = 1, t = t
            ))

        with self.lock:
            records = [record for record in records if record['id'] not in self.journal]
            self.append(records)
        return len(records)

    def commit(self, operations, *, unit, t, base, prompts, shown = None, grouping = None, scope = None, people = None):
        """
            Applies the accepted `operations` of `unit` (in rank order) to the current state and journals them (see the
            module docstring) : `(rejected, grouped)`, nothing when the unit is already committed.
                - base      : the `CardState` the pass worked on (its special cards created at their first need)
                - shown     : `{name : version}` of the cards the pass was shown (default : the versions of `base`)
                - prompts   : the `WriterPrompts` of the unit (the language of the rejections, the texts of a group)
                - grouping  : the `Grouping` of the cards it changed (`None` : none)
                - scope     : the `CardScope` of the pass (`None` : no check)
                - people    : the members of a unit of a room, `[(key, name, card)]` (`apply.bind_people`)
            `rejected` : the operations rejected by the commit (copies, with their error), `grouped` : the groups made
        """
        operations = accepted(operations)
        if shown is None: shown = base.versions()
        with self.lock:
            if self.is_consolidated(unit) or not operations: return [], []
            records, rejected, grouped = commit_records(
                self._state.copy(), operations, unit = unit, t = t, base = base, prompts = prompts, shown = shown,
                current = self._state, scope = scope, people = people, grouping = grouping
            )
            self.append(records)
        log_commit(unit, rejected, grouped)
        return rejected, grouped

    def regroup(self, names, *, unit, t, prompts, grouping):
        """ Groups the cards `names` of the current state without operation (as a commit does) and journals the changes
            under `unit` : the groups made (see `commit`), `[]` when nothing changes or the unit is already committed """
        with self.lock:
            if self.is_consolidated(unit): return []
            records, grouped = regroup_records(self._state.copy(), names, grouping, unit = unit, t = t, prompts = prompts)
            if not records: return []
            self.append(records)
        log_commit(unit, grouped = grouped)
        return grouped

    def put(self, cards, *, unit, t, renames = None, reason = None, origin = None, grouping = None, prompts = None):
        """
            Journals a new version of each card of `cards` (`[{name, content, kind, description, aliases, parent,
            overrides}]`, the missing keys kept from the current version ; a card unchanged is not journaled) under `unit` (`{unit}#{rank}`, idempotent : nothing when
            the unit is already committed) — the writes of a layer by an admin or a publication. `renames` :
            `{name : {new line : old line}}` (the identity of a replaced line kept) ; `reason` / `origin` : journaled
            with each record (the provenance of a publication : `{conv, unit}`) ; `grouping` (with `prompts`) : the
            grouping of the cards written. Returns the records journaled
        """
        with self.lock:
            if self.is_consolidated(unit): return []
            state, records = self._state.copy(), []
            source = {'unit' : unit, 'messages' : []}
            for rank, data in enumerate(cards):
                name    = data['name']
                current = state.cards.get(name, None)
                fields  = {k : data[k] for k in ('content', 'kind', 'description', 'aliases', 'parent', 'overrides') if k in data}
                if current is not None and all(getattr(current, k) == v for k, v in fields.items()): continue
                card    = current.next(t = t, source = source, ** fields) if current is not None else Card.new(
                    t = t, source = source, name = name, ** fields
                )
                state.cards[name] = card
                record = _record('{}#{}'.format(unit, rank), PUT, name, None, card.state(), version = card.version, t = t, unit = unit, rank = rank, reason = reason)
                if renames and renames.get(name, None): record['renames'] = dict(renames[name])
                records.append(record)
            if grouping is not None and records:
                group_cards(state, [r['card'] for r in records], records, grouping, unit = unit, t = t, prompts = prompts, rank = len(records))
            if origin is not None:
                for record in records: record['origin'] = dict(origin)
            self.append(records)
            return records

    def append(self, records):
        """ Journals `records` (built by a commit, see `store/apply.py`) and projects them on the current state — their
            line ids assigned first (`line_ids`) """
        if not records: return
        with self.lock:
            if self.line_ids: self._identify(records)
            self.journal.append(records)
            self._project(records)

    def _identify(self, records):
        """ Assigns the ids of the lines of the cards of `records` (in order, see the module docstring) : `ids` added to
            their `state`, their `renames` consumed """
        index   = {line : value for card in self._state.cards.values() for line, value in card.ids.items()}
        current = {name : dict(card.ids) for name, card in self._state.cards.items()}
        for record in records:
            renames = record.pop('renames', None) or {}
            if record.get('entry', None): continue
            name    = record['card']
            before  = current.get(name, {})
            lines   = [line for line in record['state'].get('content', '').split('\n') if line.strip()]
            themed  = _rethemed(before, lines)
            if not renames and record['op'] != GROUP:
                removed = [line for line in before if line not in lines and line not in themed.values()]
                added   = [line for line in lines if line not in before and line not in index and line not in themed]
                if len(removed) == 1 and len(added) == 1: renames = {added[0] : removed[0]}

            ids = {}
            for line in lines:
                if line in ids: continue
                old = renames.get(line, None)
                if line in before:
                    ids[line] = list(before[line])
                elif line in themed:
                    ids[line] = list(before[themed[line]])
                elif old is not None and (old in before or old in index):
                    previous  = before.get(old, None) or index[old]
                    ids[line] = [previous[0], previous[1] + 1]
                elif line in index:
                    ids[line] = list(index[line])
                else:
                    ids[line] = ['S{}'.format(self._next_id), 1]
                    self._next_id += 1
            record['state']['ids'] = ids
            index.update(ids)
            current[name] = ids

    ##############################
    #           Index            #
    ##############################

    def claim_missing(self, model, *, limit = None):
        """ The lines of the cards to embed with `model` (`[(key, card name, text)]`, see
            `CardIndex.missing`), marked as pending until `add_vectors` / `release_pending` — a line is
            claimed by one job only ; the vectors of the lines no card has anymore are dropped first """
        with self.lock:
            cards = list(self._state.cards.values())
            self.index.prune(cards)
            lines = [line for line in self.index.missing(cards, model) if line[0] not in self._pending]
            if limit: lines = lines[: limit]
            self._pending.update(key for key, _, _ in lines)
            return lines

    def missing(self, model, cards):
        """ The lines of `cards` (current versions) without a vector of `model`, claimed by a job or not
            (the prefetch embeds them inline : see `CardMemoryReader._embed_now`) """
        with self.lock:
            return self.index.missing([card for card in cards if self._state.cards.get(card.name, None) is card], model)

    def add_vectors(self, lines, vectors, model):
        """ Inserts the vectors of `lines` (claimed, `[(key, card name, text)]`) : a line its card no
            longer has (changed meanwhile) is skipped """
        with self.lock:
            self._pending.difference_update(key for key, _, _ in lines)
            current = {
                key for name in {name for _, name, _ in lines} if name in self._state.cards
                for key in card_lines(self._state.cards[name])
            }
            keep = [i for i, line in enumerate(lines) if line[0] in current]
            if keep: self.index.insert([lines[i] for i in keep], [vectors[i] for i in keep], model)

    def release_pending(self, lines):
        """ Forgets the claim of `lines` (a failed embedding job) """
        with self.lock:
            self._pending.difference_update(key for key, _, _ in lines)

    def search(self, queries, *, k, exclude = (), keep = None):
        """ `[(name, score)]` : the `k` cards nearest to the `(n, dim)` `queries`, a card scored by its
            best line (see `CardIndex.search`) ; `exclude` : names, `keep` : `name -> bool`, the cards
            searched (`None` : all) """
        exclude = set(exclude)
        with self.lock:
            return self.index.search(queries, [
                card for card in self._state.cards.values()
                if card.name not in exclude and (keep is None or keep(card.name))
            ], k = k)

    def line_scores(self, queries, cards):
        """ `{card name : [(line index, line, score)]}` : the lines of `cards` scored for the `(n, dim)`
            `queries` (see `CardIndex.line_scores`) """
        with self.lock:
            return self.index.line_scores(queries, cards)

    def link(self, text, *, cards = None):
        """ The names of the cards (of `cards`, default : the current ones) whose name or alias appears
            in `text` """
        if cards is None: cards = self._state.cards.values()
        return self.index.link(cards, text)

    ##############################
    #           Storage          #
    ##############################

    def save(self, *, index = False):
        """ Persists the journal (no-op in memory), and the index when `index` (rewritten as a whole :
            at a session close) """
        with self.lock:
            self.journal.save_data()
            if index: self.index.save()

    def _sub(self, name):
        return os.path.join(self.path, name) if self.path else None

    def _project(self, records):
        """ Applies journal `records` to the current state (a new `CardState`) """
        state = self._state.copy()
        for record in records:
            if record.get('unit', None) is not None: self._units.add(str(record['unit']))
            for line_id, _ in (record['state'].get('ids', None) or {}).values():
                if line_id[1 :].isdigit(): self._next_id = max(self._next_id, int(line_id[1 :]) + 1)
            if record.get('entry', None):
                entry_id = record['entry']
                state.agenda[entry_id] = AgendaEntry.from_journal(state.agenda.get(entry_id, None), record, id = entry_id)
            else:
                name = record['card']
                state.cards[name] = Card.from_journal(state.cards.get(name, None), record, name = name)
        self._state = state

    @classmethod
    def open(cls, directory):
        """ The store of the directory `directory` (`{directory}/memory/cards`, one instance per directory), a new
            in-memory store when `directory` is `None` """
        if directory is None: return cls(None)
        return cls.at(_store_path(directory))

    @classmethod
    def at(cls, path, *, line_ids = False):
        """ The store of the directory `path` (one instance per path), a new in-memory store when `path` is `None` """
        if path is None: return cls(None, line_ids = line_ids)
        path = os.path.abspath(path)
        with _stores_lock:
            if path not in _stores: _stores[path] = cls(path, line_ids = line_ids)
            store = _stores[path]
        if store.line_ids != line_ids:
            raise ValueError('The store {} is opened with `line_ids = {}`, asked {}'.format(path, store.line_ids, line_ids))
        return store

    @classmethod
    def opened(cls, directory):
        """ The store of `directory` when it is open (`None` : not open, nothing is loaded) """
        if directory is None: return None
        with _stores_lock:
            return _stores.get(_store_path(directory), None)

    @classmethod
    def read(cls, path, *, line_ids = False):
        """ The store of the directory `path` as it is, to read it : its open instance, else a private one read from its
            journal (never registered nor saved, its index never opened : the reader of a store another process
            writes) """
        with _stores_lock:
            store = _stores.get(os.path.abspath(path), None)
        return store if store is not None else cls(path, line_ids = line_ids, index = False)

    @classmethod
    def release(cls, directory):
        """ Forgets the store of `directory` (persisted first) : the next `open` reloads it """
        if directory is None: return
        cls.release_path(_store_path(directory))

    @classmethod
    def release_path(cls, path):
        """ Forgets the store of the directory `path` (persisted first) """
        if path is None: return
        with _stores_lock:
            store = _stores.pop(os.path.abspath(path), None)
        if store is not None: store.save(index = True)


def _store_path(directory):
    return os.path.abspath(os.path.join(directory, MEMORY_DIR, STORE_DIR))

def _rethemed(before, lines):
    """ `{line : its previous form}` : the lines of `lines` which are a line of `before` gone from them, but for its theme """
    kept, gone = set(lines), {}
    for line in before:
        if line not in kept: gone.setdefault(strip_theme(line).strip(), []).append(line)
    themed = {}
    for line in lines:
        if line in before or line in themed: continue
        previous = gone.get(strip_theme(line).strip(), None)
        if previous: themed[line] = previous.pop(0)
    return themed

def _agenda_ids(agenda):
    """ The seeded `agenda` with an id per entry : the explicit ones kept (unique, else a `ValueError`),
        the missing ones the first free `A{n}` from the rank of the entry on """
    agenda   = list(agenda)
    explicit = [entry.id if isinstance(entry, AgendaEntry) else entry.get('id', None) for entry in agenda]
    taken    = [entry_id for entry_id in explicit if entry_id]
    if len(set(taken)) != len(taken):
        raise ValueError('Duplicate ids in the seeded agenda : {}'.format(sorted({i for i in taken if taken.count(i) > 1})))

    taken, result = set(taken), []
    for rank, (entry, entry_id) in enumerate(zip(agenda, explicit)):
        if not entry_id:
            n = rank + 1
            while 'A{}'.format(n) in taken: n += 1
            entry = {** entry, 'id' : 'A{}'.format(n)}
            taken.add(entry['id'])
        result.append(entry)
    return result
