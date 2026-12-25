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
    `DocumentReading` : the state of the documents pass for an **agent** — shared by the `cards` memory of every
    conversation of the agent (`DocumentReading.open(store)`, one instance per `CardStore`, like it), under its
    lock (an in-memory store has its own) :

        {directory}/memory/cards/documents/
            plans/data.jsonl        the plan of each content read (`id = sha`) : its root `doc-<slug>` (stable for a
                                    content), its title, its tokens, its number of units, its status (`cards` :
                                    it has text, `empty` : none — whether it is read into cards is decided by the
                                    memory at use), its origin, its arrival `t`, and the speakers of the
                                    conversation that received it ; a plan completed later is recorded again
                                    (`id = {sha}/{version}`, `sha` : its content), the last record of a content
                                    prevailing
            decisions/data.jsonl    one decision per written unit (`write:doc:{sha}/{k}~{pass}`, see `WriteResult`)

    **Slots** (in memory) : the unit of a document being written (`Slot` : its key, its owner, its result once the
    job is done). A document has at most one slot not yet **taken** : its next unit starts only once the previous
    one is committed. The result of a slot is taken (committed, journaled) by the first one who asks (`take`) : the
    callback of its job (applied by the `MemoryList` of its owner), or an `open` waiting for it during a turn (no
    callback of a conversation is applied during its turns : waiting for it would block). A unit whose
    job failed is skipped until the next `load` (`failed`), and the next units of its document wait.
"""

import os
import threading

from dataclasses import dataclass, field
from typing import Any

from ...utils import get_memory_log

# the statuses of a plan (`search` : not read into cards, decided at use)
CARDS   = 'cards'
SEARCH  = 'search'
EMPTY   = 'empty'

_PLANS      = 'plans'
_DECISIONS  = 'decisions'
DOCUMENTS_DIR   = 'documents'

_readings       = {}
_readings_lock  = threading.Lock()

@dataclass(eq = False)
class Slot:
    """ A unit of a document being written : its pass `key` (`doc:{sha}/{k}~{pass}`), its owner, its result (`done`
        once the job ended : `None` if it failed) and whether it was taken """
    sha     : str
    k       : int
    key     : str
    owner   : Any   = None
    result  : Any   = None
    done    : bool  = False
    taken   : bool  = False
    event   : threading.Event   = field(default_factory = threading.Event, repr = False)

    def finish(self, result):
        """ The job ended (in its worker) : its `result` (`None` : failed) """
        self.result, self.done = result, True
        self.event.set()

    def wait(self, timeout = None):
        """ Whether the job ended within `timeout` seconds """
        return self.event.wait(timeout)

class DocumentReading:
    """
        Arguments :
            - path  : the directory of its logs (`{store}/documents`), `None` : in memory
    """
    def __init__(self, path = None):
        self.path   = path
        self.lock   = threading.RLock()
        self.plans      = get_memory_log(os.path.join(path, _PLANS) if path else None)
        self.decisions  = get_memory_log(os.path.join(path, _DECISIONS) if path else None)

        self._plans     = {}
        for record in self.plans:
            sha = str(record.get('sha', None) or record['id'])
            self._plans[sha] = {** record, 'id' : sha}
        self._roots     = {record['root'] : sha for sha, record in self._plans.items() if record.get('root', None)}
        self._decided   = {str(record['unit']) for record in self.decisions}
        self._slots     = {}        # `{sha : Slot}` : the last slot of each document
        self._failed    = set()     # the pass keys of the units whose job failed (until the next `load`)
        self._parsing   = set()     # the contents being parsed by a job
        self.resumed    = False     # the decisions missing from the store committed again (once)

    def __repr__(self):
        return '<DocumentReading plans={} decisions={}>'.format(len(self._plans), len(self._decided))

    ##############################
    #           Plans            #
    ##############################

    def plan(self, sha):
        with self.lock:
            record = self._plans.get(sha, None)
            return dict(record) if record is not None else None

    def all_plans(self):
        """ The plans, by arrival (then by content) """
        with self.lock:
            return sorted((dict(record) for record in self._plans.values()), key = lambda r: (r.get('t', None) or 0., r['id']))

    def sha_of_root(self, root):
        with self.lock:
            return self._roots.get(root, None)

    def roots(self):
        with self.lock:
            return set(self._roots)

    def add_plan(self, record):
        """ Records the plan of a content (`record['id']` : its sha), unless it has one : the plan kept """
        with self.lock:
            sha = str(record['id'])
            if sha in self._plans: return dict(self._plans[sha])
            if record.get('root', None) in self._roots:
                raise ValueError('The root {!r} is already the one of {}'.format(record['root'], self._roots[record['root']]))
            self.plans.append([dict(record)])
            self._plans[sha] = dict(record)
            if record.get('root', None): self._roots[record['root']] = sha
            return dict(record)

    def update_plan(self, sha, ** fields):
        """ Records the plan of `sha` again with `fields` changed (its root kept) : the new plan """
        with self.lock:
            if sha not in self._plans: raise KeyError('No plan for {}'.format(sha))
            current = self._plans[sha]
            version = current.get('version', 1) + 1
            record  = {** current, ** fields, 'root' : current.get('root', None), 'version' : version}
            self.plans.append([{** record, 'id' : '{}/{}'.format(sha, version), 'sha' : sha}])
            self._plans[sha] = {** record, 'id' : sha}
            return dict(self._plans[sha])

    def claim_parsing(self, sha):
        """ Whether the analysis of `sha` is claimed now by a job (`False` : another job holds it) """
        with self.lock:
            if sha in self._parsing: return False
            self._parsing.add(sha)
            return True

    def release_parsing(self, sha):
        with self.lock:
            self._parsing.discard(sha)

    ##############################
    #           Units            #
    ##############################

    def is_decided(self, key):
        with self.lock:
            return str(key) in self._decided

    def decided_units(self, sha, pass_key):
        """ The number of units of `sha` with a decision (`pass_key(k)` : the key of the pass on the unit `k`) """
        with self.lock:
            plan = self._plans.get(sha, None)
            if plan is None: return 0
            return sum(1 for k in range(1, plan['n'] + 1) if pass_key(k) in self._decided)

    def next_k(self, sha, pass_key):
        """ The first unit of `sha` without decision (`None` : read, or no unit), `0` when it failed (until the next
            `load`) """
        with self.lock:
            plan = self._plans.get(sha, None)
            if plan is None or not plan.get('n', 0): return None
            for k in range(1, plan['n'] + 1):
                key = pass_key(k)
                if key in self._decided: continue
                return 0 if key in self._failed else k
            return None

    def slot(self, sha):
        """ The slot of `sha` not taken yet (`None` : none) """
        with self.lock:
            slot = self._slots.get(sha, None)
            return slot if slot is not None and not slot.taken else None

    def start(self, sha, k, key, owner):
        """ A new `Slot` for the unit `k` of `sha`, `None` when the document has a slot not taken yet """
        with self.lock:
            if self.slot(sha) is not None or key in self._decided: return None
            slot = self._slots[sha] = Slot(sha = sha, k = k, key = key, owner = owner)
            return slot

    def take(self, slot):
        """ Whether the result of `slot` is taken now (by the caller : the first one who asks) """
        with self.lock:
            if slot.taken or not slot.done: return False
            slot.taken = True
            if slot.result is None: self._failed.add(slot.key)
            return True

    def fail(self, key):
        """ The unit of the pass `key` failed (its result did not apply) : skipped until the next `load` """
        with self.lock:
            self._failed.add(str(key))

    def clear_failed(self):
        """ The failed units are written again (a `load`) """
        with self.lock:
            self._failed.clear()

    ##############################
    #         Decisions          #
    ##############################

    def journal(self, record):
        """ Journals the decision `record` of a unit (once) : whether it was journaled """
        with self.lock:
            key = str(record['unit'])
            if key in self._decided: return False
            self.decisions.append([record])
            self._decided.add(key)
            return True

    def decision_records(self):
        with self.lock:
            return [dict(record) for record in self.decisions]

    ##############################
    #           Storage          #
    ##############################

    def save(self):
        with self.lock:
            self.plans.save_data()
            self.decisions.save_data()

    @classmethod
    def open(cls, store):
        """ The reading of the agent of `store` (one instance per directory of store), a new in-memory one for an
            in-memory store (one per conversation, like it) """
        if store.path is None: return cls(None)
        key = os.path.abspath(store.path)
        with _readings_lock:
            if key not in _readings: _readings[key] = cls(os.path.join(store.path, DOCUMENTS_DIR))
            return _readings[key]

    @classmethod
    def release(cls, store):
        """ Forgets the reading of `store` (persisted first) """
        if store.path is None: return
        with _readings_lock:
            reading = _readings.pop(os.path.abspath(store.path), None)
        if reading is not None: reading.save()
