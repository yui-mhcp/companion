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
    `ThemeLog` : the state of the rethemer for an **agent** — shared by the `cards` memory of every conversation of
    the agent (`ThemeLog.open(store)`, one instance per `CardStore`, like it), under its lock (an in-memory store has
    its own) :

        {directory}/memory/cards/themes/data.jsonl  one decision per card version rethemed (`theme:{name}@{version}`,
                                                    see `ThemeResult`) : its operation, its calls, its `outcome`
                                                    (`themed`, or `unthemable` : still over its cap once grouped),
                                                    the tokens of the card after its commit (`tokens_after`), the
                                                    groups of the commit

    The queue is **derived from the store** (the cards over their cap, see `CardMemoryBase.over_cap`) : nothing else
    is logged. In memory : the cards in flight (`claim` / `release` : a card is rethemed by one job at a time, whatever
    the conversation).

    A layer has its own log, in its folder (`{layers}/{name}/themes/`). A pass with the same life (a queue derived from
    the store, a decision per version) subclasses it with its own `folder` (`reorganizer/log.py`).
"""

import os
import threading

from ...utils import get_memory_log

THEMES_DIR  = 'themes'

# `outcome` of a decision
THEMED      = 'themed'
UNTHEMABLE  = 'unthemable'

# an `unthemable` card is tried again once it has grown by this ratio
GROWTH      = 1.25

_logs       = {}
_logs_lock  = threading.Lock()

class ThemeLog:
    """
        Arguments :
            - path  : the directory of its log (`{store}/themes`), `None` : in memory
    """
    folder  = THEMES_DIR

    def __init__(self, path = None):
        self.path   = path
        self.lock   = threading.RLock()
        self.decisions  = get_memory_log(path)

        self._last      = {}        # `{name : record}` : the last decision of each card
        for record in self.decisions: self._last[record['card']] = record
        self._inflight  = {}        # `{name : key}`
        self.resumed    = False     # the decisions missing from the store committed again (once)

    def __repr__(self):
        return '<ThemeLog decisions={} inflight={}>'.format(len(self.decisions), len(self._inflight))

    def last(self, name):
        """ The last decision on the card `name` (`None` : none) """
        with self.lock: return self._last.get(name, None)

    def in_flight(self, name):
        """ Whether a job works on the card `name` """
        with self.lock: return name in self._inflight

    def due(self, name, key, tokens, growth = GROWTH, relieved = None):
        """ Whether the card `name` (its version `key`, `tokens` long) is due a rethemer : not in flight, not decided
            at this version, and not `unthemable` unless it has grown by `growth` since — or unless another pass brought
            it back under its cap since (`relieved` : the time of the version that pass read) """
        with self.lock:
            if name in self._inflight or key in self.decisions: return False
            last = self._last.get(name, None)
            if last is not None and last.get('outcome', None) == UNTHEMABLE:
                if relieved is not None and (last.get('t', None) or 0.) <= relieved: return True
                return tokens >= growth * (last.get('tokens_after', None) or 0)
            return True

    def claim(self, name, key):
        """ Whether the caller now owns the job of `name` (`key`) : `False` when one is in flight """
        with self.lock:
            if name in self._inflight: return False
            self._inflight[name] = key
            return True

    def release(self, name, key):
        """ The job of `name` (`key`) is done """
        with self.lock:
            if self._inflight.get(name, None) == key: del self._inflight[name]

    def journal(self, record):
        """ Journals the decision `record` (once per key) : whether it is new """
        with self.lock:
            if record['id'] in self.decisions: return False
            self.decisions.append([record])
            self._last[record['card']] = record
            return True

    def records(self):
        with self.lock: return [dict(record) for record in self.decisions]

    def save(self):
        with self.lock: self.decisions.save_data()

    @classmethod
    def open(cls, store):
        """ The log of the agent of `store` (one instance per directory of store), a new in-memory one for an
            in-memory store (one per conversation, like it) """
        if store.path is None: return cls(None)
        key = (cls.folder, os.path.abspath(store.path))
        with _logs_lock:
            if key not in _logs: _logs[key] = cls(os.path.join(store.path, cls.folder))
            return _logs[key]

    @classmethod
    def release_store(cls, store):
        """ Forgets the log of `store` (persisted first) """
        if store.path is None: return
        with _logs_lock:
            log = _logs.pop((cls.folder, os.path.abspath(store.path)), None)
        if log is not None: log.save()
