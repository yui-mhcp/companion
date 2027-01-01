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
    `UnitScheduler` : the background jobs of the `cards` memory, **one in flight at a time** per instance of the memory.

    A **source** is a callable returning its next job, `(key, fn, callback)`, or `None` when it has none. Each face
    declares its sources with a priority (`CardMemoryBase.unit_sources`, the lower first, see the `*_PRIORITY`
    constants below). `fn` runs in a background job (`Memory.submit`), and `callback` receives its result once the
    `MemoryList` applies it.

    The scheduler owns the slot (`inflight`) : it is released before the callback, and the next job is taken right
    after it. A job **fails** when its result is `None` (the job raised, see `Memory.submit`) or when its callback
    raises : its key joins `failed` and is given to `CardMemoryBase.job_failed`. A failed key is never submitted again
    by the instance until `retry` (called by `load`) : a source offering it is skipped for the round, so a source
    filters its failed keys itself to keep its other jobs going.

    Without the writer, no source has a job (`enabled`) : the scheduler only reports that it is idle.
    The work left by `load` is resumed at the first event of the memory (`due`) : `load` runs before the memory is
    attached, without model nor job.
"""

import logging

from functools import partial

logger = logging.getLogger(__name__)

# the priorities of the sources (the lower first) : the documents received in the chat, the rethemer (short, and the
# next unit sees the card restructured), the units of the conversation, the documents found on disk, then the
# reorganizer (long : after every unit of the conversation), then the gate
DOCUMENTS_CHAT_PRIORITY = 0
THEMER_PRIORITY         = 5
CONVERSATION_PRIORITY   = 10
DOCUMENTS_DISK_PRIORITY = 20
REORGANIZER_PRIORITY    = 50
GATE_PRIORITY           = 100

class UnitScheduler:
    """
        Arguments :
            - submit    : `submit(fn, callback)`, the background jobs of the memory (`Memory.submit`)
            - sources   : `() -> [(priority, source)]`, the sources of jobs (`CardMemoryBase.unit_sources`)
            - idle      : `() -> None`, called when no source has a job left (`CardMemoryBase.idle`)
            - enabled   : `() -> bool`, whether a source may have a job (the memory has a writer)
            - failed    : `(key) -> None`, called when the job `key` failed (`CardMemoryBase.job_failed`)
    """
    def __init__(self, *, submit, sources, idle, enabled, failed = None):
        self._submit    = submit
        self._sources   = sources
        self._idle      = idle
        self._enabled   = enabled
        self._failed    = failed

        self.inflight   = None      # the key of the job in flight (`None` : none)
        self.due        = True      # the work left by `load` is resumed at the next event
        self.failed     = set()     # the keys of the failed jobs

    @property
    def busy(self):
        """ Whether a job is in flight """
        return self.inflight is not None

    def __repr__(self):
        return '<UnitScheduler inflight={}>'.format(self.inflight)

    def pump(self):
        """ Submits the first job of the sources, by priority, when none is in flight (`idle` when no source has one) """
        if not self._enabled():
            self._idle()
            return
        sources = [source for _, source in sorted(self._sources(), key = lambda item: item[0])]
        while self.inflight is None:
            job = None
            for source in list(sources):
                job = source()
                if job is None: continue
                if job[0] in self.failed:
                    logger.error('[cards] The job {} failed already : its source is skipped'.format(job[0]))
                    sources.remove(source)
                    job = None
                    continue
                break
            if job is None:
                self._idle()
                return
            key, fn, callback = job
            self.inflight = key
            self._submit(fn, partial(self._done, key, callback))

    def retry(self, prefix = None):
        """ The failed jobs whose key starts with `prefix` (default : all) may be submitted again """
        self.failed = {key for key in self.failed if prefix is not None and not str(key).startswith(prefix)}

    def _done(self, key, callback, result):
        """ The job `key` is applied : its slot released, its `callback` run, its failure recorded, then the next job """
        if self.inflight == key: self.inflight = None
        failed = result is None
        try:
            callback(result)
        except Exception:
            logger.error('[cards] The result of the job {} failed to apply'.format(key), exc_info = True)
            failed = True
        if failed:
            self.failed.add(key)
            if self._failed is not None: self._failed(key)
        self.pump()
