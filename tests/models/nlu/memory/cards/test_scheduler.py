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

""" The scheduler of the sources of units of the ``cards`` memory (`UnitScheduler`) : one job in flight, by priority, the
slot released before the callback, the next job taken after it, idle without job — and nothing without the writer. """

from models.nlu.memory.cards.scheduler import UnitScheduler

class _Jobs:
    """ Sources of jobs run inline (`submit` calls back at once), or kept pending (`hold`) ; each callback records its
        result and the job in flight it sees """
    def __init__(self, sources, *, hold = False, enabled = True):
        self.hold       = hold
        self.pending    = []
        self.log        = []
        self.idle       = 0
        self.sources    = {name : [(name, i) for i in range(n)] for name, n in sources}
        self.scheduler  = UnitScheduler(
            submit = self.submit, idle = self.on_idle, enabled = lambda: enabled,
            # the priorities given in reverse order : the scheduler sorts them
            sources = lambda: [(priority, self.source(name)) for priority, name in reversed(list(enumerate(self.sources)))]
        )

    def submit(self, fn, callback):
        if self.hold: self.pending.append((fn, callback))
        else:         callback(fn())

    def on_idle(self):
        self.idle += 1

    def source(self, name):
        def next_job():
            if not self.sources[name]: return None
            key = self.sources[name].pop(0)
            return key, lambda: key, lambda result: self.log.append((result, self.scheduler.inflight))
        return next_job

def test_the_jobs_run_by_priority_one_at_a_time():
    jobs = _Jobs([('a', 2), ('b', 1)])
    jobs.scheduler.pump()
    # the slot is released before each callback, every job of the first source before the next one
    assert jobs.log == [(('a', 0), None), (('a', 1), None), (('b', 0), None)]
    assert not jobs.scheduler.busy and jobs.idle >= 1

def test_a_job_in_flight_holds_the_slot():
    jobs = _Jobs([('a', 2)], hold = True)
    jobs.scheduler.pump()
    jobs.scheduler.pump()
    assert len(jobs.pending) == 1 and jobs.scheduler.inflight == ('a', 0)
    fn, callback = jobs.pending.pop(0)
    callback(fn())
    # the next job is taken right after the callback
    assert jobs.log == [(('a', 0), None)] and jobs.scheduler.inflight == ('a', 1)

def test_without_the_writer_no_job_runs():
    jobs = _Jobs([('a', 2)], enabled = False)
    jobs.scheduler.pump()
    assert jobs.log == [] and jobs.idle == 1

def test_a_raising_callback_fails_its_job_and_the_next_one_runs():
    failed = []
    jobs   = _Jobs([('a', 2), ('b', 1)])
    jobs.scheduler._failed = failed.append
    def source(name):
        inner = jobs.source(name)
        def next_job():
            job = inner()
            if job is None or job[0] != ('a', 0): return job
            def raising(result): raise ValueError('the commit failed')
            return job[0], job[1], raising
        return next_job
    jobs.scheduler._sources = lambda: [(0, source('a')), (1, source('b'))]
    jobs.scheduler.pump()
    # the failure is given to the source, the slot released, and the next jobs run
    assert failed == [('a', 0)] and ('a', 0) in jobs.scheduler.failed
    assert [result for result, _ in jobs.log] == [('a', 1), ('b', 0)] and not jobs.scheduler.busy

def test_a_job_that_failed_is_never_submitted_again_until_retried():
    offered = []
    jobs    = _Jobs([])
    def stuck():
        offered.append(1)
        return 'k', lambda: 'k', jobs.log.append
    jobs.scheduler._sources = lambda: [(0, stuck)]
    jobs.scheduler.failed.add('k')
    jobs.scheduler.pump()
    assert jobs.log == [] and jobs.idle == 1 and len(offered) == 1

    jobs.scheduler.retry('x')
    assert 'k' in jobs.scheduler.failed
    jobs.scheduler.retry('k')
    assert not jobs.scheduler.failed
