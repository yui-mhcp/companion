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

""" Tests for :class:`bots.features.process_feature.ProcessFeature.stop`. """

from bots.features.process_feature import ProcessFeature


class FakeProcess:
    def __init__(self, exits = True):
        self.exits  = exits
        self.calls  = []

    def stop(self):
        self.calls.append('stop')

    def join(self, timeout = None):
        self.calls.append(('join', timeout))

    def is_alive(self):
        return not self.exits

    def terminate(self):
        self.calls.append('terminate')


def _feature(process):
    feature = ProcessFeature()
    feature._process = process
    return feature


def test_stop_does_not_wait_by_default(asserts):
    process = FakeProcess()
    feature = _feature(process)
    feature.stop()

    asserts.assert_equal(['stop'], process.calls)
    assert feature._process is None

def test_stop_waits_for_the_process_to_exit(asserts):
    process = FakeProcess()
    _feature(process).stop(wait = True, timeout = 3)

    asserts.assert_equal(['stop', ('join', 3)], process.calls)

def test_a_process_that_does_not_exit_is_terminated(asserts):
    process = FakeProcess(exits = False)
    _feature(process).stop(wait = True, timeout = 3)

    asserts.assert_equal(['stop', ('join', 3), 'terminate'], process.calls)

def test_stop_without_process_is_a_noop():
    _feature(None).stop(wait = True)
