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

""" Tests for :class:`bots.features.process_feature.ProcessFeature` : its stop, the Ctrl+C its process ignores, its progress. """

import signal
import socket

from bots.features.process_feature import ProcessFeature, _Progress, _run_model
from utils.threading import Stream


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

def _waits(stream, callback = None, ** _):
    for _ in Stream(lambda x: x, stream, callback = callback): pass

class _IdleFeature(ProcessFeature):
    name    = 'idle'
    fn      = property(lambda self: _waits)

def test_a_connection_closed_by_the_bot_is_closed_for_its_client():
    """ The process of a model, forked, keeps none of the connections of the bot """
    with socket.create_server(('127.0.0.1', 0)) as server:
        client = socket.create_connection(server.getsockname(), timeout = 5)
        connection, _ = server.accept()
        feature = _IdleFeature()
        try:
            assert feature.start().is_running(timeout = 20)
            connection.close()
            assert client.recv(1) == b''
        finally:
            client.close()
            feature.stop(wait = True, timeout = 10)

def test_the_model_ignores_the_ctrl_c_of_the_terminal():
    """ Sent to every process of the terminal : the bot stops its models by itself """
    def model(* args, ** kwargs):
        signal.raise_signal(signal.SIGINT)
        return args, kwargs

    previous = signal.getsignal(signal.SIGINT)
    try:
        assert _run_model(model, False, 1, fn = 2) == ((1, ), {'fn' : 2})
        # a program started by the model would inherit `SIG_IGN`
        assert signal.getsignal(signal.SIGINT) is not signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, previous)

def test_stop_without_process_is_a_noop():
    _feature(None).stop(wait = True)


# --- the progress of the loading -----------------------------------------------------

def _loads_slowly(stream, on_progress, callback = None, ** _):
    on_progress('download', 1, 4, step = 2, steps = 2)
    for _ in Stream(lambda x: x, stream, callback = callback): pass

class _SlowFeature(ProcessFeature):
    name    = 'slow'
    tells_progress  = True
    fn      = property(lambda self: _loads_slowly)

def test_the_progress_of_the_sub_process_reaches_its_owner():
    feature, received = _SlowFeature(), []
    feature.on_progress = received.append
    try:
        # answered after the progress : both go by the same stream
        assert feature.start().is_running(timeout = 20)
    finally:
        feature.stop(wait = True, timeout = 10)
    assert received == [{'stage' : 'download', 'done' : 1, 'total' : 4, 'step' : 2, 'steps' : 2}]

def test_a_result_is_not_a_progress():
    feature, received = ProcessFeature(), []
    feature._on_output(_Progress(stage = 'load'))      # nobody listens
    feature.on_progress = received.append
    feature._on_output({'text' : 'hello'})
    assert received == []
