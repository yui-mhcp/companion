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

import os
import stat
import signal
import socket
import logging

from .feature import Feature

logger = logging.getLogger(__name__)

class ProcessFeature(Feature):
    """
        A model run in a sub-process (`fn`, configured by `get_config`), started and stopped on demand

        `on_progress(progress)`, when set by its owner, is called from another thread with the progress of its loading
        (`{stage, done, total, step, steps}`, see `events.State`), if its `fn` tells it (`tells_progress`)
    """
    # one instance per bot : two would load the model twice (see `Bot._check_models`)
    unique  = True
    # whether `fn` takes an `on_progress` (see `models.nlu.stream`)
    tells_progress  = False

    def __init__(self):
        super().__init__()
        
        self._process = None
        self.on_progress    = None

    @property
    def fn(self):
        raise NotImplementedError()
    
    def __call__(self, * args, ** kwargs):
        return self._process(* args, ** kwargs)
    
    def is_alive(self):
        """ Whether the sub-process is started and alive (no round-trip : cheap, never blocks) """
        return self._process is not None and self._process.is_alive()

    def is_running(self, ** kwargs):
        """ Round-trip liveness check (`timeout` is forwarded to `Process.is_running`) """
        return self._process.is_running(** kwargs) if self._process is not None else False
    
    def clear(self):
        if self._process is not None: self._process.clear()

    def start(self, ** kwargs):
        if self._process is None:
            from utils.threading import Process
            self._process = Process(
                _run_model, args = (self.fn, self.tells_progress), name = self.name, callbacks = self._on_output,
                ** self.get_config(** kwargs)
            ).start()
        return self

    def stop(self, *, wait = False, timeout = None):
        """
            Stop the sub-process

            Arguments :
                - wait  : whether to block until it actually exited (i.e. released its memory).
                          A stopped `Process` is replaced by a new one as soon as the feature is
                          started again : without waiting, a quick release then reload could
                          run two copies of a model at once
                - timeout   : how long to wait (`None` = forever) before terminating it
        """
        if self._process is None: return

        process, self._process = self._process, None
        process.stop()
        if not wait: return

        process.join(timeout = timeout)
        if process.is_alive():
            logger.warning('`{}` did not exit within {}s : terminating it'.format(self.name, timeout))
            process.terminate()

    def get_config(self, ** kwargs):
        return kwargs

    def _on_output(self, output):
        """ What the sub-process sends : its progress, among its results (given to those waiting for them) """
        if isinstance(output, _Progress) and self.on_progress is not None: self.on_progress(dict(output))

class _Progress(dict):
    """ The progress of a loading, told apart from the results of the model """

def _run_model(fn, tells_progress, /, * args, ** kwargs):
    """
        Run `fn` in the sub-process of a model. The Ctrl+C of a terminal reaches all its processes : the one of the model
        ignores it, the bot stops it by itself (a function, as the programs it starts would inherit `SIG_IGN`).
        Its progress (`tells_progress`) goes to the bot by the stream of its results
    """
    _leave_connections()
    signal.signal(signal.SIGINT, lambda * _: None)

    if tells_progress:
        results = kwargs['callback']
        kwargs['on_progress'] = lambda stage, done, total, ** step: results.put(
            _Progress(stage = stage, done = done, total = total, ** step)
        )
    return fn(* args, ** kwargs)

def _leave_connections():
    """
        Let go of the network connections of the bot, which a forked process inherits : one closed by the bot would stay
        open as long as the model runs, and its client (a browser, a proxy) would send it requests nobody answers
    """
    if os.name != 'posix': return

    null = os.open(os.devnull, os.O_RDWR)
    for fd in map(int, os.listdir('/dev/fd')):
        try:
            if not stat.S_ISSOCK(os.fstat(fd).st_mode): continue
            with socket.socket(fileno = os.dup(fd)) as sock: family = sock.family
        except OSError:
            # the one listing the folder
            continue
        # replaced, not closed : the copies of the objects of the bot still hold its number
        if family in (socket.AF_INET, socket.AF_INET6): os.dup2(null, fd, inheritable = False)
    os.close(null)
