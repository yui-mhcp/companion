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

import logging

from .feature import Feature

logger = logging.getLogger(__name__)

class ProcessFeature(Feature):
    """ A model run in a sub-process (`fn`, configured by `get_config`), started and stopped on demand """
    # one instance per bot : two would load the model twice (see `Bot._check_models`)
    unique  = True

    def __init__(self):
        super().__init__()
        
        self._process = None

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
            self._process = Process(self.fn, name = self.name, ** self.get_config(** kwargs)).start()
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