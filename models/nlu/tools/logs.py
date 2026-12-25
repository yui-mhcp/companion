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
    The **logs** of a tool call : what a tool tells the model about its call (e.g. the summary
    `"marc : fiche créée"` of the card writer), independently of its returned value.

    A tool calls `log(message)` (a `str` or a `utils.translation.Translation`, resolved in the
    language of the turn when rendered) ; the executor of the calls collects them per statement
    (python mode, `StatementResult.logs`) or per call (native mode, `ToolCall.logs`) with
    `capture_logs`. Outside a capture, a log is dropped (a tool called directly, e.g. in a test).

    The capture is a `ContextVar` : each thread (e.g. the worker of a background memory task) has
    its own, and a nested capture (a statement calling a tool calling another one) is restored
    when it ends.

    ```python
    with capture_logs() as logs:
        tool(...)       # calls `log('...')`
    logs                # ['...']
    ```
"""

from contextlib import contextmanager
from contextvars import ContextVar

_logs   = ContextVar('tool_logs', default = None)

def log(message):
    """ Adds `message` to the logs of the current call (dropped outside a `capture_logs`) """
    logs = _logs.get()
    if logs is not None and message is not None: logs.append(message)

@contextmanager
def capture_logs():
    """ Collects the `log`s made inside the block into the yielded list """
    logs  = []
    token = _logs.set(logs)
    try:
        yield logs
    finally:
        _logs.reset(token)
