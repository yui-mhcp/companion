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
    The errors of the interpreter, and their rendering.

    Errors never escape `Interpreter.run` (syntax, names, types, tools) : each **statement**
    (top-level, in program order, 0-based `index`) gets a `StatementResult` whose `error` is a
    short Python-like message `'{ExceptionName}: {message}'` (`format_error`), and the program
    goes on with the next statement. A failed assignment **unbinds** its target : a later use is a
    `NameError`, never a stale value.
"""

import re

from ..tool import ToolError

_DETECTED_RE    = re.compile(r'\s*\(detected at line \d+\)')

class InterpreterError(Exception):
    """ Base of the errors raised by the interpreter itself (a tool raises its own errors) """

class UnsupportedSyntax(InterpreterError):
    """ A node / operator / attribute / method not allowed by the profile """

class ReadOnlyError(InterpreterError):
    """ Assignment of a read-only name (a binding or a tool) """

class StepLimitError(InterpreterError):
    """ The `max_steps` budget of the run is exhausted """

class SizeLimitError(InterpreterError):
    """ A result (or a format width) beyond the size guards """

def format_error(error, lang = 'en'):
    """ `'{ExceptionName}: {message}'` (the bare message of a `SyntaxError`, without its position ;
        the message of a `ToolError` in `lang`) """
    message = error.format(lang) if isinstance(error, ToolError) else str(error)
    if isinstance(error, SyntaxError) and error.msg:
        # the line in "(detected at line 1)" is relative to the parsed chunk
        message = _DETECTED_RE.sub('', error.msg)
    if not message: return type(error).__name__
    return '{}: {}'.format(type(error).__name__, message)
