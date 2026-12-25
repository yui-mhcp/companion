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

""" The result of a run (`Program`, one `StatementResult` per top-level statement) and the extraction
    of the code from a model output (`extract_program`) """

import textwrap

from typing import Any
from dataclasses import dataclass, field

# the tags of a python code block
PYTHON_TAGS = ('python', 'py', 'python3')

@dataclass
class StatementResult:
    """
        The outcome of a top-level statement
            - index     : its 0-based rank in program order (comments / blank lines excluded)
            - source    : its source code
            - lineno    : its first line in the program (1-based)
            - target    : the assigned name (`x = ...` / `x += ...`), `None` otherwise
            - value     : the assigned value, or the value of an expression statement
            - error     : `'{ExceptionName}: {message}'`, `None` when it succeeded
            - output    : what the statement printed (profile `control`), `''` if nothing
            - logs      : the messages the tools `log`ged during the statement (`tools/logs.py`),
                          raw `str` / `Translation` (resolved by the renderer). Those logged before
                          a failure are kept (their calls did happen) ; `[]` for a statement not
                          executed (syntax error, exhausted step budget)
    """
    index   : int
    source  : str
    lineno  : int
    target  : str   = None
    value   : Any   = None
    error   : str   = None
    output  : str   = ''
    logs    : list  = field(default_factory = list)

@dataclass
class Program:
    """ The result of `Interpreter.run` : the statements, the variables of the program (the
        initial `variables` of the run included, not the bindings) and the captured `print`
        output (profile `control`) """
    code    : str
    statements  : list  = field(default_factory = list)
    variables   : dict  = field(default_factory = dict)
    stdout  : str   = ''

    @property
    def errors(self):
        return [statement for statement in self.statements if statement.error is not None]

    def to_record(self):
        """ json-able record of the run (the values and the logs are not serialized) """
        return {
            'code'  : self.code,
            'statements'    : [{
                'index' : statement.index,
                'source'    : statement.source,
                'lineno'    : statement.lineno,
                'target'    : statement.target,
                'error'     : statement.error,
                'output'    : statement.output
            } for statement in self.statements],
            'stdout'    : self.stdout
        }

def extract_program(text):
    """
        The code of the first ```python (or bare ```) block of `text`, tolerant to a missing
        closing fence. A `text` without fence is returned stripped, as is the text before a
        single trailing closing fence (`"x = f()\\n```"`, a kept stop word). The blocks of
        another language are skipped (`''` if there is no Python block)
    """
    if not text: return ''
    if '```' not in text: return text.strip()

    position = 0
    while True:
        start = text.find('```', position)
        if start == -1: return ''

        newline = text.find('\n', start)
        if newline == -1: newline = len(text)
        tag     = text[start + 3 : newline].strip().lower()
        end     = text.find('```', newline)

        if not tag or tag in PYTHON_TAGS:
            code = text[newline + 1 : end if end != -1 else len(text)]
            if not tag and start > 0 and position == 0 and end == -1 and not code.strip():
                # a lone closing fence : the code is before it
                code = text[:start]
            return textwrap.dedent(code).strip()

        if end == -1: return ''
        position = end + 3
