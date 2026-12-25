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
    `Interpreter` : a **strict AST interpreter** for the small Python programs written by an LLM.
    First user : the background writer of the memory cards, where the model writes **declarative
    calls**, e.g.
    `edit("user", old = "Habite à Paris.", new = "Habite à Bruxelles depuis 2026-09.", evidence = [T3])`.

    Why no `exec` / `eval` / `compile` : a restricted `exec` is not a sandbox (attribute walks
    such as `().__class__.__base__.__subclasses__()` reach anything), and a program is not
    all-or-nothing : one wrong call must not cost the others. The code is parsed with
    `ast.parse`, then **evaluated node by node** by one handler per node type (`_eval_Call`,
    `_eval_Name`, ...) on a white-list of node types defined per profile (`_PROFILE_NODES`) :
    any other node is an error of its statement. The only callables are the given tools (plus a
    few pure builtins in the richer profiles) : no import, no attribute starting with `_`, no
    function definition.

    Profiles (cumulative : `calls` ⊂ `expressions` ⊂ `control`, white-lists in `profiles.py`) :
        - `calls`   : statements `Expr` / `Assign` (a single `Name` target) ; calls of a tool
          (positional and keyword arguments, no `*` / `**` unpacking, nested calls allowed),
          names, constants, `-` / `+` on a number, list / tuple / dict displays
        - `expressions` : + operators (arithmetic, boolean, comparison), `x if c else y`,
          subscripts (index / slice), f-strings, **read** of attributes not starting with `_`,
          a white-list of methods of the builtin types (`_METHODS`, e.g. `str.lower`,
          `dict.get`) and of pure builtins (`_BUILTINS`, e.g. `len`, `sorted`, a bounded `range`)
        - `control` : + `if`, `for` (target : a name or a tuple of names), comprehensions and
          generator expressions (evaluated eagerly), `print` (captured in `Program.stdout`),
          `pass` / `break` / `continue`, augmented assignments (`n += 1`) and tuple unpacking
          (`a, b = pair`). Never `while`, `def`, `lambda`, `import`, `with`, `try`, `global`,
          `del`, nor an attribute / subscript assignment

    Modules :
        - `interpreter` : `Interpreter` (configuration, `run`)
        - `evaluator`   : the state of a run, the names resolution, the statements
        - `expressions` / `fstrings` : the expression handlers, the implicit f-strings
        - `parsing`     : the top-level statements, the recovery of an unparsable program, the
                          incomplete last statement of a cut program (`split_incomplete_tail`)
        - `profiles` / `guards` : the white-lists, the step budget and the size guards
        - `program` / `errors`  : `Program` / `StatementResult` / `extract_program`, the errors

    Pure Python and deterministic (no clock, no randomness ; the iteration order of a `set` of
    strings still depends on the hash seed of the process, as in Python).

    ```python
    interpreter = Interpreter([write, edit], bindings = {'T3' : 't3'})
    program = interpreter.run(extract_program(output))
    program.variables   # {'x' : ...}
    program.errors      # [StatementResult(index = 2, ..., error = "NameError: name 'T9' is not defined")]
    program.to_record() # json-able, for the decision journal
    ```
"""

from .errors import (
    InterpreterError, UnsupportedSyntax, ReadOnlyError, StepLimitError, SizeLimitError, format_error
)
from .program import StatementResult, Program, extract_program
from .parsing import split_incomplete_tail
from .profiles import CALLS, EXPRESSIONS, CONTROL, PROFILES
from .interpreter import Interpreter
