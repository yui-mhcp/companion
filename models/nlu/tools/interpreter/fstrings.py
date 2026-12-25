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
    Implicit f-strings (`Interpreter(implicit_fstrings = ...)`, profiles `expressions` / `control`) :
    a plain string literal is read as if it were an f-string — a model forgetting the `f` of
    `"- Leaves in {after(T1, 'month')}."` gets the computed text. Each `{expr}` field whose `expr`
    parses as an expression is evaluated (`format(value, '')`) ; the rest of the text is kept as is,
    `{{` / `}}` included. A field falls back to its **literal** text, silently, when it does not
    parse (`{x!r}`, `{x:>3}`, `{}`), when its evaluation fails, or when it calls a tool not allowed
    by `implicit_fstrings` (`True` : the tools whose `pure` attribute is truthy, else the listed
    names — checked before anything is evaluated : a field never makes a side effect) or `print` ;
    only the step budget still fails the statement. The literal parts of an explicit f-string and
    the receiver of a `.format` call are never formatted implicitly, and a failing explicit
    f-string keeps failing its statement.
"""

import ast

from .errors import StepLimitError
from .guards import _check_size

def _closing_brace(text, start):
    """ The index of the `}` closing the field opened at `text[start] == '{'` (nested braces and
        quoted strings skipped), `None` if it is never closed """
    depth, quote = 0, None
    for index in range(start, len(text)):
        char = text[index]
        if quote is not None:
            if char == quote: quote = None
        elif char in '\'"':
            quote = char
        elif char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0: return index
    return None

class _ImplicitFStringsMixin:
    """ The implicit f-strings of `_Evaluator` (`self.implicit` : the tools callable in the fields) """
    def _implicit_format(self, text):
        """ `text` read as an f-string : each parsable `{expr}` field evaluated, the others (and the
            `{{` / `}}`) kept as is (see the module docstring) """
        parts, index = [], 0
        while index < len(text):
            start = text.find('{', index)
            if start < 0:
                parts.append(text[index :])
                break
            elif text.startswith('{{', start):
                parts.append(text[index : start + 2])
                index = start + 2
                continue

            end = _closing_brace(text, start)
            if end is None:
                parts.append(text[index :])
                break
            parts.extend((text[index : start], self._implicit_field(text[start : end + 1])))
            index = end + 1
        return _check_size(''.join(parts))

    def _implicit_field(self, field):
        """ The text of an implicit `{expr}` field : its evaluated `expr`, or `field` itself """
        expression = field[1 : -1].strip()
        if not expression: return field
        try:
            tree = ast.parse(expression, mode = 'eval')
        except (SyntaxError, ValueError):
            return field

        # never a side effect : only the allowed (pure) tools and the builtins but `print`
        for sub in ast.walk(tree.body):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and (
                sub.func.id == 'print' or (sub.func.id in self.tools and sub.func.id not in self.implicit)
            ):
                return field

        scopes = len(self.scopes)
        try:
            return format(self._eval(tree.body), '')
        except StepLimitError:
            raise
        except Exception:
            del self.scopes[scopes :]
            return field
