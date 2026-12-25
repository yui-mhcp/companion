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
    `_Evaluator` : the state of a single `Interpreter.run` (variables, budget, output), the node
    dispatch (`_eval` → `_eval_{NodeType}`, on the white-list of the profile), the names and the
    statement handlers ; the expression handlers come from `_ExpressionsMixin` (`expressions.py`)
    and the implicit f-strings from `_ImplicitFStringsMixin` (`fstrings.py`).

    Names : resolved in the comprehension variables, the program variables, the `bindings`, then
    the tools (a tool — or a builtin — used as a value instead of being called is an error). The
    tool names are always read-only, the bindings by default (`readonly`) : assigning one is a
    `ReadOnlyError` (checked before the value is evaluated : no tool call for a lost assignment).
"""

import io
import ast
import inspect
import itertools

from .errors import UnsupportedSyntax, ReadOnlyError, StepLimitError, SizeLimitError
from .guards import _MAX_LENGTH
from .fstrings import _ImplicitFStringsMixin
from .profiles import CALLS, CONTROL, _PROFILE_NODES, _BUILTINS
from .expressions import _ExpressionsMixin

class _Break(Exception):
    pass

class _Continue(Exception):
    pass

class _Evaluator(_ExpressionsMixin, _ImplicitFStringsMixin):
    """ The state of a single `Interpreter.run` (variables, budget, output) and the node handlers """
    def __init__(self, interpreter):
        self.interpreter    = interpreter
        self.profile    = interpreter.profile
        self.nodes      = _PROFILE_NODES[interpreter.profile]
        self.tools      = interpreter.tools
        self.bindings   = interpreter.bindings
        self.readonly   = interpreter.readonly
        self.implicit   = interpreter.implicit_fstrings

        self.variables  = {}
        # the variables of the running comprehensions (innermost last)
        self.scopes     = []
        self.steps      = 0
        self.loops      = 0
        self.stdout     = io.StringIO()

        self.builtins   = {}
        # the signatures the builtins arguments are bound against (the others raise their own errors)
        self.builtin_signatures = {}
        if self.profile != CALLS: self.builtins.update(_BUILTINS)
        if self.profile == CONTROL:
            self.builtins['print']  = self._print
            self.builtin_signatures['print']    = inspect.signature(self._print)

    def execute(self, node):
        return self._eval(node)

    ##############################
    #       Helpers              #
    ##############################

    def _step(self):
        self.steps += 1
        if self.steps > self.interpreter.max_steps:
            raise StepLimitError('more than {} evaluation steps'.format(self.interpreter.max_steps))

    def _unsupported(self, what):
        return UnsupportedSyntax('{} is not allowed (profile {!r})'.format(what, self.profile))

    def _eval(self, node):
        if type(node) not in self.nodes:
            raise self._unsupported(repr(type(node).__name__))
        self._step()
        return getattr(self, '_eval_' + type(node).__name__)(node)

    def _run_body(self, statements):
        for statement in statements:
            self._eval(statement)

    def _lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope: return scope[name]
        if name in self.variables:  return self.variables[name]
        elif name in self.bindings: return self.bindings[name]
        elif name in self.tools or name in self.builtins:
            raise TypeError('function {!r} can only be called'.format(name))
        raise NameError('name {!r} is not defined'.format(name))

    def _resolve_function(self, name):
        """ `(callable, signature, is_tool)` of a called name (same resolution order as `_lookup`) """
        if any(name in scope for scope in self.scopes) or name in self.variables or name in self.bindings:
            raise TypeError('{!r} is not a function'.format(name))
        elif name in self.tools:
            return self.tools[name], self.interpreter.signatures[name], True
        elif name in self.builtins:
            return self.builtins[name], self.builtin_signatures.get(name), False
        raise NameError('name {!r} is not defined'.format(name))

    def _check_target(self, target, unpacking = False, local = False):
        """ Raises if `target` cannot be assigned (before its value is evaluated) """
        if isinstance(target, ast.Name):
            if not local and target.id in self.readonly:
                raise ReadOnlyError('cannot assign {!r}'.format(target.id))
        elif isinstance(target, (ast.Tuple, ast.List)) and unpacking:
            for element in target.elts:
                self._check_target(element, unpacking, local)
        else:
            raise self._unsupported('assignment to a {!r}'.format(type(target).__name__))

    def _assign(self, target, value, scope = None):
        if isinstance(target, ast.Name):
            (self.variables if scope is None else scope)[target.id] = value
            return

        values = list(itertools.islice(iter(value), len(target.elts) + 1))
        if len(values) < len(target.elts):
            raise ValueError('not enough values to unpack (expected {}, got {})'.format(
                len(target.elts), len(values)
            ))
        elif len(values) > len(target.elts):
            raise ValueError('too many values to unpack (expected {})'.format(len(target.elts)))
        for element, item in zip(target.elts, values):
            self._assign(element, item, scope)

    def _unbind(self, target):
        if isinstance(target, ast.Name):
            self.variables.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts: self._unbind(element)

    def _print(self, * values, sep = ' ', end = '\n'):
        """ The `print` of the programs (profile `control`) : writes into `Program.stdout` """
        if sep is None: sep = ' '
        if end is None: end = '\n'
        if not isinstance(sep, str) or not isinstance(end, str):
            raise TypeError('sep and end must be None or a string')
        self.stdout.write(sep.join(str(value) for value in values) + end)
        if self.stdout.tell() > _MAX_LENGTH:
            raise SizeLimitError('output too large (max {} characters)'.format(_MAX_LENGTH))

    ##############################
    #       Statements           #
    ##############################

    def _eval_Expr(self, node):
        return self._eval(node.value)

    def _eval_Assign(self, node):
        if len(node.targets) != 1:
            raise self._unsupported('chained assignment')

        target = node.targets[0]
        self._check_target(target, unpacking = self.profile == CONTROL)
        try:
            value = self._eval(node.value)
        except Exception:
            # never a stale value : a later use of the target is a `NameError`
            self._unbind(target)
            raise
        self._assign(target, value)
        return value

    def _eval_AugAssign(self, node):
        if not isinstance(node.target, ast.Name):
            raise self._unsupported('augmented assignment to a {!r}'.format(type(node.target).__name__))

        self._check_target(node.target)
        value = self._binary(node.op, self._lookup(node.target.id), self._eval(node.value))
        self._assign(node.target, value)
        return value

    def _eval_Pass(self, node):
        return None

    def _eval_Break(self, node):
        if not self.loops: raise SyntaxError("'break' outside loop")
        raise _Break()

    def _eval_Continue(self, node):
        if not self.loops: raise SyntaxError("'continue' not properly in loop")
        raise _Continue()

    def _eval_If(self, node):
        self._run_body(node.body if self._eval(node.test) else node.orelse)

    def _eval_For(self, node):
        self._check_target(node.target, unpacking = True)

        iterable = self._eval(node.iter)
        self.loops += 1
        try:
            for item in iterable:
                self._step()
                self._assign(node.target, item)
                try:
                    self._run_body(node.body)
                except _Break:
                    break
                except _Continue:
                    continue
            else:
                self._run_body(node.orelse)
        finally:
            self.loops -= 1
