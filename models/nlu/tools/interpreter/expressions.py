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

""" The expression handlers of `_Evaluator` (`_eval_{NodeType}`) : constants, containers,
    operators, subscripts, attributes, f-strings, calls, methods and comprehensions """

import ast
import string

from .guards import _MAX_LENGTH, _check_size, _check_operands, _check_format_spec
from .errors import SizeLimitError
from .profiles import (
    CALLS, _UNARY_OPERATORS, _BINARY_OPERATORS, _COMPARE_OPERATORS, _METHODS, _FORBIDDEN_ATTRIBUTES
)

class _ExpressionsMixin:
    """ The expression handlers, on the state of `_Evaluator` (`_eval`, `_step`, `_lookup`, ...) """

    ##############################
    #       Helpers              #
    ##############################

    def _check_attribute(self, name):
        if name.startswith('_') or name in _FORBIDDEN_ATTRIBUTES:
            raise self._unsupported('attribute {!r}'.format(name))

    def _binary(self, op, left, right):
        function = _BINARY_OPERATORS.get(type(op))
        if function is None:
            raise self._unsupported(repr(type(op).__name__))
        elif isinstance(op, ast.Mod) and isinstance(left, (str, bytes)):
            raise self._unsupported("'%' formatting")

        _check_operands(op, left, right)
        return _check_size(function(left, right))

    ##############################
    #       Values               #
    ##############################

    def _eval_Constant(self, node):
        if self.implicit is not None and isinstance(node.value, str) and '{' in node.value:
            return self._implicit_format(node.value)
        return node.value

    def _eval_Name(self, node):
        return self._lookup(node.id)

    def _eval_List(self, node):
        return [self._eval(element) for element in node.elts]

    def _eval_Tuple(self, node):
        return tuple(self._eval(element) for element in node.elts)

    def _eval_Set(self, node):
        return {self._eval(element) for element in node.elts}

    def _eval_Dict(self, node):
        if any(key is None for key in node.keys):
            raise self._unsupported("'**' unpacking")
        return {self._eval(key) : self._eval(value) for key, value in zip(node.keys, node.values)}

    ##############################
    #       Operators            #
    ##############################

    def _eval_UnaryOp(self, node):
        function = _UNARY_OPERATORS[self.profile].get(type(node.op))
        if function is None:
            raise self._unsupported(repr(type(node.op).__name__))

        value = self._eval(node.operand)
        if self.profile == CALLS and (isinstance(value, bool) or not isinstance(value, (int, float, complex))):
            raise TypeError('bad operand type for unary {}: {!r}'.format(
                '-' if isinstance(node.op, ast.USub) else '+', type(value).__name__
            ))
        return function(value)

    def _eval_BinOp(self, node):
        if type(node.op) not in _BINARY_OPERATORS:
            raise self._unsupported(repr(type(node.op).__name__))
        return self._binary(node.op, self._eval(node.left), self._eval(node.right))

    def _eval_BoolOp(self, node):
        is_and = isinstance(node.op, ast.And)
        for value_node in node.values:
            value = self._eval(value_node)
            if bool(value) != is_and: return value
        return value

    def _eval_Compare(self, node):
        left = self._eval(node.left)
        for op, comparator in zip(node.ops, node.comparators):
            right   = self._eval(comparator)
            result  = _COMPARE_OPERATORS[type(op)](left, right)
            if not result: return result
            left = right
        return result

    def _eval_IfExp(self, node):
        return self._eval(node.body if self._eval(node.test) else node.orelse)

    ##############################
    #   Subscripts / attributes  #
    ##############################

    def _eval_Subscript(self, node):
        return self._eval(node.value)[self._eval(node.slice)]

    def _eval_Slice(self, node):
        return slice(* [
            self._eval(part) if part is not None else None for part in (node.lower, node.upper, node.step)
        ])

    def _eval_Attribute(self, node):
        self._check_attribute(node.attr)
        return getattr(self._eval(node.value), node.attr)

    ##############################
    #       F-strings            #
    ##############################

    def _eval_JoinedStr(self, node):
        # the literal parts as written (never formatted again by `implicit_fstrings`)
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                self._step()
                parts.append(str(value.value))
            else:
                parts.append(str(self._eval(value)))
        return _check_size(''.join(parts))

    def _eval_FormattedValue(self, node):
        value = self._eval(node.value)
        if node.conversion == ord('s'):     value = str(value)
        elif node.conversion == ord('r'):   value = repr(value)
        elif node.conversion == ord('a'):   value = ascii(value)

        spec = self._eval(node.format_spec) if node.format_spec is not None else ''
        _check_format_spec(spec)
        return format(value, spec)

    ##############################
    #       Calls                #
    ##############################

    def _eval_arguments(self, node):
        args = []
        for arg in node.args:
            if isinstance(arg, ast.Starred): raise self._unsupported("'*' unpacking")
            args.append(self._eval(arg))

        kwargs = {}
        for keyword in node.keywords:
            if keyword.arg is None: raise self._unsupported("'**' unpacking")
            kwargs[keyword.arg] = self._eval(keyword.value)
        return args, kwargs

    def _eval_Call(self, node):
        func = node.func
        if isinstance(func, ast.Name):
            function, signature, is_tool = self._resolve_function(func.id)
            args, kwargs = self._eval_arguments(node)
            if signature is not None:
                try:
                    bound = signature.bind(* args, ** kwargs)
                except TypeError as e:
                    raise TypeError('{}() {}'.format(func.id, e)) from None
                args, kwargs = bound.args, bound.kwargs

            result = function(* args, ** kwargs)
            return result if is_tool else _check_size(result)
        elif isinstance(func, ast.Attribute):
            if ast.Attribute not in self.nodes:
                raise self._unsupported("'Attribute'")
            return self._call_method(node, func)

        raise self._unsupported('calling a {!r}'.format(type(func).__name__))

    def _call_method(self, node, func):
        """ Call of a white-listed method of a builtin type (`_METHODS`) """
        self._check_attribute(func.attr)
        if func.attr == 'format' and isinstance(func.value, ast.Constant):
            # the template of `.format` : its fields are `.format`'s, never implicit f-string ones
            self._step()
            receiver = func.value.value
        else:
            receiver = self._eval(func.value)

        base = next((base for base in _METHODS if isinstance(receiver, base)), None)
        if base is None or func.attr not in _METHODS[base]:
            raise self._unsupported('method {!r}'.format('{}.{}'.format(type(receiver).__name__, func.attr)))

        args, kwargs = self._eval_arguments(node)
        if base is str and func.attr == 'format':
            for _, field_name, spec, _ in string.Formatter().parse(receiver):
                if field_name and ('.' in field_name or '[' in field_name):
                    raise self._unsupported('attribute / index lookup in a format string')
                elif spec and '{' in spec:
                    raise self._unsupported('nested field in a format specification')
                elif spec:
                    _check_format_spec(spec)
        elif base is str and func.attr == 'join' and args:
            items = list(args[0])
            total = sum(len(item) for item in items if isinstance(item, str))
            if total + len(receiver) * max(len(items) - 1, 0) > _MAX_LENGTH:
                raise SizeLimitError('result too large (max {} items)'.format(_MAX_LENGTH))
            args = [items] + args[1:]
        elif base is str and func.attr == 'replace' and len(args) >= 2:
            old, new = args[0], args[1]
            if isinstance(old, str) and isinstance(new, str) and len(new) > len(old):
                count = receiver.count(old) if old else len(receiver) + 1
                if len(receiver) + count * (len(new) - len(old)) > _MAX_LENGTH:
                    raise SizeLimitError('result too large (max {} items)'.format(_MAX_LENGTH))

        return _check_size(getattr(base, func.attr)(receiver, * args, ** kwargs))

    ##############################
    #       Comprehensions       #
    ##############################

    def _comprehension(self, generators, produce):
        scope = {}
        self.scopes.append(scope)
        try:
            self._generate(generators, 0, scope, produce)
        finally:
            self.scopes.pop()

    def _generate(self, generators, i, scope, produce):
        if i == len(generators): return produce()

        generator = generators[i]
        if generator.is_async: raise self._unsupported("'async for'")
        self._check_target(generator.target, unpacking = True, local = True)
        for item in self._eval(generator.iter):
            self._step()
            self._assign(generator.target, item, scope)
            if all(self._eval(condition) for condition in generator.ifs):
                self._generate(generators, i + 1, scope, produce)

    def _eval_ListComp(self, node):
        result = []
        self._comprehension(node.generators, lambda: result.append(self._eval(node.elt)))
        return result

    def _eval_SetComp(self, node):
        result = set()
        self._comprehension(node.generators, lambda: result.add(self._eval(node.elt)))
        return result

    def _eval_DictComp(self, node):
        result = {}
        def produce():
            key = self._eval(node.key)
            result[key] = self._eval(node.value)
        self._comprehension(node.generators, produce)
        return result

    def _eval_GeneratorExp(self, node):
        # eager (no live generator frame is ever exposed to the program)
        result = []
        self._comprehension(node.generators, lambda: result.append(self._eval(node.elt)))
        return iter(result)
