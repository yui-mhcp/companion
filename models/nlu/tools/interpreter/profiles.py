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
    The white-lists of the profiles (cumulative : `calls` ⊂ `expressions` ⊂ `control`, see the
    package docstring) : the evaluated node types (`_PROFILE_NODES`, any other one is an
    `UnsupportedSyntax`), the operators, the methods of the builtin types (`_METHODS`), the never
    readable attributes and the pure builtins (`_BUILTINS`).
"""

import ast
import operator

from .guards import _bounded_range, _number_sum

CALLS       = 'calls'
EXPRESSIONS = 'expressions'
CONTROL     = 'control'
PROFILES    = (CALLS, EXPRESSIONS, CONTROL)

_CALLS_NODES    = frozenset({
    ast.Expr, ast.Assign,
    ast.Call, ast.Name, ast.Constant, ast.UnaryOp, ast.List, ast.Tuple, ast.Dict
})
_EXPRESSIONS_NODES  = _CALLS_NODES | {
    ast.BinOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Subscript, ast.Slice,
    ast.JoinedStr, ast.FormattedValue, ast.Attribute, ast.Set
}
_CONTROL_NODES  = _EXPRESSIONS_NODES | {
    ast.If, ast.For, ast.AugAssign, ast.Pass, ast.Break, ast.Continue,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp
}
# the node types evaluated by each profile, any other one is an `UnsupportedSyntax`
_PROFILE_NODES  = {
    CALLS       : _CALLS_NODES,
    EXPRESSIONS : _EXPRESSIONS_NODES,
    CONTROL     : _CONTROL_NODES
}

_UNARY_OPERATORS    = {
    CALLS       : {ast.UAdd : operator.pos, ast.USub : operator.neg},
    EXPRESSIONS : {
        ast.UAdd : operator.pos, ast.USub : operator.neg, ast.Not : operator.not_, ast.Invert : operator.invert
    }
}
_UNARY_OPERATORS[CONTROL]   = _UNARY_OPERATORS[EXPRESSIONS]

_BINARY_OPERATORS   = {
    ast.Add     : operator.add,
    ast.Sub     : operator.sub,
    ast.Mult    : operator.mul,
    ast.Div     : operator.truediv,
    ast.FloorDiv    : operator.floordiv,
    ast.Mod     : operator.mod,
    ast.Pow     : operator.pow,
    ast.BitAnd  : operator.and_,
    ast.BitOr   : operator.or_,
    ast.BitXor  : operator.xor,
    ast.LShift  : operator.lshift,
    ast.RShift  : operator.rshift
}
_COMPARE_OPERATORS  = {
    ast.Eq      : operator.eq,
    ast.NotEq   : operator.ne,
    ast.Lt      : operator.lt,
    ast.LtE     : operator.le,
    ast.Gt      : operator.gt,
    ast.GtE     : operator.ge,
    ast.Is      : operator.is_,
    ast.IsNot   : operator.is_not,
    ast.In      : lambda a, b: a in b,
    ast.NotIn   : lambda a, b: a not in b
}

# the methods callable on the builtin types (profile `expressions`), all without side effect
_METHODS    = {
    str     : frozenset({
        'lower', 'upper', 'title', 'capitalize', 'casefold', 'strip', 'lstrip', 'rstrip',
        'split', 'rsplit', 'splitlines', 'join', 'replace', 'startswith', 'endswith', 'format',
        'find', 'rfind', 'index', 'rindex', 'count', 'partition', 'rpartition',
        'removeprefix', 'removesuffix', 'isdigit', 'isnumeric', 'isalpha', 'isalnum',
        'isspace', 'islower', 'isupper'
    }),
    list    : frozenset({'index', 'count'}),
    tuple   : frozenset({'index', 'count'}),
    dict    : frozenset({'get', 'keys', 'values', 'items'})
}
# never readable, even without a leading `_` : the introspection of frames / code objects
_FORBIDDEN_ATTRIBUTES   = frozenset({
    'gi_frame', 'gi_code', 'gi_yieldfrom', 'cr_frame', 'cr_code', 'cr_await', 'ag_frame',
    'ag_code', 'ag_await', 'f_globals', 'f_locals', 'f_builtins', 'f_back', 'f_code',
    'tb_frame', 'tb_next', 'co_code', 'func_globals', 'mro', 'format_map'
})

# the pure builtins callable in the profiles `expressions` / `control` (+ `print` in `control`)
_BUILTINS   = {
    'len'   : len,
    'str'   : str,
    'int'   : int,
    'float' : float,
    'bool'  : bool,
    'min'   : min,
    'max'   : max,
    'sum'   : _number_sum,
    'abs'   : abs,
    'round' : round,
    'sorted'    : sorted,
    'range'     : _bounded_range,
    'enumerate' : enumerate,
    'zip'   : zip,
    'list'  : list,
    'dict'  : dict,
    'tuple' : tuple,
    'set'   : set,
    'any'   : any,
    'all'   : all
}
