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
    The budget and the size guards of a run.

    Budget : every evaluated node (and every loop iteration) is a step (`_Evaluator._step`) ; past
    `max_steps`, the current statement fails with a `StepLimitError` and the remaining ones are
    marked with the same error, not executed. Best-effort size guards (`range`, `*`, `**`, `<<`,
    format widths, `str.join` / `str.replace`, results of the operators and builtins) bound the
    obvious memory blow-ups — they are not a hard memory limit.
"""

import re
import ast

from .errors import SizeLimitError

# the largest `range` (number of elements)
_MAX_RANGE  = 10_000
# the longest result (str / bytes / container) of an operator, a method or a builtin
_MAX_LENGTH = 1_000_000
# the largest integer (in bits) produced by an operator
_MAX_INT_BITS   = 100_000
# the largest number (width / precision) in a format specification
_MAX_FORMAT_NUMBER  = 10_000

def _check_size(value):
    if isinstance(value, (str, bytes, list, tuple, dict, set, frozenset)) and len(value) > _MAX_LENGTH:
        raise SizeLimitError('result too large ({} items, max {})'.format(len(value), _MAX_LENGTH))
    elif isinstance(value, int) and value.bit_length() > _MAX_INT_BITS:
        raise SizeLimitError('integer too large (more than {} bits)'.format(_MAX_INT_BITS))
    return value

def _check_operands(op, left, right):
    """ Raises if the binary operator `op` would build a too large sequence / integer (before computing it) """
    if isinstance(op, ast.Mult):
        for sequence, times in ((left, right), (right, left)):
            if isinstance(sequence, (str, bytes, list, tuple)) and isinstance(times, int):
                if len(sequence) * max(times, 0) > _MAX_LENGTH:
                    raise SizeLimitError('result too large (max {} items)'.format(_MAX_LENGTH))
        if isinstance(left, int) and isinstance(right, int):
            if left.bit_length() + right.bit_length() > _MAX_INT_BITS:
                raise SizeLimitError('integer too large (more than {} bits)'.format(_MAX_INT_BITS))
    elif isinstance(op, ast.Pow) and isinstance(left, int) and isinstance(right, int):
        if right > 0 and abs(left) > 1 and right * left.bit_length() > _MAX_INT_BITS:
            raise SizeLimitError('integer too large (more than {} bits)'.format(_MAX_INT_BITS))
    elif isinstance(op, ast.LShift) and isinstance(left, int) and isinstance(right, int):
        if left and right > 0 and left.bit_length() + right > _MAX_INT_BITS:
            raise SizeLimitError('integer too large (more than {} bits)'.format(_MAX_INT_BITS))

def _check_format_spec(spec):
    if any(int(number) > _MAX_FORMAT_NUMBER for number in re.findall(r'\d+', spec)):
        raise SizeLimitError('format specification {!r} too large (max {})'.format(spec, _MAX_FORMAT_NUMBER))

def _bounded_range(* args):
    values = range(* args)
    try:
        length = len(values)
    except OverflowError:
        length = _MAX_RANGE + 1
    if length > _MAX_RANGE:
        raise SizeLimitError('range() too large ({} elements, max {})'.format(length, _MAX_RANGE))
    return values

def _number_sum(iterable, /, start = 0):
    # `sum` of numbers only : summing lists / strings is quadratic
    if not isinstance(start, (int, float, complex)):
        raise TypeError('sum() can only add numbers')
    return sum(iterable, start)
