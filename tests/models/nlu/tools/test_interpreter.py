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

""" The strict AST interpreter : binding of the tool arguments, names / bindings / read-only names,
error capture and continuation, the white-list of each profile (`calls` / `expressions` /
`control`), the step budget, the syntax-error recovery, `extract_program` and the record. """

import json

import pytest

from models.nlu.tools import (
    PROFILES, Interpreter, Program, StatementResult, Tool, extract_program
)
from models.nlu.tools.logs import log


##############################
#     Write-path tools       #
##############################

def entity(name, type = None, aliases = []):
    if not name: raise ValueError('empty entity name')
    return {'entity' : name, 'type' : type}

def state(subject, relation, object, statement, *, evidence, since = None, volatility = 'stable'):
    return {'subject' : subject, 'relation' : relation, 'object' : object, 'statement' : statement, 'since' : since}

def supersedes(old, new, *, reason = None):
    return ('supersedes', old, new['statement'])

BINDINGS    = {'user' : 'U', 'totoro' : 'T', 'E1' : 'e1', 'F1' : 'f1', 'T3' : 't3'}

def _interpreter(profile = 'calls', ** kwargs):
    kwargs.setdefault('bindings', BINDINGS)
    return Interpreter([entity, state, supersedes], profile = profile, ** kwargs)

def _run(code, profile = 'calls', ** kwargs):
    return _interpreter(profile, ** kwargs).run(code)

def _errors(program):
    return [statement.error for statement in program.statements]

def _error(code, profile = 'calls', ** kwargs):
    """ The error of a single-statement program """
    program = _run(code, profile, ** kwargs)
    assert len(program.statements) == 1, program.statements
    return program.statements[0].error

def _value(code, profile = 'expressions', ** kwargs):
    """ The value of the last statement (which must succeed) """
    program = _run(code, profile, ** kwargs)
    assert not program.errors, program.errors
    return program.statements[-1].value


# --- binding -----------------------------------------------------------------------

def test_calls_bind_positional_and_keyword_arguments():
    program = _run('F2 = state(user, "lives_in", E1, "Anna habite à Bruxelles", since = "2026-09-01", evidence = [T3])')

    statement = program.statements[0]
    assert statement == StatementResult(
        index = 0, source = program.code, lineno = 1, target = 'F2', value = statement.value, error = None
    )
    assert statement.value == {
        'subject' : 'U', 'relation' : 'lives_in', 'object' : 'e1',
        'statement' : 'Anna habite à Bruxelles', 'since' : '2026-09-01'
    }
    assert program.variables == {'F2' : statement.value}
    assert program.errors == [] and program.stdout == ''

def test_missing_argument():
    assert _error('state(user, "lives_in", E1, "x")') == (
        "TypeError: state() missing a required keyword-only argument: 'evidence'"
    )
    assert _error('entity()') == "TypeError: entity() missing a required argument: 'name'"

def test_unknown_keyword_and_too_many_arguments():
    assert _error('entity("Bruxelles", color = "red")') == (
        "TypeError: entity() got an unexpected keyword argument 'color'"
    )
    assert _error('entity("a", "b", [], 4)') == 'TypeError: entity() too many positional arguments'

def test_tool_signature_excludes_injected_parameters():
    def ask(question, *, model, ** _):
        return model(question)

    tool = Tool(ask, description = '')
    interpreter = Interpreter([tool])
    # `model` is not part of the exposed signature : passing it is an unknown argument
    assert interpreter.run('ask("q", model = 1)').errors[0].error == (
        "TypeError: ask() got an unexpected keyword argument 'model'"
    )
    # the caller injects it
    interpreter = Interpreter({'ask' : lambda question: question.upper()})
    assert interpreter.run('ask("q")').statements[0].value == 'Q'

def test_tools_as_dict_and_tool_instances():
    interpreter = Interpreter({'double' : lambda x: 2 * x, 'state' : Tool(state, description = '')})

    program = interpreter.run('a = double(2)\nb = state(1, 2, 3, 4, evidence = [])')
    assert not program.errors
    assert program.variables['a'] == 4 and program.variables['b']['statement'] == 4

def test_invalid_interpreter_configuration_raises():
    with pytest.raises(ValueError, match = 'profile'):
        Interpreter([state], profile = 'everything')
    with pytest.raises(ValueError, match = 'Duplicated'):
        Interpreter([state, Tool(state, description = '')])
    assert PROFILES == ('calls', 'expressions', 'control')


# --- names, variables and bindings -------------------------------------------------

def test_nested_calls_and_variables_referencing_earlier_results():
    program = _run('\n'.join([
        'E2 = entity("Bruxelles", "city")',
        'F2 = state(user, "lives_in", E2, "Anna habite à Bruxelles", evidence = [T3])',
        'supersedes(F1, state(user, "lived_in", E2, "Anna habitait à Bruxelles", evidence = [T3]))',
        'F3 = F2'
    ]))

    assert not program.errors
    assert program.variables['F2']['object'] == {'entity' : 'Bruxelles', 'type' : 'city'}
    assert program.statements[2].value == ('supersedes', 'f1', 'Anna habitait à Bruxelles')
    assert program.statements[2].target is None
    assert program.variables['F3'] is program.variables['F2']
    # only the names assigned by the program, in assignment order
    assert list(program.variables) == ['E2', 'F2', 'F3']

def test_name_error():
    program = _run('F2 = state(user, "r", E9, "s", evidence = [T3])\nentity(F2)')

    assert _errors(program) == ["NameError: name 'E9' is not defined", "NameError: name 'F2' is not defined"]
    assert program.variables == {}

def test_failed_assignment_unbinds_its_target():
    program = _run('E2 = entity("a")\nE2 = entity("")\nentity(E2)')

    assert _errors(program) == [None, 'ValueError: empty entity name', "NameError: name 'E2' is not defined"]
    assert 'E2' not in program.variables

def test_reassigning_a_program_variable_is_allowed():
    program = _run('E2 = entity("a")\nE2 = entity("b")')
    assert not program.errors and program.variables['E2']['entity'] == 'b'

def test_tool_used_as_a_value():
    assert _error('x = state') == "TypeError: function 'state' can only be called"
    assert _error('entity(entity)') == "TypeError: function 'entity' can only be called"

def test_variables_and_bindings_are_not_callable():
    assert _error('user()') == "TypeError: 'user' is not a function"
    assert _error('unknown(1)') == "NameError: name 'unknown' is not defined"

def test_bindings_are_readable():
    program = _run('x = user', bindings = {'user' : 'anna'})
    assert program.variables == {'x' : 'anna'}


# --- read-only names ---------------------------------------------------------------

def test_readonly_binding():
    program = _run('F1 = entity("x")\nuser = 1\nentity(F1)')

    assert _errors(program) == ["ReadOnlyError: cannot assign 'F1'", "ReadOnlyError: cannot assign 'user'", None]
    # the read-only check runs before the value : the tool is not called for a lost assignment
    calls = []
    Interpreter({'f' : lambda: calls.append(1)}, bindings = {'F1' : 1}).run('F1 = f()')
    assert calls == []

def test_readonly_tool_name():
    program = _run('state = 1\nentity = entity("x")')
    assert _errors(program) == ["ReadOnlyError: cannot assign 'state'", "ReadOnlyError: cannot assign 'entity'"]

def test_explicit_readonly():
    program = _run('F1 = entity("x")\nuser = 2', readonly = ['user'])

    assert _errors(program) == [None, "ReadOnlyError: cannot assign 'user'"]
    assert program.variables['F1'] == {'entity' : 'x', 'type' : None}

def test_readonly_in_for_target():
    assert _error('for F1 in [1]: pass', 'control') == "ReadOnlyError: cannot assign 'F1'"


# --- errors of the tools -----------------------------------------------------------

def test_tool_error_is_captured_and_the_program_continues():
    program = _run('E2 = entity("")\nE3 = entity("b")\nstate(user, "r", E3, "s", evidence = [])')

    assert _errors(program) == ['ValueError: empty entity name', None, None]
    assert list(program.variables) == ['E3']
    assert [statement.index for statement in program.errors] == [0]

def test_error_without_message():
    def fail():
        raise RuntimeError()

    assert Interpreter([fail]).run('fail()').statements[0].error == 'RuntimeError'


# --- profile `calls` : rejected constructs -----------------------------------------

@pytest.mark.parametrize('code, error', [
    ('for x in [1]:\n    entity(x)',   "UnsupportedSyntax: 'For' is not allowed (profile 'calls')"),
    ('while True:\n    pass',          "UnsupportedSyntax: 'While' is not allowed (profile 'calls')"),
    ('import os',                       "UnsupportedSyntax: 'Import' is not allowed (profile 'calls')"),
    ('from os import path',             "UnsupportedSyntax: 'ImportFrom' is not allowed (profile 'calls')"),
    ('().__class__',                    "UnsupportedSyntax: 'Attribute' is not allowed (profile 'calls')"),
    ('().__class__.__base__.__subclasses__()', "UnsupportedSyntax: 'Attribute' is not allowed (profile 'calls')"),
    ('f = lambda: 1',                   "UnsupportedSyntax: 'Lambda' is not allowed (profile 'calls')"),
    ('def f():\n    return 1',          "UnsupportedSyntax: 'FunctionDef' is not allowed (profile 'calls')"),
    ('entity(*["a"])',                  "UnsupportedSyntax: '*' unpacking is not allowed (profile 'calls')"),
    ('entity(**{"name" : "a"})',        "UnsupportedSyntax: '**' unpacking is not allowed (profile 'calls')"),
    ('x = [1][0]',                      "UnsupportedSyntax: 'Subscript' is not allowed (profile 'calls')"),
    ('x = f"{user}"',                   "UnsupportedSyntax: 'JoinedStr' is not allowed (profile 'calls')"),
    ('x = 1 + 1',                       "UnsupportedSyntax: 'BinOp' is not allowed (profile 'calls')"),
    ('x = len([1])',                    "NameError: name 'len' is not defined"),
    ('print(1)',                        "NameError: name 'print' is not defined"),
    ('x = y = 1',                       "UnsupportedSyntax: chained assignment is not allowed (profile 'calls')"),
    ('a, b = 1, 2',                     "UnsupportedSyntax: assignment to a 'Tuple' is not allowed (profile 'calls')"),
    ('x += 1',                          "UnsupportedSyntax: 'AugAssign' is not allowed (profile 'calls')"),
    ('x: int = 1',                      "UnsupportedSyntax: 'AnnAssign' is not allowed (profile 'calls')"),
    ('with open("f") as f:\n    pass',  "UnsupportedSyntax: 'With' is not allowed (profile 'calls')"),
    ('try:\n    pass\nexcept:\n    pass', "UnsupportedSyntax: 'Try' is not allowed (profile 'calls')"),
    ('global x',                        "UnsupportedSyntax: 'Global' is not allowed (profile 'calls')"),
    ('del E1',                          "UnsupportedSyntax: 'Delete' is not allowed (profile 'calls')"),
    ('x = not True',                    "UnsupportedSyntax: 'Not' is not allowed (profile 'calls')"),
    ('x = -"a"',                        "TypeError: bad operand type for unary -: 'str'"),
    ('x = [i for i in [1]]',            "UnsupportedSyntax: 'ListComp' is not allowed (profile 'calls')"),
    ('entity("a")()',                   "UnsupportedSyntax: calling a 'Call' is not allowed (profile 'calls')"),
    ('pass',                            "UnsupportedSyntax: 'Pass' is not allowed (profile 'calls')"),
    ('exec("1")',                       "NameError: name 'exec' is not defined"),
    ('__import__("os")',                "NameError: name '__import__' is not defined")
])
def test_calls_rejects(code, error):
    assert _error(code) == error

def test_calls_accepts_its_constructs():
    program = _run('\n'.join([
        'x = entity("a", None, ["b", "c"])',
        'y = {"k" : (1, -2.5, +3), "l" : [True, None]}',
        'entity("d")'
    ]))

    assert not program.errors
    assert program.variables['y'] == {'k' : (1, -2.5, 3), 'l' : [True, None]}
    assert program.statements[2].value == {'entity' : 'd', 'type' : None}

def test_rejected_statement_does_not_stop_the_program():
    program = _run('for x in [1]:\n    entity(x)\nE2 = entity("ok")')

    assert _errors(program) == ["UnsupportedSyntax: 'For' is not allowed (profile 'calls')", None]
    assert [statement.index for statement in program.statements] == [0, 1]
    assert program.statements[1].lineno == 3


# --- profile `expressions` ---------------------------------------------------------

@pytest.mark.parametrize('code, expected', [
    ('x = 1 + 2 * 3 - 4 / 2',         5.),
    ('x = 7 // 2 + 7 % 2 + 2 ** 3',   12),
    ('x = not (1 < 2 <= 2) or 3',     3),
    ('x = 0 and 1',                   0),
    ('x = "a" in ["a"] and 1 is not None', True),
    ('x = "yes" if user == "U" else "no"',  'yes'),
    ('x = [1, 2, 3][1:]',             [2, 3]),
    ('x = {"a" : 1}["a"]',            1),
    ('x = "abc"[-1]',                 'c'),
    ('x = f"{user}-{1 + 1:03d}-{E1!r}"',  "U-002-'e1'"),
    ('x = " A b ".strip().lower().split()', ['a', 'b']),
    ('x = ", ".join(["a", "b"])',     'a, b'),
    ('x = "{} {}".format(1, "b")',    '1 b'),
    ('x = {"a" : 1}.get("b", 2)',     2),
    ('x = list({"a" : 1}.items())',   [('a', 1)]),
    ('x = [3, 1, 2].index(2)',        2),
    ('x = sorted([3, 1, 2])',         [1, 2, 3]),
    ('x = len("abc") + sum([1, 2]) + max(1, 5) + abs(-1) + round(2.4)', 3 + 3 + 5 + 1 + 2),
    ('x = list(range(3))',            [0, 1, 2]),
    ('x = list(zip([1], ["a"]))',     [(1, 'a')]),
    ('x = list(enumerate("ab"))',     [(0, 'a'), (1, 'b')]),
    ('x = any([0, 1]) and all([1])',  True),
    ('x = int("3") + float("1.5")',   4.5),
    ('x = {1, 2} | {3}',              {1, 2, 3}),
    ('x = entity("a").get("entity").upper()', 'A')
])
def test_expressions_accepts(code, expected):
    assert _value(code) == expected

def test_expressions_attribute_read():
    class Fact:
        def __init__(self):
            self.statement  = 'Anna habite à Bruxelles'
            self._secret    = 1

    interpreter = Interpreter([], bindings = {'fact' : Fact()}, profile = 'expressions')
    program = interpreter.run('x = fact.statement\ny = fact._secret')
    assert program.variables == {'x' : 'Anna habite à Bruxelles'}
    assert program.statements[1].error == (
        "UnsupportedSyntax: attribute '_secret' is not allowed (profile 'expressions')"
    )

@pytest.mark.parametrize('code, error', [
    ('x = ().__class__',              "UnsupportedSyntax: attribute '__class__' is not allowed (profile 'expressions')"),
    ('x = "".__class__.__mro__',      "UnsupportedSyntax: attribute '__mro__' is not allowed (profile 'expressions')"),
    ('x = ().__class__.__base__.__subclasses__()', "UnsupportedSyntax: attribute '__subclasses__' is not allowed (profile 'expressions')"),
    ('x = "{0.__class__}".format(1)', "UnsupportedSyntax: attribute / index lookup in a format string is not allowed (profile 'expressions')"),
    ('import os',                     "UnsupportedSyntax: 'Import' is not allowed (profile 'expressions')"),
    ('x = [1].append(2)',             "UnsupportedSyntax: method 'list.append' is not allowed (profile 'expressions')"),
    ('x = {"a" : 1}.pop("a")',        "UnsupportedSyntax: method 'dict.pop' is not allowed (profile 'expressions')"),
    ('x = "%s" % 1',                  "UnsupportedSyntax: '%' formatting is not allowed (profile 'expressions')"),
    ('x = [1] @ [2]',                 "UnsupportedSyntax: 'MatMult' is not allowed (profile 'expressions')"),
    ('x = sorted([2, 1], key = len)', "TypeError: function 'len' can only be called"),
    ('x = getattr(1, "real")',        "NameError: name 'getattr' is not defined"),
    ('x = range(10 ** 6)',            'SizeLimitError: range() too large (1000000 elements, max 10000)'),
    ('x = 10 ** 10 ** 10',            'SizeLimitError: integer too large (more than 100000 bits)'),
    ('x = "a" * 10 ** 9',             'SizeLimitError: result too large (max 1000000 items)'),
    ('x = f"{1:1000000000}"',         "SizeLimitError: format specification '1000000000' too large (max 10000)"),
    ('x = sum([[1]], [])',            'TypeError: sum() can only add numbers'),
    ('x = [i for i in [1]]',          "UnsupportedSyntax: 'ListComp' is not allowed (profile 'expressions')"),
    ('print(1)',                      "NameError: name 'print' is not defined")
])
def test_expressions_rejects(code, error):
    assert _error(code, 'expressions') == error


# --- profile `control` -------------------------------------------------------------

def test_control_if_for_and_print():
    program = _run('\n'.join([
        'total = 0',
        'for i, name in enumerate(["a", "b", "c"]):',
        '    if name == "b":',
        '        continue',
        '    elif name == "z":',
        '        pass',
        '    else:',
        '        total += i',
        '    print(i, name, sep = "-")',
        'print("total", total)'
    ]), 'control')

    assert not program.errors
    assert len(program.statements) == 3
    assert program.variables == {'total' : 2, 'i' : 2, 'name' : 'c'}
    assert program.stdout == '0-a\n2-c\ntotal 2\n'

def test_control_break_and_for_else():
    program = _run('\n'.join([
        'found = None',
        'for x in [1, 2, 3]:',
        '    if x == 2:',
        '        found = x',
        '        break',
        'else:',
        '    found = -1',
        'break'
    ]), 'control')

    assert program.variables['found'] == 2 and program.variables['x'] == 2
    assert _errors(program) == [None, None, "SyntaxError: 'break' outside loop"]

def test_control_comprehensions():
    program = _run('\n'.join([
        'a = [x * 2 for x in range(4) if x % 2]',
        'b = {k : v for k, v in [("a", 1), ("b", 2)]}',
        'c = {x for x in "aab"}',
        'd = sum(x for x in range(4))',
        'e = [(i, j) for i in range(2) for j in range(i)]',
        'f = any(user == u for u in ["U"])'
    ]), 'control')

    assert not program.errors
    assert program.variables == {
        'a' : [2, 6], 'b' : {'a' : 1, 'b' : 2}, 'c' : {'a', 'b'}, 'd' : 6, 'e' : [(1, 0)], 'f' : True
    }

def test_control_comprehension_variables_are_local():
    program = _run('x = [user for user in [1, 2]]\ny = user', 'control')

    assert not program.errors
    assert program.variables == {'x' : [1, 2], 'y' : 'U'}

def test_control_unpacking_errors():
    assert _error('a, b = [1]', 'control') == 'ValueError: not enough values to unpack (expected 2, got 1)'
    assert _error('a, b = [1, 2, 3]', 'control') == 'ValueError: too many values to unpack (expected 2)'
    assert _value('a, b = "xy"', 'control') == 'xy'

def test_control_calls_tools_in_loops():
    program = _run('\n'.join([
        'facts = []',
        'for name in ["a", "", "c"]:',
        '    state(user, "knows", entity(name), "s", evidence = [T3])'
    ]), 'control')
    # the error stops the statement, not the program
    assert _errors(program) == [None, 'ValueError: empty entity name']

@pytest.mark.parametrize('code, error', [
    ('while True:\n    pass',          "UnsupportedSyntax: 'While' is not allowed (profile 'control')"),
    ('def f():\n    pass',             "UnsupportedSyntax: 'FunctionDef' is not allowed (profile 'control')"),
    ('f = lambda: 1',                   "UnsupportedSyntax: 'Lambda' is not allowed (profile 'control')"),
    ('import math',                     "UnsupportedSyntax: 'Import' is not allowed (profile 'control')"),
    ('with x:\n    pass',               "UnsupportedSyntax: 'With' is not allowed (profile 'control')"),
    ('try:\n    pass\nfinally:\n    pass', "UnsupportedSyntax: 'Try' is not allowed (profile 'control')"),
    ('global x',                        "UnsupportedSyntax: 'Global' is not allowed (profile 'control')"),
    ('del E1',                          "UnsupportedSyntax: 'Delete' is not allowed (profile 'control')"),
    ('E1.name = 1',                     "UnsupportedSyntax: assignment to a 'Attribute' is not allowed (profile 'control')"),
    ('x = [1]\nx[0] = 2',               None),
    ('x = (y for y in [1]).gi_frame',   "UnsupportedSyntax: attribute 'gi_frame' is not allowed (profile 'control')"),
    ('x = [].__class__',                "UnsupportedSyntax: attribute '__class__' is not allowed (profile 'control')"),
    ('print(1, file = None)',           "TypeError: print() got an unexpected keyword argument 'file'"),
    ('async def f():\n    pass',        "UnsupportedSyntax: 'AsyncFunctionDef' is not allowed (profile 'control')"),
    ('class A:\n    pass',              "UnsupportedSyntax: 'ClassDef' is not allowed (profile 'control')"),
    ('x = [y := 1]',                    "UnsupportedSyntax: 'NamedExpr' is not allowed (profile 'control')")
])
def test_control_rejects(code, error):
    program = _run(code, 'control')
    if error is None:
        # subscript assignment
        assert _errors(program) == [
            None, "UnsupportedSyntax: assignment to a 'Subscript' is not allowed (profile 'control')"
        ]
    else:
        assert _errors(program) == [error]


# --- step budget -------------------------------------------------------------------

def test_step_limit_marks_the_remaining_statements():
    program = _run('x = entity("a")\nfor i in range(10000):\n    y = i\nz = entity("b")\nw = 1', 'control', max_steps = 500)

    errors = _errors(program)
    assert errors[0] is None
    assert errors[1] == 'StepLimitError: more than 500 evaluation steps'
    assert errors[2:] == [errors[1]] * 2
    # not executed : `z` and `w` unbound, the loop stopped midway
    assert 'z' not in program.variables and 'w' not in program.variables
    assert program.variables['x'] == {'entity' : 'a', 'type' : None} and program.variables['i'] < 10000
    assert program.statements[2].target == 'z'

def test_step_limit_in_calls_and_comprehensions():
    program = _run('\n'.join(['entity("{}")'.format(i) for i in range(10)]), max_steps = 12)
    assert [error is None for error in _errors(program)] == [True] * 4 + [False] * 6

    error = _error('x = [i for i in range(10000)]', 'control', max_steps = 1000)
    assert error == 'StepLimitError: more than 1000 evaluation steps'

def test_step_budget_is_per_run():
    interpreter = _interpreter('control', max_steps = 100)
    for _ in range(3):
        assert not interpreter.run('for i in range(20):\n    pass').errors


# --- syntax-error recovery ---------------------------------------------------------

def test_recovery_keeps_the_valid_statements():
    code = '\n'.join([
        '# the facts of the segment',
        'E2 = entity("Bruxelles")',
        'F2 = state(user, "lives_in", E2, "Anna habite à Bruxelles", evidence = [T3]',
        '',
        'F3 = state(user, "likes", E2,',
        '           "Anna aime Bruxelles",',
        '           evidence = [T3])',
        'F4 = state(user, "x", E2, "unterminated, evidence = [T3])',
        'supersedes(F1, F3)  # a comment',
    ])
    program = _run(code)

    assert [statement.index for statement in program.statements] == [0, 1, 2, 3, 4]
    assert [statement.lineno for statement in program.statements] == [2, 3, 5, 8, 9]
    assert [statement.target for statement in program.statements] == ['E2', None, 'F3', None, None]
    assert _errors(program) == [
        None, "SyntaxError: '(' was never closed", None, 'SyntaxError: unterminated string literal', None
    ]
    assert program.statements[1].source.startswith('F2 = state(')
    assert program.statements[2].source == (
        'F3 = state(user, "likes", E2,\n           "Anna aime Bruxelles",\n           evidence = [T3])'
    )
    assert program.statements[4].value == ('supersedes', 'f1', 'Anna aime Bruxelles')
    assert list(program.variables) == ['E2', 'F3']

def test_recovery_of_a_broken_line_among_valid_ones():
    program = _run('E2 = entity("a")\nE3 = entity("b"))\nE4 = entity("c")')

    assert _errors(program) == [None, "SyntaxError: unmatched ')'", None]
    assert [statement.lineno for statement in program.statements] == [1, 2, 3]
    assert list(program.variables) == ['E2', 'E4']

def test_recovery_of_a_trailing_unclosed_call():
    program = _run('E2 = entity("a")\nE3 = entity("b",\n    "city"')

    assert _errors(program) == [None, "SyntaxError: '(' was never closed"]
    assert program.statements[1].source == 'E3 = entity("b",\n    "city"'

def test_recovery_repairs_the_inner_quotes():
    code = '\n'.join([
        'E2 = entity("Bruxelles")',
        'F2 = state(user, "says", E2, "N\'aime pas "entendre" la "musique". Fin", evidence = [T3])',
        "F3 = state(user, 'likes', E2, 'Aime l'idée', evidence = [T3])",
        'F4 = state(user, "x", E2, "unterminated, evidence = [T3])',
    ])
    program = _run(code)

    assert _errors(program) == [None, None, None, 'SyntaxError: unterminated string literal']
    assert program.variables['F2']['statement'] == 'N\'aime pas "entendre" la "musique". Fin'
    assert program.variables['F3']['statement'] == "Aime l'idée"
    # the source of a repaired statement is the repaired one, its line that of the program
    assert program.statements[1].source == 'F2 = state(user, "says", E2, "N\'aime pas \\"entendre\\" la \\"musique\\". Fin", evidence = [T3])'
    assert [statement.lineno for statement in program.statements] == [1, 2, 3, 4]

def test_repair_quotes_leaves_valid_strings_untouched():
    from models.nlu.tools.interpreter.parsing import repair_quotes

    for code in (
        'f("a", \'b\', x = "c")  # "comment"', 'f("""il dit "oui" """)', 'f("a \\" b")', 'f(["a", "b"], ("c"))'
    ):
        assert repair_quotes(code) == code
    assert repair_quotes('f("Dit "oui".")') == 'f("Dit \\"oui\\".")'

def test_the_incomplete_tail_of_a_cut_program():
    from models.nlu.tools.interpreter import split_incomplete_tail

    assert split_incomplete_tail('E2 = entity("a")\n# b\nE3 = entity("b",\n    "ci') == ('E2 = entity("a")\n# b', 'E3 = entity("b",\n    "ci')
    # a complete program, or a broken statement that is not the last one : kept as is
    assert split_incomplete_tail('E2 = entity("a")') == ('E2 = entity("a")', None)
    assert split_incomplete_tail('E2 = entity("a"))\nE3 = entity("b")') == ('E2 = entity("a"))\nE3 = entity("b")', None)
    # cut in its first statement : nothing left
    assert split_incomplete_tail('# T1 : x\nE2 = entity("a') == ('# T1 : x', 'E2 = entity("a')
    assert split_incomplete_tail('') == ('', None)

def test_recovery_with_stray_indentation_and_semicolons():
    program = _run('E2 = entity("a"); E3 = entity("b")\n   E4 = entity("c")\nE5 = entity(\n')

    assert [statement.index for statement in program.statements] == [0, 1, 2, 3]
    assert _errors(program) == [None, None, 'IndentationError: unexpected indent', "SyntaxError: '(' was never closed"]
    assert [statement.source for statement in program.statements[:2]] == ['E2 = entity("a")', 'E3 = entity("b")']

def test_recovery_keeps_blocks_together():
    code = 'n = 0\nfor x in [1, 2]:\n    n += x\n\n    # inside\n    print(n)\nprint(n +)\nprint("end")'
    program = _run(code, 'control')

    assert _errors(program) == [None, None, 'SyntaxError: invalid syntax', None]
    assert [statement.lineno for statement in program.statements] == [1, 2, 7, 8]
    assert program.stdout == '1\n3\nend\n'

def test_comments_and_blank_lines_are_ignored():
    program = _run('# first\n\nE2 = entity("a")  # inline\n    # indented comment\n\n# last\nE3 = entity("b")\n')

    assert not program.errors
    assert [(statement.index, statement.lineno) for statement in program.statements] == [(0, 3), (1, 7)]
    assert program.statements[0].source == 'E2 = entity("a")'

def test_empty_programs():
    for code in ('', '   \n', '# only a comment', None):
        program = _run(code)
        assert program.statements == [] and program.variables == {}


# --- extract_program ---------------------------------------------------------------

@pytest.mark.parametrize('text, expected', [
    ('Voici :\n```python\nE2 = entity("a")\n```\nFin', 'E2 = entity("a")'),
    ('```python\nE2 = entity("a")\nF2 = state(E2)\n', 'E2 = entity("a")\nF2 = state(E2)'),
    ('```\nx = 1\n```', 'x = 1'),
    ('```py\nx = 1\n```', 'x = 1'),
    ('  x = 1\n  y = 2  \n', 'x = 1\n  y = 2'),
    ('x = 1\ny = 2\n```', 'x = 1\ny = 2'),
    ('```json\n{"a" : 1}\n```\n```python\nx = 1\n```', 'x = 1'),
    ('```json\n{"a" : 1}\n```', ''),
    ('```python\n```', ''),
    ('', ''),
    (None, ''),
    ('- item :\n    ```python\n    x = 1\n    ```', 'x = 1')
])
def test_extract_program(text, expected):
    assert extract_program(text) == expected

def test_extract_program_takes_the_first_block():
    assert extract_program('```python\nx = 1\n```\n```python\ny = 2\n```') == 'x = 1'


# --- record and determinism --------------------------------------------------------

def test_to_record_is_json_serializable():
    program = _run('E2 = entity("a")\nF2 = state(user, "r", E2, "s", evidence = [T3])\nE3 = entity(\n')
    record = program.to_record()

    assert json.loads(json.dumps(record)) == record
    assert set(record) == {'code', 'statements', 'stdout'} and record['code'] == program.code
    assert set(record['statements'][0]) == {'index', 'source', 'lineno', 'target', 'error', 'output'}
    assert [statement['error'] is None for statement in record['statements']] == [True, True, False]

def test_runs_are_deterministic_and_independent():
    code = 'E2 = entity("a")\nx = E2\nE3 = entity("")\nfor i in range(3):\n    print(i)\nbroken(('
    interpreter = _interpreter('control')

    first, second = interpreter.run(code), interpreter.run(code)
    assert first.to_record() == second.to_record()
    assert first.variables == second.variables and first.stdout == second.stdout
    # no state leaks from a run to the next
    assert _errors(interpreter.run('y = x')) == ["NameError: name 'x' is not defined"]

def test_program_dataclass():
    program = Program(code = 'x')
    assert program.statements == [] and program.errors == [] and program.stdout == ''

def test_run_continues_a_session_of_programs():
    interpreter = _interpreter('control')
    first   = interpreter.run('x = 2\ny = x + 1')
    initial = dict(first.variables)
    second  = interpreter.run('print(x * y)\nz = y', variables = first.variables)

    assert _errors(second) == [None, None] and second.stdout == '6\n'
    assert second.variables == {'x' : 2, 'y' : 3, 'z' : 3}
    # the given variables are copied, never mutated
    assert first.variables == initial

def test_run_rejects_variables_shadowing_a_read_only_name():
    with pytest.raises(ValueError):
        _interpreter('control').run('x = 1', variables = {'T3' : 1})

def test_statements_record_what_they_printed():
    program = _interpreter('control').run('print("a")\nx = 1\nfor i in range(2):\n    print(i)')

    assert [statement.output for statement in program.statements] == ['a\n', '', '0\n1\n']
    assert program.stdout == 'a\n0\n1\n'


##############################
#     Implicit f-strings     #
##############################

def later(ref, unit = 'month'):
    """ A pure date function """
    return '{}+1{}'.format(ref, unit[0])

def _implicit(code, implicit = ('later', ), profile = 'expressions', ** kwargs):
    """ `(program, calls)` : the run of `code`, and the calls of the (impure) tool `note` """
    calls = []
    def note(text):
        calls.append(text)
        return text
    interpreter = Interpreter([later, note], bindings = BINDINGS, profile = profile, implicit_fstrings = implicit, ** kwargs)
    return interpreter.run(code), calls

def _implicit_value(code, ** kwargs):
    program, _ = _implicit('x = ' + code, ** kwargs)
    assert _errors(program) == [None], _errors(program)
    return program.variables['x']

def test_implicit_fstrings_evaluate_the_fields_of_a_plain_string():
    assert _implicit_value('"- Leaves in {later(T3)}."') == '- Leaves in t3+1m.'
    assert _implicit_value('"{T3} and {T3.upper()} in {later(T3, \'year\')}"') == 't3 and T3 in t3+1y'
    assert _implicit_value('"""- One.\n- Two in {later(T3)}."""') == '- One.\n- Two in t3+1m.'
    # in the arguments of a tool call
    program, calls = _implicit('note("since {later(T3)}")')
    assert _errors(program) == [None] and calls == ['since t3+1m']

@pytest.mark.parametrize('text', [
    '{name}', '{T3!r}', '{T3:>4}', '{}', '{ }', '{{T3}}', 'a {T3', '{1/0}', '{x := 1}', '{"a" + 1}'
])
def test_implicit_fields_fall_back_to_their_literal_text(text):
    assert _implicit_value(repr(text)) == text

def test_each_implicit_field_falls_back_alone():
    assert _implicit_value('"{later(T3)} and {missing}, {{x}} {T3}"') == 't3+1m and {missing}, {{x}} t3'

def test_implicit_fields_never_make_a_side_effect():
    program, calls = _implicit('x = "{note(\'a\')} {later(note(\'b\'))}"')
    assert program.variables['x'] == "{note('a')} {later(note('b'))}" and calls == []
    # `print` (profile `control`) neither
    program, _ = _implicit('x = "{print(1)}"', profile = 'control')
    assert program.variables['x'] == '{print(1)}' and program.stdout == ''
    # `True` : only the pure tools (none here), the names / builtins still evaluated
    assert _implicit_value('"{later(T3)} {T3} {len(T3)}"', implicit = True) == '{later(T3)} t3 2'

def test_explicit_fstrings_and_format_are_unchanged():
    # the literal parts of an explicit f-string are never formatted again
    assert _implicit_value('f"{{T3}} {T3}"') == '{T3} t3'
    assert _implicit_value('"{0}-{1}".format(T3, 2)') == 't3-2'
    program, _ = _implicit('x = f"{missing}"')
    assert _errors(program) == ["NameError: name 'missing' is not defined"]

def test_implicit_fields_respect_the_step_budget():
    program, _ = _implicit('x = "' + '{later(T3)}' * 20 + '"\ny = 1', max_steps = 20)
    assert [error.split(':')[0] for error in _errors(program)] == ['StepLimitError', 'StepLimitError']

def test_implicit_fstrings_configuration():
    # off by default : a plain string is a literal
    assert Interpreter([later], bindings = BINDINGS, profile = 'expressions').run('x = "{T3}"').variables['x'] == '{T3}'
    with pytest.raises(ValueError):
        Interpreter([later], profile = 'calls', implicit_fstrings = True)
    with pytest.raises(ValueError):
        Interpreter([later], profile = 'expressions', implicit_fstrings = ('later', 'unknown'))
    assert Interpreter([later], profile = 'expressions', implicit_fstrings = 'later').implicit_fstrings == {'later'}

def test_implicit_fstrings_true_allows_the_pure_tools():
    def pure_later(ref, unit = 'month'):
        return later(ref, unit)
    pure_later.pure = True

    calls = []
    def impure(text):
        calls.append(text)
        return text

    interpreter = Interpreter(
        [pure_later, impure], bindings = BINDINGS, profile = 'expressions', implicit_fstrings = True
    )
    assert interpreter.implicit_fstrings == {'pure_later'}

    program = interpreter.run('x = "{pure_later(T3)} {impure(T3)}"')
    assert _errors(program) == [None] and program.variables['x'] == "t3+1m {impure(T3)}" and calls == []


##############################
#           Logs             #
##############################

def logged(text):
    log('called ' + text)
    if not text: raise ValueError('empty text')
    log(text + ' done')
    return text

def test_logs_are_captured_per_statement():
    program = Interpreter([logged], profile = 'control').run(
        'a = logged("a")\nx = 1\nfor t in ["b", "c"]:\n    logged(t)'
    )
    assert _errors(program) == [None, None, None]
    assert [statement.logs for statement in program.statements] == [
        ['called a', 'a done'], [], ['called b', 'b done', 'called c', 'c done']
    ]
    # the logs are not part of the record
    assert 'logs' not in program.to_record()['statements'][0]
    # outside a run, a log is dropped
    assert logged('d') == 'd'

def test_logs_of_failed_and_skipped_statements():
    program = Interpreter([logged], profile = 'calls', max_steps = 9).run(
        'logged("a")\nlogged("")\nbroken((\n\nlogged("b")\nlogged("c")\nlogged("d")'
    )
    errors = [error and error.split(':')[0] for error in _errors(program)]
    assert errors == [None, 'ValueError', 'SyntaxError', None, 'StepLimitError', 'StepLimitError']
    # a failed statement keeps the logs made before its failure (its calls did happen)
    assert [statement.logs for statement in program.statements] == [
        ['called a', 'a done'], ['called '], [], ['called b', 'b done'], [], []
    ]
