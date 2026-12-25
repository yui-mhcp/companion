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

""" The tool calls of the tool-calling loop (`models.nlu.tools.tool_calls`) : python blocks
(detection, stop condition, split, execution and rendered output) and native calls (split,
XML / JSON parsing with type conversion, execution with errors). """

import typing

import pytest

from utils.translation import get_translation
from models.nlu.tools import Tool, Toolkit
from models.nlu.tools import tool_calls
from models.nlu.tools.tool_calls import (
    NATIVE, PYTHON, TOOL_CALL, TOOL_RESULT, ToolCall, ToolRound,
    execute_round, execute_tool_calls, find_code_block, format_program_output,
    format_python_result, parse_tool_calls, python_stop_condition, round_results, split_native_text,
    split_python_text, truncate
)


def add(a : int, b : int = 1):
    """ Adds `a` and `b` """
    return a + b

def read(name : str, *, tags : typing.List[str] = None):
    """ Reads the card `name` """
    return {'name' : name, 'tags' : tags}

def fail():
    raise RuntimeError('boom')

TOOLS = {tool.name : tool for tool in (Tool(add), Tool(read), Tool(fail))}


# --- python blocks -----------------------------------------------------------------

@pytest.mark.parametrize('text, code', [
    ('```python\nx = 1\n```', 'x = 1'),
    ('Let me see.\n```python\nx = 1\ny = 2\n```\nafter', 'x = 1\ny = 2'),
    ('```py\nx\n```', 'x'),
    ('```python\n```', ''),
    ('```python  \nx\n  ```', 'x')
])
def test_find_code_block(text, code):
    start, end, found = find_code_block(text)
    assert found == code and text[start : end].startswith('```') and text[: end].endswith('```')

@pytest.mark.parametrize('text', [
    'no code', '```python\nx = 1\n', '```json\n{}\n```', '```\nx = 1\n```', 'inline ```python x```'
])
def test_find_code_block_requires_a_closed_python_block(text):
    assert find_code_block(text) is None

def test_python_stop_condition_with_a_forced_opening():
    assert not python_stop_condition()('x = 1\n```')
    assert python_stop_condition('```python\n')('x = 1\n```')
    assert not python_stop_condition('```python\n')('x = 1\n')

def test_split_python_text_drops_what_follows_the_block():
    before, call = split_python_text('I check.\n```python\nx = add(1)\n```\n```output\nfake\n```')
    assert before == 'I check.\n'
    assert call == {'type' : TOOL_CALL, 'mode' : PYTHON, 'code' : 'x = add(1)', 'text' : '```python\nx = add(1)\n```'}

    assert split_python_text('just text') == ('just text', None)

def _toolkit(profile = 'control', ** kwargs):
    return Toolkit(list(TOOLS.values()), bindings = {'T1' : 't1'}, profile = profile, ** kwargs)

def _run(code, profile = 'control', variables = None, lang = 'en'):
    """ `(tool_round, variables, output)` of the python round `code` """
    toolkit    = _toolkit(profile)
    tool_round = ToolRound(index = 0, mode = PYTHON, code = code)
    variables  = execute_round(tool_round, toolkit, list(toolkit.leaves()), variables = variables, lang = lang)
    return tool_round, variables, round_results(tool_round, lang = lang)[0]['text']

def test_execute_round_renders_like_a_console():
    tool_round, variables, output = _run('x = add(2, 3)\nprint("x =", x)\nx * 10\nadd(1)\n"text"\nnone = None\nnone')
    assert variables['x'] == 5 and tool_round.program.variables is variables
    assert output == 'x = 5\n50\n2\ntext' and tool_round.output == output

def test_execute_round_keeps_the_variables_of_the_session():
    _, variables, _ = _run('x = add(2, 3)')
    _, _, output    = _run('x + 1', variables = variables)
    assert output == '6'

def test_execute_round_drops_the_variables_shadowing_a_read_only_name():
    _, variables, output = _run('T1', variables = {'T1' : 'stale', 'y' : 1})
    assert output == 't1' and variables == {'y' : 1}

def test_execute_round_uses_the_protocol_of_the_toolkit():
    _, _, output = _run('[x for x in range(2)]', profile = 'calls')
    assert 'UnsupportedSyntax' in output

def test_execute_round_reports_the_errors_of_the_statements():
    _, _, output = _run('y = add(1)\nunknown(2)\nadd(\n  "a", 2, 3\n)\nfail()', profile = 'calls')
    assert output == (
        "Line 2 : unknown(2)\n  -> NameError: name 'unknown' is not defined\n"
        "Line 3 : add( ...\n  -> TypeError: add() too many positional arguments\n"
        "Line 6 : fail()\n  -> RuntimeError: boom"
    )

def test_execute_round_without_output():
    assert _run('x = 1')[2] == get_translation(tool_calls._NO_OUTPUT, 'en')
    assert _run('x = 1', lang = 'fr')[2] == get_translation(tool_calls._NO_OUTPUT, 'fr')

def test_execute_round_of_native_calls():
    toolkit    = _toolkit()
    tool_round = ToolRound(index = 0, mode = NATIVE, calls = [ToolCall(name = 'add', arguments = {'a' : 2})])
    assert execute_round(tool_round, toolkit, list(toolkit.leaves()), variables = {'x' : 1}) == {'x' : 1}
    assert round_results(tool_round, escape = str.upper) == [{
        'type' : TOOL_RESULT, 'mode' : NATIVE, 'id' : tool_round.calls[0].id, 'name' : 'add', 'text' : '3'
    }]

def test_round_results_end_with_the_notice():
    toolkit    = _toolkit()
    tool_round = ToolRound(index = 0, mode = NATIVE, calls = [
        ToolCall(name = 'add', arguments = {'a' : 2}), ToolCall(name = 'add', arguments = {'a' : 3})
    ])
    execute_round(tool_round, toolkit, list(toolkit.leaves()))
    notice  = tool_calls.LAST_ROUND_NOTICE
    results = round_results(tool_round, lang = 'fr', notice = notice)
    # the notice closes the last result only, in the language of the turn
    assert results[0]['text'] == '3' and results[1]['text'] == '4\n\n' + get_translation(notice, 'fr')
    assert round_results(tool_round, notice = 'Stop.')[-1]['text'].endswith('\n\nStop.')
    assert [item['text'] for item in round_results(tool_round)] == ['3', '4']

    python_round = ToolRound(index = 0, mode = PYTHON, code = '', output = 'out')
    assert round_results(python_round, notice = 'Stop.')[0]['text'] == 'out\n\nStop.'

def test_round_results_keep_the_output_set_by_the_toolkit():
    tool_round = ToolRound(index = 0, mode = PYTHON, code = '', output = 'custom')
    assert round_results(tool_round, escape = str.upper) == [{
        'type' : TOOL_RESULT, 'mode' : PYTHON, 'id' : tool_round.id, 'text' : 'CUSTOM'
    }]

def test_format_program_output_is_truncated():
    tool_round, _, _ = _run('"a" * 50')
    output = format_program_output(tool_round.program, max_length = 10)
    assert output == 'a' * 10 + '\n' + get_translation(tool_calls._TRUNCATED.format(n = 40), 'en')

def test_format_python_result():
    assert format_python_result({'text' : '5'}) == '\n```output\n5\n```\n'

def test_truncate():
    assert truncate('abc', None) == 'abc' and truncate('abc', 3) == 'abc'
    assert truncate('abcd', 2, lang = 'fr') == 'ab\n' + get_translation(tool_calls._TRUNCATED.format(n = 2), 'fr')


# --- native calls ------------------------------------------------------------------

XML_CALL = '<tool_call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n3\n</parameter>\n</function>\n</tool_call>'

def test_split_native_text():
    text = 'Let me add.\n\n' + XML_CALL + '\n' + XML_CALL + '\ntrailing'
    before, calls = split_native_text(text)
    assert before == 'Let me add.\n\n' and calls == [XML_CALL, XML_CALL]

    assert split_native_text('no call') == ('no call', [])
    # a hallucinated tool response is never part of the pass
    assert split_native_text('a <tool_response> b', stop_token = '<tool_response>') == ('a ', [])

def test_parse_xml_calls_converts_the_arguments_to_their_annotated_types():
    calls = parse_tool_calls(XML_CALL + (
        '<tool_call>\n<function=read>\n<parameter=name>\n42\n</parameter>\n'
        '<parameter=tags>\n["a", "b"]\n</parameter>\n</function>\n</tool_call>'
    ), TOOLS)
    assert [(call.name, call.arguments) for call in calls] == [
        ('add', {'a' : 2, 'b' : 3}),
        # a `str` parameter stays a string, even when it looks like a number
        ('read', {'name' : '42', 'tags' : ['a', 'b']})
    ]
    assert calls[0].raw == XML_CALL and calls[0].error is None

def test_parse_xml_call_keeps_multiline_values():
    calls = parse_tool_calls('<tool_call>\n<function=read>\n<parameter=name>\nline 1\nline 2\n</parameter>\n</function>\n</tool_call>', TOOLS)
    assert calls[0].arguments == {'name' : 'line 1\nline 2'}

def test_parse_json_calls():
    calls = parse_tool_calls('<tool_call>\n{"name": "add", "arguments": {"a": 1}}\n</tool_call>', TOOLS)
    assert (calls[0].name, calls[0].arguments) == ('add', {'a' : 1})

def test_parse_an_invalid_call():
    calls = parse_tool_calls('<tool_call>\n{"name": "add", "arguments": \n</tool_call>', TOOLS)
    assert calls[0].name is None and calls[0].error.startswith('JSONDecodeError')

def test_parse_an_unclosed_call():
    calls = parse_tool_calls('<tool_call>\n<function=add>\n<parameter=a>\n2\n', TOOLS)
    assert (calls[0].name, calls[0].arguments) == ('add', {'a' : 2})

def test_execute_tool_calls():
    calls = execute_tool_calls([
        ToolCall(name = 'add', arguments = {'a' : 2, 'b' : 3}),
        ToolCall(name = 'read', arguments = {'name' : 'léa'}),
        ToolCall(name = 'add', arguments = {'c' : 2}),
        ToolCall(name = 'missing'),
        ToolCall(name = 'fail'),
        ToolCall(raw = '...', error = 'JSONDecodeError: bad')
    ], TOOLS)

    assert [call.output for call in calls] == [
        '5',
        '{"name": "léa", "tags": null}',
        "Error: TypeError: missing a required argument: 'a'",
        "Error: NameError: unknown tool 'missing'",
        'Error: RuntimeError: boom',
        'Error: JSONDecodeError: bad'
    ]
    assert calls[0].result == 5

def test_a_call_by_an_alias_runs_the_tool_under_its_name():
    alias  = Tool(add, aliases = ('plus', 'read'))
    tools  = tool_calls.tools_index([Tool(read), alias])
    # an alias never shadows the name of another tool
    assert tools['plus'] is alias and tools['read'].name == 'read'

    calls = parse_tool_calls('<tool_call>\n<function=plus>\n<parameter=a>\n2\n</parameter>\n</function>\n</tool_call>', tools)
    assert (calls[0].name, calls[0].alias, calls[0].arguments) == ('add', 'plus', {'a' : 2})

    calls = execute_tool_calls(calls + [ToolCall(name = 'plus', arguments = {'a' : 1}), ToolCall(name = 'add', arguments = {'a' : 1})], tools)
    assert [(call.name, call.alias, call.output) for call in calls] == [('add', 'plus', '3'), ('add', 'plus', '2'), ('add', None, '2')]
    assert calls[0].to_record()['alias'] == 'plus' and 'alias' not in calls[2].to_record()

def test_execute_round_resolves_the_aliases():
    toolkit    = Toolkit([Tool(add, aliases = ('plus', ))])
    tool_round = ToolRound(index = 0, mode = NATIVE, calls = [ToolCall(name = 'plus', arguments = {'a' : 2})])
    execute_round(tool_round, toolkit, list(toolkit.leaves()))
    assert (tool_round.calls[0].name, tool_round.calls[0].output) == ('add', '3')
    assert round_results(tool_round)[0]['name'] == 'add'

def test_tool_round_records():
    python_round, _, output = _run('add(1)\nmissing()')
    assert python_round.errors == [('missing()', "NameError: name 'missing' is not defined")]
    record = python_round.to_record()
    assert record['code'] == 'add(1)\nmissing()' and record['output'] == output and 'program' in record

    calls = execute_tool_calls([ToolCall(name = 'add', arguments = {'a' : 1}), ToolCall(name = 'fail')], TOOLS)
    native_round = ToolRound(index = 1, mode = NATIVE, calls = calls)
    assert native_round.errors == [('', 'RuntimeError: boom')]
    assert native_round.to_record() == {'index' : 1, 'mode' : NATIVE, 'calls' : [
        {'id' : calls[0].id, 'name' : 'add', 'arguments' : {'a' : 1}, 'error' : None, 'output' : '2'},
        {
            'id' : calls[1].id, 'name' : 'fail', 'arguments' : {}, 'error' : 'RuntimeError: boom',
            'output' : 'Error: RuntimeError: boom'
        }
    ]}
