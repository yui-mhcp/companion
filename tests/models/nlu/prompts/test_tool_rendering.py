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

""" The rendering of the tool-calling loop by `PromptFormatter` : the tools (native schemas /
python section), the expansion of the tool items of an assistant message, the history of the
previous turns (`preserve_tool_calls`) and the continuation of a partial answer. The real
Qwen3.8 template is checked against `transformers` in `test_qwen_tools_template.py`. """

import pytest

from models.nlu.tools import Tool
from models.nlu.prompts import PromptFormatter
from models.nlu.prompts.prompt_formatter import (
    add_tools, continue_final_message, expand_tool_content, flatten_message_content
)

from .._helpers import TOOLS_TEMPLATE, lossless_tokenizer


def add(a : int, b : int = 1):
    """ Adds `a` and `b` """
    return a + b

TOOLS   = [Tool(add)]

NATIVE_ANSWER   = [
    {'type' : 'reasoning', 'text' : 'I should add.'},
    {'type' : 'text', 'text' : 'Adding.'},
    {'type' : 'tool_call', 'mode' : 'native', 'name' : 'add', 'arguments' : {'a' : 1}, 'text' : '<tool_call>...'},
    {'type' : 'tool_call', 'mode' : 'native', 'name' : 'add', 'arguments' : {'a' : 2}, 'text' : '<tool_call>...'},
    {'type' : 'tool_result', 'mode' : 'native', 'name' : 'add', 'text' : '2'},
    {'type' : 'tool_result', 'mode' : 'native', 'name' : 'add', 'text' : '3'},
    {'type' : 'reasoning', 'text' : 'Done.'},
    {'type' : 'text', 'text' : '2 and 3.'}
]
PYTHON_ANSWER   = [
    {'type' : 'text', 'text' : 'Adding.\n'},
    {'type' : 'tool_call', 'mode' : 'python', 'code' : 'add(1)', 'text' : '```python\nadd(1)\n```'},
    {'type' : 'tool_result', 'mode' : 'python', 'text' : '2'},
    {'type' : 'text', 'text' : 'Two.'}
]

def _calls(* arguments):
    return [{'type' : 'function', 'function' : {'name' : 'add', 'arguments' : args}} for args in arguments]


# --- expand_tool_content -----------------------------------------------------------

def test_expand_native_calls_into_the_messages_of_the_template():
    messages = expand_tool_content({'role' : 'assistant', 'content' : NATIVE_ANSWER, 'time' : 1.})
    assert messages == [
        {'role' : 'assistant', 'time' : 1., 'content' : 'Adding.', 'tool_calls' : _calls({'a' : 1}, {'a' : 2}),
         'reasoning_content' : 'I should add.'},
        {'role' : 'tool', 'content' : '2', 'name' : 'add'},
        {'role' : 'tool', 'content' : '3', 'name' : 'add'},
        {'role' : 'assistant', 'time' : 1., 'content' : '2 and 3.', 'reasoning_content' : 'Done.'}
    ]

def test_expand_without_reasoning():
    messages = expand_tool_content({'role' : 'assistant', 'content' : NATIVE_ANSWER}, keep_reasoning = False)
    assert all('reasoning_content' not in message for message in messages)

def test_expand_python_calls_inline():
    assert expand_tool_content({'role' : 'assistant', 'content' : PYTHON_ANSWER}) == [{
        'role' : 'assistant', 'content' : 'Adding.\n```python\nadd(1)\n```\n```output\n2\n```\nTwo.'
    }]

def test_expand_drops_an_empty_trailing_assistant_message():
    messages = expand_tool_content({'role' : 'assistant', 'content' : NATIVE_ANSWER[:6]})
    assert [message['role'] for message in messages] == ['assistant', 'tool', 'tool']


# --- flatten_message_content -------------------------------------------------------

def _history(answer):
    return [
        {'role' : 'user', 'content' : 'q1'},
        {'role' : 'assistant', 'content' : answer},
        {'role' : 'user', 'content' : 'q2'}
    ]

@pytest.mark.parametrize('answer, text', [(NATIVE_ANSWER, 'Adding.\n2 and 3.'), (PYTHON_ANSWER, 'Adding.\n\nTwo.')])
def test_flatten_drops_the_previous_tool_calls_by_default(answer, text):
    messages = flatten_message_content(_history(answer))
    assert messages[1] == {'role' : 'assistant', 'content' : text}

def test_flatten_preserve_tool_calls():
    messages = flatten_message_content(_history(NATIVE_ANSWER), preserve_tool_calls = True)
    assert [message['role'] for message in messages] == ['user', 'assistant', 'tool', 'tool', 'assistant', 'user']
    # the previous reasoning still follows `preserve_reasoning`
    assert all('reasoning_content' not in message for message in messages)

    messages = flatten_message_content(_history(NATIVE_ANSWER), preserve_tool_calls = True, preserve_reasoning = True)
    assert messages[1]['reasoning_content'] == 'I should add.'

def test_flatten_expands_the_tool_calls_of_the_current_turn():
    messages = flatten_message_content(_history(NATIVE_ANSWER)[:2])
    assert [message['role'] for message in messages] == ['user', 'assistant', 'tool', 'tool', 'assistant']


# --- tools and partial answers in `get_prompt` --------------------------------------

@pytest.fixture
def formatter():
    return PromptFormatter(lossless_tokenizer())

def _messages():
    return [{'role' : 'user', 'content' : 'question'}]

def test_add_tools():
    kwargs = {'lang' : 'en'}
    add_tools(kwargs, {}, TOOLS, 'native')
    assert kwargs['tools'] == [TOOLS[0].to_json('en')]

    kwargs = {}
    add_tools(kwargs, {'python_tools' : '...'}, TOOLS, 'python')
    assert kwargs['python_tools'] == TOOLS

    kwargs = {}
    add_tools(kwargs, {}, TOOLS, 'python')
    assert kwargs['python_tools'] == '```python\n' + TOOLS[0].to_signature() + '\n```'

    with pytest.raises(ValueError):
        add_tools({}, {}, TOOLS, 'json')

def test_native_tools_and_partial_answer(formatter):
    prompt, _ = formatter.get_prompt(_messages(), tools = TOOLS, tool_mode = 'native', partial_answer = NATIVE_ANSWER[:6])
    assert prompt.startswith('<tools>{"type": "function", "function": {"name": "add", "description": "Adds `a` and `b`"')
    assert prompt.endswith(
        '<user>question</user><assistant><think>I should add.</think>Adding.'
        '<tool_call>add{"a": 1}</tool_call><tool_call>add{"a": 2}</tool_call></assistant>'
        '<tool>2</tool><tool>3</tool><assistant>'
    )

def test_python_partial_answer_continues_the_message(formatter):
    first, _  = formatter.get_prompt(_messages(), tools = TOOLS, tool_mode = 'python')
    second, _ = formatter.get_prompt(
        _messages(), tools = TOOLS, tool_mode = 'python', partial_answer = PYTHON_ANSWER[:3]
    )
    assert first.endswith('<user>question</user><assistant>')
    assert second == first + 'Adding.\n```python\nadd(1)\n```\n```output\n2\n```\n'
    assert '<tools>' not in first and 'def add(a: int, b: int = 1):' in first

def test_the_last_message_format_applies_to_the_query(formatter):
    prompt, _ = formatter.get_prompt(
        _messages(), last_message_format = '[{{ text }}]', tools = TOOLS, tool_mode = 'python',
        partial_answer = PYTHON_ANSWER[:3]
    )
    assert '<user>[question]</user>' in prompt and '[Adding' not in prompt

def test_continue_final_message():
    assert continue_final_message('<a>x\ny</a>', 'x\ny\n') == '<a>x\ny\n'
    assert continue_final_message('<a>  x </a><b>x</b>', ' x ') == '<a>  x </a><b>x '
    with pytest.raises(ValueError):
        continue_final_message('<a>x</a>', 'y')


# --- resumptions -------------------------------------------------------------------

def test_a_resumption_merges_into_the_answer_it_continues():
    from models.nlu.prompts.prompt_formatter import merge_resumptions

    call    = {'type' : 'tool_call', 'mode' : 'native', 'id' : 'c', 'name' : 'workshop', 'arguments' : {}}
    result  = {'type' : 'tool_result', 'mode' : 'native', 'id' : 'c', 'text' : 'done', 'visible' : True}
    messages = [
        {'role' : 'user', 'content' : 'learn', 'id' : 'u'},
        {'role' : 'assistant', 'content' : [{'type' : 'text', 'text' : 'Sure.'}, call], 'id' : 'a'},
        {'role' : 'assistant', 'content' : [result, {'type' : 'text', 'text' : 'Learned.'}], 'id' : 'b', 'resumes' : ['a']},
        {'role' : 'assistant', 'content' : 'unrelated', 'id' : 'x', 'resumes' : ['zzz']}
    ]
    merged = merge_resumptions(messages)
    assert [m['id'] for m in merged] == ['u', 'a', 'x']
    assert [item['type'] for item in merged[1]['content']] == ['text', 'tool_call', 'tool_result', 'text']
    assert messages[1]['content'][-1] is call and len(messages[1]['content']) == 2
