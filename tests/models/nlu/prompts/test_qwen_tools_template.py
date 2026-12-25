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

""" The tool-calling loop on the **real** Qwen3.8 chat template (`nvidia/Qwen3.8-27B-NVFP4`,
tokenizer only : no weight is loaded) — slow, skipped when the checkpoint / `transformers` is
unavailable :

  - native mode : our rendering (`Tool.to_json`, `tojson`, expansion of the tool items) is
    **byte-identical** to `transformers.apply_chat_template(tools = ...)`, accents and lists
    included ;
  - python mode : the continuation of a pass only **extends** the prompt of the previous one
    (the KV cache of the previous passes is reused), with and without reasoning ;
  - the native call / response delimiters are single tokens.
"""

import typing

import pytest

from models.nlu.tools import Tool
from models.nlu.prompts import PromptFormatter

_QWEN   = 'nvidia/Qwen3.8-27B-NVFP4'


@pytest.fixture(scope = 'module')
def qwen():
    """ `(PromptFormatter, transformers tokenizer)` over the real Qwen3.8 template, or skip """
    transformers = pytest.importorskip('transformers')

    from utils.text import Tokenizer
    try:
        tokenizer   = Tokenizer.from_transformers_pretrained(_QWEN)
        reference   = transformers.AutoTokenizer.from_pretrained(_QWEN)
    except Exception as e:
        pytest.skip('could not load {} : {}'.format(_QWEN, e))

    return PromptFormatter(tokenizer), reference


def read(name : str, *, sections : typing.List[str] = None):
    """ Lit la fiche `name` (état actuel, date de mise à jour) """
    return name

TOOLS   = [Tool(read, parameters = {'name' : 'le nom de la fiche (ex. « léa »)'})]

SYSTEM  = 'Tu es Totoro.'
ANSWER  = [
    {'type' : 'reasoning', 'text' : 'Je dois lire la fiche de Nausicaä.'},
    {'type' : 'text', 'text' : 'Je regarde.'},
    {'type' : 'tool_call', 'mode' : 'native', 'name' : 'read', 'arguments' : {'name' : 'léa', 'sections' : ['travail', 'ville']}, 'text' : ''},
    {'type' : 'tool_call', 'mode' : 'native', 'name' : 'read', 'arguments' : {'name' : 'haku'}, 'text' : ''},
    {'type' : 'tool_result', 'mode' : 'native', 'name' : 'read', 'text' : '- Pharmacienne à <Lisbonne> & co'},
    {'type' : 'tool_result', 'mode' : 'native', 'name' : 'read', 'text' : '- Kiné'}
]

def _reference_messages():
    return [
        {'role' : 'system', 'content' : SYSTEM},
        {'role' : 'user', 'content' : 'Que devient Nausicaä ?'},
        {'role' : 'assistant', 'content' : 'Je regarde.', 'reasoning_content' : 'Je dois lire la fiche de Nausicaä.', 'tool_calls' : [
            {'type' : 'function', 'function' : {'name' : 'read', 'arguments' : {'name' : 'léa', 'sections' : ['travail', 'ville']}}},
            {'type' : 'function', 'function' : {'name' : 'read', 'arguments' : {'name' : 'haku'}}}
        ]},
        {'role' : 'tool', 'content' : '- Pharmacienne à <Lisbonne> & co', 'name' : 'read'},
        {'role' : 'tool', 'content' : '- Kiné', 'name' : 'read'}
    ]


@pytest.mark.slow
@pytest.mark.parametrize('enable_thinking', [False, True])
def test_native_rendering_matches_transformers(qwen, enable_thinking):
    formatter, reference = qwen

    prompt, _ = formatter.get_prompt(
        [{'role' : 'user', 'content' : 'Que devient Nausicaä ?'}], system = SYSTEM, lang = 'fr',
        tools = TOOLS, tool_mode = 'native', partial_answer = ANSWER, enable_thinking = enable_thinking
    )
    expected = reference.apply_chat_template(
        _reference_messages(), tools = [tool.to_json('fr') for tool in TOOLS], add_generation_prompt = True,
        tokenize = False, enable_thinking = enable_thinking
    )
    assert prompt == expected
    assert '"description": "Lit la fiche `name` (état actuel, date de mise à jour)"' in prompt
    assert '<parameter=sections>\n["travail", "ville"]\n</parameter>' in prompt

@pytest.mark.slow
def test_native_first_pass_matches_transformers(qwen):
    formatter, reference = qwen

    prompt, _ = formatter.get_prompt(
        [{'role' : 'user', 'content' : 'Que devient Nausicaä ?'}], system = SYSTEM, lang = 'fr',
        tools = TOOLS, tool_mode = 'native', enable_thinking = False
    )
    expected = reference.apply_chat_template(
        _reference_messages()[:2], tools = [tool.to_json('fr') for tool in TOOLS], add_generation_prompt = True,
        tokenize = False, enable_thinking = False
    )
    assert prompt == expected

@pytest.mark.slow
@pytest.mark.parametrize('reasoning', [False, True])
def test_python_continuation_extends_the_previous_prompt(qwen, reasoning):
    formatter, _ = qwen

    kwargs = dict(system = SYSTEM, lang = 'fr', tools = TOOLS, tool_mode = 'python', enable_thinking = reasoning)
    messages = [{'role' : 'user', 'content' : 'Que devient Nausicaä ?'}]
    answer   = [
        {'type' : 'text', 'text' : 'Je regarde.\n'},
        {'type' : 'tool_call', 'mode' : 'python', 'code' : 'read("léa")', 'text' : '```python\nread("léa")\n```'},
        {'type' : 'tool_result', 'mode' : 'python', 'text' : '- Pharmacienne'}
    ]
    if reasoning: answer.insert(0, {'type' : 'reasoning', 'text' : 'Lire la fiche.'})

    first, _  = formatter.get_prompt(list(messages), ** kwargs)
    second, _ = formatter.get_prompt(list(messages), partial_answer = answer, ** kwargs)

    generated = ('Lire la fiche.\n</think>\n\n' if reasoning else '') + (
        'Je regarde.\n```python\nread("léa")\n```\n```output\n- Pharmacienne\n```\n'
    )
    assert first.endswith('<|im_start|>assistant\n<think>\n' + ('' if reasoning else '\n</think>\n\n'))
    assert second == first + generated

@pytest.mark.slow
def test_native_delimiters_are_single_tokens(qwen):
    formatter, _ = qwen
    tokenizer = formatter.tokenizer
    for token in ('<tool_call>', '</tool_call>', '<tool_response>', '<think>', '</think>'):
        assert isinstance(tokenizer[token], int), token


@pytest.mark.slow
def test_consecutive_user_messages_of_a_room(qwen):
    """ The messages heard in a room are consecutive user messages : rendered as is by the template, each one opening
        with its author (`message_format`, `is_group`) """
    from models.nlu.prompts.templates.fr import prompts_default

    formatter, reference = qwen
    room = [
        {'role' : 'user', 'content' : 'Salut Totoro', 'user' : 'Nausicaä'},
        {'role' : 'assistant', 'content' : 'Coucou !'},
        {'role' : 'user', 'content' : 'Tu as vu le match ?', 'user' : 'Haku'},
        {'role' : 'user', 'content' : 'Totoro, et toi ?', 'user' : 'Nausicaä'}
    ]
    prompt, _ = formatter.get_prompt(
        [dict(m) for m in room], system = SYSTEM, lang = 'fr', enable_thinking = False, is_group = True,
        message_format = prompts_default['message_format']
    )
    expected = reference.apply_chat_template(
        [{'role' : 'system', 'content' : SYSTEM}] + [
            {'role' : m['role'], 'content' : (m['user'] + ' : ' if m.get('user') else '') + m['content']} for m in room
        ], add_generation_prompt = True, tokenize = False, enable_thinking = False
    )
    assert prompt == expected
