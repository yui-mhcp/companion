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

""" The tool-calling loop of `BaseLLM.infer(tools = ...)`, end to end on the fake runtime (one
scripted reply per pass, the stop conditions not being applied : a reply may overshoot) :

  - python mode : the block is executed by the `Interpreter` (variables kept across rounds), its
    output continues the **same** assistant message, the overshoot is dropped ;
  - native mode : parallel calls, results rendered as `tool` messages, banned call opening once
    the rounds are spent ;
  - per-pass configuration : `answer_start` only once, stop condition of a pass starting (or
    not) in the reasoning block ;
  - streaming : one stream for the whole turn, the calls never streamed ;
  - abort between two passes, history of the previous turns, memories' tools, validation ;
  - the skills of a turn (`infer(skills = ...)`) : declared, or deferred when a memory presents them.
"""

import pytest

from utils.translation import get_translation

from models.nlu.base_llm import _DISPLAYED, DISPLAY_KEY
from models.nlu.conversations import Conversation
from models.nlu.memory import Memory, MemoryList
from models.nlu.request_controller import END_OF_STREAM, END_OF_REQUEST
from models.nlu.tools import Tool, Toolkit, Translation, View, show_view

from ._helpers import TOOLS_TEMPLATE, build_fake_tool_llm, lossless_tokenizer


def add(a : int, b : int = 1):
    """ Adds `a` and `b` """
    return a + b

def call_xml(name, ** arguments):
    parameters = ''.join('<parameter={}>\n{}\n</parameter>\n'.format(k, v) for k, v in arguments.items())
    return '<tool_call>\n<function={}>\n{}</function>\n</tool_call>'.format(name, parameters)


@pytest.fixture
def tllm(make_llm):
    # `make_llm` pulls the isolation fixtures (saving dir, registry, fake runtime)
    return build_fake_tool_llm()

def _infer(model, replies, text = 'question', ** kwargs):
    model.model.reply_text = replies
    model.model.calls.clear()
    kwargs.setdefault('conv', Conversation(id = 'c'))
    kwargs.setdefault('tools', [add])
    return model.infer(text, now = 1000., save = False, _add_prompts = False, ** kwargs)

def _prompts(model):
    """ The prompt of each pass, as received by the runtime """
    return [model.tokenizer.decode(list(call['inputs'][0])) for call in model.model.calls]


# ===================================================================================
#  python mode
# ===================================================================================

def test_python_round(tllm):
    out = _infer(tllm, [
        'Let me compute.\n```python\nx = add(2, 3)\nx * 10\n```\n```output\nhallucinated\n```',
        'The result is 50.'
    ], tool_mode = 'python')

    assert out['predicted'] == 'Let me compute.\n\nThe result is 50.'
    assert out['tool_mode'] == 'python'
    assert [(r['code'], r['output']) for r in out['tool_rounds']] == [('x = add(2, 3)\nx * 10', '50')]

    first, second = _prompts(tllm)
    # the second pass continues the same assistant message : its prompt extends the first one
    assert second == first + 'Let me compute.\n```python\nx = add(2, 3)\nx * 10\n```\n```output\n50\n```\n'
    assert 'def add(a: int, b: int = 1):' in first

    message = out['session'].messages[-1]
    assert message.text == out['predicted']
    assert [item['type'] for item in message.content] == ['text', 'tool_call', 'tool_result', 'text']
    assert message.metadata['n_passes'] == 2 and message.metadata['n_tool_rounds'] == 1
    assert out['session'].messages[0].metadata['tools'] == ['add']

def test_python_variables_are_kept_across_rounds(tllm):
    out = _infer(tllm, ['```python\ny = add(1, 1)\n```', '```python\ny + 1\n```', 'done'], tool_mode = 'python')

    assert [r['output'] for r in out['tool_rounds']] == ['(no output)', '3']
    assert out['predicted'] == 'done'

def test_python_last_pass_executes_nothing(tllm):
    out = _infer(tllm, ['```python\nadd(1)\n```', '```python\nadd(2)\n```'], tool_mode = 'python', max_tool_rounds = 1)

    assert len(out['tool_rounds']) == 1
    # the block of the last pass is part of the answer
    assert out['predicted'] == '```python\nadd(2)\n```'
    first, second = tllm.model.calls
    assert first['stop_condition']('```python\nadd(1)\n```') and second.get('stop_condition', None) is None

def test_a_pass_over_the_input_budget_ends_the_turn(tllm):
    """ The prompt of the pass after a round no longer fits in the model : the turn ends with the
        previous passes (their round executed and kept), the runtime never receives it """
    replies = ['Let me compute.\n```python\nadd(2, 3)\n```', 'The result is 5.']
    _infer(tllm, replies, tool_mode = 'python')
    first, second = [len(call['inputs'][0]) for call in tllm.model.calls]
    assert second > first

    tllm._max_input_length = first
    out = _infer(tllm, replies, tool_mode = 'python')
    assert len(tllm.model.calls) == 1 and out['budget_stopped']
    assert out['predicted'] == 'Let me compute.\n' and [r['code'] for r in out['tool_rounds']] == ['add(2, 3)']
    assert out['session'].messages[-1].metadata['budget_stopped']

    tllm._max_input_length = None
    assert not _infer(tllm, replies, tool_mode = 'python')['budget_stopped']

def test_a_pass_is_shortened_within_max_seq_len(tllm):
    """ The prompt of a pass leaves less room than `max_new_tokens` within the `max_seq_len` of the
        model, and its context has nothing left to drop : the pass is generated with the room left
        (the first one included), or the turn ends when the room is under `_MIN_PASS_TOKENS` — a turn
        that produced no answer at all is rolled back """
    replies = ['Let me compute.\n```python\nadd(2, 3)\n```', 'The result is 5.']
    _infer(tllm, replies, tool_mode = 'python', max_new_tokens = 64)
    first, second = [len(call['inputs'][0]) for call in tllm.model.calls]

    tllm.model.max_seq_len = second + 300
    out = _infer(tllm, replies, tool_mode = 'python', max_new_tokens = 2048)
    assert not out['budget_stopped'] and len(tllm.model.calls) == 2
    assert tllm.model.calls[0]['max_new_tokens'] == second + 300 - first and tllm.model.calls[1]['max_new_tokens'] == 300

    tllm.model.max_seq_len = second + 100
    out = _infer(tllm, replies, tool_mode = 'python', max_new_tokens = 64)
    # 64 new tokens fit : the pass keeps its own budget
    assert not out['budget_stopped'] and tllm.model.calls[1]['max_new_tokens'] == 64

    tllm.model.max_seq_len = first + 100
    out = _infer(tllm, replies, tool_mode = 'python', max_new_tokens = 2048)
    assert out['aborted'] and out['error'] == 'context_overflow' and not tllm.model.calls
    tllm.model.max_seq_len = None

def test_a_cut_block_is_a_round_only_for_a_toolkit_continuing_it(tllm):
    """ A pass ending inside a python block (cut by `max_new_tokens`) : by default the turn ends with
        it (the block stays in the text) ; a toolkit with `continue_truncated` gets it as a round
        (`truncated`, without its incomplete last statement), its output continuing the message """
    cut = 'Let me compute.\n```python\nx = add(2, 3)\ny = add(x, '
    out = _infer(tllm, [cut, 'never generated'], tool_mode = 'python')
    assert len(tllm.model.calls) == 1 and out['tool_rounds'] == [] and out['predicted'] == cut

    class Continuing(Toolkit):
        continue_truncated = True
        lead = '```python\n# continued\n'

        def finalize(self, tool_round):
            self.rounds = getattr(self, 'rounds', []) + [(tool_round.truncated, tool_round.dropped)]
            tool_round.output = 'cut' if tool_round.truncated else 'done'
            tool_round.stop   = not tool_round.truncated

    toolkit = Continuing([add])
    out = _infer(tllm, [cut, 'x * 10\n```'], tool_mode = 'python', tools = [toolkit])
    assert toolkit.rounds == [(True, 'y = add(x,'), (False, None)]
    assert [(r['code'], r.get('truncated', False)) for r in out['tool_rounds']] == [('x = add(2, 3)', True), ('# continued\nx * 10', False)]
    assert out['tool_rounds'][0]['dropped'] == 'y = add(x,'
    # the cut block is closed in the prompt of the next pass, then continued after the lead
    assert _prompts(tllm)[1].endswith('```python\nx = add(2, 3)\ny = add(x, \n```\n```output\ncut\n```\n```python\n# continued\n')

def test_python_answer_start_opens_the_block_once(tllm):
    out = _infer(
        tllm, ['x = add(1, 2)\nx\n```', 'ok'], tool_mode = 'python', answer_start = '```python\n'
    )

    assert out['tool_rounds'][0]['code'] == 'x = add(1, 2)\nx' and out['tool_rounds'][0]['output'] == '3'
    assert out['predicted'] == 'ok'
    first, second = tllm.model.calls
    # the condition sees the forced opening
    assert first['stop_condition']('x\n```') and not first['stop_condition']('x\n')
    # the forced opening ends the first prompt, and is not repeated by the continuation
    prompt_1, prompt_2 = _prompts(tllm)
    assert prompt_1.endswith('<assistant>```python\n')
    assert prompt_2 == prompt_1 + 'x = add(1, 2)\nx\n```\n```output\n3\n```\n'

def test_python_errors_are_shown_to_the_model(tllm):
    out = _infer(tllm, ['```python\nadd()\n```', 'sorry'], tool_mode = 'python')

    assert out['tool_rounds'][0]['output'] == "Line 1 : add()\n  -> TypeError: add() missing a required argument: 'a'"
    assert "-> TypeError" in _prompts(tllm)[1]

def test_python_bindings_and_profile(tllm):
    out = _infer(
        tllm, ['```python\nadd(T1)\n```', 'ok'], tool_mode = 'python',
        tools = [Toolkit([add], bindings = {'T1' : 41}, profile = 'calls')]
    )
    assert out['tool_rounds'][0]['output'] == '42'

class _DrivenLoop(Toolkit):
    """ A toolkit driving the loop : its `lead` starts the passes after a round, `finalize` gives
        their output and ends the turn after the second round, `bindings` is asked again """
    lead = '```python\n# review\n'

    def __init__(self):
        self.created, self.seen = [], []
        super().__init__([self.make])

    def make(self, name):
        """ Creates a name, bound for the next rounds """
        self.created.append(name)
        return name

    def bindings(self):
        return {name : name for name in self.created}

    def finalize(self, tool_round):
        self.seen.append(tool_round.index)
        tool_round.stop   = tool_round.index == 1
        tool_round.output = 'feedback {}'.format(tool_round.index)

def test_python_hooks_of_a_driven_loop(tllm):
    loop = _DrivenLoop()
    created, seen = loop.created, loop.seen
    out = _infer(
        tllm, ['make("A1")\n```', 'make(A1 + "b")\n```', 'never generated'], tool_mode = 'python',
        tools = [loop], answer_start = '```python\n', max_tool_rounds = 3
    )
    assert created == ['A1', 'A1b'] and seen == [0, 1] and len(tllm.model.calls) == 2
    # the output of the stopping round is recorded, never shown
    assert [r['output'] for r in out['tool_rounds']] == ['feedback 0', 'feedback 1']
    assert out['tool_rounds'][1]['code'] == '# review\nmake(A1 + "b")'
    assert out['predicted'] == ''

    first, second = _prompts(tllm)
    assert second == first + 'make("A1")\n```\n```output\nfeedback 0\n```\n```python\n# review\n'
    # the stop condition of the second pass sees its lead
    assert tllm.model.calls[1]['stop_condition']('x\n```')

def test_conflicting_hooks(tllm):
    """ two tools with different leads, or binding the same name to different values """
    with pytest.raises(ValueError):
        _infer(tllm, ['```python\nadd(1)\n```'], tool_mode = 'python', tools = [
            Toolkit([add], lead = 'a'), Toolkit([lambda: 1], name = 'other', lead = 'b')
        ])

def test_tools_receive_the_model(tllm):
    def whoami(*, model):
        """ The name of the model """
        return model.name

    out = _infer(tllm, ['```python\nwhoami()\n```', 'ok'], tool_mode = 'python', tools = [whoami])
    assert out['tool_rounds'][0]['output'] == tllm.name


# ===================================================================================
#  native mode
# ===================================================================================

def test_native_parallel_calls(tllm):
    out = _infer(tllm, [
        'Checking.\n\n' + call_xml('add', a = 2, b = 3) + '\n' + call_xml('add', a = 1),
        'Sums : 5 and 2.'
    ])

    assert out['tool_mode'] == 'native'
    assert out['predicted'] == 'Checking.\nSums : 5 and 2.'
    calls = out['tool_rounds'][0]['calls']
    assert [(c['name'], c['arguments'], c['output']) for c in calls] == [
        ('add', {'a' : 2, 'b' : 3}, '5'), ('add', {'a' : 1}, '2')
    ]

    first, second = _prompts(tllm)
    assert first.startswith('<tools>{"type": "function", "function": {"name": "add"')
    # the results are rendered by the template as `tool` messages, then a new assistant message
    assert second.endswith(
        '<assistant>Checking.<tool_call>add{"a": 2, "b": 3}</tool_call><tool_call>add{"a": 1}</tool_call>'
        '</assistant><tool>5</tool><tool>2</tool><assistant>'
    )

    message = out['session'].messages[-1]
    assert [item['type'] for item in message.content] == ['text', 'tool_call', 'tool_call', 'tool_result', 'tool_result', 'text']
    assert message.content[1]['arguments'] == {'a' : 2, 'b' : 3}

def test_native_stop_condition_and_hallucinated_response(tllm):
    out = _infer(tllm, [call_xml('add', a = 1) + '\n<tool_response>\n99\n</tool_response>', 'two'])

    assert tllm.model.calls[0]['stop_condition']('x <tool_response>')
    assert out['tool_rounds'][0]['calls'][0]['output'] == '2' and out['predicted'] == 'two'

def test_native_last_pass_bans_the_call_opening(tllm):
    out = _infer(tllm, [call_xml('add', a = 1), 'Again ' + call_xml('add', a = 2)], max_tool_rounds = 1)

    first, second = tllm.model.calls
    assert 'banned_tokens' not in first
    assert second['banned_tokens'] == [tllm.tokenizer['<tool_call>']]
    # a call generated anyway (the fake runtime ignores the ban) is dropped
    assert len(out['tool_rounds']) == 1 and out['predicted'] == 'Again '

def test_a_last_pass_of_dropped_calls_is_followed_by_an_answer(tllm):
    """ Without any text in the turn, one more pass (without call) answers — once only, whatever it generates """
    replies = [call_xml('add', a = 1), call_xml('add', a = 2), 'It is 2.', 'Never generated.']
    out = _infer(tllm, replies, max_tool_rounds = 1)
    assert out['predicted'] == 'It is 2.' and len(out['tool_rounds']) == 1
    assert len(tllm.model.calls) == 3 and tllm.model.calls[-1]['banned_tokens'] == [tllm.tokenizer['<tool_call>']]

    out = _infer(tllm, [call_xml('add', a = i) for i in range(5)], max_tool_rounds = 1)
    assert len(tllm.model.calls) == 3 and len(out['tool_rounds']) == 1 and not out['predicted']

    # a text said before the calls is the answer
    out = _infer(tllm, ['Let me see.' + call_xml('add', a = 1), call_xml('add', a = 2), 'Never generated.'], max_tool_rounds = 1)
    assert len(tllm.model.calls) == 2 and out['predicted'].strip() == 'Let me see.'

def test_the_answer_after_dropped_calls_is_streamed(tllm):
    items = []
    _infer(tllm, [call_xml('add', a = 1), call_xml('add', a = 2), 'It is 2.'], max_tool_rounds = 1,
           stream_callback = items.append)
    texts = [item for item in items if isinstance(item, str)]
    assert texts and texts[-1] == 'It is 2.' and not any('tool_call' in text for text in texts)

def test_native_errors_are_results(tllm):
    out = _infer(tllm, [call_xml('missing', a = 1), 'sorry'])
    assert out['tool_rounds'][0]['calls'][0]['output'] == "Error: NameError: unknown tool 'missing'"
    assert "<tool>Error: NameError: unknown tool 'missing'</tool>" in _prompts(tllm)[1]

def test_native_deferred_tool_is_called_without_being_declared(tllm):
    multiply = Tool(lambda a, b: a * b, name = 'multiply', deferred = True, version = 'v1')
    out = _infer(tllm, [call_xml('multiply', a = 2, b = 3), 'six'], tools = [add, multiply])

    assert out['tool_rounds'][0]['calls'][0]['output'] == '6' and out['predicted'] == 'six'
    first, _ = _prompts(tllm)
    # never rendered : the prompt is the one of a turn without it
    assert '"name": "multiply"' not in first and '"name": "add"' in first
    metadata = out['session'].messages[0].metadata
    assert metadata['tools'] == ['add', 'multiply']
    assert metadata['deferred_tools'] == ['multiply'] and metadata['tool_versions'] == {'multiply' : 'v1'}

def test_last_round_notice(tllm):
    from models.nlu.tools.tool_calls import LAST_ROUND_NOTICE
    notice = get_translation(LAST_ROUND_NOTICE, 'en')

    # the last round only : its results end with the notice, the earlier ones never
    out = _infer(tllm, [call_xml('add', a = 1), call_xml('add', a = 2), 'done'], max_tool_rounds = 2, last_round_notice = True)
    first, second, last = _prompts(tllm)
    assert notice not in second and notice in last and out['predicted'] == 'done'
    assert out['session'].messages[0].metadata['last_round_notice'] is True

    # its own text, and none by default
    _infer(tllm, [call_xml('add', a = 1), 'done'], max_tool_rounds = 1, last_round_notice = 'No more tools.')
    assert 'No more tools.' in _prompts(tllm)[1]
    _infer(tllm, [call_xml('add', a = 1), 'done'], max_tool_rounds = 1)
    assert notice not in _prompts(tllm)[1]

def test_native_call_by_an_alias(tllm):
    multiply = Tool(lambda a, b: a * b, name = 'multiply', deferred = True, aliases = ('skill-multiply', ))
    out = _infer(tllm, [call_xml('skill-multiply', a = 2, b = 3), 'six'], tools = [add, multiply])

    call = out['tool_rounds'][0]['calls'][0]
    assert (call['name'], call['alias'], call['output']) == ('multiply', 'skill-multiply', '6')
    # the next pass reads the call under the name of the tool
    assert '<tool_call>multiply' in _prompts(tllm)[1] and 'skill-multiply' not in _prompts(tllm)[1]

def test_deferred_tools_keep_the_prompt(tllm):
    _infer(tllm, ['plain'])
    alone = _prompts(tllm)[0]
    _infer(tllm, ['plain'], tools = [add, Tool(lambda: 1, name = 'later', deferred = True)])
    assert _prompts(tllm)[0] == alone

def test_only_deferred_tools_render_no_tools(tllm):
    out = _infer(tllm, [call_xml('later'), 'done'], tools = [Tool(lambda: 'ok', name = 'later', deferred = True)])
    assert not _prompts(tllm)[0].startswith('<tools>')
    assert out['tool_rounds'][0]['calls'][0]['output'] == 'ok'

def test_native_requires_a_template_with_tools(make_llm):
    model = build_fake_tool_llm(tokenizer = lossless_tokenizer(template = TOOLS_TEMPLATE.replace('tools', 'functions')))
    assert model.default_tool_mode == 'python'
    with pytest.raises(NotImplementedError):
        _infer(model, ['x'], tool_mode = 'native')


# ===================================================================================
#  reasoning, streaming, abort
# ===================================================================================

def test_stop_condition_follows_the_reasoning_state_of_each_pass(tllm):
    out = _infer(
        tllm, ['plan</think>```python\nx = add(1, 2)\nx\n```', 'Result : 3.'], tool_mode = 'python', reasoning = True
    )

    assert out['predicted'] == 'Result : 3.' and out['reasoning'] == 'plan'
    first, second = tllm.model.calls
    # the first pass starts inside the reasoning block : a block in the reasoning does not stop it
    assert not first['stop_condition']('```python\nx\n```')
    assert first['stop_condition']('r</think>```python\nx\n```')
    # the second one continues the answer, after the (closed) reasoning
    assert second['stop_condition']('```python\nx\n```')

    prompt_1, prompt_2 = _prompts(tllm)
    assert prompt_1.endswith('<assistant><think>')
    assert prompt_2 == prompt_1 + 'plan</think>```python\nx = add(1, 2)\nx\n```\n```output\n3\n```\n'

def test_streaming_relays_one_stream_without_the_calls(tllm):
    items = []
    out = _infer(
        tllm, ['Checking.\n' + call_xml('add', a = 2), 'Sum is 3.'], stream_callback = items.append
    )

    assert items.count(END_OF_STREAM) == 1 and items[-2 :] == [END_OF_STREAM, END_OF_REQUEST]
    texts = [item for item in items if isinstance(item, str)]
    assert texts[-1] == out['predicted'] == 'Checking.\nSum is 3.'
    assert not any('<' in text for text in texts)
    # cumulated : every item extends the previous one
    assert all(b.startswith(a) for a, b in zip(texts, texts[1 :]))

def test_streaming_delta_mode(tllm):
    items = []
    out = _infer(
        tllm, ['Let me see.\n```python\nadd(1)\n```', 'Two.'], tool_mode = 'python',
        stream_callback = items.append, stream_mode = 'delta'
    )
    deltas = [item for item in items if isinstance(item, str)]
    assert ''.join(deltas) == out['predicted'] == 'Let me see.\n\nTwo.'

def test_abort_between_two_passes(tllm):
    class Manager:
        aborted = False
        def __call__(self, item, request_id = None): return True
        def is_aborted(self, request_id): return self.aborted
        def pop(self, request_id): pass

    manager = Manager()
    def stop():
        """ Stops the request """
        manager.aborted = True

    conv = Conversation(id = 'c')
    out  = _infer(
        tllm, ['```python\nstop()\n```', 'never'], tool_mode = 'python', tools = [stop],
        request_manager = manager, request_id = 'r', conv = conv
    )

    assert out == {'predicted' : None, 'aborted' : True}
    assert len(tllm.model.calls) == 1
    assert conv.active_session is None or len(conv.active_session) == 0


# ===================================================================================
#  history, memories, validation
# ===================================================================================

def test_previous_tool_calls_are_dropped_from_the_history_by_default(tllm):
    conv = Conversation(id = 'c')
    _infer(tllm, ['```python\nadd(1)\n```', 'Two.'], tool_mode = 'python', conv = conv)

    _infer(tllm, ['ok'], text = 'next', conv = conv, tools = None)
    assert '<assistant>Two.</assistant><user>next</user>' in _prompts(tllm)[0]

    _infer(tllm, ['ok'], text = 'last', conv = conv, tools = None, preserve_tool_calls = True)
    assert '<assistant>```python\nadd(1)\n```\n```output\n2\n```\nTwo.</assistant>' in _prompts(tllm)[0]

def test_previous_native_calls_are_expanded_when_preserved(tllm):
    conv = Conversation(id = 'c')
    _infer(tllm, ['Hm.' + call_xml('add', a = 1), 'Two.'], conv = conv)
    _infer(tllm, ['ok'], text = 'next', conv = conv, tools = None, preserve_tool_calls = True)

    assert (
        '<assistant>Hm.<tool_call>add{"a": 1}</tool_call></assistant><tool>2</tool><assistant>Two.</assistant>'
        '<user>next</user>'
    ) in _prompts(tllm)[0]

class _ToolMemory(Memory):
    name = 'tool_memory'

    def __init__(self):
        super().__init__(None, None)

    def get_tools(self, turn):
        def recall(key : str):
            """ Recalls `key` """
            return 'value of ' + key
        return [Tool(recall)]

def test_the_memories_contribute_their_tools(tllm):
    out = _infer(tllm, [call_xml('recall', key = 'x'), 'ok'], tools = None, memory = MemoryList([_ToolMemory()]))
    assert out['tool_rounds'][0]['calls'][0]['output'] == 'value of x'

class _SkillsMemory(Memory):
    """ A memory presenting the skills of a turn """
    name = 'skills_memory'

    def __init__(self):
        super().__init__(None, None)

    def on_turn_begin(self, turn):
        if turn.skills is not None: turn.skills.present(self)

def _skills(tmp_path):
    import sys

    from .tools.skills._helpers import write_skill

    write_skill(tmp_path / 'skills', 'echo')
    return {'directory' : str(tmp_path / 'skills'), 'python' : sys.executable, 'timeout' : 10}

def test_the_skills_of_a_turn_are_declared_tools(tllm, tmp_path):
    """ Without a memory presenting them, the skills of the request are declared : rendered, called by their name """
    from models.nlu.tools.skills import SkillLibrary

    try:
        out = _infer(tllm, [call_xml('echo', text = 'a', times = 1), 'ok'], tools = None, skills = _skills(tmp_path))
        call = out['tool_rounds'][0]['calls'][0]
        assert call['name'] == 'echo' and '"a"' in call['output'] and '"name": "echo"' in _prompts(tllm)[0]
        assert out['session'].messages[0].metadata['tools'] == ['echo']
    finally:
        SkillLibrary.release()

def test_a_declared_skill_named_like_a_tool_is_left_out(tllm, tmp_path):
    """ A skill whose name is taken by another tool is never offered : the turn keeps the other tool """
    from models.nlu.tools.skills import SkillLibrary

    mine = Tool(lambda text, times = 1: 'mine', name = 'echo')
    try:
        out = _infer(tllm, [call_xml('echo', text = 'a'), 'ok'], tools = [mine], skills = _skills(tmp_path))
        assert out['tool_rounds'][0]['calls'][0]['output'] == 'mine'
        assert out['session'].messages[0].metadata['tools'] == ['echo']
    finally:
        SkillLibrary.release()

def test_the_skills_presented_by_a_memory_are_deferred(tllm, tmp_path):
    from models.nlu.tools.skills import SkillLibrary

    try:
        _infer(tllm, ['plain'], tools = None, memory = MemoryList([_SkillsMemory()]))
        alone = _prompts(tllm)[0]
        out = _infer(
            tllm, [call_xml('echo', text = 'a', times = 1), 'ok'], tools = None, skills = _skills(tmp_path),
            memory = MemoryList([_SkillsMemory()])
        )
        assert '"a"' in out['tool_rounds'][0]['calls'][0]['output'] and _prompts(tllm)[0] == alone
        assert out['session'].messages[0].metadata['deferred_tools'] == ['echo']
    finally:
        SkillLibrary.release()

def test_no_tool_no_loop(tllm):
    out = _infer(tllm, ['```python\nadd(1)\n```'], tools = None)
    assert out['predicted'] == '```python\nadd(1)\n```' and 'tool_rounds' not in out
    assert len(tllm.model.calls) == 1 and 'stop_condition' not in tllm.model.calls[0]

@pytest.mark.parametrize('kwargs, error', [
    ({'tool_mode' : 'json'}, ValueError),
    ({'max_tool_rounds' : -1}, ValueError),
    ({'possible_answers' : ['a', 'b']}, ValueError),
    ({'tools' : [add, add]}, ValueError)
])
def test_invalid_tool_configurations(tllm, kwargs, error):
    with pytest.raises(error):
        _infer(tllm, ['x'], ** kwargs)

def test_python_mode_requires_stop_conditions(tllm):
    tllm.model.supports_stop_condition = False
    with pytest.raises(NotImplementedError):
        _infer(tllm, ['x'], tool_mode = 'python')

def test_python_toolkit_options_are_kept_for_every_round(tllm):
    """ the `implicit_fstrings` of the toolkit : the interpreter of every round """
    for bindings in ({'T1' : 41}, lambda: {'T1' : 41}):
        out = _infer(
            tllm, ['```python\nadd(int("{T1}"))\n```', '```python\nadd(int("{T1 + 1}"))\n```', 'ok'],
            tool_mode = 'python', max_tool_rounds = 2,
            tools = [Toolkit([add], bindings = bindings, profile = 'expressions', implicit_fstrings = True)]
        )
        assert [r['output'] for r in out['tool_rounds']] == ['42', '43']

def test_python_logs_are_the_output(tllm):
    """ what a tool `log`s is shown in the output of its statement (its returned `None` is not) """
    class Greet(Tool):
        name    = 'greet'
        messages    = {'greeted' : Translation(en = '{name} greeted', fr = '{name} salue')}

        def call(self, name: str):
            self.log('greeted', name = name)

    out = _infer(tllm, ['```python\ngreet("Nausicaa")\n```', 'ok'], tool_mode = 'python', tools = [Greet()], lang = 'fr')
    assert out['tool_rounds'][0]['output'] == 'Nausicaa salue'
    out = _infer(tllm, ['```python\ngreet("Nausicaa")\n```', 'ok'], tool_mode = 'python', tools = [Greet()], lang = 'en')
    assert out['tool_rounds'][0]['output'] == 'Nausicaa greeted'


# ===================================================================================
#  the context budget : every pass fits in the model, its context selected again
# ===================================================================================

def _conversation(model, n_turns = 3, size = 120):
    """ A conversation of `n_turns` scripted turns of ~`2 * size` characters """
    conv = Conversation(id = 'c')
    for i in range(n_turns):
        model.infer(
            'question {} {}'.format(i, 'x' * size), scripted_answer = 'answer {} {}'.format(i, 'y' * size),
            conv = conv, now = 900. + i, save = False, _add_prompts = False
        )
    return conv

def test_a_pass_over_the_model_selects_its_context_again(tllm):
    """ The results of a round push the next pass over `max_seq_len - max_new_tokens` : the context is
        selected again with a lower budget (the oldest turns leave), the answer in progress is kept and the
        pass keeps its whole generation budget """
    replies = ['Checking.\n' + call_xml('add', a = 2), 'Sum is 3.']
    _infer(tllm, replies, conv = _conversation(tllm), max_new_tokens = 64)
    first, second = _prompts(tllm)
    assert 'question 0' in first and 'question 0' in second

    tllm.model.max_seq_len = len(tllm.model.calls[1]['inputs'][0]) + 64 - 1
    out = _infer(tllm, replies, conv = _conversation(tllm), max_new_tokens = 64)
    first, second = _prompts(tllm)

    assert 'question 0' in first and 'question 0' not in second and 'question 2' in second
    assert 'Checking.' in second and tllm.model.calls[1]['max_new_tokens'] == 64
    assert out['predicted'] == 'Checking.\nSum is 3.' and not out['budget_stopped']
    assert out['session'].messages[-1].metadata['context_rebuilds'] == 1
    tllm.model.max_seq_len = None

def test_the_context_budget_leaves_room_for_the_fixed_part(tllm):
    """ The selection budget is what the model leaves once the prompt without context is rendered : the first
        pass fits (selected again only for the error of the estimate of the template around the messages) """
    _infer(tllm, 'Fine.', tools = None, conv = _conversation(tllm), max_new_tokens = 64)
    full = len(tllm.model.calls[0]['inputs'][0])

    tllm.model.max_seq_len = full + 64 - 200
    out = _infer(tllm, 'Fine.', tools = None, conv = _conversation(tllm), max_new_tokens = 64)
    assert len(tllm.model.calls[0]['inputs'][0]) + 64 <= tllm.model.max_seq_len
    assert 'question 0' not in _prompts(tllm)[0] and 'question 2' in _prompts(tllm)[0]
    assert out['predicted'] == 'Fine.' and out['session'].messages[-1].metadata.get('context_rebuilds', 0) <= 1
    tllm.model.max_seq_len = None

def test_a_rejected_prompt_selects_its_context_again(tllm, monkeypatch):
    """ The runtime counts more than the estimate and rejects the prompt (`ContextLengthError`) : the
        estimate is corrected, the context selected again, and the pass tried once more """
    from runtimes import ContextLengthError
    from ._helpers import FakeLLMRuntime

    _infer(tllm, 'Fine.', tools = None, conv = _conversation(tllm), max_new_tokens = 64)
    full = len(tllm.model.calls[0]['inputs'][0])
    tllm.model.max_seq_len = full + 64

    original, rejected = FakeLLMRuntime.__call__, []
    def call(self, inputs, ** kwargs):
        if not rejected:
            rejected.append(len(inputs[0]))
            raise ContextLengthError('too long', n_tokens = len(inputs[0]) + 100, max_length = self.max_seq_len)
        return original(self, inputs, ** kwargs)
    monkeypatch.setattr(FakeLLMRuntime, '__call__', call)

    out = _infer(tllm, 'Fine.', tools = None, conv = _conversation(tllm), max_new_tokens = 64)
    assert rejected == [full] and out['predicted'] == 'Fine.'
    assert len(tllm.model.calls[0]['inputs'][0]) + 100 + 64 <= tllm.model.max_seq_len
    assert out['session'].messages[-1].metadata['context_rebuilds'] == 1
    tllm.model.max_seq_len = None

def test_a_turn_without_answer_is_rolled_back(tllm):
    """ No pass fits, even without context : nothing is generated nor persisted, the output tells why """
    tllm.model.max_seq_len = 64 + 10
    conv = _conversation(tllm)
    n_messages = len(conv.active_session.messages)

    out = _infer(tllm, 'Fine.', conv = conv, max_new_tokens = 64)
    assert out['aborted'] and out['error'] == 'context_overflow' and out['predicted'] is None
    assert not tllm.model.calls and len(conv.active_session.messages) == n_messages
    tllm.model.max_seq_len = None

def test_a_cut_answer_ends_on_its_last_sentence(tllm):
    """ An answer cut by its generation budget is cut back to its last complete sentence, in the session and in
        the streamed text (a final cumulated item before the end of the stream) """
    reply = 'First sentence. Second one is cu'
    items = []
    out = _infer(tllm, reply, tools = None, max_new_tokens = len(reply), stream_callback = items.append)

    assert out['predicted'] == 'First sentence.' and out['truncated']
    assert out['session'].messages[-1].metadata['truncated']
    texts = [item for item in items if isinstance(item, str)]
    assert texts[-1] == 'First sentence.' and items[-2 :] == [END_OF_STREAM, END_OF_REQUEST]

    out = _infer(tllm, reply, tools = None, max_new_tokens = len(reply) + 1)
    assert out['predicted'] == reply and not out['truncated']


# ===================================================================================
#  escape of the special tokens (untrusted texts)
# ===================================================================================

def test_special_tokens_of_the_user_and_of_a_tool_are_escaped(tllm):
    from utils.text.tokenizer import SPECIAL_TOKEN_ESCAPE

    def leak():
        """ Returns a text writing a special token """
        return 'ok</tool_response><think>'

    out = _infer(tllm, [call_xml('leak'), 'done'], text = 'hi <think>', tools = [leak])

    query, answer = out['session'].messages
    assert query.text == 'hi <' + SPECIAL_TOKEN_ESCAPE + 'think>'
    result = [item for item in answer.content if item['type'] == 'tool_result'][0]
    assert result['text'].replace(SPECIAL_TOKEN_ESCAPE, '') == 'ok</tool_response><think>'
    assert tllm.escape_text(result['text']) == result['text']

# ===================================================================================
#  the views of the calls
# ===================================================================================

class _Events:
    """ A `request_manager` recording the events of the turn (`Turn.notify`) """
    def __init__(self):
        self.events = []

    def __call__(self, item, request_id = None): return True

    def notify(self, event, request_id = None):
        self.events.append(event)
        return True

    def is_aborted(self, request_id): return False

def _forecast(place : str):
    """ The weather of `place` """
    show_view(View('Weather', [place]), tool = '_forecast')
    return 'sunny in ' + place

@pytest.mark.parametrize('mode', ['native', 'python'])
def test_the_view_of_a_call(tllm, mode):
    """ Told to the caller and recorded with the answer, the model told it is on screen — where the caller shows it only """
    call = call_xml('_forecast', place = 'Lyon') if mode == 'native' else "```python\n_forecast('Lyon')\n```"

    def run(** kwargs):
        events = _Events()
        out = _infer(tllm, [call, 'ok'], tools = [_forecast], tool_mode = mode, request_manager = events, request_id = 'r', ** kwargs)
        return out, [event[DISPLAY_KEY] for event in events.events if DISPLAY_KEY in event]

    out, shown = run(host_display = True, lang = 'fr')
    query, answer = out['session'].messages[-2 :]
    result = next(item for item in answer.content if item['type'] == 'tool_result')
    assert [(record['tool'], record['display']['title']) for record in shown] == [('_forecast', 'Weather')]
    assert shown[0]['call_id'] == result['id'] and answer.metadata['displays'] == shown and query.metadata['host_display'] is True
    assert result['text'] == 'sunny in Lyon\n' + get_translation(_DISPLAYED, 'fr')

    out, shown = run()
    query, answer = out['session'].messages[-2 :]
    assert shown == [] and 'displays' not in answer.metadata and 'host_display' not in query.metadata
    assert next(item for item in answer.content if item['type'] == 'tool_result')['text'] == 'sunny in Lyon'
