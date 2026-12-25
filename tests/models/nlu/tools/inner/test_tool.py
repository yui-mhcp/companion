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

""" The tools opening an inner conversation (`models.nlu.tools.inner.tool`) and the effects of the calls (`effects.py`) :
a `Suspension` emitted by a call (one per round), recorded on its round with the id of its call, the `InnerDecision`s of
`finish` / `abandon`, the events of an inner conversation (`on_event`), the hooks naming, describing and finding an
inner conversation again, the review of a delivery, and the outcome given back to the parent (`output`). """

import json

import pytest

from utils.translation import get_translation
from models.nlu.tools.inner import tool as tool_module
from models.nlu.conversations import InnerConversation, InnerPolicy, TurnRefused
from models.nlu.tools import (
    AbandonTool, Closing, InnerTool, EditableChoice, EditableText, EditRefused, FinishTool, Suspension, InnerContext,
    InnerDecision, ToolError, Toolkit, capture_effects, emit_effect, normalize_tools, review_version, text_diff,
    agent_tools, tool_from_spec
)
from models.nlu.tools.tool_calls import NATIVE, PYTHON, ToolCall, ToolRound, execute_round, extract_round


from models.nlu.tools.inner import MONO, Cell, Fact, Facts, Grid, Note, Text, View

class Workshop(InnerTool):
    name    = 'workshop'
    key     = 'name'
    place   = {'en' : 'A workshop', 'fr' : 'Un atelier'}
    description = 'Opens a workshop'
    policy  = InnerPolicy(approve_close = ('admin', ))

    def call(self, name : str = None):
        if name is not None and ' ' in name: raise self.error('one_inner')
        return self.open_inner(name = name, level = 2)

def _inner(inner_id, name = None, tool = 'workshop', ** arguments):
    return InnerConversation(
        parent = 'dm', inner_id = inner_id, name = name, opener = {'kind' : 'tool', 'tool' : tool, 'arguments' : arguments}
    )

def _ctx(inner = None, lang = 'en'):
    return InnerContext(inner if inner is not None else _inner('x-1'), lang = lang)

def _toolkit():
    return Toolkit([Workshop(), * agent_tools()])

def test_the_policy_of_an_instance():
    policy = InnerPolicy(implicit_approval = False)
    tool   = Workshop(policy = policy)
    assert tool.policy is policy and Workshop().policy is Workshop.policy
    with capture_effects() as effects:
        tool('x')
    assert effects[0].policy is policy and effects[0].source is tool
    assert Workshop(policy = {'approve_open' : 'admin'}).policy.approve_open == ('admin', )
    with pytest.raises(ValueError):
        Workshop(policy = 'admin')

def test_an_effect_needs_a_capture():
    with pytest.raises(RuntimeError):
        emit_effect(object())
    with capture_effects() as effects:
        emit_effect('x')
    assert effects == ['x']

def test_native_calls_record_their_effects_with_their_id():
    toolkit = _toolkit()
    calls   = [ToolCall(name = 'workshop', arguments = {'name' : 'learn'}), ToolCall(name = 'finish')]
    tool_round = ToolRound(index = 0, mode = NATIVE, calls = calls)
    execute_round(tool_round, toolkit, list(toolkit.leaves()))

    suspension, event = tool_round.effects
    assert isinstance(suspension, Suspension) and suspension.call_id == calls[0].id
    assert suspension.tool == 'workshop' and suspension.arguments == {'name' : 'learn', 'level' : 2}
    assert suspension.inner_id is None and suspension.to_record() == {'tool' : 'workshop', 'inner_id' : None, 'call_id' : calls[0].id}
    assert suspension.policy is Workshop.policy
    assert isinstance(event, InnerDecision) and event.event == 'finish' and event.call_id == calls[1].id
    assert calls[0].output == get_translation(Workshop.messages['opened'], 'en')

def test_python_round_records_its_effects_with_the_id_of_its_block():
    toolkit = _toolkit()
    items, tool_round = extract_round(['```python\nworkshop(name = "skill-x")\n```'], mode = PYTHON)
    assert items[-1]['id'] == tool_round.id
    execute_round(tool_round, toolkit, list(toolkit.leaves()))
    assert [(type(e), e.call_id, e.arguments['name']) for e in tool_round.effects] == [(Suspension, tool_round.id, 'skill-x')]

def test_a_single_inner_conversation_per_round():
    toolkit = _toolkit()
    _, tool_round = extract_round(['```python\nworkshop("a")\nworkshop("b")\n```'], mode = PYTHON)
    execute_round(tool_round, toolkit, list(toolkit.leaves()))
    assert len(tool_round.effects) == 1 and len(tool_round.errors) == 1

def test_a_failed_call_has_no_effect():
    toolkit = _toolkit()
    calls   = [ToolCall(name = 'workshop', arguments = {'name' : 'not a name'})]
    tool_round = ToolRound(index = 0, mode = NATIVE, calls = calls)
    execute_round(tool_round, toolkit, list(toolkit.leaves()))
    assert calls[0].error is not None and tool_round.effects == []

def test_native_items_carry_the_id_of_their_call():
    text = '<tool_call>\n<function=finish>\n</function>\n</tool_call>'
    items, tool_round = extract_round([text], mode = NATIVE, tools = {'finish' : FinishTool()})
    assert items[-1]['id'] == tool_round.calls[0].id and tool_round.calls[0].id.startswith('call_')

def test_abandon_emits_its_reason():
    with capture_effects() as effects:
        AbandonTool()(reason = 'too long')
    assert effects == [InnerDecision('abandon', reason = 'too long')] and effects[0].stop

def _status(status):
    inner = _inner('x-1')
    inner.status = status
    return _ctx(inner)

def test_finish_once_the_delivery_is_proposed():
    assert [tool.name for tool in agent_tools(_status('pending_validation'))] == ['finish', 'abandon']
    assert not agent_tools(_status('open'))[0].proposed and agent_tools(_status('pending_validation'))[0].proposed
    assert not agent_tools()[0].proposed
    with capture_effects() as effects:
        with pytest.raises(ToolError) as error:
            agent_tools(_status('pending_validation'))[0]()
    assert error.value.code == 'already_proposed' and effects == []

class _Picky(InnerTool):
    """ A tool whose delivery waits until `go` was called, asking how it went when proposed without a word """
    name    = 'picky'

    def ready(self, ctx):
        return None if 'go' in ctx.calls else 'Call go first.'

    def finish_prompt(self, ctx):
        return 'How was it?'

def test_finish_asks_the_tool_of_the_inner_conversation():
    """ `ready` refuses the proposal (`not_ready`, the turn goes on), `finish_prompt` is the prompt of the event — a
        failing `ready` refuses it too (`cannot_check`) """
    ctx = _status('open')
    finish = agent_tools(ctx, _Picky())[0]
    with capture_effects() as effects:
        with pytest.raises(ToolError) as error:
            finish()
    assert error.value.code == 'not_ready' and 'go' in error.value.get_message() and effects == []

    class _Ready(_Picky):
        def ready(self, ctx):
            return None
    with capture_effects() as effects:
        agent_tools(ctx, _Ready())[0]()
    assert effects == [InnerDecision('finish', prompt = 'How was it?')]

    # a failing `ready` refuses the proposal (nothing is proposed unchecked), the turn goes on
    class _Broken(_Picky):
        def ready(self, ctx):
            raise RuntimeError('boom')
    with capture_effects() as effects:
        with pytest.raises(ToolError) as error:
            agent_tools(ctx, _Broken())[0]()
    assert error.value.code == 'cannot_check' and effects == []

    # a failing `finish_prompt` only leaves the prompt out
    class _Mute(_Ready):
        def finish_prompt(self, ctx):
            raise RuntimeError('boom')
    with capture_effects() as effects:
        agent_tools(ctx, _Mute())[0]()
    assert effects == [InnerDecision('finish')]

def test_the_events_of_a_inner_conversation():
    """ `on_event` calls the handler `on_{name}` when the tool defines one """
    class _Listening(InnerTool):
        def __init__(self, ** kwargs):
            super().__init__(** kwargs)
            self.heard = []

        def on_open(self, ctx):
            self.heard.append(('open', None))

        def on_approve_close(self, ctx, record):
            self.heard.append(('approve_close', record['by']))

    tool, ctx = _Listening(), _ctx()
    tool.on_event('open', ctx)
    tool.on_event('approve_close', ctx, record = {'by' : 'anna'})
    tool.on_event('refuse_close', ctx, record = {'by' : 'anna'})
    assert tool.heard == [('open', None), ('approve_close', 'anna')]

def _output(tool = None, result = None, *, lang = 'en', inner = None, ** kwargs):
    return (tool or InnerTool()).output(_ctx(inner, lang), Closing(result = result, ** kwargs))

def test_output():
    output = _output(result = {'skill' : 'weather'}, status = 'delivered', summaries = ['first', '', 'second\nline'])
    lines = output.split('\n')
    assert lines[0] == get_translation(tool_module._OUTPUT['delivered'], 'en')
    assert 'weather' in lines[1] and lines[2] == get_translation(tool_module._OUTPUT['summaries'], 'en')
    assert lines[-3 :] == ['- first', '- second', '  line']
    assert _output(status = 'abandoned').count('\n') == 0
    # a status without its own sentence is named
    assert 'open' in _output(status = 'open')

def test_output_gives_the_reason_of_the_decision():
    output = _output(status = 'abandoned', reason = '  too\n long. ')
    assert output.count('\n') == 0 and output.endswith(': too long.') and not output.endswith('..')
    assert _output(status = 'abandoned', reason = 'why?').endswith(': why?')
    assert _output(status = 'abandoned', reason = ' ') == get_translation(
        tool_module._OUTPUT['abandoned'], 'en'
    ).format(reason = '')
    # a delivery has no reason : what its approver said is not a reason
    assert 'thanks' not in _output(status = 'delivered', reason = 'thanks')

def test_a_delivery_tells_how_long_its_session_took():
    output = _output(status = 'delivered', duration = 2410, lang = 'fr')
    assert output.startswith(tool_module.succeeded(2410, 'fr')) and '40 min' in output
    # only a delivery
    assert '40 min' not in _output(status = 'abandoned', duration = 2410, lang = 'fr')

def test_output_never_tells_how_to_open_the_inner_conversation_again():
    output = _output(Workshop(), status = 'interrupted', inner = _inner('workshop-1', 'weather'))
    assert 'workshop(' not in output and output.count('\n') == 0

def test_the_name_of_an_inner_conversation_is_its_key():
    tool = Workshop()
    assert tool.inner_name(_ctx(_inner('workshop-1', name = None, name_arg = None))) is None
    assert tool.inner_name(_ctx(InnerConversation(
        parent = 'dm', inner_id = 'workshop-1', opener = {'tool' : 'workshop', 'arguments' : {'name' : ' weather '}}
    ))) == 'weather'
    assert InnerTool().inner_name(_ctx(_inner('x-1', name = None))) is None

def test_find_inner_by_its_name_then_its_id():
    tool    = Workshop()
    inner_convs = [_inner('workshop-1', 'weather'), _inner('workshop-2'), _inner('post-1', 'news', tool = 'post')]
    assert tool.find_inner(inner_convs, {'name' : 'weather'}) is inner_convs[0]
    assert tool.find_inner(inner_convs, {'name' : 'workshop-2'}) is inner_convs[1]
    # the inner conversations of another tool, an unknown name, no name : a new inner conversation
    assert tool.find_inner(inner_convs, {'name' : 'news'}) is None
    assert tool.find_inner(inner_convs, {'name' : 'rain'}) is None
    assert tool.find_inner(inner_convs, {}) is None
    assert InnerTool().find_inner(inner_convs, {'name' : 'weather'}) is None

def test_the_place_of_a_inner_conversation():
    tool = Workshop()
    assert tool.describe(_ctx(lang = 'fr')) == 'Un atelier' and tool.describe(_ctx(lang = 'en')) == 'A workshop'
    assert Workshop(place = 'Elsewhere').describe(_ctx(lang = 'fr')) == 'Elsewhere'
    assert InnerTool().describe(_ctx()) is None

def test_the_default_hooks_do_nothing():
    tool, ctx = InnerTool(), _ctx()
    assert tool.deliver(ctx) is None and tool.outcome(ctx) is None and tool.preview(ctx) is None
    assert tool.workspace(ctx) is None and tool.on_open(ctx) is None and tool.display(ctx) is None
    assert tool.tools(ctx) == [] and tool.agent_view(ctx) is None and tool.notices(ctx) == [] and tool.ready(ctx) is None
    assert tool.editable(ctx) == [] and tool.review(ctx) is None and not tool.reviewable(ctx)
    assert tool.apply_edits(ctx, {}) == {}

class _Oxo(InnerTool):
    """ A game of oxo : its board in its state (`'XO.......'`), the last move marked """
    name    = 'oxo'

    def display(self, ctx):
        board, last = ctx.state.get('board', '.' * 9), ctx.state.get('last', None)
        cells = [Cell(c.strip('.'), {'X' : 'accent', 'O' : 'agent'}.get(c), mark = i == last) for i, c in enumerate(board)]
        return View('Oxo', [Grid([cells[i : i + 3] for i in (0, 3, 6)], label = 'Board'), Note('Your turn')], summary = 'Your turn')

class _Hangman(InnerTool):
    """ A hangman : the letters found of its word, the others tried — never the word """
    name    = 'hangman'

    def display(self, ctx):
        word, tried = ctx.state['word'], ctx.state['tried']
        missed = [letter for letter in tried if letter not in word]
        return View('Hangman', [
            Grid([[letter if letter in tried else '' for letter in word]]), Text('O-|', format = MONO),
            Facts([Fact('Missed', missed, warn = True)])
        ])

def test_a_view_of_a_board():
    ctx = _ctx()
    ctx.state.update(board = 'X...O....', last = 4)
    view = _Oxo().display(ctx).to_dict()
    json.dumps(view)
    grid, note = view['blocks']
    assert (view['title'], view['summary'], grid['type'], note) == ('Oxo', 'Your turn', 'grid', {'type' : 'note', 'text' : 'Your turn'})
    assert [len(row) for row in grid['rows']] == [3, 3, 3]
    assert grid['rows'][0][0] == {'text' : 'X', 'tone' : 'accent'}
    assert grid['rows'][1][1] == {'text' : 'O', 'tone' : 'agent', 'mark' : True} and grid['rows'][2][2] == ''

def test_a_view_of_a_word_to_guess():
    ctx = _ctx()
    ctx.state.update(word = 'SAPIN', tried = ['I', 'E'])
    view = _Hangman().display(ctx).to_dict()
    assert view['blocks'][0]['rows'][0] == ['', '', '', 'I', '']
    assert view['blocks'][2]['facts'] == [{'label' : 'Missed', 'values' : ['E'], 'warn' : True}]
    assert 'SAPIN' not in json.dumps(view)

def test_the_blocks_of_a_view_are_checked():
    assert View('t', ['a']).to_dict()['blocks'] == [Text('a').to_dict()] and View('t').to_dict()['blocks'] == []
    with pytest.raises(TypeError): View('t', [{'type' : 'text'}])
    with pytest.raises(ValueError): Text('a', format = 'html')
    with pytest.raises(ValueError): Cell('a', 'pink')
    for rows in ([], [[]], [['a'], ['a', 'b']]):
        with pytest.raises(ValueError): Grid(rows)

class _Post(InnerTool):
    """ A tool whose delivery is a text of its state (bounded), edited by its approvers """
    name    = 'post'

    def preview(self, ctx):
        return View('A post', ['Hello'])

    def editable(self, ctx):
        return [EditableText('text', ctx.state.get('text', 'Hello'), max_length = 10)]

    def edit(self, ctx, edits):
        if 'spam' in edits.get('text', ''): raise EditRefused('no spam')
        super().edit(ctx, edits)

def test_the_review_of_a_delivery():
    """ Its preview, its editable texts with their defaults, and a version following them """
    tool, ctx = _Post(), _ctx(_inner('post-1'))
    review = tool.review(ctx)
    assert review['preview'] == View('A post', ['Hello']).to_dict() and review['version'] == review_version(review)
    assert review['editable'] == [{'key' : 'text', 'label' : 'text', 'text' : 'Hello', 'format' : 'text', 'max_length' : 10}]
    ctx.state.update(text = 'Hi')
    assert tool.review(ctx)['version'] != review['version']

def test_a_review_is_typed():
    class _Loose(InnerTool):
        def preview(self, ctx):
            return {'title' : 'A post'}
    with pytest.raises(TypeError):
        _Loose().review(_ctx())

def test_the_edits_of_a_delivery():
    """ Checked (a known key, its bound, the tool), all before any is written — by default in the state of the
        inner conversation : their differences """
    tool, ctx = _Post(), _ctx(_inner('post-1'))
    for edits in ({'other' : 'x'}, {'text' : 'x' * 11}, {'text' : 'spam'}, {'text' : 3}, ['text']):
        with pytest.raises(TurnRefused) as error:
            tool.apply_edits(ctx, edits)
        assert error.value.code == 'edits_invalid'
    assert 'text' not in ctx.state
    assert tool.apply_edits(ctx, {'text' : 'Hello'}) == {}
    diffs = tool.apply_edits(ctx, {'text' : 'Hi\r\nall'})
    assert ctx.state['text'] == 'Hi\nall' and ctx.inner.state == {'text' : 'Hi\nall'}
    assert '+Hi' in diffs['text'] and '-Hello' in diffs['text']
    assert text_diff('a\n', 'b\n', 'x').startswith('--- a/x\n+++ b/x\n')

class _Choice(_Post):
    def editable(self, ctx):
        return super().editable(ctx) + [EditableChoice(
            'image', ctx.state.get('image', 'join'), label = 'Image', choices = [('join', 'Joined'), ('drop', 'Removed')]
        )]

def test_an_editable_choice():
    """ A value among its choices, edited as a text : rendered with its choices, its value checked """
    tool, ctx = _Choice(), _ctx(_inner('post-1'))
    field = tool.review(ctx)['editable'][1]
    assert field['format'] == 'choice' and field['text'] == 'join'
    assert field['choices'] == [{'value' : 'join', 'label' : 'Joined'}, {'value' : 'drop', 'label' : 'Removed'}]
    with pytest.raises(TurnRefused) as error:
        tool.apply_edits(ctx, {'image' : 'maybe'})
    assert error.value.code == 'edits_invalid' and 'image' not in ctx.state
    diffs = tool.apply_edits(ctx, {'image' : 'drop'})
    assert ctx.state['image'] == 'drop' and '+drop' in diffs['image']
    for bad in ({'choices' : [('a', 'A')]}, {'choices' : [('a', 'A'), ('a', 'B')]}, {'choices' : [('a', 'A'), ('b', 'B')], 'text' : 'c'}):
        with pytest.raises(ValueError):
            EditableChoice('x', bad.pop('text', 'a'), ** bad)

def test_a_tool_of_a_configuration():
    finish = tool_from_spec('finish')
    assert isinstance(finish, FinishTool) and tool_from_spec({'tool' : 'finish'}) is finish
    assert [type(tool) for tool in normalize_tools(['finish', {'tool' : 'abandon'}])] == [FinishTool, AbandonTool]
    with pytest.raises(ValueError):
        tool_from_spec('no_such_tool')
    with pytest.raises(ValueError):
        tool_from_spec({'name' : 'finish'})
