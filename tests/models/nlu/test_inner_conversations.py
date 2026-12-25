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

""" The inner conversations of `BaseLLM.infer`, end to end on the fake runtime (one scripted reply per pass) : a call of
an `InnerTool` suspends its conversation on an inner conversation, the turns of the inner conversation (speakers, its
tools, its events), the events decided by the caller (`inner_event`), the resumption (the outcome of the inner
conversation rendered after its call, the exchange continued, the history merged afterwards), a restart in the middle,
and the memories (the `turn_end` of the suspended exchange deferred to its resumption, the summaries of the inner
conversation relayed). """

import os
import json

import pytest

from models.nlu.base_llm import ConversationBusy
from models.nlu.conversations import (
    APPROVER, NOT_SUSPENDED, SPEAKER, INNER_CLOSED, VISIBLE, Conversation, ConversationManager, ConversationSuspended,
    InnerConversation, InnerPolicy, TurnRefused
)
from models.nlu.conversations.inner import ABANDONED, DELIVERED, INTERRUPTED, OPEN, PENDING, PROPOSED, REFUSED
from models.nlu.memory import Memory, MemoryList, Occupant, get_memory_path
from models.nlu.memory.utils import answer_of
from models.nlu.request_controller import RequestController
from models.nlu.tools import (
    Closing, InnerTool, DeliveryRefused, EditableText, FinishTool, Notice, InnerContext, View
)

from utils.translation import get_translation

from ._helpers import build_fake_tool_llm


class Workshop(InnerTool):
    name    = 'workshop'
    description = 'Opens a workshop'
    policy  = InnerPolicy(
        agents = ('agent:bot', ), approve_open = ('admin', ), approve_close = ('admin', ), copies = 4
    )

    key     = 'name'
    place   = 'A workshop to learn x'

    def call(self, name : str = None):
        return self.open_inner(name = name)

class _Recorder(Memory):
    """ Records the events it receives (`(name, data)`) """
    name = 'recorder'

    def __init__(self):
        super().__init__(None, None)
        self.events = []

    def on_event(self, name, data = None):
        self.events.append((name, data))
        super().on_event(name, data)

def call_xml(_function, ** arguments):
    parameters = ''.join('<parameter={}>\n{}\n</parameter>\n'.format(k, v) for k, v in arguments.items())
    return '<tool_call>\n<function={}>\n{}</function>\n</tool_call>'.format(_function, parameters)

def call_block(code):
    return '\n```python\n{}\n```'.format(code)

T = 1_800_000_000.


@pytest.fixture
def tllm(make_llm):
    return build_fake_tool_llm()

@pytest.fixture
def agent(tmp_path):
    return str(tmp_path / 'agent')

def _prompts(model):
    return [model.tokenizer.decode(list(call['inputs'][0])) for call in model.model.calls]

def _infer(model, agent, replies, text = None, ** kwargs):
    model.model.reply_text = replies
    model.model.calls.clear()
    kwargs.setdefault('conv_id', 'dm')
    kwargs.setdefault('kind', 'dm' if 'inner_id' not in kwargs else None)
    kwargs.setdefault('_add_prompts', False)
    return model.infer(text, directory = agent, ** kwargs)

def _user(** kwargs):
    return {'user' : 'Anna', 'user_id' : 'anna', ** kwargs}

def _open(model, agent, mode = 'native', roles = None, ** kwargs):
    """ A first exchange, then the call opening the inner conversation `workshop-1` (named `skill-x`) : the output of
        the call """
    _infer(model, agent, 'Hello!', 'hi', now = T, ** _user())
    call  = call_xml('workshop', name = 'skill-x') if mode == 'native' else call_block('workshop(name = "skill-x")')
    reply = 'Sure.' + call
    return _infer(
        model, agent, reply, 'learn x', now = T + 10, tools = [Workshop()], tool_mode = mode,
        roles = roles if roles is not None else {'admin' : ['anna']}, ** _user(), ** kwargs
    )


# ===================================================================================
#  suspension
# ===================================================================================

@pytest.mark.parametrize('mode', ['native', 'python'])
def test_a_conversation_tool_suspends_its_conversation(tllm, agent, mode):
    out = _open(tllm, agent, mode = mode)

    assert out['inner']['inner_id'] == 'workshop-1' and out['inner']['status'] == OPEN
    assert out['predicted'].strip() == 'Sure.' and out['tool_rounds'][0].get('stop', False)

    conv, answer = out['conv'], out['session'].messages[-1]
    call = answer.content[-1]
    assert call['type'] == 'tool_call' and call['id'] == out['inner']['call_id']
    assert conv.suspended['inner_id'] == 'workshop-1' and conv.suspended['answer'] == str(answer.id)
    assert conv.suspended['message'] == str(out['session'].messages[-2].id)
    assert answer.metadata['suspended']['tool'] == 'workshop'

    inner = tllm.conv_manager.get_inner(conv, 'workshop-1')
    assert inner.status == OPEN and inner.description == Workshop.place and inner.members == ['anna']
    assert inner.name == 'skill-x' and inner.label == 'skill-x'
    assert inner.agents == ['agent:bot'] and inner.opener['caller'] == 'anna'
    session = inner.active_session
    assert session.metadata['anchor'] == call['id'] and len(session.messages) == 4
    assert all(message.copied_from is not None for message in session.messages)

def test_a_suspended_conversation_refuses_its_turns(tllm, agent):
    _open(tllm, agent)
    with pytest.raises(ConversationSuspended) as error:
        _infer(tllm, agent, 'x', 'still there?', now = T + 20, ** _user())
    assert error.value.inner_id == 'workshop-1'
    with pytest.raises(ConversationSuspended):
        tllm.close_session(conv_id = 'dm', directory = agent)
    with pytest.raises(TurnRefused) as error:
        _infer(tllm, agent, 'x', conv_id = 'other', resume = True, now = T)
    assert error.value.code == NOT_SUSPENDED

def test_nothing_is_heard_in_a_suspended_conversation(tllm, agent):
    _open(tllm, agent)
    with pytest.raises(ConversationSuspended):
        tllm.observe('psst', conv_id = 'dm', directory = agent, now = T + 20, ** _user())
    # the inner conversation itself still hears its speakers
    result = tllm.observe('psst', conv_id = 'dm', inner_id = 'workshop-1', directory = agent, now = T + 20, ** _user())
    assert result['heard']

def test_a_suspended_occupant_is_never_handed_over(tllm, agent, monkeypatch):
    _open(tllm, agent)
    monkeypatch.setattr(tllm.memory_manager, 'admit', lambda conv, memory, ** _: Occupant('dm', agent))
    with pytest.raises(ConversationBusy) as error:
        tllm.claim(conv_id = 'other', directory = agent, memory = {})
    assert error.value.until is None

def test_a_proposed_inner_conversation_waits_for_its_approval(tllm, agent):
    # the admin reads the conversation without being its only reader : the opening waits for it
    out = _open(tllm, agent, roles = {'admin' : ['admin1']}, audience = ['anna', 'admin1'])
    assert out['inner']['status'] == PROPOSED
    inner = tllm.conv_manager.get_inner(out['conv'], 'workshop-1')
    assert inner.active_session is None

    with pytest.raises(TurnRefused) as error:
        _infer(tllm, agent, 'x', 'hello', inner_id = 'workshop-1', now = T + 20, ** _user())
    assert error.value.code == INNER_CLOSED
    with pytest.raises(TurnRefused) as error:
        tllm.inner_event('approve_open', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna')
    assert error.value.code == APPROVER

    result = tllm.inner_event(
        'approve_open', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'admin1', by_name = 'Root',
        now = T + 30
    )
    assert result['status'] == OPEN and result['message_id'] is not None
    message = inner.active_session.messages[-1]
    assert message.heard and message.metadata['inner_event'] == 'approve_open' and 'Root' in message.text
    assert inner.active_session.metadata['anchor'] == out['inner']['call_id']


def test_a_tool_is_offered_only_where_its_inner_conversation_may_open(tllm, agent):
    """ The admins of the policy do not read the DM of another person, or the caller hosts no inner conversation : the
        tool opening an inner conversation is not offered (the call is then unknown, nothing is suspended) """
    out = _open(tllm, agent, roles = {'admin' : ['admin1']})
    assert out.get('inner', None) is None and not out['conv'].is_suspended

    out = _infer(tllm, agent, 'ok', 'again', now = T + 20, tools = [Workshop()], roles = {'admin' : ['anna']},
                 host_inner = False, ** _user())
    assert out.get('inner', None) is None and not out['conv'].is_suspended

def test_the_refusal_of_a_conversation_tool():
    from models.nlu.conversations import Conversation

    dm = Conversation(id = 'dm', kind = 'dm', participants = ['anna'])
    assert Workshop().refusal(dm, roles = {'admin' : ['anna']}, caller = 'anna') is None
    assert Workshop().refusal(dm, roles = {'admin' : ['admin1']}, caller = 'anna') == 'readers'
    assert Workshop().refusal(dm, roles = {}, caller = 'anna') == 'readers'
    assert Workshop().refusal(Conversation(id = 'room', kind = 'group'), roles = {'admin' : ['anna']}) == 'audience'
    assert InnerPolicy(members = ('caller', )).unreachable(audience = ['anna'], caller = 'anna') == []

def test_a_call_made_by_mistake_is_refused_in_the_dm_of_the_admin(tllm, agent):
    """ With `implicit_approval = False`, even the admin's own DM waits for the approval : a refused opening resumes the
        conversation at once, without a session of the inner conversation """
    from dataclasses import replace

    _infer(tllm, agent, 'Hello!', 'hi', now = T, ** _user())
    tool = Workshop(policy = replace(Workshop.policy, implicit_approval = False))
    out  = _infer(tllm, agent, 'Sure.' + call_xml('workshop', name = 'skill-x'), 'post it', tools = [tool],
                  roles = {'admin' : ['anna']}, now = T + 10, ** _user())
    assert out['inner']['status'] == PROPOSED

    tllm.inner_event('refuse_open', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna', now = T + 20)
    out = _infer(tllm, agent, 'Ok, cancelled.', resume = True, tools = [tool], now = T + 30)
    assert out['resumed']['status'] == REFUSED and out['predicted'] == 'Ok, cancelled.'
    assert tllm.conv_manager.get_inner(out['conv'], 'workshop-1').session_ids == []


# ===================================================================================
#  turns of the inner conversation
# ===================================================================================

def test_the_turns_of_the_inner_conversation(tllm, agent):
    _open(tllm, agent)
    out = _infer(tllm, agent, 'I need x.', 'what do you need?', inner_id = 'workshop-1', user = 'Bot', user_id = 'agent:bot',
                 tools = [Workshop()], now = T + 20)
    assert out['conv'].id == 'dm~workshop-1' and out['session'].messages[-1].text == 'I need x.'
    # an inner conversation has no inner conversation : the conversation tools are not offered there, its own tools are
    prompt = _prompts(tllm)[0]
    assert '"finish"' in prompt and '"abandon"' in prompt and '"workshop"' not in prompt
    # its history starts with the copies of the parent
    assert '<user>learn x</user>' in prompt

    with pytest.raises(TurnRefused) as error:
        _infer(tllm, agent, 'x', 'let me in', inner_id = 'workshop-1', user = 'Ursula', user_id = 'ursula', now = T + 30)
    assert error.value.code == SPEAKER

    observed = tllm.observe('a remark', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', user = 'Bot',
                            user_id = 'agent:bot', now = T + 40)
    assert observed['heard'] and observed['conv_id'] == 'dm~workshop-1'

def test_the_agent_proposes_the_end_of_its_inner_conversation(tllm, agent):
    _open(tllm, agent)
    out = _infer(tllm, agent, ['Done.' + call_xml('finish'), 'It is delivered.'], 'it works', inner_id = 'workshop-1',
                 now = T + 20, ** _user())
    assert [(e['event'], e['status'], e['inner_id']) for e in out['inner_events']] == [('finish', PENDING, 'workshop-1')]
    assert out['conv'].status == PENDING
    # the turn ends on the call : no pass follows its result, kept as the end of the answer
    assert len(tllm.model.calls) == 1 and out['predicted'] == 'Done.'
    result = out['session'].messages[-1].content[-1]
    assert result['type'] == 'tool_result' and get_translation(FinishTool.messages['proposed'], tllm.lang) in result['text']

    # a delivery already proposed waits : `finish` tells it, without ending the turn nor recording anything
    out = _infer(tllm, agent, ['Again.' + call_xml('finish'), 'It waits for Anna.'], 'propose it', inner_id = 'workshop-1',
                 now = T + 30, ** _user())
    assert 'inner_events' not in out and out['conv'].status == PENDING and len(tllm.model.calls) == 2
    assert 'already_proposed' in _prompts(tllm)[1] and out['predicted'].endswith('It waits for Anna.')

    # refused, the inner conversation is open again : `finish` proposes it again
    tllm.inner_event('refuse_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna', now = T + 40)
    out = _infer(tllm, agent, ['Fixed.' + call_xml('finish')], 'fix it', inner_id = 'workshop-1', now = T + 50, ** _user())
    assert [e['status'] for e in out['inner_events']] == [PENDING]

def test_finish_stays_callable_once_the_rounds_are_spent(tllm, agent):
    """ A tool ending the turn needs no pass after it : the last pass may call it, never another tool """
    _open(tllm, agent)
    replies = ['Try.' + call_xml('workshop', name = 'a'), 'Again.' + call_xml('workshop', name = 'b'), 'It suits me.' + call_xml('finish')]
    out = _infer(tllm, agent, replies, 'try it', inner_id = 'workshop-1', tools = [Workshop()], max_tool_rounds = 2,
                 last_round_notice = True, now = T + 20, ** _user())
    assert [e['status'] for e in out['inner_events']] == [PENDING] and len(tllm.model.calls) == 3
    # the notice of the last round names the tools still callable
    assert '`finish`' in _prompts(tllm)[-1].split('<tool_call>workshop')[-1]

def test_a_finish_refused_in_the_last_pass_is_answered(tllm, agent):
    """ The rounds spent, a `finish` refused (the delivery is not ready) does not end the turn : a pass without call
        answers its error, whether something was said before or not """
    class Never(Maker):
        def ready(self, ctx):
            return 'Too long.'

    tool = Never()
    _open_maker(tllm, agent, tool, name = 'x')
    for i, said in enumerate(('', 'I propose it.')):
        replies = [call_xml('missing'), said + call_xml('finish'), 'It is too long.' + call_xml('finish'), 'Never generated.']
        out = _infer(tllm, agent, replies, 'propose it', inner_id = 'workshop-1', tools = [tool], max_tool_rounds = 1,
                     last_round_notice = True, now = T + 20 + i, ** _user())
        assert len(tllm.model.calls) == 3 and out['predicted'].endswith('It is too long.')
        assert 'inner_events' not in out and [r['calls'][0]['name'] for r in out['tool_rounds']] == ['missing', 'finish']
        # its error is read, no tool is offered anymore
        result = _prompts(tllm)[-1].split('<tool_call>finish')[-1]
        assert 'Too long.' in result and '`finish`' not in result

def test_the_last_pass_drops_the_other_calls(tllm, agent):
    _open(tllm, agent)
    replies = ['Try.' + call_xml('finish_not', x = 1), 'Done.' + call_xml('abandon_not')]
    out = _infer(tllm, agent, replies, 'try it', inner_id = 'workshop-1', max_tool_rounds = 1, now = T + 20, ** _user())
    assert 'inner_events' not in out and len(tllm.model.calls) == 2 and out['predicted'].endswith('Done.')

def test_abandon_ends_the_turn(tllm, agent):
    _open(tllm, agent)
    out = _infer(tllm, agent, ['Let us stop.' + call_xml('abandon', reason = 'no api'), 'Bye.'], 'no api',
                 inner_id = 'workshop-1', now = T + 20, ** _user())
    assert [e['status'] for e in out['inner_events']] == ['abandoned']
    assert len(tllm.model.calls) == 1 and out['predicted'] == 'Let us stop.'

def test_an_aborted_turn_has_no_effect(tllm, agent, monkeypatch):
    """ The effects are applied at the commit : a turn aborted after its round opens nothing """
    _infer(tllm, agent, 'Hello!', 'hi', now = T, ** _user())
    monkeypatch.setattr(RequestController, 'finalize', lambda self, * args, ** kwargs: False)
    out = _infer(
        tllm, agent, 'Sure.' + call_xml('workshop', name = 'skill-x'), 'learn', tools = [Workshop()], now = T + 10, ** _user()
    )
    assert out['aborted'] and 'inner' not in out
    conv = tllm.conv_manager.get_conv(conv_id = 'dm', directory = agent)
    assert not conv.is_suspended and tllm.conv_manager.inner_ids(conv) == []


# ===================================================================================
#  resumption
# ===================================================================================

def _deliver(model, agent):
    model.inner_event('finish', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna', now = T + 40)
    return model.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                              by_name = 'Anna', tools = [Workshop()], now = T + 50)

def test_the_agent_reads_the_reason_of_an_event(tllm, agent):
    """ A refused delivery tells its reason in the inner conversation, an abandon gives its reason back with the outcome
        """
    out = _open(tllm, agent)
    tllm.inner_event('finish', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna', now = T + 20)
    tllm.inner_event('refuse_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                      by_name = 'Anna', reason = 'the tests fail', now = T + 30)
    inner = tllm.conv_manager.get_inner(out['conv'], 'workshop-1')
    message = inner.active_session.messages[-1]
    assert message.metadata['inner_event'] == 'refuse_close' and 'the tests fail' in message.text

    tllm.inner_event('abandon', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                      reason = 'not needed anymore', now = T + 40)
    out    = _infer(tllm, agent, 'Ok.', resume = True, tools = [Workshop()], now = T + 50)
    output = Workshop().output(
        InnerContext(out['conv'], lang = tllm.lang), Closing(status = 'abandoned', reason = 'not needed anymore')
    )
    assert output in out['session'].messages[-1].text

@pytest.mark.parametrize('mode', ['native', 'python'])
def test_the_resumption_continues_the_exchange(tllm, agent, mode):
    opened = _open(tllm, agent, mode = mode)
    message, answer = opened['session'].messages[-2 :]
    assert _deliver(tllm, agent)['status'] == DELIVERED

    out = _infer(tllm, agent, 'I learned x!', resume = {'result' : {'skill' : 'x'}}, tools = [Workshop()],
                 tool_mode = mode, now = T + 60)
    assert out['predicted'] == 'I learned x!'
    assert out['resumed'] == {'conv_id' : 'dm', 'inner_id' : 'workshop-1', 'name' : 'skill-x', 'status' : DELIVERED,
                              'call_id' : opened['inner']['call_id']}
    assert not out['conv'].is_suspended

    # the answer continues the suspended one : the call, then its outcome, in the same prompt
    prompt = _prompts(tllm)[0]
    # opened at T + 10, delivered at T + 50 : its session took 40 s
    output = Workshop().output(
        InnerContext(out['conv'], lang = tllm.lang), Closing(status = DELIVERED, result = {'skill' : 'x'}, duration = 40)
    )
    call   = prompt.index('<tool_call>workshop' if mode == 'native' else 'workshop(name = "skill-x")')
    assert prompt.index(output) > call and prompt.rstrip().endswith(('<assistant>', '```'))
    assert prompt.count('<user>learn x</user>') == 1

    user, message = message, out['session'].messages[-1]
    item    = message.content[0]
    assert item['type'] == 'tool_result' and item[VISIBLE] and item['id'] == opened['inner']['call_id']
    assert message.metadata['resumes'] == [str(answer.id)]
    # visible to the memories, never part of the answer
    assert output in message.text and out['predicted'] == 'I learned x!'
    assert answer_of(out['session'], user) is message

    inner = tllm.conv_manager.get_inner(out['conv'], 'workshop-1')
    assert inner.result == {'skill' : 'x'} and inner.active_session is None

    # afterwards, the exchange renders as a single answer
    _infer(tllm, agent, 'ok', 'next', now = T + 70, ** _user())
    prompt = _prompts(tllm)[0]
    assert '<assistant>Sure.\n' in prompt and 'I learned x!</assistant><user>next</user>' in prompt

def test_the_resumption_interrupts_an_active_inner_conversation(tllm, agent):
    _open(tllm, agent)
    out = _infer(tllm, agent, 'Never mind.', resume = True, now = T + 60)
    assert out['resumed']['status'] == INTERRUPTED
    inner = tllm.conv_manager.get_inner(out['conv'], 'workshop-1')
    assert inner.events[-1]['event'] == 'interrupt' and inner.active_session is None
    with pytest.raises(TurnRefused) as error:
        _infer(tllm, agent, 'x', 'hello', inner_id = 'workshop-1', now = T + 70, ** _user())
    assert error.value.code == INNER_CLOSED

def test_an_inner_conversation_survives_a_restart(tllm, agent):
    _open(tllm, agent)
    tllm.conv_manager = ConversationManager()
    _infer(tllm, agent, 'I need x.', 'go', inner_id = 'workshop-1', now = T + 20, ** _user())
    tllm.conv_manager = ConversationManager()
    _deliver(tllm, agent)
    tllm.conv_manager = ConversationManager()
    with pytest.raises(ConversationSuspended):
        _infer(tllm, agent, 'x', 'hello', now = T + 55, ** _user())
    out = _infer(tllm, agent, 'Learned.', resume = True, now = T + 60)
    assert out['resumed']['status'] == DELIVERED and out['predicted'] == 'Learned.'
    assert [t['status'] for t in tllm.inner_conversations(conv_id = 'dm', directory = agent)['inner_conversations']] == [DELIVERED]

def test_the_same_name_opens_the_same_inner_conversation_again(tllm, agent):
    first = _open(tllm, agent)
    _infer(tllm, agent, 'Ok.', resume = True, now = T + 60)
    again = _infer(tllm, agent, 'Again.' + call_xml('workshop', name = 'skill-x'), 'improve x', tools = [Workshop()],
                   roles = {'admin' : ['anna']}, now = T + 70, ** _user())
    assert again['inner']['inner_id'] == 'workshop-1' and again['inner']['call_id'] != first['inner']['call_id']
    inner = tllm.conv_manager.get_inner(again['conv'], 'workshop-1')
    assert len(inner.session_ids) == 2 and inner.active_session.metadata['anchor'] == again['inner']['call_id']

    # its id opens it too, a name of nothing opens a new inner conversation
    _infer(tllm, agent, 'Ok.', resume = True, tools = [Workshop()], now = T + 80)
    by_id = _infer(tllm, agent, 'Back.' + call_xml('workshop', name = 'workshop-1'), 'again', tools = [Workshop()],
                   roles = {'admin' : ['anna']}, now = T + 90, ** _user())
    assert by_id['inner']['inner_id'] == 'workshop-1'
    _infer(tllm, agent, 'Ok.', resume = True, tools = [Workshop()], now = T + 100)
    other = _infer(tllm, agent, 'New.' + call_xml('workshop', name = 'skill-y'), 'learn y', tools = [Workshop()],
                   roles = {'admin' : ['anna']}, now = T + 110, ** _user())
    assert other['inner']['inner_id'] == 'workshop-2' and other['inner']['name'] == 'skill-y'


class Maker(InnerTool):
    """ A tool whose inner conversations are named by what they make (`made`), delivered or not """
    name    = 'workshop'
    key     = 'name'
    policy  = InnerPolicy(approve_close = ('admin', ))

    def __init__(self, ** kwargs):
        super().__init__(** kwargs)
        self.made, self.fail, self.delivered, self.opened = None, None, [], []
        self.text = 'v1'
        self.notes, self.untried, self.called = [], None, set()
        self.prompt = None

    def call(self, name : str = None):
        return self.open_inner(name = name)

    def inner_name(self, ctx):
        return super().inner_name(ctx) or self.made

    def on_open(self, ctx):
        self.opened.append(ctx.inner.inner_id)

    def workspace(self, ctx):
        return '/work/{}'.format(ctx.inner.inner_id)

    def agent_resources(self, ctx):
        return {'repository' : '/work', 'path' : []}

    def preview(self, ctx):
        return View(self.made or 'Nothing')

    def editable(self, ctx):
        return [EditableText('text', self.text, max_length = 20)]

    def edit(self, ctx, edits):
        self.text = edits['text']

    def deliver(self, ctx):
        if self.fail: raise DeliveryRefused(self.fail)
        self.delivered.append(ctx.inner.name)
        return {'made' : ctx.inner.name, 'description' : 'what it does'}

    def outcome(self, ctx):
        return {'made' : ctx.inner.name, 'delivered' : False}

    def notices(self, ctx):
        return [Notice(key, text) for key, text in self.notes]

    def ready(self, ctx):
        self.called = set(ctx.calls)
        return None if self.untried is None or self.untried in self.called else 'Try {} first.'.format(self.untried)

    def finish_prompt(self, ctx):
        return self.prompt

def _open_maker(model, agent, tool, name = None):
    _infer(model, agent, 'Hello!', 'hi', now = T, ** _user())
    call = call_xml('workshop', name = name) if name else call_xml('workshop')
    return _infer(model, agent, 'Sure.' + call, 'make x', tools = [tool], roles = {'admin' : ['anna']},
                  now = T + 10, ** _user())

def test_an_inner_conversation_is_named_by_its_tool_once(tllm, agent):
    tool = Maker()
    out  = _open_maker(tllm, agent, tool)
    inner = tllm.conv_manager.get_inner(out['conv'], 'workshop-1')
    assert inner.name is None and inner.label == 'workshop-1' and tool.opened == ['workshop-1']

    # a heard message without the tool names nothing, with it the inner conversation takes the name of what was made
    tllm.observe('step', conv_id = 'dm', inner_id = 'workshop-1', directory = agent, now = T + 20, ** _user())
    assert inner.name is None
    tool.made = 'weather'
    heard = tllm.observe('done', conv_id = 'dm', inner_id = 'workshop-1', directory = agent, now = T + 30,
                         tools = [tool], ** _user())
    assert heard['name'] == 'weather' and inner.name == 'weather'
    # a name is kept
    tool.made = 'rain'
    _infer(tllm, agent, 'ok', 'go', inner_id = 'workshop-1', tools = [tool], now = T + 40, ** _user())
    assert inner.name == 'weather'
    assert tllm.conv_manager.get_inner(ConversationManager().get_conv(conv_id = 'dm', directory = agent), 'workshop-1')

def test_the_tool_delivers_its_inner_conversation(tllm, agent):
    tool = Maker()
    _open_maker(tllm, agent, tool, name = 'weather')
    view = tllm.inner_conversations(conv_id = 'dm', directory = agent, tools = [tool])['inner_conversations'][0]
    assert view['name'] == 'weather' and view['workspace'] == '/work/workshop-1'
    assert view['resources'] == {'repository' : '/work', 'path' : []}
    assert view['reviewable'] and view['review'] is None
    assert not tllm.inner_conversations(conv_id = 'dm', directory = agent)['inner_conversations'][0]['reviewable']

    # an approval refused by the policy delivers nothing
    with pytest.raises(TurnRefused):
        tllm.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'ursula',
                          tools = [tool], now = T + 15)
    assert tool.delivered == []

    tool.fail = 'the tests fail'
    failed = tllm.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                               by_name = 'Anna', tools = [tool], now = T + 20)
    assert failed['status'] == OPEN and failed['event']['event'] == 'delivery_failed'
    assert failed['event']['reason'] == 'the tests fail' and failed['event']['by'] is None
    inner = tllm.conv_manager.get_inner(ConversationManager().get_conv(conv_id = 'dm', directory = agent), 'workshop-1')
    message = inner.active_session.messages[-1]
    assert message.metadata['inner_event'] == 'delivery_failed' and 'the tests fail' in message.text

    tool.fail = None
    done = tllm.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                             tools = [tool], now = T + 30)
    assert done['status'] == DELIVERED and tool.delivered == ['weather']
    out = _infer(tllm, agent, 'Done.', resume = True, tools = [tool], now = T + 40)
    assert out['resumed']['name'] == 'weather'
    result = out['session'].messages[-1].content[0]
    assert '"made": "weather"' in result['text'] and 'workshop(' not in result['text']

def test_an_inner_conversation_is_never_delivered_without_its_tool(tllm, agent):
    """ The tool of an inner conversation is not given (e.g. removed from the configuration) : an approved delivery
        fails, and a proposal without approver too — the inner conversation stays open, its tool named in the reason """
    tool = Maker()
    _open_maker(tllm, agent, tool, name = 'weather')
    failed = tllm.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                               now = T + 20)
    assert failed['status'] == OPEN and failed['event']['event'] == 'delivery_failed'
    assert 'workshop' in failed['event']['reason'] and tool.delivered == []
    done = tllm.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                             tools = [tool], now = T + 30)
    assert done['status'] == DELIVERED and tool.delivered == ['weather']

class _Publisher(Maker):
    """ A tool whose delivery writes its state, then fails """
    def deliver(self, ctx):
        ctx.state.update(published = ['first'])
        raise DeliveryRefused('the second target fails')

def test_what_a_delivery_writes_in_its_state_is_saved_at_once(tllm, agent):
    """ Each change of the state during a delivery is on disk before the delivery ends (a crash never loses it) """
    tool  = _Publisher()
    _open_maker(tllm, agent, tool, name = 'weather')
    saved = []
    original = tllm.conv_manager.save
    def save(conv, * sessions):
        if conv.is_inner: saved.append(dict(conv.state or {}))
        return original(conv, * sessions)
    tllm.conv_manager.save = save
    try:
        failed = tllm.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1',
                                   by = 'anna', tools = [tool], now = T + 20)
    finally:
        tllm.conv_manager.save = original
    assert failed['event']['event'] == 'delivery_failed' and saved[0] == {'published' : ['first']}
    inner = tllm.conv_manager.get_inner(ConversationManager().get_conv(conv_id = 'dm', directory = agent), 'workshop-1')
    assert inner.state == {'published' : ['first']}

def test_the_context_of_an_inner_conversation_reads_its_time_zone(tllm, agent):
    tool = Maker()
    out  = _open_maker(tllm, agent, tool, name = 'weather')
    inner = tllm.conv_manager.get_inner(out['conv'], 'workshop-1')
    assert tllm._inner_ctx(inner).timezone is None
    inner.timezone = 'Europe/Brussels'
    assert tllm._inner_ctx(inner).timezone == 'Europe/Brussels'
    inner.timezone = 'Not/AZone'
    assert tllm._inner_ctx(inner).timezone is None

def test_a_proposal_without_approver_is_not_delivered_without_its_tool(tllm, agent):
    tool = Maker(policy = InnerPolicy())
    _open_maker(tllm, agent, tool, name = 'weather')
    out = _infer(tllm, agent, ['Done.' + call_xml('finish'), 'ok'], 'it works', inner_id = 'workshop-1', now = T + 20,
                 ** _user())
    assert [(e['event'], e['status']) for e in out['inner_events']] == [('delivery_failed', OPEN)]
    assert tool.delivered == [] and out['conv'].result is None

class _BrokenReview(Maker):
    """ A tool whose review fails """
    def review(self, ctx):
        raise RuntimeError('boom')

def test_an_approval_whose_review_fails_is_refused(tllm, agent):
    """ The review of an approval is made first : a review the tool fails to make refuses it (`review_failed`), nothing
        delivered — listed with its failure, the delivery reviewable — while asking for changes stays possible """
    from models.nlu.conversations import REVIEW_FAILED

    tool = _BrokenReview()
    _open_maker(tllm, agent, tool, name = 'weather')
    tllm.inner_event('finish', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna', now = T + 15)
    listed = tllm.inner_conversations(conv_id = 'dm', directory = agent, tools = [tool], review = True)
    view   = listed['inner_conversations'][0]
    assert view['reviewable'] and view['review']['error'] and view['review']['version'] is None

    with pytest.raises(TurnRefused) as error:
        tllm.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                          tools = [tool], now = T + 20)
    assert error.value.code == REVIEW_FAILED and tool.delivered == []
    inner = tllm.conv_manager.get_inner(ConversationManager().get_conv(conv_id = 'dm', directory = agent), 'workshop-1')
    assert inner.status == PENDING and inner.events[-1]['event'] == 'finish'

    refused = tllm.inner_event('refuse_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                                tools = [tool], now = T + 30)
    assert refused['status'] == OPEN

def test_a_failing_reviewable_lists_the_delivery_as_reviewable(tllm, agent):
    class _Unsure(Maker):
        def reviewable(self, ctx):
            raise RuntimeError('boom')

    tool = _Unsure()
    _open_maker(tllm, agent, tool, name = 'weather')
    assert tllm.inner_conversations(conv_id = 'dm', directory = agent, tools = [tool])['inner_conversations'][0]['reviewable']

class _SkillMaker(Maker):
    """ A tool working on the skills : the library of the request given by the model """
    requires    = ('skills', )
    skills      = None

    def workspace(self, ctx):
        return self.skills.directory if self.skills is not None else None

    def deliver(self, ctx):
        self.delivered.append(self.skills.root if self.skills is not None else None)
        return {'made' : ctx.inner.name}

def test_the_tool_of_an_inner_conversation_is_given_the_skills_of_the_request(tllm, agent, tmp_path):
    from models.nlu.tools.skills import SkillLibrary

    tool   = _SkillMaker()
    skills = {'directory' : str(tmp_path / 'skills')}
    _open_maker(tllm, agent, tool, name = 'weather')
    try:
        view = tllm.inner_conversations(conv_id = 'dm', directory = agent, tools = [tool], skills = skills)['inner_conversations'][0]
        assert view['workspace'] == str(tmp_path / 'skills')
        assert tllm.inner_conversations(conv_id = 'dm', directory = agent, tools = [tool])['inner_conversations'][0]['workspace'] is None
        tllm.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                          tools = [tool], skills = skills, now = T + 30)
        # a copy of the configured tool holds it, never the tool itself
        assert tool.delivered == [str(tmp_path / 'skills')] and tool.skills is None
    finally:
        SkillLibrary.release()

def test_an_inner_conversation_closed_without_delivery_gives_the_outcome_of_its_tool(tllm, agent):
    tool = Maker()
    _open_maker(tllm, agent, tool)
    tool.made = 'weather'
    out = _infer(tllm, agent, 'Stopped.', resume = True, tools = [tool], now = T + 40)
    inner = tllm.conv_manager.get_inner(out['conv'], 'workshop-1')
    assert out['resumed']['status'] == INTERRUPTED and inner.name == 'weather'
    assert inner.result == {'made' : 'weather', 'delivered' : False}
    # the outcome is given back to the parent
    assert '"delivered": false' in out['session'].messages[-1].content[0]['text']

def test_a_proposal_without_approver_is_delivered_by_the_tool(tllm, agent):
    tool = Maker(policy = InnerPolicy())
    _open_maker(tllm, agent, tool, name = 'weather')
    out = _infer(tllm, agent, ['Done.' + call_xml('finish'), 'ok'], 'it works', inner_id = 'workshop-1', tools = [tool],
                 now = T + 20, ** _user())
    assert [e['status'] for e in out['inner_events']] == [DELIVERED] and tool.delivered == ['weather']
    assert out['conv'].result == {'made' : 'weather', 'description' : 'what it does'}

    tool2 = Maker(policy = InnerPolicy())
    tool2.fail = 'broken'
    _infer(tllm, agent, 'Ok.', resume = True, tools = [tool], now = T + 30)
    _infer(tllm, agent, 'Again.' + call_xml('workshop', name = 'weather'), 'again', tools = [tool2],
           roles = {'admin' : ['anna']}, now = T + 40, ** _user())
    out = _infer(tllm, agent, ['Done.' + call_xml('finish'), 'ok'], 'go', inner_id = 'workshop-1', tools = [tool2],
                 now = T + 50, ** _user())
    assert [(e['event'], e['status']) for e in out['inner_events']] == [('delivery_failed', OPEN)]


# ===================================================================================
#  memories
# ===================================================================================

def _write_summaries(inner_id, session_id, texts):
    path = os.path.join(get_memory_path(inner_id, 'summaries', session_id), 'summaries')
    os.makedirs(path, exist_ok = True)
    with open(os.path.join(path, 'data.jsonl'), 'w') as file:
        for i, text in enumerate(texts):
            record = {'id' : 'summary:{}'.format(i), 'messages' : [], 'text' : text, 'session' : session_id}
            file.write(json.dumps(record) + '\n')

def test_the_memories_see_the_exchange_once_resumed(tllm, agent):
    recorder = _Recorder()
    memory   = MemoryList([recorder])
    _infer(tllm, agent, 'Hello!', 'hi', now = T, memory = memory, ** _user())
    opened = _infer(tllm, agent, 'Sure.' + call_xml('workshop', name = 'skill-x'), 'learn x', tools = [Workshop()],
                    roles = {'admin' : ['anna']}, now = T + 10, memory = memory, ** _user())
    names = [name for name, _ in recorder.events]
    assert names.count('turn_begin') == 2 and names.count('turn_end') == 1
    message = opened['session'].messages[-2]

    inner = tllm.conv_manager.get_inner(opened['conv'], 'workshop-1')
    _write_summaries(inner, inner.active_session.id, ['one', 'two', 'three'])
    recorder.events.clear()

    out = _infer(tllm, agent, 'Learned.', resume = True, now = T + 60, memory = memory)
    names = [name for name, _ in recorder.events]
    assert names == ['turn_begin', 'summary', 'summary', 'summary', 'turn_end']
    summaries = [data for name, data in recorder.events if name == 'summary']
    assert [s['id'] for s in summaries] == ['workshop-1/summary:0', 'workshop-1/summary:1', 'workshop-1/summary:2']
    assert summaries[0]['inner_id'] == 'workshop-1' and summaries[0]['inner_session'] == inner.session_ids[-1]
    # the turn of the exchange : its user message, the answer of the resumption
    turn = recorder.events[-1][1]
    assert turn.message is message and turn.pred == 'Learned.'
    # the last summaries of the inner conversation are part of its outcome (`summaries = 2` by default)
    item = out['session'].messages[-1].content[0]
    assert '- two' in item['text'] and '- three' in item['text'] and '- one' not in item['text']

def test_an_inner_conversation_turn_is_never_admitted(tllm, agent, monkeypatch):
    _open(tllm, agent)
    def refuse(* args, ** kwargs): raise AssertionError('an inner conversation is never admitted')
    monkeypatch.setattr(tllm.memory_manager, 'admit', refuse)
    out = _infer(
        tllm, agent, 'ok', 'go', inner_id = 'workshop-1', now = T + 20, memory = MemoryList([_Recorder()]), ** _user()
    )
    assert out['predicted'] == 'ok'

def test_the_session_of_an_inner_conversation_is_announced_to_its_memories(tllm, agent):
    _open(tllm, agent)
    recorder = _Recorder()
    _infer(tllm, agent, 'ok', 'go', inner_id = 'workshop-1', now = T + 20, memory = MemoryList([recorder]), ** _user())
    assert [name for name, _ in recorder.events][: 2] == ['session_open', 'turn_begin']
    recorder.events.clear()
    _infer(tllm, agent, 'ok', 'again', inner_id = 'workshop-1', now = T + 30, memory = MemoryList([recorder]), ** _user())
    assert 'session_open' not in [name for name, _ in recorder.events]

def test_the_notices_of_its_tool_are_heard_once_before_the_next_message(tllm, agent):
    """ What the tool of an inner conversation tells its agent (`notices`) : heard once per key, right before the next
        message of the inner conversation (a heard message or a turn), given to the memories first — never told again
        """
    tool = Maker()
    out  = _open_maker(tllm, agent, tool)
    session = tllm.conv_manager.get_inner(out['conv'], 'workshop-1').active_session
    recorder = _Recorder()
    tool.notes = [('ready:x', '[x is ready : call `x()`.]')]
    tllm.observe('x is written', conv_id = 'dm', inner_id = 'workshop-1', directory = agent, now = T + 20, tools = [tool],
                 memory = MemoryList([recorder]), ** _user())
    texts = [message.text for message in session.messages if not message.copied_from]
    assert texts[-2 :] == ['[x is ready : call `x()`.]', 'x is written']
    assert session.messages[-2].metadata == {'heard' : True, 'inner_notice' : 'ready:x'}
    heard = [data.text for name, data in recorder.events if name == 'message_heard']
    assert heard == ['[x is ready : call `x()`.]', 'x is written'] and recorder.events[0][0] == 'session_open'

    # a key is heard once : a new one comes before the message of the next turn, which renders it
    tool.notes.append(('ready:y', '[y is ready.]'))
    recorder.events.clear()
    _infer(tllm, agent, 'ok', 'try them', inner_id = 'workshop-1', tools = [tool], now = T + 30,
           memory = MemoryList([recorder]), ** _user())
    texts = [message.text for message in session.messages if not message.copied_from]
    assert texts.count('[x is ready : call `x()`.]') == 1 and texts[-3 :] == ['[y is ready.]', 'try them', 'ok']
    assert _prompts(tllm)[0].index('[y is ready.]') < _prompts(tllm)[0].index('try them')
    names = [name for name, _ in recorder.events]
    assert names.index('message_heard') < names.index('turn_begin') and 'session_open' not in names
    # without its tool, nothing
    tllm.observe('later', conv_id = 'dm', inner_id = 'workshop-1', directory = agent, now = T + 40, ** _user())
    assert [message.text for message in session.messages][-1] == 'later'

def test_finish_waits_for_what_its_tool_requires(tllm, agent):
    """ `finish` refused while the tool of the inner conversation says why (`ready`, the tools called since the
        opening) : an error, the turn goes on — accepted once the call was made, in a previous turn or earlier in the
        same one """
    from models.nlu.tools import Tool

    class Echo(Tool):
        name = 'echo'
        description = 'Echoes'
        def call(self):
            return 'echo'

    tool = Maker()
    _open_maker(tllm, agent, tool, name = 'x')
    tool.untried = 'echo'
    out = _infer(tllm, agent, ['Done.' + call_xml('finish'), 'I try it first.'], 'propose it', inner_id = 'workshop-1',
                 tools = [tool, Echo()], now = T + 20, ** _user())
    assert 'inner_events' not in out and out['conv'].status == OPEN and 'Try echo first.' in _prompts(tllm)[1]

    # the call made earlier in the turn : accepted
    out = _infer(tllm, agent, ['Let me try.' + call_xml('echo'), 'It works.' + call_xml('finish')], 'try then propose',
                 inner_id = 'workshop-1', tools = [tool, Echo()], now = T + 30, ** _user())
    assert [e['status'] for e in out['inner_events']] == [PENDING] and 'echo' in tool.called

def test_finish_without_a_word_asks_for_the_last_words(tllm, agent):
    """ `finish` called before any text in the turn, its tool asking for the last words (`finish_prompt`) : the result
        of the call is that prompt, and one last pass follows it, without any call — once the rounds are spent too """
    from models.nlu.tools import Tool

    class Echo(Tool):
        name = 'echo'
        description = 'Echoes'
        def call(self):
            return 'echo'

    tool = Maker()
    _open_maker(tllm, agent, tool, name = 'x')
    tool.prompt = 'Sent : how did it go?'
    replies = [call_xml('echo'), call_xml('finish'), 'It went well.' + call_xml('echo'), 'Never generated.']
    out = _infer(tllm, agent, replies, 'try then propose', inner_id = 'workshop-1', tools = [tool, Echo()],
                 max_tool_rounds = 1, now = T + 20, ** _user())
    assert [e['status'] for e in out['inner_events']] == [PENDING] and len(tllm.model.calls) == 3
    assert out['predicted'] == 'It went well.'
    last = _prompts(tllm)[-1]
    assert 'Sent : how did it go?' in last and get_translation(FinishTool.messages['proposed'], tllm.lang) not in last
    # the call of the last words is never run
    assert [r['calls'][0]['name'] for r in out['tool_rounds']] == ['echo', 'finish']

    # a word said before the call : the turn ends on it
    tllm.inner_event('refuse_close', conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna', now = T + 30)
    out = _infer(tllm, agent, ['Fixed.' + call_xml('finish'), 'Never generated.'], 'propose it', inner_id = 'workshop-1',
                 tools = [tool, Echo()], now = T + 40, ** _user())
    assert len(tllm.model.calls) == 1 and out['predicted'] == 'Fixed.'

def test_finish_is_an_agent_tool():
    assert FinishTool().name == 'finish'


# ===================================================================================
#  what the consumer of a request learns
# ===================================================================================

class _Events:
    """ A `request_manager` recording the events of the turn (`Turn.notify`) """
    def __init__(self):
        self.events = []

    def __call__(self, item, request_id = None):
        return True

    def notify(self, event, request_id = None):
        self.events.append(event)
        return True

    def is_aborted(self, request_id):
        return False

    def pop(self, request_id):
        pass

def test_the_answer_of_the_call_names_its_inner_conversation(tllm, agent):
    class Unnamed(Workshop):
        key = None

        def call(self, name : str = None):
            return self.open_inner()

    _infer(tllm, agent, 'Hello!', 'hi', now = T, ** _user())
    out = _infer(tllm, agent, 'Sure.' + call_xml('workshop', name = 'skill-x'), 'learn x', now = T + 10,
                 tools = [Unnamed()], roles = {'admin' : ['anna']}, ** _user())
    assert out['inner']['inner_id'] == 'workshop-1' and out['inner']['name'] is None
    assert out['session'].messages[-1].metadata['suspended']['inner_id'] == 'workshop-1'

def test_the_resumption_tells_its_consumer(tllm, agent):
    opened = _open(tllm, agent)
    _deliver(tllm, agent)
    events = _Events()
    out = _infer(tllm, agent, 'Learned.', resume = True, now = T + 60, request_manager = events, request_id = 'r')

    assert events.events[0] == {'action' : 'closing', 'target' : 'workshop-1'}
    assert events.events[-1] == {'resumed' : out['resumed']}
    assert out['session'].messages[-1].metadata['call_id'] == opened['inner']['call_id']

def test_the_consumer_learns_the_display_before_the_commit(tllm, agent):
    """ Each round of calls changing the state tells what the clients show, a round changing nothing tells nothing """
    class Game(Board):
        requires    = ()

    tool = Game()
    _infer(tllm, agent, 'Hello!', 'hi', now = T, ** _user())
    _infer(tllm, agent, 'Sure.' + call_xml('board'), 'play', tools = [tool], roles = {'admin' : ['anna']}, now = T + 10, ** _user())
    events = _Events()
    out = _infer(tllm, agent, ['E4.' + call_xml('play', move = 'e4'), 'Then.' + call_xml('play', move = 'd4'), 'Your turn.'],
                 'start', inner_id = 'board-1', tools = [tool], now = T + 20, request_manager = events, request_id = 'r', ** _user())
    told = [event['inner_display'] for event in events.events if 'inner_display' in event]
    assert [(e['conv_id'], e['inner_id'], e['display']['blocks'][0]['text']) for e in told] == [
        ('dm', 'board-1', 'moves : 1'), ('dm', 'board-1', 'moves : 2')
    ]
    assert out['conv'].state == {'moves' : ['e4', 'd4']}

def test_the_families_of_the_tools_are_declared_to_the_agent(tllm, agent):
    from models.nlu.memory.cards.inner import declared_families, release_families

    class Learn(Workshop):
        policy  = InnerPolicy(family = {'name' : 'skill', 'kind' : 'skill'})

    try:
        _infer(tllm, agent, 'Hello!', 'hi', now = T, tools = [Learn()], memory = {'session_memory' : {}}, ** _user())
        assert declared_families(agent) == [{'name' : 'skill', 'kind' : 'skill'}]
    finally:
        release_families(agent)

def test_the_consumer_learns_the_inner_conversation_before_the_end_of_the_request(tllm, agent):
    events = _Events()
    opened = _open(tllm, agent, request_manager = events, request_id = 'r')
    assert events.events == [{'inner' : opened['inner']}]

def test_the_consumer_learns_what_is_already_persisted(tllm, agent):
    """ The consumer reads the disk as soon as it is told : the opening, the events the agent decided and the resumption
        are saved before their notification """
    class Reader(_Events):
        def notify(self, event, request_id = None):
            parent = Conversation.load(agent, 'dm')
            inner  = InnerConversation.load_inner(agent, 'dm', 'workshop-1')
            self.events.append((next(iter(event)), inner.status, parent.is_suspended))
            return True

    def told(reader):
        return [event for event in reader.events if event[0] in ('inner', 'inner_events', 'resumed')]

    opening, finish, abandon, resumption = Reader(), Reader(), Reader(), Reader()
    _open(tllm, agent, request_manager = opening, request_id = 'r1')
    for i, (events, tool) in enumerate(((finish, 'finish'), (abandon, 'abandon'))):
        _infer(tllm, agent, 'Ok.' + call_xml(tool), 'go', inner_id = 'workshop-1', tools = [Workshop()],
               now = T + 20 + i, request_manager = events, request_id = tool, ** _user())
    _infer(tllm, agent, 'Bye.', resume = True, now = T + 60, request_manager = resumption, request_id = 'r2')

    assert told(opening) == [('inner', OPEN, True)]
    assert told(finish) == [('inner_events', PENDING, True)]
    assert told(abandon) == [('inner_events', ABANDONED, True)]
    assert told(resumption) == [('resumed', ABANDONED, False)]


def test_a_resumption_never_opens_another_inner_conversation(tllm, agent):
    """ The answer of a resumption may not call a tool opening an inner conversation : it is not offered """
    _open(tllm, agent)
    _deliver(tllm, agent)
    out = _infer(tllm, agent, ['Encore !' + call_xml('workshop', name = 'skill-y'), 'Bon.'], resume = True,
                 tools = [Workshop()], roles = {'admin' : ['anna']}, now = T + 60)
    assert 'inner' not in out and not out['conv'].is_suspended

def test_an_approver_edits_the_delivery(tllm, agent):
    """ The review of a delivery read on demand, its version checked, the edits written before the delivery : the event
        journals their differences and the agent learns what was edited, never the differences """
    tool = Maker()
    _open_maker(tllm, agent, tool, name = 'weather')
    review = tllm.inner_conversations(conv_id = 'dm', directory = agent, tools = [tool], inner_id = 'workshop-1', review = True)
    review = review['inner_conversations'][0]['review']
    assert review['preview']['title'] == 'Nothing' and [f['key'] for f in review['editable']] == ['text'] and review['version']

    def event(name, ** kwargs):
        return tllm.inner_event(name, conv_id = 'dm', directory = agent, inner_id = 'workshop-1', by = 'anna',
                                 by_name = 'Anna', tools = [tool], now = T + 20, ** kwargs)

    # an edit refused by the tool, a stale review, an edit with another event : nothing written nor recorded
    for kwargs, code in (
        ({'edits' : {'text' : 'x' * 30}}, 'edits_invalid'), ({'edits' : {'other' : 'x'}}, 'edits_invalid'),
        ({'reviewed' : 'stale'}, 'review_stale')
    ):
        with pytest.raises(TurnRefused) as error:
            event('approve_close', ** kwargs)
        assert error.value.code == code
    with pytest.raises(TurnRefused):
        event('interrupt', edits = {'text' : 'v2'})
    assert tool.text == 'v1' and tool.delivered == []

    done = event('approve_close', edits = {'text' : 'v2'}, reviewed = review['version'])
    assert done['status'] == DELIVERED and tool.text == 'v2' and tool.delivered == ['weather']
    assert list(done['event']['edits']) == ['text'] and '+v2' in done['event']['edits']['text']
    assert done['event']['edited_by'] == 'anna'
    inner_id = tllm.conv_manager.get_inner(ConversationManager().get_conv(conv_id = 'dm', directory = agent), 'workshop-1')
    message = inner_id.active_session.messages[-1]
    assert '`text`' in message.text and 'Anna' in message.text and '+v2' not in message.text


# ===================================================================================
#  the hooks of an inner conversation : its tools, its context, its state, its events, its view
# ===================================================================================

class Board(InnerTool):
    """ A tool keeping a board in the state of its inner conversation : a move by its tool `play`, the board shown to
        the agent (`context`) and to the clients (`display`), the events it hears, the resource it requires """
    name    = 'board'
    requires    = ('skills', )
    skills  = None
    policy  = InnerPolicy(approve_close = ('admin', ))

    def __init__(self, ** kwargs):
        super().__init__(** kwargs)
        self.heard = []

    def call(self):
        return self.open_inner()

    def on_open(self, ctx):
        self.heard.append(('open', self.skills is not None))
        ctx.state.update(moves = [])

    def on_approve_close(self, ctx, record):
        self.heard.append(('approve_close', record['by']))

    def on_close(self, ctx):
        self.heard.append(('close', ctx.inner.status))

    def tools(self, ctx):
        from models.nlu.tools import tool

        @tool(en = 'Plays a move')
        def play(move : str):
            ctx.state.update(moves = list(ctx.state.get('moves', [])) + [move])
            return 'played'
        return [play]

    def agent_view(self, ctx):
        return 'BOARD: {}'.format(' '.join(ctx.state.get('moves', [])) or 'empty')

    def display(self, ctx):
        return View('Board', ['moves : {}'.format(len(ctx.state.get('moves', [])))])

    def deliver(self, ctx):
        return {'moves' : list(ctx.state['moves'])}

def test_the_tools_the_context_and_the_state_of_a_inner_conversation(tllm, agent, tmp_path):
    """ The tools of the inner conversation offered to its agent, its board in the last message, the moves written in
        its state at the commit, the opening told with the resources of the request, its events and its close told to
        its tool """
    from models.nlu.tools.skills import SkillLibrary

    tool, skills = Board(), {'directory' : str(tmp_path / 'skills')}
    try:
        _infer(tllm, agent, 'Hello!', 'hi', now = T, ** _user())
        _infer(tllm, agent, 'Sure.' + call_xml('board'), 'play', tools = [tool], skills = skills,
               roles = {'admin' : ['anna']}, now = T + 10, ** _user())
        assert tool.heard == [('open', True)]
        inner = tllm.conv_manager.get_inner(ConversationManager().get_conv(conv_id = 'dm', directory = agent), 'board-1')
        assert inner.state == {'moves' : []}

        out = _infer(tllm, agent, ['E4.' + call_xml('play', move = 'e4'), 'Your turn.'], 'start', inner_id = 'board-1',
                     tools = [tool], skills = skills, now = T + 20, _add_prompts = True, ** _user())
        assert 'BOARD: empty' in _prompts(tllm)[0] and _prompts(tllm)[0].index('BOARD: empty') < _prompts(tllm)[0].index('start')
        assert out['conv'].state == {'moves' : ['e4']}
        view = tllm.inner_conversations(conv_id = 'dm', directory = agent, tools = [tool], skills = skills)['inner_conversations'][0]
        assert view['state'] == {'moves' : ['e4']} and view['display'] == Board().display(InnerContext(out['conv'])).to_dict()

        # the board of the next turn
        _infer(tllm, agent, 'Ok.', 'next', inner_id = 'board-1', tools = [tool], skills = skills, now = T + 30,
               _add_prompts = True, ** _user())
        assert 'BOARD: e4' in _prompts(tllm)[0]

        tllm.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'board-1', by = 'anna',
                          tools = [tool], skills = skills, now = T + 40)
        assert ('approve_close', 'anna') in tool.heard
        out = _infer(tllm, agent, 'Done.', resume = True, tools = [tool], skills = skills, now = T + 50)
        assert tool.heard[-1] == ('close', DELIVERED) and '"moves": ["e4"]' in out['session'].messages[-1].content[0]['text']
    finally:
        SkillLibrary.release()

def test_the_context_of_an_inner_conversation_joins_an_ordered_last_message(tllm, agent):
    """ A configuration ordering the blocks of the last message without it : the block of the inner conversation comes
        last """
    tool = Board()
    _infer(tllm, agent, 'Hello!', 'hi', now = T, ** _user())
    _infer(tllm, agent, 'Sure.' + call_xml('board'), 'play', tools = [tool], roles = {'admin' : ['anna']},
           now = T + 10, ** _user())
    _infer(tllm, agent, 'Ok.', 'start', inner_id = 'board-1', tools = [tool], now = T + 20, last_message_order = [],
           _add_prompts = True, ** _user())
    assert 'BOARD: empty' in _prompts(tllm)[0]
