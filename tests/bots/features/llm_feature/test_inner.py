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

""" Tests for :mod:`bots.features.llm_feature.inner` : the inner conversations on the side of the bot — the call opening
one (its clients told, its conversation suspended), the exchanges held until the resumption, the actions of the people,
the resumption, the idle timeout and the agents taking part. The model is a fake (its stream, its actions) and the disk
is replaced by the views of the test. """

import asyncio
import dataclasses

from types import SimpleNamespace

import pytest

from bots.core.events import (
    AGENT_ACTIVITY, ASSISTANT, CHANGED, DONE, ERROR, INNER_BUSY, INNER_EDITS, INNER_REVIEW, INNER_STALE, INNER_STATUS,
    IN_INNER, OPENED, QUEUED, RESUMED, RUNNING, UNAUTHORIZED, USER, Activity, ExchangeStatus, InnerEvent, MessageEvent
)
from bots.core.exchange import ExchangeError
from bots.core.resources import ResourceManager
from bots.features.llm_feature import inner as inner_module
from bots.features.llm_feature.inner import AgentMember, InnerConversations
from bots.features.profiles import PROFILES
from bots.features.text_chat import TextChat
from models.nlu.conversations import TurnRefused
from tests.bots._helpers import FakeModel, RecordingBot, make_message

END_OF_STREAM   = None
CALL    = 'call_1'

def _view(status, ** kwargs):
    return {
        'inner' : 'skill-x', 'status' : status, 'tool' : 'learn', 'description' : 'learn x', 'exchange_id' : None,
        'speakers' : ['anna'], 'approvers' : {'open' : None, 'close' : ['anna']}, 'agents' : [], 'idle_timeout' : None,
        ** kwargs
    }

class FakeLLM(FakeModel):
    """ The `LLMFeature` the inner conversations need : its stream (scripted replies, by request), its actions, its
        hooks """
    def __init__(self, replies, * , agents = None):
        super().__init__('llm')
        self.replies    = list(replies)
        self.calls, self.actions, self.observed = [], [], []
        self.is_loaded  = True
        self.config = {'memory' : None}
        self.agent_dir  = None
        self.tables = SimpleNamespace(
            speaker_label = lambda origin, person = None, ** _: origin.user,
            speaker_name  = lambda person: {'anna' : 'Anna'}.get(person, None)
        )
        self.inner  = InnerConversations(self, agents = agents)
        self.action_results = []

    def set_bot(self, bot):
        super().set_bot(bot)
        self.inner.attach(bot)
        return self

    def identity(self, origin):
        return origin.channel_id, origin.user_id

    async def ensure_started(self, origin = None):
        return None

    def released(self):
        pass

    def _origin_of(self, conv_id):
        return make_message(conv_id)

    async def _run_action(self, action, ** kwargs):
        self.actions.append((action, kwargs))
        result = self.action_results.pop(0)
        if isinstance(result, Exception): raise result
        return result

    async def observe(self, message, ** kwargs):
        self.observed.append((message, kwargs))
        return {'heard' : True}

    async def announce_boundary(self, origin, now):
        return None

    def abort_request(self, request_id):
        pass

    async def astream(self, text, *, state = None, on_event = None, origin = None, exchange_id = None, ** kwargs):
        self.calls.append({'text' : text, 'origin' : origin, 'exchange_id' : exchange_id, ** kwargs})
        reply = self.replies.pop(0)
        result = SimpleNamespace(aget = _value(reply.get('result', {})))
        state.update({'request_id' : 'r{}'.format(len(self.calls)), 'result' : result})
        for item in reply.get('items', ()):
            if isinstance(item, dict):
                if not await self.inner.on_turn_event(origin, item, exchange_id = exchange_id) and on_event is not None:
                    await on_event(item)
                continue
            yield item, END_OF_STREAM, state['request_id']

    exchange_hold   = lambda self, exchange: self.inner.exchange_hold(exchange)

    async def inner_action(self, origin, action, *, reason = None, edits = None, reviewed = None):
        if action == 'review': return await self.inner.review(origin)
        return await self.inner.inner_action(origin, action, reason = reason, edits = edits, reviewed = reviewed)

def _value(value):
    async def aget():
        return value
    return aget

@pytest.fixture
def disk(monkeypatch):
    """ The views of the inner conversations (`{(conv_id, name) : view}`) and the suspended conversations, in place of
        the disk """
    state = SimpleNamespace(views = {}, suspended = {})
    monkeypatch.setattr(inner_module, 'sessions', SimpleNamespace(
        RESUME_EXCHANGE = 'resume-{}',
        load_inner      = lambda agent_dir, conv_id, name: dict(state.views[(conv_id, name)]) if (conv_id, name) in state.views else None,
        suspended_conversations = lambda agent_dir: dict(state.suspended),
        inner_conversations = lambda agent_dir, conv_id: [dict(v) for (c, _), v in state.views.items() if c == conv_id]
    ))
    return state

def _bot(llm):
    resources = ResourceManager({'llm' : llm, 'stt' : FakeModel('stt'), 'tts' : FakeModel('tts')}, PROFILES)
    feature = TextChat()
    feature.interval, feature.busy_wait, feature._waiting = 0., 0., set()
    feature.speech_options, feature._speech = {}, None
    return RecordingBot(name = 'test', features = [feature], resources = resources)

def _opened(status = 'open'):
    return {'inner' : {'conv_id' : 'anna', 'inner_id' : 'skill-x', 'status' : status, 'tool' : 'learn', 'call_id' : CALL}}

def _open_reply(status = 'open'):
    return {'items' : ['Je m\'y mets.', _opened(status)], 'result' : {'inner' : _opened(status)['inner']}}

def _resumed(status = 'delivered'):
    return {'resumed' : {'conv_id' : 'anna', 'inner_id' : 'skill-x', 'status' : status, 'call_id' : CALL}}

async def _say(bot, text, exchange_id, ** kwargs):
    message = dataclasses.replace(make_message(text = text), ** kwargs)
    exchange = await bot.open_exchange(message, 'text', exchange_id = exchange_id, data = {'text' : text})
    return bot.schedule(bot.run_exchange(exchange))

async def _settle():
    for _ in range(20): await asyncio.sleep(0)

async def _until(condition):
    """ Waits for what a thread or another task does """
    async with asyncio.timeout(5):
        while not condition(): await asyncio.sleep(0.005)

def _inner_events(bot):
    return [(event.action, event.status) for event in bot.of_type(InnerEvent)]


def test_a_call_opens_an_inner_conversation_and_suspends_its_conversation(disk):
    disk.views[('anna', 'skill-x')] = _view('open')
    llm = FakeLLM([_open_reply()])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))

    asyncio.run(main())
    assert _inner_events(bot) == [(OPENED, 'open')]
    assert bot.of_type(InnerEvent)[0].exchange_id == 't1'
    assert bot.statuses('t1') == [RUNNING, DONE]
    assert bot.exchanges.recent('anna', 't1').snapshot()['opens'] == 'skill-x'
    assert llm.inner.is_suspended('anna')

def test_a_call_without_text_answers_its_exchange(disk):
    disk.views[('anna', 'skill-x')] = _view('open')
    llm = FakeLLM([{'items' : [_opened()], 'result' : {'inner' : _opened()['inner']}}])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))

    asyncio.run(main())
    assert bot.statuses('t1') == [RUNNING, DONE]

def test_a_turn_ending_on_an_event_of_its_inner_conversation_answers_its_exchange(disk):
    """ A turn of the inner conversation ending on the proposal of its delivery (no text) is answered, never an error """
    disk.views[('anna', 'skill-x')] = _view('open')
    finished = {'conv_id' : 'anna', 'inner_id' : 'skill-x', 'event' : 'finish', 'by' : '@agent', 'status' : 'pending_validation'}
    llm = FakeLLM([_open_reply(), {'items' : [{'inner_events' : [finished]}], 'result' : {'inner_events' : [finished]}}])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        disk.views[('anna', 'skill-x')] = _view('pending_validation')
        await (await _say(bot, 'livre-la', 't2', inner = 'skill-x'))

    asyncio.run(main())
    assert bot.statuses('t2') == [RUNNING, DONE]

def test_a_turn_changing_its_inner_conversation_without_text_answers_its_exchange(disk):
    """ Its calls wrote in the state of the inner conversation (shown by its display) : never an error — a turn without
    text nor change is one """
    disk.views[('anna', 'skill-x')] = _view('open')
    llm = FakeLLM([_open_reply(), {'items' : [], 'result' : {'inner_changed' : True}}, {'items' : [], 'result' : {}}])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        await (await _say(bot, 'raccourcis', 't2', inner = 'skill-x'))
        await (await _say(bot, 'encore', 't3', inner = 'skill-x'))

    asyncio.run(main())
    assert bot.statuses('t2') == [RUNNING, DONE]
    assert bot.statuses('t3')[-1] == ERROR

def test_the_exchanges_of_a_suspended_conversation_wait_for_its_resumption(disk):
    disk.views[('anna', 'skill-x')] = _view('open')
    llm = FakeLLM([
        _open_reply(),
        {'items' : ['Voilà, je sais faire x.', _resumed()], 'result' : _resumed()},
        {'items' : ['Bonjour !']}
    ])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        held = await _say(bot, 'tu es là ?', 't2')
        await _settle()
        assert bot.statuses('t2') == [QUEUED] and len(llm.calls) == 1
        assert [a.action for a in bot.of_type(Activity) if a.exchange_id == 't2'] == [IN_INNER]

        # the inner conversation is delivered : the resumption runs, then the held exchange
        disk.views[('anna', 'skill-x')] = _view('delivered')
        llm.action_results.append({'status' : 'delivered', 'event' : {'event' : 'approve_close', 'by' : 'anna'}})
        result = await bot.inner_action(
            dataclasses.replace(make_message(), inner = 'skill-x'), 'approve_close'
        )
        assert result == {'inner' : 'skill-x', 'status' : 'delivered'}
        await held

    asyncio.run(main())
    resume, after = llm.calls[1], llm.calls[2]
    assert resume['text'] is None and resume['resume'] == {} and resume['exchange_id'] == 'resume-' + CALL
    assert after['text'] == 'tu es là ?'
    assert bot.statuses('t2') == [QUEUED, RUNNING, DONE]
    assert _inner_events(bot) == [(OPENED, 'open'), (CHANGED, 'delivered'), (RESUMED, 'delivered')]
    assert not llm.inner.is_suspended('anna')
    # the resumption has no user message, and names the inner conversation it follows
    assert [e.role for e in bot.of_type(MessageEvent) if e.exchange_id == 'resume-' + CALL] == [ASSISTANT]
    assert {e.resumes for e in bot.of_type(ExchangeStatus) if e.exchange_id == 'resume-' + CALL} == {'skill-x'}
    assert {e.resumes for e in bot.of_type(ExchangeStatus) if e.exchange_id == 't2'} == {None}
    # the event that changed it names its author
    changed = next(e for e in bot.of_type(InnerEvent) if e.action == CHANGED)
    assert changed.event == {'event' : 'approve_close', 'by' : 'anna', 'by_name' : 'Anna'}

def test_the_journal_of_an_inner_conversation_names_its_authors(disk):
    events = [
        {'event' : 'open', 'by' : None, 'time' : 1., 'status' : 'open'},
        {'event' : 'finish', 'by' : '@agent', 'time' : 2., 'status' : 'pending_validation', 'reason' : 'it works'},
        {'event' : 'refuse_close', 'by' : 'anna', 'time' : 3., 'status' : 'open', 'reason' : 'not yet'},
        {'event' : 'approve_close', 'by' : 'agent:claude', 'time' : 4., 'status' : 'delivered'}
    ]
    disk.views[('anna', 'skill-x')] = _view('delivered', events = events)
    llm = FakeLLM([])
    _bot(llm)

    views = asyncio.run(llm.inner.inner_conversations(make_message()))
    assert [event.get('by_name', None) for event in views[0]['events']] == [None, None, 'Anna', 'claude']
    assert views[0]['events'][1]['reason'] == 'it works'

def _abandoned():
    return {'conv_id' : 'anna', 'inner_id' : 'skill-x', 'event' : 'abandon', 'by' : '@agent', 'status' : 'abandoned'}

@pytest.mark.parametrize('missed', [False, True])
def test_the_agent_abandoning_its_inner_conversation_resumes_its_conversation(disk, monkeypatch, missed):
    """ The conversation resumes once, and the exchange it held goes on — even when the close was not read at its event
        (`missed`) : it is found when the inner conversation is read again, after the exchange """
    disk.views[('anna', 'skill-x')] = _view('open')
    llm = FakeLLM([
        _open_reply(), {'items' : [{'inner_events' : [_abandoned()]}], 'result' : {'inner_events' : [_abandoned()]}},
        {'items' : [_resumed('abandoned'), 'Tant pis.'], 'result' : {}}, {'items' : ['Oui.'], 'result' : {}}
    ])
    bot = _bot(llm)
    changed = llm.inner._changed

    async def on_changed(* args, ** kwargs):
        if not missed: disk.views[('anna', 'skill-x')] = _view('abandoned')
        await changed(* args, ** kwargs)
        disk.views[('anna', 'skill-x')] = _view('abandoned')
    monkeypatch.setattr(llm.inner, '_changed', on_changed)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        held = await _say(bot, 'tu es là ?', 't2')
        await (await _say(bot, 'laisse tomber', 't3', inner = 'skill-x'))
        async with asyncio.timeout(5): await held
        await _settle()

    asyncio.run(main())
    assert [call['exchange_id'] for call in llm.calls] == ['t1', 't3', 'resume-' + CALL, 't2']
    assert bot.statuses('t2') == [QUEUED, RUNNING, DONE]
    assert (CHANGED, 'abandoned') in _inner_events(bot) and _inner_events(bot)[-1] == (RESUMED, 'abandoned')
    assert not llm.inner.is_suspended('anna')

def test_a_failed_resumption_fails_the_held_exchanges(disk):
    disk.views[('anna', 'skill-x')] = _view('open')
    llm = FakeLLM([_open_reply(), {'items' : [], 'result' : {'error' : 'no_answer'}}])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        held = await _say(bot, 'tu es là ?', 't2')
        await _settle()
        disk.views[('anna', 'skill-x')] = _view('abandoned')
        llm.action_results.append({'status' : 'abandoned', 'event' : {'event' : 'abandon', 'by' : 'anna'}})
        await bot.inner_action(dataclasses.replace(make_message(), inner = 'skill-x'), 'abandon')
        await held

    asyncio.run(main())
    assert bot.statuses('t2')[-1] == ERROR
    assert llm.inner.is_suspended('anna')

def test_a_refused_action_is_an_exchange_error(disk):
    llm = FakeLLM([])
    bot = _bot(llm)
    llm.action_results.append(TurnRefused('approver', 'not an approver'))

    with pytest.raises(ExchangeError) as error:
        asyncio.run(bot.inner_action(dataclasses.replace(make_message(), inner = 'skill-x'), 'approve_close'))
    assert error.value.code == UNAUTHORIZED

    llm.action_results.append(TurnRefused('inner_status', 'already delivered'))
    with pytest.raises(ExchangeError) as error:
        asyncio.run(bot.inner_action(dataclasses.replace(make_message(), inner = 'skill-x'), 'approve_close'))
    assert error.value.code == INNER_STATUS

def test_an_exchange_of_the_inner_conversation_is_a_turn_of_the_model(disk):
    disk.views[('anna', 'skill-x')] = _view('open')
    llm = FakeLLM([_open_reply(), {'items' : ['On commence par l\'API.']}])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        await (await _say(bot, 'quelle API ?', 'w1', inner = 'skill-x'))

    asyncio.run(main())
    call = llm.calls[1]
    assert call['origin'].inner == 'skill-x' and call['text'] == 'quelle API ?'
    assert bot.statuses('w1') == [RUNNING, DONE]
    # its author is shown, as in a room
    user = [e for e in bot.of_type(MessageEvent) if e.exchange_id == 'w1' and e.role == USER][0]
    assert user.user_id == 'anna'

class _Member(AgentMember):
    instances = []

    def __init__(self, id):
        super().__init__(id, name = 'Claude')
        self.started, self.delivered, self.stopped, self.addressed, self.events = [], [], [], [], []
        self.working = False
        _Member.instances.append(self)

    @property
    def busy(self):
        return self.working

    async def on_event(self, event):
        self.events.append(event)

    async def start(self, view, *, restarted = False):
        self.started.append((view['inner'], restarted))

    async def deliver(self, event, *, addressed = False):
        self.delivered.append((event.role, event.text))
        self.addressed.append((event.text, addressed))

    async def stop(self, status):
        self.stopped.append(status)

def test_the_agents_take_part_in_the_inner_conversation(disk):
    _Member.instances.clear()
    disk.views[('anna', 'skill-x')] = _view('open', agents = ['agent:claude'])
    llm = FakeLLM([_open_reply(), {'items' : ['Merci Claude.']}], agents = {'agent:claude' : _Member})
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        member = _Member.instances[0]
        heard = await member.say('Je propose Open-Meteo.')
        answered = await member.say('Calcifer, tu valides ?', answer = True)
        # its turn waits for the inner conversation to be read again after the message heard
        await _until(lambda: (ASSISTANT, 'Merci Claude.') in member.delivered)
        return member, heard, answered

    member, heard, answered = asyncio.run(main())
    assert member.started == [('skill-x', False)]
    assert bot.exchanges.recent('anna~skill-x', heard.id).status == 'heard'
    assert llm.observed[0][0].agent == 'agent:claude' and llm.observed[0][0].inner == 'skill-x'
    assert llm.calls[1]['origin'].agent == 'agent:claude'
    # the answer of the agent of the bot is told to the member, never its own messages
    assert (ASSISTANT, 'Merci Claude.') in member.delivered
    assert all(text != 'Je propose Open-Meteo.' for _, text in member.delivered)

def test_an_idle_inner_conversation_is_interrupted(disk):
    disk.views[('anna', 'skill-x')] = _view('open', idle_timeout = 0.01)
    llm = FakeLLM([_open_reply()])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        disk.views[('anna', 'skill-x')] = _view('interrupted')
        llm.action_results.append({'status' : 'interrupted', 'event' : {'event' : 'interrupt', 'by' : None}})
        llm.replies.append({'items' : ['On reprendra plus tard.', _resumed('interrupted')], 'result' : _resumed('interrupted')})
        await asyncio.sleep(0.05)
        await _settle()

    asyncio.run(main())
    assert llm.actions[0][1]['event'] == 'interrupt'
    assert (RESUMED, 'interrupted') in _inner_events(bot)

def test_the_suspended_conversations_are_read_from_the_disk(disk):
    disk.suspended['anna'] = {'inner_id' : 'skill-x', 'call_id' : CALL, 'tool' : 'learn'}
    disk.views[('anna', 'skill-x')] = _view('pending_validation')
    llm = FakeLLM([])
    bot = _bot(llm)
    assert llm.inner.is_suspended('anna')
    assert llm.inner.suspension_of(make_message())['inner'] == 'skill-x'
    assert llm.inner.suspension_of(dataclasses.replace(make_message(), inner = 'skill-x')) is None

def test_an_inner_conversation_is_hosted_where_its_platform_shows_it(disk):
    llm = FakeLLM([])
    bot = _bot(llm)
    assert not llm.inner.can_host(make_message())
    bot.platform.inner_conversations = True
    assert llm.inner.can_host(make_message())
    # never from a room (its resumption is not supported), nor from an inner conversation
    assert not llm.inner.can_host(make_message(channel_id = 'room', is_dm = False))
    assert not llm.inner.can_host(dataclasses.replace(make_message(), inner = 'skill-x'))
    assert not llm.inner.can_host(None)

def test_a_proposed_inner_conversation_is_interrupted_by_its_idle_timeout(disk):
    disk.views[('anna', 'skill-x')] = _view('proposed', idle_timeout = 0.01)
    llm = FakeLLM([_open_reply('proposed')])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        disk.views[('anna', 'skill-x')] = _view('interrupted')
        llm.action_results.append({'status' : 'interrupted', 'event' : {'event' : 'interrupt', 'by' : None}})
        llm.replies.append({'items' : ['Tant pis.', _resumed('interrupted')], 'result' : _resumed('interrupted')})
        await asyncio.sleep(0.05)
        await _settle()

    asyncio.run(main())
    assert llm.actions[0][1]['event'] == 'interrupt'
    assert (RESUMED, 'interrupted') in _inner_events(bot)

def test_the_held_texts_are_merged_into_one_turn(disk):
    """ Several messages sent while the conversation waits : once it resumed, the deferred heard messages are heard,
        then a single turn answers every held text (the earlier exchanges closed `heard`) """
    disk.views[('anna', 'skill-x')] = _view('open')
    llm = FakeLLM([
        _open_reply(),
        {'items' : ['Voilà.', _resumed()], 'result' : _resumed()},
        {'items' : ['Oui, je suis là !']}
    ])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        first  = await _say(bot, 'tu es là ?', 't2')
        second = await _say(bot, 'et tu as fini ?', 't3')
        assert llm.inner.defer(make_message(text = 'un message entendu'), 'h1')
        await _settle()
        disk.views[('anna', 'skill-x')] = _view('delivered')
        llm.action_results.append({'status' : 'delivered', 'event' : {'event' : 'approve_close', 'by' : 'anna'}})
        await bot.inner_action(dataclasses.replace(make_message(), inner = 'skill-x'), 'approve_close')
        await first
        await second

    asyncio.run(main())
    assert len(llm.calls) == 3
    after = llm.calls[2]
    assert after['text'] == 'tu es là ?\n\net tu as fini ?' and after['exchange_id'] == 't3'
    assert bot.statuses('t2')[-1] == 'heard' and bot.statuses('t3')[-1] == DONE
    assert [message.text for message, _ in llm.observed] == ['un message entendu']
    assert llm.observed[0][1]['exchange_id'] == 'h1'
    assert not llm.inner.defer(make_message(text = 'plus tard'))

def test_the_decision_of_speech_of_an_inner_conversation_with_an_agent(disk):
    """ An inner conversation with an agent is spoken in like a room : a message addressing the agent is heard (and
        told to it as addressing it), a message naming the agent of the bot is answered """
    _Member.instances.clear()
    disk.views[('anna', 'skill-x')] = _view('open', agents = ['agent:claude'], speakers = ['anna', 'agent:claude'])
    llm = FakeLLM([_open_reply(), {'items' : ['Bonne idée.']}], agents = {'agent:claude' : _Member})
    llm.config['agent'] = 'Calcifer'
    bot = _bot(llm)

    async def say(text, exchange_id):
        message = dataclasses.replace(make_message(text = text), inner = 'skill-x')
        exchange = await bot.open_exchange(message, 'text', exchange_id = exchange_id, data = {'text' : text}, speech = True)
        if exchange is not None: await bot.run_exchange(exchange)
        await _settle()

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        await say('Claude, propose une API', 'w1')
        await say('Calcifer, tu en penses quoi ?', 'w2')

    asyncio.run(main())
    member = _Member.instances[0]
    assert llm.inner.speech_kind(dataclasses.replace(make_message(), inner = 'skill-x')) == 'group'
    assert [message.text for message, _ in llm.observed] == ['Claude, propose une API']
    assert len(llm.calls) == 2 and llm.calls[1]['text'] == 'Calcifer, tu en penses quoi ?'
    assert ('Claude, propose une API', True) in member.addressed
    assert ('Calcifer, tu en penses quoi ?', False) in member.addressed

def test_an_inner_conversation_of_a_single_person_answers_every_message(disk):
    disk.views[('anna', 'post-1')] = _view('open', inner = 'post-1', speakers = ['anna'])
    llm = FakeLLM([])
    _bot(llm)
    asyncio.run(llm.inner._view('anna', 'post-1'))
    assert llm.inner.speech_kind(dataclasses.replace(make_message(), inner = 'post-1')) == 'dm'
    # unknown : the kind of its conversation
    assert llm.inner.speech_kind(dataclasses.replace(make_message(), inner = 'other')) == 'dm'

def test_the_agents_wait_for_a_person_after_their_cap(disk):
    """ After `max_agent_exchanges` messages of agents in a row, the agent of the bot answers no more, the agents are
        no longer addressed, the clients told it waits : until the next message of a person """
    _Member.instances.clear()
    disk.views[('anna', 'skill-x')] = _view(
        'open', agents = ['agent:claude'], speakers = ['anna', 'agent:claude'], budget = {'max_agent_exchanges' : 3}
    )
    llm = FakeLLM([_open_reply(), {'items' : ['Je regarde.']}, {'items' : ['Claude, c\'est en Kelvin.']}],
                  agents = {'agent:claude' : _Member})
    llm.config['agent'] = 'Calcifer'
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        member = _Member.instances[0]
        await member.say('Calcifer, essaie la météo de Lyon.', answer = True)       # 1, answered (2)
        await _settle()
        await member.say('Calcifer, j\'ai corrigé.', answer = True)                 # 3 : the cap, heard
        await _settle()
        return member

    member = asyncio.run(main())
    key = ('anna', 'skill-x')
    assert len(llm.calls) == 2 and llm.inner.capped(key)
    assert [message.text for message, _ in llm.observed] == ['Calcifer, j\'ai corrigé.']
    assert [e.waiting for e in bot.of_type(InnerEvent)][-1] is True

    # a message of a person : the count starts again
    async def person():
        message = dataclasses.replace(make_message(text = 'Claude, continue'), inner = 'skill-x')
        exchange = await bot.open_exchange(message, 'text', exchange_id = 'w9', data = {'text' : message.text}, speech = True)
        if exchange is not None: await bot.run_exchange(exchange)
        await _settle()

    asyncio.run(person())
    assert not llm.inner.capped(key) and [e.waiting for e in bot.of_type(InnerEvent)][-1] is False
    assert ('Claude, continue', True) in member.addressed

def test_an_inner_conversation_without_agent_has_no_cap(disk):
    disk.views[('anna', 'post-1')] = _view('open', inner = 'post-1', speakers = ['anna'])
    llm = FakeLLM([])
    _bot(llm)
    asyncio.run(llm.inner._view('anna', 'post-1'))
    assert llm.inner._cap(('anna', 'post-1')) is None and not llm.inner.reaches_cap(('anna', 'post-1'))

def test_the_model_completes_the_view_of_an_active_inner_conversation(disk):
    """ The folder of its agents, what they are given besides and whether it has something to review come from its
        tool (`inner_conversations`), its name refreshed : its clients told — an agent may read its view again """
    _Member.instances.clear()
    disk.views[('anna', 'skill-x')] = _view('open', agents = ['agent:claude'])
    llm = FakeLLM([_open_reply()], agents = {'agent:claude' : _Member})
    llm.config['tools'] = [{'tool' : 'learn'}]
    details = {'inner_conversations' : [{
        'inner_id' : 'skill-x', 'name' : None, 'workspace' : '/w/x', 'reviewable' : False,
        'resources' : {'repository' : '/w', 'path' : ['/env/bin']}
    }]}
    llm.action_results.extend([details, details])
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        await _settle()

    asyncio.run(main())
    member = _Member.instances[0]
    assert member.workspace == '/w/x' and member.view['resources'] == {'repository' : '/w', 'path' : ['/env/bin']}
    assert llm.actions[0] == ('inner_conversations', {
        'conv_id' : 'anna', 'tools' : [{'tool' : 'learn'}], 'lang' : bot.lang
    })

    # read again by the agent : a new workspace given to it
    llm.action_results[:] = [{'inner_conversations' : [{** details['inner_conversations'][0], 'workspace' : '/w/y'}]}]
    asyncio.run(llm.inner.refresh_member(member))
    assert member.workspace == '/w/y' and member.view['workspace'] == '/w/y'

    # named by its tool : one event for its clients
    llm.action_results[:] = [{'inner_conversations' : [
        {'inner_id' : 'skill-x', 'name' : 'weather', 'workspace' : '/w/x', 'reviewable' : True}
    ]}]
    before = len(bot.of_type(InnerEvent))
    asyncio.run(llm.inner.refresh('anna', 'skill-x'))
    events = bot.of_type(InnerEvent)[before :]
    assert [(e.action, e.name, e.reviewable) for e in events] == [(CHANGED, 'weather', True)]
    llm.action_results.append({'inner_conversations' : [
        {'inner_id' : 'skill-x', 'name' : 'weather', 'workspace' : '/w/x', 'reviewable' : True}
    ]})
    asyncio.run(llm.inner.refresh('anna', 'skill-x'))
    assert len(bot.of_type(InnerEvent)) == before + 1


# ===================================================================================
#  what its tool shows of it
# ===================================================================================

def _display(text, * media):
    return {'title' : 'Draft', 'summary' : text, 'blocks' : [{'type' : 'text', 'text' : text, 'format' : 'text', 'label' : None}, * media]}

def _displaying(text, ** kwargs):
    return {'inner_conversations' : [{'inner_id' : 'skill-x', 'name' : None, 'display' : _display(text), ** kwargs}]}

def _written(text):
    """ A turn of the inner conversation changing what it shows """
    return {'items' : [
        {'inner_display' : {'conv_id' : 'anna', 'inner_id' : 'skill-x', 'display' : _display(text)}}, 'Written.'
    ]}

def _shown(bot):
    return [(e.status, e.display['summary']) for e in bot.of_type(InnerEvent) if e.display and e.display['blocks']]

def _written_in(disk, committed):
    """ The events of a turn showing « v2 », `committed` : what its inner conversation shows once it is over """
    disk.views[('anna', 'skill-x')] = _view('open')
    llm = FakeLLM([_open_reply(), _written('v2')])
    llm.config['tools'] = [{'tool' : 'learn'}]
    bot = _bot(llm)

    async def main():
        llm.action_results.append(_displaying('v1'))
        await (await _say(bot, 'apprends x', 't1'))
        llm.action_results.append(_displaying(committed))
        await (await _say(bot, 'go on', 'w1', inner = 'skill-x'))
        # read again once the exchange is over, in a thread
        await _until(lambda: len(_shown(bot)) >= 3)

    asyncio.run(main())
    return bot

def test_the_clients_see_the_display_during_the_turn(disk):
    """ Told alone during the turn (before its answer is over), then with the view read again once it is """
    bot = _written_in(disk, 'v2')
    assert _shown(bot) == [('open', 'v1'), (None, 'v2'), ('open', 'v2')]
    live = next(e for e in bot.of_type(InnerEvent) if e.status is None)
    assert live.inner == 'skill-x' and set(live.to_dict()) >= {'inner', 'action', 'display'}

def test_what_an_uncommitted_turn_showed_is_taken_back(disk):
    assert _shown(_written_in(disk, 'v1'))[-2 :] == [(None, 'v2'), ('open', 'v1')]

def test_the_display_is_kept_while_the_model_sleeps(disk):
    disk.views[('anna', 'skill-x')] = _view('open')
    llm = FakeLLM([])
    llm.config['tools'] = [{'tool' : 'learn'}]
    _bot(llm)
    llm.action_results.append(_displaying('v1', reviewable = True))
    assert asyncio.run(llm.inner._view('anna', 'skill-x'))['display']['summary'] == 'v1'
    llm.is_loaded = False
    view = asyncio.run(llm.inner._view('anna', 'skill-x'))
    assert view['display']['summary'] == 'v1' and view['reviewable']
    disk.views[('anna', 'skill-x')] = _view('delivered')
    assert 'display' not in asyncio.run(llm.inner._view('anna', 'skill-x'))

# ===================================================================================
#  the review of a delivery, the activity of the agents
# ===================================================================================

def _with_member(disk, status = 'pending_validation'):
    """ A bot whose inner conversation `skill-x` is active with an agent (its member started) """
    _Member.instances.clear()
    disk.views[('anna', 'skill-x')] = _view('open', agents = ['agent:claude'])
    llm = FakeLLM([_open_reply()], agents = {'agent:claude' : _Member})
    bot = _bot(llm)

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        await _settle()

    asyncio.run(main())
    disk.views[('anna', 'skill-x')] = _view(status, agents = ['agent:claude'])
    return llm, bot, _Member.instances[0]

def test_the_review_of_a_delivery_is_read_by_its_approvers(disk):
    llm, bot, member = _with_member(disk)
    origin = dataclasses.replace(make_message(), inner = 'skill-x')
    review = {'preview' : {'title' : 'x', 'blocks' : [{'type' : 'diff', 'text' : ''}]}, 'editable' : [{'key' : 'SKILL.md', 'text' : 'a'}], 'version' : 'v1'}
    llm.action_results.append({'inner_conversations' : [{'inner_id' : 'skill-x', 'review' : review}]})
    result = asyncio.run(bot.inner_action(origin, 'review'))
    assert result == {'inner' : 'skill-x', 'review' : review, 'busy' : False}
    assert llm.actions[-1] == ('inner_conversations', {
        'conv_id' : 'anna', 'inner_id' : 'skill-x', 'review' : True, 'lang' : bot.lang, 'tools' : None
    })

    # the files of the delivery by the id of their upload, never their path
    upload = '/data/users/anna/anna/{}.jpg'.format('a' * 64)
    blocks = [{'type' : 'media', 'path' : upload, 'alt' : 'A box'}, {'type' : 'media', 'path' : '/etc/passwd'}]
    review = {'preview' : {'title' : 'post', 'blocks' : blocks}, 'editable' : [], 'version' : 'v2'}
    llm.action_results.append({'inner_conversations' : [{'inner_id' : 'skill-x', 'review' : review}]})
    result = asyncio.run(bot.inner_action(origin, 'review'))
    assert result['review']['preview']['blocks'] == [{'type' : 'media', 'id' : 'a' * 64, 'kind' : 'image', 'alt' : 'A box'}]
    assert result['review']['version'] == 'v2' and '/data' not in str(result)

    # one who does not approve the delivery reads nothing
    disk.views[('anna', 'skill-x')] = _view('pending_validation', agents = ['agent:claude'], approvers = {'close' : ['pazu']})
    llm.inner._views.clear()
    with pytest.raises(ExchangeError) as error:
        asyncio.run(bot.inner_action(origin, 'review'))
    assert error.value.code == UNAUTHORIZED

def test_a_decision_carries_the_edits_and_waits_for_the_agents(disk):
    llm, bot, member = _with_member(disk)
    origin = dataclasses.replace(make_message(), inner = 'skill-x')

    # an agent at work : the delivery waits
    member.working = True
    with pytest.raises(ExchangeError) as error:
        asyncio.run(bot.inner_action(origin, 'approve_close', edits = {'SKILL.md' : 'b'}, reviewed = 'v1'))
    assert error.value.code == INNER_BUSY
    member.working = False

    # the refusals of the model : edits refused (their reason told), a stale review
    llm.action_results.append(TurnRefused('edits_invalid', 'Le SKILL.md est invalide'))
    with pytest.raises(ExchangeError) as error:
        asyncio.run(bot.inner_action(origin, 'approve_close', edits = {'SKILL.md' : 'b'}, reviewed = 'v1'))
    assert error.value.code == INNER_EDITS and error.value.detail == 'Le SKILL.md est invalide'
    llm.action_results.append(TurnRefused('review_stale', 'changed'))
    with pytest.raises(ExchangeError) as error:
        asyncio.run(bot.inner_action(origin, 'approve_close', reviewed = 'v0'))
    assert error.value.code == INNER_STALE
    # a review its tool could not make
    llm.action_results.append(TurnRefused('review_failed', 'boom'))
    with pytest.raises(ExchangeError) as error:
        asyncio.run(bot.inner_action(origin, 'approve_close', reviewed = 'v0'))
    assert error.value.code == INNER_REVIEW

    # asking for changes with edits : given to the model, the agents told the event with its edits
    disk.views[('anna', 'skill-x')] = _view('open', agents = ['agent:claude'])
    event = {
        'event' : 'refuse_close', 'by' : 'anna', 'status' : 'open', 'reason' : 'en français',
        'edits' : {'SKILL.md' : '-a\n+b\n'}, 'edited_by' : 'anna'
    }
    llm.action_results.append({'status' : 'open', 'event' : event})
    asyncio.run(bot.inner_action(origin, 'refuse_close', reason = 'en français', edits = {'SKILL.md' : 'b'}, reviewed = 'v1'))
    kwargs = llm.actions[-1][1]
    assert kwargs['edits'] == {'SKILL.md' : 'b'} and kwargs['reviewed'] == 'v1' and kwargs['event'] == 'refuse_close'
    told = member.events[-1]
    assert told['event'] == 'refuse_close' and told['edits'] == {'SKILL.md' : '-a\n+b\n'}
    changed = [e for e in bot.of_type(InnerEvent) if e.action == CHANGED][-1]
    assert changed.event['edits'] == {'SKILL.md' : '-a\n+b\n'}

def test_the_activity_of_an_agent_is_told_to_the_clients(disk):
    llm, bot, member = _with_member(disk, status = 'open')

    async def main():
        await member.activity('edit', 'skill.py')
        view = await llm.inner._view('anna', 'skill-x')
        await member.activity(None)
        return view

    view = asyncio.run(main())
    events = [e for e in bot.of_type(InnerEvent) if e.action == AGENT_ACTIVITY]
    assert [e.activity['action'] for e in events] == ['edit', None]
    assert events[0].activity == {'agent' : 'agent:claude', 'name' : 'Claude', 'action' : 'edit', 'target' : 'skill.py'}
    assert events[0].status is None and events[0].inner == 'skill-x'
    # the view kept it while it lasted
    assert view['activity']['action'] == 'edit'


def test_an_agent_opened_from_a_dm_starts_with_its_person_as_interlocutor(disk):
    """ The first message of an agent (e.g. its plan) : the next message of the person of the DM continues the exchange
        with it without naming it — never a message calling the agent of the bot, never beyond its window """
    _Member.instances.clear()
    disk.views[('anna', 'skill-x')] = _view('open', agents = ['agent:claude'], speakers = ['anna', 'agent:claude'])
    llm = FakeLLM([_open_reply(), {'items' : ['Je regarde.']}], agents = {'agent:claude' : _Member})
    llm.config['agent'] = 'Calcifer'
    bot = _bot(llm)

    async def say(text, exchange_id):
        message = dataclasses.replace(make_message(text = text), inner = 'skill-x')
        exchange = await bot.open_exchange(message, 'text', exchange_id = exchange_id, data = {'text' : text}, speech = True)
        if exchange is not None: await bot.run_exchange(exchange)
        await _settle()

    async def main():
        await (await _say(bot, 'apprends x', 't1'))
        member = _Member.instances[0]
        assert member.addresser == 'anna' and member.speech.thread_window == inner_module.AGENT_THREAD_WINDOW
        await member.say('Anna, voici mon plan. Le nom `x` te va ?')
        await _settle()
        await say('Ok pour x, vas-y.', 'w1')
        await member.say('Anna, c\'est fait.')
        await _settle()
        await say('Calcifer, tu en penses quoi ?', 'w2')
        return member

    member = asyncio.run(main())
    assert ('Ok pour x, vas-y.', True) in member.addressed
    assert ('Calcifer, tu en penses quoi ?', False) in member.addressed
    # nobody answered the agent's messages : the agent of the bot answered the message calling it only
    assert len(llm.calls) == 2 and llm.calls[1]['text'] == 'Calcifer, tu en penses quoi ?'
