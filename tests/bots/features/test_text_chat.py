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

""" Tests for :class:`bots.features.text_chat.TextChat`, the `text` modality. """

import asyncio

from bots.features.profiles import PROFILES
from bots.features.text_chat import PAUSE_EMOJI, PAUSE_IN_DM_MESSAGE, PAUSED_MESSAGE, TextChat
from bots.platforms.platform import EXCHANGE_ERROR_TEXTS
from bots.core.events import (
    ABORTED, ASSISTANT, ChannelNotice, DONE, ERROR, INTERNAL_ERROR, QUEUED, READING, RUNNING, TOO_LONG, UNAUTHORIZED, UNAVAILABLE, USER, Activity, DisplayEvent,
    MessageEvent, Notice, Trace
)
from models.nlu.conversations import TurnRefused
from models.nlu.memory import ConversationBusy, HandoverFailed, Occupant
from bots.core.resources import ResourceManager
from tests.bots._helpers import FakeModel, RecordingBot, make_message

END_OF_STREAM   = None


class FakeLLM(FakeModel):
    """ Streams `items` (`(cumulated text, out)`, or an event of the turn : a `dict`), optionally blocking after
        `block_after` of them """
    def __init__(self, items, block_after = None):
        super().__init__('llm')
        self.items, self.block_after = items, block_after
        self.calls, self.aborted = [], []
        self.unblock = None
        self.started_event = None
        self.boundaries = []
        self.result = None          # the result of the request (`state['result']`), `None` : none
        self.is_loaded  = True
        self.heard  = []
        self.observe_kwargs = []
        self.release    = None

    async def observe(self, message, ** kwargs):
        # like `LLMFeature.observe` : nothing is sent to a model that is not loaded
        if not self.is_loaded: return None
        self.heard.append((message.user_id, message.text, len(self.calls)))
        self.observe_kwargs.append(kwargs)
        return {'heard' : True}

    def abort_request(self, request_id):
        if request_id is None: return
        self.aborted.append(request_id)
        if self.unblock is not None: self.unblock.set()

    async def announce_boundary(self, origin, now):
        self.boundaries.append(now)
        return None

    async def wait_release(self):
        if self.release is None: self.release = asyncio.Event()
        await self.release.wait()

    def released(self):
        if self.release is not None: self.release.set()

    async def astream(self, text, *, state = None, on_event = None, ** kwargs):
        self.unblock = asyncio.Event()
        self.calls.append({'text' : text, ** kwargs})
        state.update({'request_id' : 'r1', ** ({'result' : self.result} if self.result is not None else {})})
        for i, item in enumerate(self.items):
            # only the first request blocks (a queued one runs once it is over)
            if self.block_after is not None and i == self.block_after and len(self.calls) == 1:
                if self.started_event is not None: self.started_event.set()
                await self.unblock.wait()
                if 'r1' in self.aborted: return
            if isinstance(item, dict):
                if on_event is not None: await on_event(item)
                continue
            cumulated, out = item
            yield cumulated, out, 'r1'


def _bot(llm, interval = 0., speech = None, busy_wait = 0., busy_retry = 60.):
    resources   = ResourceManager({'llm' : llm, 'stt' : FakeModel('stt'), 'tts' : FakeModel('tts')}, PROFILES)
    feature     = TextChat()
    # `TextChat` is a singleton : its configuration is the one of its first instantiation
    feature.interval = interval
    feature.busy_wait, feature.busy_retry, feature._waiting = busy_wait, busy_retry, set()
    feature.speech_options, feature._speech = dict(speech or {}), None
    return RecordingBot(name = 'test', features = [feature], resources = resources)

def _text(bot, text = 'Bonjour', exchange_id = 't1', ** kwargs):
    return bot.start_exchange(
        make_message(text = text), 'text', exchange_id = exchange_id, data = {'text' : text}, ** kwargs
    )

def _messages(bot, exchange_id = None):
    return [
        (e.role, e.index, e.text, e.final) for e in bot.of_type(MessageEvent)
        if exchange_id is None or e.exchange_id == exchange_id
    ]


def test_a_text_is_answered_in_stream(asserts):
    llm = FakeLLM([('Sal', 'Sal'), ('Salut !', 'Salut !'), ('Salut !', END_OF_STREAM)])
    bot = _bot(llm)

    asyncio.run(_text(bot))

    asserts.assert_equal([
        (USER, 0, 'Bonjour', True),
        (ASSISTANT, 0, 'Sal', False),
        (ASSISTANT, 0, 'Salut !', False),
        (ASSISTANT, 0, 'Salut !', True)
    ], _messages(bot))
    asserts.assert_equal([RUNNING, DONE], bot.statuses('t1'))

def test_the_request_carries_the_exchange(asserts):
    llm = FakeLLM([('Oui.', END_OF_STREAM)])
    bot = _bot(llm)

    asyncio.run(_text(bot, 'Une question ?'))

    call = llm.calls[0]
    asserts.assert_equal(
        ('Une question ?', 't1', 'anna', 'anna', {}),
        (call['text'], call['exchange_id'], call['user_id'], call['channel_id'], call['attachments'])
    )
    # committed at the end of the generation : nothing waits for an explicit finalization
    asserts.assert_equal(False, call['wait_finalization'])
    # a DM declares its kind (a room : `group`)
    asserts.assert_equal('dm', call['kind'])

def test_the_session_boundary_and_the_turn_share_their_time():
    """ The boundary is announced at the time the model then resolves the session with """
    llm = FakeLLM([('Oui.', END_OF_STREAM)])
    asyncio.run(_text(_bot(llm)))

    assert len(llm.boundaries) == 1 and llm.calls[0]['now'] == llm.boundaries[0]

def test_the_attachments_are_the_exchange_files(asserts):
    llm = FakeLLM([('Un chat.', END_OF_STREAM)])
    bot = _bot(llm)

    async def main():
        exchange = await bot.open_exchange(
            make_message(), 'text', exchange_id = 't1', data = {'text' : 'Quoi ?'}
        )
        exchange.files = ['totoro/users/anna/anna/{}.jpg'.format('a' * 64)]
        exchange.attachments = ['a' * 64]
        await bot.run_exchange(exchange)

    asyncio.run(main())

    asserts.assert_equal({'image' : ['totoro/users/anna/anna/{}.jpg'.format('a' * 64)]}, llm.calls[0]['attachments'])
    user = bot.of_type(MessageEvent)[0]
    asserts.assert_equal(['a' * 64], user.attachments)
    asserts.assert_equal([{'id' : 'a' * 64, 'name' : '{}.jpg'.format('a' * 64), 'kind' : 'image'}], user.files)

def test_the_updates_are_throttled_but_the_last_one_is_sent(asserts):
    items = [('a' * n, 'a' * n) for n in range(1, 30)] + [('a' * 29, END_OF_STREAM)]
    bot = _bot(FakeLLM(items), interval = 3600.)

    asyncio.run(_text(bot))

    # the first update, then nothing until the end of the generation
    asserts.assert_equal([
        (USER, 0, 'Bonjour', True), (ASSISTANT, 0, 'a', False), (ASSISTANT, 0, 'a' * 29, True)
    ], _messages(bot))

def test_a_new_generation_is_a_new_message(asserts):
    bot = _bot(FakeLLM([('Je regarde.', END_OF_STREAM), ('Voilà.', END_OF_STREAM)]))
    asyncio.run(_text(bot))

    asserts.assert_equal(
        [(ASSISTANT, 0, 'Je regarde.', True), (ASSISTANT, 1, 'Voilà.', True)],
        [m for m in _messages(bot) if m[0] == ASSISTANT]
    )

def test_an_unfinished_generation_is_finalized(asserts):
    bot = _bot(FakeLLM([('Bonjour à', 'Bonjour à'), ('Bonjour à toi', 'Bonjour à toi')]), interval = 3600.)
    asyncio.run(_text(bot))

    asserts.assert_equal((ASSISTANT, 0, 'Bonjour à toi', True), _messages(bot)[-1])
    asserts.assert_equal(DONE, bot.statuses('t1')[-1])

def test_no_answer_is_an_error(asserts):
    bot = _bot(FakeLLM([]))
    asyncio.run(_text(bot))

    asserts.assert_equal([RUNNING, ERROR], bot.statuses('t1'))
    asserts.assert_equal(INTERNAL_ERROR, bot.exchanges.recent('anna', 't1').error_code)

class _Refused:
    """ The result of a request refused by the memories of the model """
    def __init__(self, error):
        self.error = error

    async def aget(self):
        raise self.error

def test_a_turn_refused_by_the_memories_tells_why(asserts):
    """ Refused by the memories (busy, handover) or by the conversation (a second participant in a DM) """
    for error, code in (
        (ConversationBusy(Occupant('a')), UNAVAILABLE), (HandoverFailed(Occupant('a')), UNAVAILABLE), (TurnRefused('dm'), UNAUTHORIZED)
    ):
        llm = FakeLLM([])
        llm.result = _Refused(error)
        bot = _bot(llm)
        asyncio.run(_text(bot))

        asserts.assert_equal([RUNNING, ERROR], bot.statuses('t1'))
        asserts.assert_equal(code, bot.exchanges.recent('anna', 't1').error_code)

class _BusyOnce(FakeLLM):
    """ Refused (`busy`, until `until`) at its first request, then answered """
    def __init__(self, items, until = None):
        super().__init__(items)
        self.until = until

    async def astream(self, text, *, state = None, on_event = None, ** kwargs):
        if not self.calls:
            self.calls.append({'text' : text, ** kwargs})
            state.update({'request_id' : 'r0', 'result' : _Refused(ConversationBusy(Occupant('a'), until = self.until))})
            return
        async for item in super().astream(text, state = state, on_event = on_event, ** kwargs): yield item

def test_a_busy_turn_waits_for_the_release_of_the_agent(asserts):
    """ Refused because the agent is elsewhere : a notice, then answered once the agent is released """
    llm = _BusyOnce([('Oui.', END_OF_STREAM)])
    bot = _bot(llm, busy_wait = 30.)

    async def main():
        task = asyncio.ensure_future(_text(bot))
        for _ in range(100):
            if llm.release is not None: break     # the turn is waiting : a release before it would be missed
            await asyncio.sleep(0.01)
        llm.released()
        await asyncio.wait_for(task, timeout = 5)

    asyncio.run(main())
    asserts.assert_equal(2, len(llm.calls))
    asserts.assert_equal(1, len(bot.of_type(Notice)))
    asserts.assert_equal(['waiting'], [a.action for a in bot.of_type(Activity)])
    asserts.assert_equal([RUNNING, DONE], bot.statuses('t1'))
    asserts.assert_equal((ASSISTANT, 0, 'Oui.', True), _messages(bot)[-1])

def test_a_busy_turn_is_asked_again_when_the_occupant_becomes_inactive(asserts):
    import time
    llm = _BusyOnce([('Oui.', END_OF_STREAM)], until = time.time() - 0.5)
    bot = _bot(llm, busy_wait = 30.)
    asyncio.run(asyncio.wait_for(_text(bot), timeout = 5))
    asserts.assert_equal([RUNNING, DONE], bot.statuses('t1'))

def test_a_busy_turn_waits_no_longer_than_busy_wait(asserts):
    llm = FakeLLM([])
    llm.result = _Refused(ConversationBusy(Occupant('a')))
    bot = _bot(llm, busy_wait = 0.05, busy_retry = 0.01)
    asyncio.run(asyncio.wait_for(_text(bot), timeout = 5))
    asserts.assert_equal([RUNNING, ERROR], bot.statuses('t1'))
    asserts.assert_equal(UNAVAILABLE, bot.exchanges.recent('anna', 't1').error_code)
    asserts.assert_equal(True, len(llm.calls) >= 2)

def test_an_abort_stops_the_request(asserts):
    llm = FakeLLM([('Une', 'Une'), ('Une longue réponse', 'Une longue réponse')], block_after = 1)
    bot = _bot(llm)

    async def main():
        llm.started_event = asyncio.Event()
        task = asyncio.ensure_future(_text(bot))
        await asyncio.wait_for(llm.started_event.wait(), timeout = 2)
        await bot.exchanges.abort('anna', 't1')
        await asyncio.wait_for(task, timeout = 2)

    asyncio.run(main())

    asserts.assert_equal(['r1'], llm.aborted[:1])
    asserts.assert_equal([RUNNING, ABORTED], bot.statuses('t1'))
    # the interrupted answer is not finalized
    asserts.assert_equal((ASSISTANT, 0, 'Une', False), _messages(bot)[-1])

def test_a_text_waits_for_the_running_one(asserts):
    llm = FakeLLM([('Un', 'Un'), ('Un.', END_OF_STREAM)], block_after = 1)
    bot = _bot(llm)

    async def main():
        llm.started_event = asyncio.Event()
        first   = asyncio.ensure_future(_text(bot, 'Premier', exchange_id = 't1'))
        await asyncio.wait_for(llm.started_event.wait(), timeout = 2)
        exchange = await bot.open_exchange(make_message(), 'text', exchange_id = 't2', data = {'text' : 'Second'})
        second  = asyncio.ensure_future(bot.run_exchange(exchange))
        await asyncio.sleep(0.01)
        llm.unblock.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout = 2)

    asyncio.run(main())

    asserts.assert_equal([QUEUED, RUNNING, DONE], bot.statuses('t2'))
    asserts.assert_equal(DONE, bot.statuses('t1')[-1])

def test_the_stages_are_traced(asserts):
    bot = _bot(FakeLLM([('Salut', 'Salut'), ('Salut', END_OF_STREAM)]))
    asyncio.run(_text(bot))

    asserts.assert_equal(
        ['llm_start', 'first_token', 'llm_end'], [event.name for event in bot.of_type(Trace)]
    )

def test_the_view_of_a_call_is_relayed():
    """ Told at once, after the text said so far """
    shown = {'call_id' : 'c1', 'tool' : 'get_weather', 'display' : {
        'title' : 'Lyon', 'summary' : None, 'blocks' : [{'type' : 'note', 'text' : 'Sunny', 'warn' : False}]
    }}
    bot = _bot(FakeLLM([('Je', 'Je'), ('Je regarde.', 'Je regarde.'), {'display' : shown}, ('Je regarde. Beau.', END_OF_STREAM)]), interval = 60.)
    asyncio.run(_text(bot))

    events = [type(event).__name__ for _, event, _ in bot.events if isinstance(event, DisplayEvent) or getattr(event, 'role', None) == ASSISTANT]
    assert events == ['MessageEvent', 'MessageEvent', 'DisplayEvent', 'MessageEvent']
    assert bot.of_type(DisplayEvent) == [DisplayEvent('t1', ** shown)]

def test_an_activity_of_the_assistant_is_relayed():
    """ The events of the turn become `Activity`s of the exchange, the text held back by the interval sent first ; an
        event that is not an activity is ignored """
    reading = {'action' : READING, 'target' : 'anna/rapport.pdf', 'done' : 0, 'total' : 2}
    llm = FakeLLM([
        ('Je', 'Je'), ('Je regarde.', 'Je regarde.'), reading, {'unknown' : True},
        {** reading, 'done' : 1}, ('Je regarde. Voilà.', END_OF_STREAM)
    ])
    bot = _bot(llm, interval = 60.)

    asyncio.run(_text(bot))

    events = [event for _, event, _ in bot.events if isinstance(event, (MessageEvent, Activity)) and event.exchange_id == 't1']
    assert [
        (type(e).__name__, getattr(e, 'text', None), getattr(e, 'done', None)) for e in events if not (isinstance(e, MessageEvent) and e.role == USER)
    ] == [
        ('MessageEvent', 'Je', None), ('MessageEvent', 'Je regarde.', None),
        ('Activity', None, 0), ('Activity', None, 1), ('MessageEvent', 'Je regarde. Voilà.', None)
    ]
    activity = bot.of_type(Activity)[0]
    assert (activity.action, activity.target, activity.total) == (READING, 'anna/rapport.pdf', 2)
    assert activity.to_dict() == {
        'type' : 'activity', 'exchange_id' : 't1', 'action' : READING, 'target' : 'anna/rapport.pdf', 'done' : 0, 'total' : 2
    }


def test_a_free_text_of_a_room_is_answered_when_addressed():
    """ The decision of speech of the free texts (`handle_text`) : a message not addressed is not given to the model, an
    address by name opens an exchange, the answer opens the thread of its interlocutor """
    llm = FakeLLM([('Oui.', END_OF_STREAM)])
    bot = _bot(llm, speech = {'names' : ['Totoro']})
    room = lambda user, text: make_message(user, channel_id = 'room', text = text, is_dm = False)

    async def main():
        await bot.handle_text(room('pazu', 'Bonjour à tous'))
        assert llm.calls == []
        await bot.handle_text(room('pazu', 'Totoro, tu es là ?'))
        assert [call['text'] for call in llm.calls] == ['Totoro, tu es là ?'] and llm.calls[0]['kind'] == 'group'
        await bot.handle_text(room('pazu', 'Et pourquoi ?'))
        assert len(llm.calls) == 2
        await bot.handle_text(room('carl', 'Moi aussi'))
        assert len(llm.calls) == 2

    asyncio.run(main())



def test_a_free_text_of_a_room_left_by_the_rule_is_heard():
    """ A message of a room the decision of speech leaves is heard (`LLMFeature.observe`) : after the running exchange
    of its channel, never in a DM, never when the model is not loaded """
    llm = FakeLLM([('Oui.', END_OF_STREAM)])
    bot = _bot(llm, speech = {'names' : ['Totoro']})
    room = lambda user, text: make_message(user, channel_id = 'room', text = text, is_dm = False)

    async def main():
        await bot.handle_text(room('pazu', 'Bonjour à tous'))
        await bot.handle_text(room('pazu', 'Totoro, tu es là ?'))
        await bot.handle_text(room('carl', 'Moi aussi'))
        assert llm.heard == [('pazu', 'Bonjour à tous', 0), ('carl', 'Moi aussi', 1)]

        llm.is_loaded = False
        await bot.handle_text(room('carl', 'Encore moi'))
        assert len(llm.heard) == 2

    asyncio.run(main())


def test_the_inputs_of_a_room_of_the_web_go_through_the_decision_of_speech():
    """ An input of a room opened with `speech` (the web) : left by the rule, it is heard with the id of its exchange
    (status `heard`) ; addressed, it is answered, its message naming its author """
    llm = FakeLLM([('Oui.', END_OF_STREAM)])
    bot = _bot(llm, speech = {'names' : ['Totoro']})
    room = lambda user, text: make_message(user, channel_id = 'room', text = text, is_dm = False)

    async def main():
        heard = await bot.open_exchange(room('pazu', 'Bonjour à tous'), 'text', exchange_id = 'w1', data = {'text' : 'Bonjour à tous'}, speech = True)
        assert heard is None
        for _ in range(3): await asyncio.sleep(0)
        assert llm.heard == [('pazu', 'Bonjour à tous', 0)] and llm.observe_kwargs == [{'exchange_id' : 'w1'}]
        assert bot.statuses('w1') == ['heard'] and llm.calls == []

        exchange = await bot.open_exchange(room('pazu', 'Totoro, ça va ?'), 'text', exchange_id = 'w2', data = {'text' : 'Totoro, ça va ?'}, speech = True)
        await bot.run_exchange(exchange)
        assert [call['text'] for call in llm.calls] == ['Totoro, ça va ?'] and bot.statuses('w2')[-1] == 'done'
        user = [e for e in bot.of_type(MessageEvent) if e.exchange_id == 'w2' and e.role == 'user'][0]
        assert (user.user, user.user_id) == ('Pazu', 'pazu')

    asyncio.run(main())
    # in a DM, a message carries no author
    asyncio.run(_text(bot, exchange_id = 'd1'))
    assert all(e.user is None for e in bot.of_type(MessageEvent) if e.exchange_id == 'd1')

def test_a_pause_of_a_room():
    """ The command `pause` (for anyone in a room) : the thread broken, the room still heard, confirmed by a reaction —
    else by a fixed text ; in a DM, only a text """
    llm = FakeLLM([('Oui.', END_OF_STREAM)])
    bot = _bot(llm, speech = {'names' : ['Totoro']})
    room = lambda user, text: make_message(user, channel_id = 'room', text = text, is_dm = False)
    reactions = []
    async def react(message, emoji):
        reactions.append((message.text, emoji))
        return True

    async def main():
        await bot.handle_text(room('pazu', 'Totoro, tu es là ?'))
        answered = len(bot.replies)
        bot.platform.react = react
        await bot.handle_message(room('pazu', '.pause'))
        assert reactions == [('.pause', PAUSE_EMOJI)] and len(bot.replies) == answered
        await bot.handle_text(room('pazu', 'Claude, une question'))
        assert len(llm.calls) == 1 and llm.heard[-1][1] == 'Claude, une question'

        # a platform without reactions : the fixed text, for the whole room
        del bot.platform.react
        await bot.handle_message(room('pazu', '.pause'))
        assert bot.replies[answered :] == [PAUSED_MESSAGE.format(agent = 'Totoro')['en']]
        assert bot.of_type(ChannelNotice)[-1].audience == 'channel'
        await bot.handle_message(make_message('pazu', text = '.pause'))
        assert bot.replies[-1] == PAUSE_IN_DM_MESSAGE.format(agent = 'Totoro')['en']

    asyncio.run(main())


def test_the_files_sent_before_a_call_join_the_exchange():
    """ The files an author sent in the channel without answer (the pending files of the bot) join its next exchange,
    within the thread window : a picture posted, then the agent called """
    import time

    llm = FakeLLM([('Oui.', END_OF_STREAM)])
    bot = _bot(llm, speech = {'names' : ['Totoro']})
    pending = {('pazu', 'room') : [('/files/old.png', time.time() - 3600), ('/files/chat.png', time.time())]}
    bot.document_manager._new_files.update(pending)

    async def main():
        await bot.handle_text(make_message('pazu', channel_id = 'room', text = 'Totoro, regarde ma photo', is_dm = False))
        assert llm.calls[0]['attachments'] == {'image' : ['/files/chat.png']}
        assert bot.document_manager.get_new_files('pazu', 'room') == []

    asyncio.run(main())


class _Output:
    """ The result of a request rolled back without answer (its `error`, see `BaseLLM.infer`) """
    def __init__(self, error):
        self.error = error

    async def aget(self):
        return {'error' : self.error}

def _room_files(bot, * paths):
    """ The files `paths` pazu sent in the channel `room` without answer (the pending files of the bot) """
    import time
    bot.document_manager._new_files[('pazu', 'room')] = [(path, time.time()) for path in paths]
    return lambda text: make_message('pazu', channel_id = 'room', text = text, is_dm = False)

def test_an_input_too_long_for_the_model_keeps_its_files():
    """ A turn rolled back because its input does not fit (`context_overflow`) : the code `too_long` and its text, the
    files of the exchange left new for the next one — consumed once it is answered """
    llm = FakeLLM([])
    llm.result = _Output('context_overflow')
    bot = _bot(llm, speech = {'names' : ['Totoro']})
    room = _room_files(bot, '/files/a.jpg', '/files/b.jpg')

    async def main():
        await bot.handle_text(room('Totoro, regarde mes photos'))
        exchange = bot.exchanges.recent('room', llm.calls[0]['exchange_id'])
        assert exchange.error_code == TOO_LONG and bot.replies[-1] == EXCHANGE_ERROR_TEXTS[TOO_LONG]['en']
        assert bot.document_manager.get_new_files('pazu', 'room', pop = False) == ['/files/a.jpg', '/files/b.jpg']

        llm.items, llm.result = [('Jolies !', END_OF_STREAM)], None
        await bot.handle_text(room('Totoro, et maintenant ?'))
        assert llm.calls[-1]['attachments'] == {'image' : ['/files/a.jpg', '/files/b.jpg']}
        assert bot.document_manager.get_new_files('pazu', 'room', pop = False) == []

    asyncio.run(main())

def test_the_files_of_an_exchange_are_the_same_at_every_try():
    """ A turn waiting for the agent (`busy`) tries again with the files of its exchange """
    llm = _BusyOnce([('Oui.', END_OF_STREAM)])
    bot = _bot(llm, speech = {'names' : ['Totoro']}, busy_wait = 30.)
    room = _room_files(bot, '/files/a.jpg')

    async def main():
        task = asyncio.ensure_future(bot.handle_text(room('Totoro, regarde')))
        for _ in range(100):
            if llm.release is not None: break     # the turn is waiting : a release before it would be missed
            await asyncio.sleep(0.01)
        llm.released()
        await asyncio.wait_for(task, timeout = 5)

    asyncio.run(main())
    assert [call['attachments'] for call in llm.calls] == [{'image' : ['/files/a.jpg']}] * 2
    assert bot.document_manager.get_new_files('pazu', 'room', pop = False) == []
