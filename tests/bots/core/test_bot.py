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

""" Tests for the engine of a bot (:class:`bots.core.bot.Bot`) and its platforms. """

import time
import signal
import asyncio
import hashlib
import dataclasses

import pytest

from bots.core import command
from bots.core.bot import UNAUTHORIZED_COMMAND_MESSAGE, Bot
from bots.core.people import People
from bots.core.events import (
    ASLEEP, ASSISTANT, CLOSED, DONE, ERROR, HEARD, LOCKED, LOG, QUOTA, RUNNING, UNAUTHORIZED, UNAVAILABLE,
    UNKNOWN_ATTACHMENT, UNSUPPORTED_MODALITY, USER, ExchangeStatus, MessageEvent, Notice, SessionEvent, Trace
)
from bots.core.exchange import ExchangeError
from bots.core.message import Message, channel_key
from tests.bots._helpers import (
    EchoFeature, FakeModel, RecordingBot, RecordingPlatform, make_message, make_models, make_resources
)

PHOTO   = b'\xff\xd8 a jpeg'
PHOTO_ID    = hashlib.sha256(PHOTO).hexdigest()


# --- emit --------------------------------------------------------------------------

def _rendering(bot):
    """ What the platform of `bot` renders, apart from what the listeners see """
    rendered = []
    async def render(origin, event, payload = None):
        rendered.append(event)
    bot.platform.render = render
    return rendered

def test_listeners_see_every_event_but_log_ones_are_not_rendered(asserts):
    bot = RecordingBot()
    rendered = _rendering(bot)
    asyncio.run(bot.emit(None, Trace(name = 'stt_start')))
    asyncio.run(bot.emit(None, Notice(text = 'hi')))

    asserts.assert_equal(2, len(bot.events))
    asserts.assert_equal(['notice'], [event.type for event in rendered])
    assert Trace.audience == LOG

def test_failing_listener_does_not_break_emit(asserts):
    bot = RecordingBot()
    rendered = _rendering(bot)
    bot.listeners.insert(0, lambda * _: 1 / 0)

    asyncio.run(bot.emit(None, Notice(text = 'hi')))
    asserts.assert_equal(1, len(bot.events))
    asserts.assert_equal(1, len(rendered))

def test_remove_listener(asserts):
    bot, seen = RecordingBot(), []
    listener = bot.add_listener(lambda * args: seen.append(args))
    bot.remove_listener(listener)

    asyncio.run(bot.emit(None, Notice(text = 'hi')))
    asserts.assert_equal([], seen)

def test_default_rendering_suits_a_chat_platform(asserts):
    bot, origin = RecordingBot(), make_message()

    async def main():
        await bot.emit(origin, Notice(text = 'notice'))
        await bot.emit(origin, MessageEvent('x', ASSISTANT, 'partial'))
        await bot.emit(origin, MessageEvent('x', USER, 'transcription', final = True))
        await bot.emit(origin, MessageEvent('x', ASSISTANT, 'answer', final = True))
        await bot.emit(origin, ExchangeStatus('x', RUNNING))
        await bot.emit(origin, ExchangeStatus('x', ERROR, error_code = 'oops'))
        # bot-level events have no origin to reply to
        await bot.emit(None, Notice(text = 'nobody'))

    asyncio.run(main())

    asserts.assert_equal(['notice', 'answer'], bot.replies[:2])
    asserts.assert_equal(3, len(bot.replies))
    assert 'oops' in str(bot.replies[2])


# --- exchange handlers -------------------------------------------------------------

def test_register_feature_with_modalities():
    feature = EchoFeature(('text', 'voice'))
    bot = RecordingBot(features = [feature])

    assert bot.exchange_handlers['text'] == feature.handle_exchange
    assert bot.exchange_handlers['voice'] == feature.handle_exchange

def test_a_modality_has_a_single_handler():
    with pytest.raises(ValueError):
        RecordingBot(features = [EchoFeature(), EchoFeature()])

def test_start_exchange_runs_the_handler(asserts):
    feature = EchoFeature()
    bot = RecordingBot(features = [feature])

    exchange = asyncio.run(bot.start_exchange(make_message(), 'text', data = {'text' : 'hi'}))

    asserts.assert_equal([exchange], feature.handled)
    asserts.assert_equal([RUNNING, DONE], bot.statuses(exchange.id))

def test_unsupported_modality_is_an_error_status(asserts):
    bot = RecordingBot(features = [EchoFeature()])

    exchange = asyncio.run(bot.start_exchange(make_message(), 'voice', exchange_id = 'v'))

    assert exchange is None
    status = bot.of_type(ExchangeStatus)[-1]
    asserts.assert_equal(('v', ERROR, UNSUPPORTED_MODALITY), (status.exchange_id, status.status, status.error_code))

def test_invalid_exchange_id_is_an_error_status(asserts):
    bot = RecordingBot(features = [EchoFeature()])

    assert asyncio.run(bot.start_exchange(make_message(), 'text', exchange_id = 'a b')) is None
    asserts.assert_equal([ERROR], bot.statuses())

class _Speech:
    """ A provider of the decision of speech : a message opening with « Totoro » is answered, the others heard """
    def __init__(self):
        self.bot    = None
        self.heard  = []

    def set_bot(self, bot):
        self.bot = bot
        return self

    def speech_decision(self, message):
        return 'name' if message.text.startswith('Totoro') else None

    async def hear_message(self, message, *, exchange_id = None):
        self.heard.append((message.text, exchange_id))

def _room_input(bot, text, exchange_id, ** kwargs):
    message = dataclasses.replace(make_message('pazu', channel_id = 'room', is_dm = False), text = text)
    async def main():
        exchange = await bot.open_exchange(message, 'text', exchange_id = exchange_id, data = {'text' : text}, ** kwargs)
        if exchange is not None: await bot.run_exchange(exchange)
        await asyncio.sleep(0)
        return exchange
    return asyncio.run(main())

def test_an_input_of_a_room_left_by_the_decision_of_speech_is_heard(asserts):
    feature, speech = EchoFeature(), _Speech()
    bot = RecordingBot(features = [feature, speech])

    assert _room_input(bot, 'Bonjour à tous', 'h1', speech = True) is None
    asserts.assert_equal([HEARD], bot.statuses('h1'))
    message, = bot.of_type(MessageEvent)
    asserts.assert_equal((USER, 'Bonjour à tous', 'Pazu', 'pazu'), (message.role, message.text, message.user, message.user_id))
    asserts.assert_equal([('Bonjour à tous', 'h1')], speech.heard)
    asserts.assert_equal([], feature.handled)
    # a closed exchange : the same id re-sent is replayed, never heard twice
    assert bot.exchanges.recent('room', 'h1') is not None

    _room_input(bot, 'Totoro, tu es là ?', 'a1', speech = True)
    asserts.assert_equal([RUNNING, DONE], bot.statuses('a1'))
    asserts.assert_equal(1, len(feature.handled))

def test_the_decision_of_speech_only_applies_when_asked(asserts):
    """ Without `speech` (a chat platform decides in `handle_text`), in a DM, or without hook : the input is run """
    feature = EchoFeature()
    bot = RecordingBot(features = [feature, _Speech()])
    _room_input(bot, 'Bonjour', 'e1')
    asserts.assert_equal([RUNNING, DONE], bot.statuses('e1'))

    asyncio.run(bot.start_exchange(make_message(), 'text', exchange_id = 'e2', data = {'text' : 'Bonjour'}, speech = True))
    asserts.assert_equal([RUNNING, DONE], bot.statuses('e2'))

    alone = RecordingBot(features = [EchoFeature()])
    _room_input(alone, 'Bonjour', 'e3', speech = True)
    asserts.assert_equal([RUNNING, DONE], alone.statuses('e3'))

def test_exchange_ensures_its_profile_first(asserts):
    loaded  = []
    async def handler(exchange):
        loaded.append(bot.resources.capabilities)

    bot = RecordingBot(features = [EchoFeature(handler = handler)], resources = make_resources())
    asyncio.run(bot.start_exchange(make_message(), 'text'))

    asserts.assert_equal([['text']], loaded)

@pytest.mark.parametrize('ready', (True, False))
def test_an_input_is_in_the_snapshots_while_its_models_are_loaded(asserts, ready):
    """ A page opened meanwhile, or after a failure (to send it again), shows it : the event itself is its handler's """
    models = make_models(llm = {'ready' : ready})
    gate, bot = models['llm'].block(), RecordingBot(features = [EchoFeature()], resources = make_resources(models = models))
    message = make_message()

    def texts():
        return [[m['text'] for m in ex['messages']] for ex in bot.exchanges.snapshot(channel_key(message))]

    async def main():
        exchange = asyncio.ensure_future(bot.start_exchange(message, 'text', data = {'text' : 'Bonjour'}))
        while not models['llm'].started: await asyncio.sleep(0.005)
        meanwhile = texts()
        gate.set()
        await exchange
        return meanwhile

    asserts.assert_equal([['Bonjour']], asyncio.run(main()))
    asserts.assert_equal([['Bonjour']], texts())
    asserts.assert_equal([], bot.of_type(MessageEvent))

def test_exchange_fails_when_its_profile_cannot_be_loaded(asserts):
    feature = EchoFeature(('voice', ))
    bot = RecordingBot(features = [feature], resources = make_resources())

    exchange = asyncio.run(bot.start_exchange(make_message('guest'), 'voice'))

    # the assistant sleeps : nothing is loaded for a user who may not load it
    asserts.assert_equal([], feature.handled)
    asserts.assert_equal(ASLEEP, exchange.error_code)
    asserts.assert_equal([RUNNING, ERROR], bot.statuses(exchange.id))
    asserts.assert_equal([], bot.resources.models['stt'].started)

def test_a_chat_tells_that_the_assistant_sleeps(asserts):
    from bots.platforms.platform import EXCHANGE_ERROR_TEXTS

    bot = RecordingBot(features = [EchoFeature()], resources = make_resources(public = ()), lang = 'en')
    asyncio.run(bot.start_exchange(make_message('guest'), 'text', data = {'text' : 'hi'}))
    asserts.assert_equal(EXCHANGE_ERROR_TEXTS[ASLEEP].format(agent = 'test')['en'], bot.replies[-1])
    assert 'test' in bot.replies[-1]

def test_a_guest_waits_for_a_model_an_admin_is_loading(asserts):
    feature = EchoFeature(('voice', ))
    bot = RecordingBot(admin_ids = ('root', ), features = [feature], resources = make_resources(public = ()))

    async def main():
        loading = asyncio.ensure_future(bot.resources.ensure('voice', make_message('root')))
        await asyncio.sleep(0)
        exchange = await bot.start_exchange(make_message('guest'), 'voice')
        await loading
        return exchange

    exchange = asyncio.run(main())
    asserts.assert_equal(DONE, exchange.status)
    asserts.assert_equal(1, len(feature.handled))

def test_modality_without_profile_needs_no_resource(asserts):
    feature = EchoFeature(('camera', ))
    bot = RecordingBot(features = [feature], resources = make_resources())

    asyncio.run(bot.start_exchange(make_message(), 'camera'))
    asserts.assert_equal(1, len(feature.handled))
    asserts.assert_equal([], bot.resources.capabilities)

def test_handler_error_code_reaches_the_status(asserts):
    async def handler(exchange):
        raise ExchangeError('quota')

    bot = RecordingBot(features = [EchoFeature(handler = handler)])
    exchange = asyncio.run(bot.start_exchange(make_message(), 'text'))

    asserts.assert_equal('quota', exchange.error_code)


# --- commands ----------------------------------------------------------------------

def test_execute_command_checks_the_permissions(asserts):
    bot = RecordingBot(admin_ids = ('root', ))

    asyncio.run(bot.execute_command(make_message('guest'), 'kill'))
    asyncio.run(bot.execute_command(make_message('guest'), 'unknown'))
    asyncio.run(bot.execute_command(make_message('guest'), 'hello'))

    asserts.assert_equal(3, len(bot.replies))
    assert 'Guest' in str(bot.replies[-1])

@command(description = 'A command without state')
async def ping(message):
    return 'pong'

def test_a_guest_runs_the_commands_for_everyone_only_in_a_room_of_a_strict_platform(asserts):
    bot = RecordingBot(admin_ids = ('root', ), features = [_EveryoneCommands()], lang = 'en')

    asyncio.run(bot.handle_message(make_message('guest', channel_id = 'room', is_dm = False, text = '/hello')))
    asyncio.run(bot.handle_message(make_message('guest', channel_id = 'room', is_dm = False, text = '/step')))
    asyncio.run(bot.handle_message(make_message('root', channel_id = 'room', is_dm = False, text = '/hello')))
    asyncio.run(bot.handle_message(make_message('guest', text = '/hello')))

    asserts.assert_equal(UNAUTHORIZED_COMMAND_MESSAGE['en'], bot.replies[0])
    asserts.assert_equal(['stepped', 'Hello Root !', 'Hello Guest !'], [bot.resolve(reply) for reply in bot.replies[1 :]])

def test_an_input_refused_by_its_platform_is_never_opened(asserts):
    texts, feature = _Texts(), EchoFeature()
    bot = RecordingBot(admin_ids = ('root', ), features = [texts, feature], resources = make_resources())
    # the room `locked` refuses its inputs
    bot.platform.input_refusal = lambda origin: LOCKED if origin.channel_id == 'locked' else None
    refused = []
    async def on_refused(message, code):
        refused.append((message.user_id, message.text, code))
    bot.platform.refused = on_refused

    async def main():
        await bot.start_exchange(make_message('guest', channel_id = 'locked', is_dm = False), 'text', data = {'text' : 'hi'})
        await bot.handle_message(make_message('guest', channel_id = 'locked', is_dm = False, text = 'Totoro, hi'))
        await bot.handle_message(make_message('guest', channel_id = 'locked', is_dm = False, text = '/hello'))
        await bot.handle_message(make_message('root', channel_id = 'locked', is_dm = False, text = '/hello'))

    asyncio.run(main())
    asserts.assert_equal(LOCKED, bot.of_type(ExchangeStatus)[-1].error_code)
    asserts.assert_equal(([], []), (feature.handled, texts.texts))
    asserts.assert_equal([('guest', 'Totoro, hi', LOCKED), ('guest', '/hello', LOCKED)], refused)
    # an admin's command runs in a locked room
    asserts.assert_equal('Hello Root !', bot.resolve(bot.replies[-1]))
    asserts.assert_equal([], bot.resources.models['llm'].started)

def test_a_plain_function_is_a_command(asserts):
    bot = RecordingBot(commands = [ping])
    asyncio.run(bot.handle_message(make_message(text = '/ping')))
    asserts.assert_equal(['pong'], bot.replies)


# --- resent inputs, attachments, model commands ------------------------------------

def test_a_resent_input_replays_its_closed_exchange(asserts):
    async def handler(exchange):
        await feature.bot.emit(exchange.origin, MessageEvent(exchange.id, ASSISTANT, 'answer', final = True))

    feature = EchoFeature(handler = handler)
    bot = RecordingBot(features = [feature])

    async def main():
        await bot.start_exchange(make_message(), 'text', exchange_id = 'e1', data = {'text' : 'hi'})
        bot.events.clear()
        # the client lost its connection before the answer, and sends its input again
        return await bot.start_exchange(make_message(), 'text', exchange_id = 'e1', data = {'text' : 'hi'})

    assert asyncio.run(main()) is None
    # not run twice : its answer and its final status are emitted again
    asserts.assert_equal(1, len(feature.handled))
    asserts.assert_equal(['answer'], [event.text for event in bot.of_type(MessageEvent)])
    asserts.assert_equal([DONE], bot.statuses('e1'))

def test_attachments_are_resolved_to_their_files(tmp_path, asserts):
    feature = EchoFeature()
    bot = RecordingBot(features = [feature], directory = str(tmp_path))

    async def main():
        path = await bot.save_upload(make_message(), PHOTO_ID, PHOTO, 'jpg')
        await bot.start_exchange(make_message(), 'text', data = {'text' : 'hi'}, attachments = [PHOTO_ID])
        return path

    path = asyncio.run(main())

    asserts.assert_equal([PHOTO_ID], feature.handled[0].attachments)
    asserts.assert_equal([path], feature.handled[0].files)

def test_unknown_attachment_is_an_error_status(tmp_path, asserts):
    feature = EchoFeature()
    bot = RecordingBot(features = [feature], directory = str(tmp_path))

    asyncio.run(bot.start_exchange(make_message(), 'text', exchange_id = 'e1', attachments = [PHOTO_ID]))

    asserts.assert_equal([], feature.handled)
    asserts.assert_equal(UNKNOWN_ATTACHMENT, bot.of_type(ExchangeStatus)[-1].error_code)

def test_upload_over_quota_is_an_exchange_error(tmp_path, asserts):
    bot = RecordingBot(directory = str(tmp_path), max_size_per_user = 1)

    with pytest.raises(ExchangeError) as error:
        asyncio.run(bot.save_upload(make_message(), PHOTO_ID, PHOTO, 'jpg'))
    asserts.assert_equal(QUOTA, error.value.code)

class _ModelWithCommand(FakeModel):
    @command(description = 'Start a new session')
    async def new(self, message):
        return 'new session'

def test_the_commands_of_the_models_are_registered():
    models = {** make_models(), 'llm' : _ModelWithCommand('llm')}
    bot = RecordingBot(resources = make_resources(models))

    assert 'new' in bot.commands


# --- closing the conversations (before powering off) -----------------------------------------

class _Closer(EchoFeature):
    """ A feature closing the sessions of the conversations it is given (like `LLMFeature`) """
    def __init__(self, fail = False):
        super().__init__()
        self.fail   = fail
        self.closed = []

    async def close_sessions(self, origins):
        if self.fail: raise RuntimeError('boom')
        self.closed.append([origin.channel_id for origin in origins])
        return [{'session_id' : 's-' + origin.channel_id} for origin in origins]

def test_close_sessions_closes_the_conversations_then_refuses_the_inputs(asserts):
    closer = _Closer()
    bot = RecordingBot(features = [closer])
    asyncio.run(bot.start_exchange(make_message(), 'text', data = {'text' : 'hi'}))

    closed = asyncio.run(bot.close_sessions())

    asserts.assert_equal([['anna']], closer.closed)
    asserts.assert_equal([{'session_id' : 's-anna'}], closed)
    assert bot.closing
    exchange = asyncio.run(bot.start_exchange(make_message(), 'text', exchange_id = 'late', data = {'text' : 'hi'}))
    assert exchange is None
    asserts.assert_equal([ERROR], bot.statuses('late'))
    asserts.assert_equal(UNAVAILABLE, bot.of_type(ExchangeStatus)[-1].error_code)

def test_a_failing_closer_never_breaks_the_shutdown():
    bot = RecordingBot(features = [_Closer(fail = True)])
    assert asyncio.run(bot.close_sessions()) == []

def test_a_closed_session_is_a_boundary_of_the_snapshot(asserts):
    feature = EchoFeature()
    bot = RecordingBot(features = [feature])
    asyncio.run(bot.start_exchange(make_message(), 'text', exchange_id = 'e1', data = {'text' : 'hi'}))

    # longer than the precision of the clock of Windows
    time.sleep(0.03)
    asyncio.run(bot.emit(make_message(), SessionEvent(action = CLOSED, session_id = 's1', end = 1.0)))
    asserts.assert_equal([], bot.exchanges.snapshot('anna'))


# --- several platforms ----------------------------------------------------------------

class _ChatPlatform(RecordingPlatform):
    """ A chat platform : its members, its room scopes (none for `closed-room`), its serving task """
    name    = 'chat'
    strict_commands = False

    def __init__(self, ** kwargs):
        super().__init__(** kwargs)
        self.fail    = False

    def channel_members(self, origin):
        return ['m1', 'm2']

    def room_scopes(self, origin):
        return [] if origin.channel_id == 'closed-room' else ['chat:private:1']

    async def serve(self):
        if self.fail: raise _BadToken('bad token')
        await super().serve()

    def is_permanent_failure(self, error):
        return isinstance(error, _BadToken)

class _BadToken(Exception):
    """ A failure no other try solves """

class _Flaky(_ChatPlatform):
    """ A platform failing `failures` times (no network yet), then connected """
    name = 'flaky'

    def __init__(self, failures, ** kwargs):
        super().__init__(** kwargs)
        self.failures, self.tries = failures, 0
        self.connected = asyncio.Event()

    async def serve(self):
        self.tries += 1
        if self.tries <= self.failures: raise OSError('Temporary failure in name resolution')
        self.connected.set()
        await asyncio.Event().wait()

class _Texts:
    """ Records the free texts it receives """
    def __init__(self):
        self.texts = []
        self.bot = None

    def set_bot(self, bot):
        self.bot = bot
        return self

    async def handle_text(self, message):
        self.texts.append(message.text)

def _chat_message(user_id = 'u1', *, channel_id = 'room', text = '', is_dm = False, files = ()):
    return dataclasses.replace(
        make_message(user_id, channel_id = channel_id, text = text, is_dm = is_dm, platform = 'chat'), files = list(files)
    )

def test_each_platform_renders_what_is_emitted_for_its_messages(asserts):
    chat = _ChatPlatform()
    host = RecordingBot(platforms = [chat], lang = 'fr')
    origin = _chat_message()

    async def main():
        await host.reply(origin, 'reply')
        await host.emit(origin, Notice(text = 'notice'))
        await host.emit(make_message(), Notice(text = 'host'))

    asyncio.run(main())
    asserts.assert_equal(['reply', 'notice'], chat.replies)
    asserts.assert_equal(['host'], host.replies)
    # the listeners of the bot see every event, the platform has its language
    asserts.assert_equal(2, len(host.events))
    assert chat.bot is host and chat.lang == 'fr' and host.platform_of(origin) is chat

def test_a_bot_level_event_is_rendered_by_every_platform(asserts):
    chat = _ChatPlatform()
    host = RecordingBot(platforms = [chat])
    rendered = []
    async def render(origin, event, payload = None):
        rendered.append(event.type)
    host.platform.render = chat.render = render

    asyncio.run(host.emit(None, Notice(text = 'everyone')))
    asserts.assert_equal(['notice', 'notice'], rendered)

def test_the_platform_of_a_message(asserts):
    alone = Bot(name = 'solo', directory = '/tmp/unused', platforms = [_ChatPlatform()])
    # a message without platform : the only one of the bot
    assert alone.platform_of(Message(context = None, text = '')) is alone.platforms['chat']
    with pytest.raises(LookupError): alone.platform_of(make_message())
    with pytest.raises(LookupError): RecordingBot(platforms = [_ChatPlatform()]).platform_of(Message(context = None, text = ''))
    # a message of an unknown platform is never rendered elsewhere, nor answered
    bot = RecordingBot()
    asyncio.run(bot.emit(_chat_message(), Notice(text = 'lost')))
    asserts.assert_equal([], bot.replies)
    assert not bot.is_admin(_chat_message())

def test_a_platform_runs_one_bot_under_one_name():
    host = RecordingBot()
    host.add_platform(_ChatPlatform())
    with pytest.raises(ValueError): host.add_platform(_ChatPlatform())
    with pytest.raises(ValueError): RecordingBot().add_platform(host.platforms['chat'])

def test_the_admins_are_those_of_the_platform_of_the_message():
    host = RecordingBot(admin_ids = ['u1'], platforms = [_ChatPlatform(admin_ids = [9])])
    assert host.is_admin(make_message('u1'))
    assert not host.is_admin(_chat_message('u1'))
    assert host.is_admin(_chat_message('9')) and not host.is_admin(make_message('9'))
    assert not host.is_admin(None)

def test_an_admin_person_is_an_admin_on_every_platform():
    people = People({'anna' : ['test:root', 'chat:7'], 'pazu' : ['chat:8']}, admin_accounts = ['test:root'])
    host   = RecordingBot(people = people, platforms = [_ChatPlatform()])
    assert people.admins == ['anna']
    assert host.is_admin(_chat_message('7', is_dm = True)) and host.is_admin_account('chat', 7)
    assert not host.is_admin(_chat_message('8')) and not host.is_admin_account('other', '7')

def test_the_audience_of_a_message_is_described_by_its_platform():
    people = People({'anna' : ['chat:m1', 'chat:7']})
    host   = RecordingBot(people = people, platforms = [_ChatPlatform()])
    # a room : its members (`m1` is `anna`), a DM : its person
    assert host.audience(_chat_message('8')) == ['anna', 'm2']
    assert host.audience(_chat_message('7', is_dm = True)) == ['anna']

def test_the_conversations_to_close(asserts):
    class _Accounts(_ChatPlatform):
        def known_origins(self):
            return [Message(context = None, text = '', user_id = 'u9', channel_id = 'dm-9', is_dm = True, platform = 'chat')]

    people = People({'anna' : ['chat:u1', 'chat:u9']}, rooms = ['chat:private:1'])
    host = RecordingBot(people = people, features = [_Texts()], platforms = [_Accounts()])

    asyncio.run(host.handle_message(_chat_message(text = 'bonjour')))
    asyncio.run(host.handle_message(_chat_message(channel_id = 'closed-room', text = 'bonjour')))
    asyncio.run(host.handle_message(_chat_message('u1', channel_id = 'dm-1', text = 'salut', is_dm = True)))
    origins = host.conversation_origins()
    # the last admitted message of each channel without its content, then the conversations of the platforms : one
    # per conversation (the DM of `u9` is the conversation of `anna`, as the DM of `u1`)
    asserts.assert_equal(['room', 'dm-1'], [origin.channel_id for origin in origins])
    assert origins[0].text == '' and origins[0].platform == 'chat'

def test_a_refused_message_is_dropped_before_its_files_and_commands(asserts, monkeypatch):
    texts = _Texts()
    host  = RecordingBot(people = People(rooms = ['chat:private:1']), features = [texts], platforms = [_ChatPlatform()])
    saved = []
    async def save_attachments(* args, ** kwargs):
        saved.append(args)
        return [], []
    monkeypatch.setattr(host.document_manager, 'save_attachments', save_attachments)

    async def main():
        await host.handle_message(_chat_message(channel_id = 'closed-room', text = 'salut', files = ['a.png']))
        await host.handle_message(_chat_message(channel_id = 'closed-room', text = '.hello'))
        await host.handle_message(_chat_message(text = 'salut', files = ['a.png']))

    asyncio.run(main())
    asserts.assert_equal(['salut'], texts.texts)
    asserts.assert_equal(1, len(saved))
    asserts.assert_equal([], host.platforms['chat'].replies + host.replies)

def test_a_refused_input_fails_before_its_handler(asserts):
    feature = EchoFeature()
    host = RecordingBot(features = [feature], people = People({'anna' : ['test:anna']}))
    origin = make_message('u1', channel_id = 'dm-u1')

    assert asyncio.run(host.start_exchange(origin, 'text', data = {'text' : 'hi'})) is None
    asserts.assert_equal([], feature.handled)
    asserts.assert_equal([ERROR], host.statuses())
    asserts.assert_equal(UNAUTHORIZED, host.of_type(ExchangeStatus)[-1].error_code)
    # the DM of a known person is its conversation
    assert host.conversation_key(make_message('anna', channel_id = 'dm-a')) == 'anna'
    assert host.conversation_key(origin) == 'dm-u1'

def test_the_commands_of_a_chat_platform(asserts):
    texts = _Texts()
    chat  = _ChatPlatform(admin_ids = ['admin'])
    host  = RecordingBot(features = [texts], platforms = [chat], lang = 'en')

    async def main():
        await host.handle_message(_chat_message('u1', text = '.hello', is_dm = True))      # a command in a DM
        await host.handle_message(_chat_message('u1', text = '... bon'))                  # not a command
        await host.handle_message(_chat_message('u1', text = '/shrug'))                   # an unknown command
        await host.handle_message(_chat_message('u1', text = '.hello'))                   # a guest's in a room
        await host.handle_message(_chat_message('admin', text = '.hello'))                # an admin's in a room

    asyncio.run(main())
    asserts.assert_equal(['... bon', '/shrug', '.hello'], texts.texts)
    asserts.assert_equal(2, len(chat.replies))
    # a strict platform answers an unknown command
    asyncio.run(host.handle_message(make_message('u1', text = '/shrug')))
    asserts.assert_equal(1, len(host.replies))


# --- life cycle -----------------------------------------------------------------------

def test_the_platforms_are_started_and_stopped(asserts):
    good, bad = _ChatPlatform(), _ChatPlatform()
    bad.name = 'other'
    bad.fail = True
    host = RecordingBot(platforms = [good, bad], resources = make_resources())

    async def main():
        await host.start()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        running = [task.done() for task in host._platform_tasks]
        await host.stop()
        return running

    # the platform failing for good is over (logged), the other ones run until they are stopped
    asserts.assert_equal([False, False, True], asyncio.run(main()))
    asserts.assert_equal([1, 1, 1], [host.platform.closed, good.closed, bad.closed])
    asserts.assert_equal([], host._platform_tasks)
    assert all(model.stopped for model in host.resources.models.values())

def test_serve_runs_until_a_stop_is_requested():
    host = RecordingBot(platforms = [_ChatPlatform()])

    async def main():
        task = asyncio.ensure_future(host.serve())
        await asyncio.sleep(0.01)
        assert not task.done()
        host.request_stop()
        await asyncio.wait_for(task, timeout = 5)

    asyncio.run(main())
    assert host.platform.closed == 1 and host.platforms['chat'].closed == 1

def test_a_signal_stops_the_bot_without_the_handlers_of_the_loop(monkeypatch):
    """ The loops of Windows have no signal handler """
    def missing(* _): raise NotImplementedError()

    host, aborts    = RecordingBot(), []
    request_stop    = host.request_stop
    host.request_stop   = lambda *, abort = False: (aborts.append(abort), request_stop(abort = abort))
    previous    = signal.getsignal(signal.SIGTERM)
    async def main():
        monkeypatch.setattr(asyncio.get_running_loop(), 'add_signal_handler', missing, raising = False)
        for sig in (signal.SIGINT, signal.SIGTERM):
            task = asyncio.ensure_future(host.serve())
            await asyncio.sleep(0.05)
            signal.raise_signal(sig)
            await asyncio.wait_for(task, timeout = 5)

    asyncio.run(main())
    assert host.platform.closed == 2 and signal.getsignal(signal.SIGTERM) is previous
    # a Ctrl+C stops at once, a service manager lets the answers finish
    assert aborts == [True, False]

class _Answering(EchoFeature):
    """ An answer in progress until `finish` is set, or its abort ; `steps` : what happened """
    def __init__(self):
        super().__init__()
        self.steps, self.started, self.finish = [], asyncio.Event(), asyncio.Event()

    async def handle_exchange(self, exchange):
        exchange.on_abort(self.finish.set)
        self.started.set()
        await self.finish.wait()
        self.steps.append('aborted' if exchange.aborted else 'answered')

def _stop_while_answering(during):
    """ The steps of a bot stopped (`request_stop`) during an answer, `during(host, feature)` run meanwhile """
    feature = _Answering()
    host = RecordingBot(features = [feature], platforms = [_ChatPlatform()], resources = make_resources())
    stop = host.stop_providers
    host.stop_providers = lambda: (feature.steps.append('stopped'), stop())

    async def main():
        serving = asyncio.ensure_future(host.serve())
        await asyncio.sleep(0)
        exchange = asyncio.ensure_future(host.start_exchange(make_message(), 'text', data = {'text' : 'hi'}))
        await asyncio.wait_for(feature.started.wait(), timeout = 5)
        await during(host, feature)
        await asyncio.wait_for(asyncio.gather(serving, exchange), timeout = 5)

    asyncio.run(main())
    return feature.steps

def test_a_stopped_bot_finishes_its_answers_first():
    async def during(host, feature):
        host.request_stop()
        await asyncio.sleep(0.05)
        # no new input meanwhile, and its platforms still give the answer
        assert await host.start_exchange(make_message('pazu'), 'text', data = {'text' : 'hi'}) is None
        assert feature.steps == [] and host.platforms['chat'].closed == 0
        feature.finish.set()

    assert _stop_while_answering(during) == ['answered', 'stopped']

def test_a_bot_stopped_at_once_aborts_its_answers():
    async def at_once(host, feature):
        host.request_stop(abort = True)
    async def then_at_once(host, feature):
        host.request_stop()
        await asyncio.sleep(0.05)
        assert feature.steps == []
        host.request_stop(abort = True)

    for during in (at_once, then_at_once): assert _stop_while_answering(during) == ['aborted', 'stopped']

def test_an_answer_too_long_is_aborted(monkeypatch):
    from bots.core import bot as bot_module

    monkeypatch.setattr(bot_module, 'EXCHANGE_STOP_TIMEOUT', 0.05)
    async def during(host, feature):
        host.request_stop()
    assert _stop_while_answering(during) == ['aborted', 'stopped']

def test_serve_ends_with_its_platforms():
    class _Once(_ChatPlatform):
        async def serve(self):
            pass

    host = Bot(name = 'solo', directory = '/tmp/unused', platforms = [_Once()])
    asyncio.run(asyncio.wait_for(host.serve(), timeout = 5))
    with pytest.raises(RuntimeError): asyncio.run(Bot(name = 'none', directory = '/tmp/unused').serve())

def test_a_platform_is_tried_again_until_it_connects(monkeypatch):
    """ A failure of `serve` (e.g. the network not ready when the machine wakes up) tried again, at growing intervals ;
    the stop of the bot ends the tries """
    from bots.core import bot as bot_module

    delays = []
    sleep  = asyncio.sleep
    async def record(delay):
        delays.append(delay)
        await sleep(0)
    monkeypatch.setattr(bot_module.asyncio, 'sleep', record)

    flaky = _Flaky(failures = 3)
    host  = RecordingBot(platforms = [flaky])

    async def main():
        await host.start()
        await asyncio.wait_for(flaky.connected.wait(), timeout = 5)
        await host.stop()

    asyncio.run(main())
    assert flaky.tries == 4 and delays[:3] == [bot_module.PLATFORM_RETRY * 2 ** i for i in range(3)]
    assert host._platform_tasks == [] and flaky.closed == 1

def test_the_delay_between_two_tries_is_bounded(monkeypatch):
    from bots.core import bot as bot_module

    delays = []
    async def record(delay):
        delays.append(delay)
        if len(delays) >= 10: raise asyncio.CancelledError()
    monkeypatch.setattr(bot_module.asyncio, 'sleep', record)

    host = RecordingBot(platforms = [_Flaky(failures = 100)])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(host._serve_platform(host.platforms['flaky']))
    assert max(delays) == bot_module.PLATFORM_RETRY_MAX and delays[-1] == bot_module.PLATFORM_RETRY_MAX


# --- commands of a platform, tables ----------------------------------------------------

class _ChatCommands:
    """ A feature with a command of the platform `chat` only """
    bot = None

    def set_bot(self, bot):
        self.bot = bot
        return self

    @command(name = 'chatonly', platform = 'chat', description = 'a command of the chat')
    async def chatonly(self, message, * args, ** kwargs):
        return 'chat only'

def test_a_command_of_a_platform_runs_for_its_messages_only(asserts):
    chat = _ChatPlatform(admin_ids = ['u1'])
    host = RecordingBot(features = [_ChatCommands()], platforms = [chat], lang = 'en')

    asyncio.run(host.handle_message(_chat_message('u1', text = '.chatonly', is_dm = True)))
    asyncio.run(host.handle_message(make_message('u1', text = '/chatonly')))
    asserts.assert_equal(['chat only'], chat.replies)
    assert 'chatonly' in host.replies[-1] and 'chat' in host.replies[-1]
    # `help` lists it on its platform only
    assert 'chatonly' in asyncio.run(host.help(_chat_message('u1', is_dm = True)))['en']
    assert 'chatonly' not in asyncio.run(host.help(make_message('u1')))['en']

class _EveryoneCommands(_ChatCommands):
    """ A feature with a command for everyone, a property its registration must never evaluate, and an attribute
        hiding a command of the same name """
    def __init__(self):
        self.tables = {'a table' : 'not a command'}

    @property
    def model(self):
        raise RuntimeError('no model yet')

    @command(name = 'tables', admin = True, description = 'reload the tables')
    async def tables(self, message, * args, ** kwargs):
        return 'reloaded'

    @command(name = 'step', everyone = True, description = 'a command for everyone')
    async def step(self, message, * args, ** kwargs):
        return 'stepped'

def test_a_command_for_everyone_runs_for_a_guest_in_a_room(asserts):
    texts = _Texts()
    chat  = _ChatPlatform(admin_ids = ['admin'])
    host  = RecordingBot(features = [texts, _EveryoneCommands()], platforms = [chat], lang = 'en')

    asyncio.run(host.handle_message(_chat_message('u1', text = '.step')))
    asyncio.run(host.handle_message(_chat_message('u1', text = '.hello')))
    asserts.assert_equal(['stepped'], chat.replies)
    asserts.assert_equal(['.hello'], texts.texts)
    # the command hidden by an attribute of the instance is registered
    asyncio.run(host.handle_message(_chat_message('admin', text = '.tables')))
    asserts.assert_equal(['stepped', 'reloaded'], chat.replies)

def test_a_reaction_on_a_platform_without_reactions(asserts):
    chat = _ChatPlatform()
    host = RecordingBot(platforms = [chat])
    asserts.assert_equal(False, asyncio.run(host.react(_chat_message('u1'), '⏸️')))

def test_a_malformed_command_of_a_chat_is_answered(asserts):
    texts = _Texts()
    chat  = _ChatPlatform()
    host  = RecordingBot(features = [texts], platforms = [chat], lang = 'en')

    # `parse_command` refuses a text whose arguments it cannot read
    asyncio.run(host.handle_message(_chat_message('u1', text = '.hello --', is_dm = True)))
    asyncio.run(host.handle_message(_chat_message('u1', text = '.nothing --', is_dm = True)))
    asserts.assert_equal(1, len(chat.replies))
    asserts.assert_equal(['.nothing --'], texts.texts)

def test_the_tables_are_updated_by_a_provider():
    with pytest.raises(ExchangeError) as error: asyncio.run(RecordingBot().update_tables(names = {'7' : 'Nausicaä'}))
    assert error.value.code == UNAVAILABLE


# --- unique providers ---------------------------------------------------------------

class _UniqueModel(FakeModel):
    unique  = True

def _resources(llm):
    return make_resources({** make_models(), 'llm' : llm})

def test_a_unique_model_is_registered_once_and_shared():
    shared = _UniqueModel('llm')
    RecordingBot(features = [shared], resources = _resources(shared))
    with pytest.raises(ValueError):
        RecordingBot(features = [_UniqueModel('llm')], resources = _resources(_UniqueModel('llm')))
