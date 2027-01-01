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

""" Tests for the API served by :class:`bots.platforms.web.WebPlatform` (`/health`, `WS /events`), and its server. """

import json
import time
import asyncio

import numpy as np
import pytest

pytest.importorskip('fastapi')
pytest.importorskip('httpx')

from fastapi.testclient import TestClient

from bots.core.bot import Bot
from bots.core.people import People
from bots.platforms.web import WebPlatform, protocol
from bots.platforms.web.platform import ServerError
from bots.core.audio import pcm_to_array
from bots.core import command
from bots.core.events import ASSISTANT, CLOSED, EXPLICIT, UNKNOWN_LINE, USER, MessageEvent, Segment, SessionEvent
from bots.core.exchange import ExchangeError
from tests.bots._helpers import EchoFeature, make_resources

PHOTO   = b'\xff\xd8 a jpeg'
PHOTO_ID    = protocol.upload_id(PHOTO)

ADMIN, GUEST, OTHER = 'secret-admin', 'secret-guest', 'secret-other'

TOKENS = {
    ADMIN   : {'user_id' : 'root', 'user' : 'Root', 'is_admin' : True},
    GUEST   : {'user_id' : 'guest'},
    OTHER   : {'user_id' : 'other'}
}

def _client(tmp_path, features = (), ** kwargs):
    platform = WebPlatform(tokens = TOKENS)
    bot = Bot(name = 'test', directory = str(tmp_path), features = list(features), platforms = [platform], ** kwargs)
    return bot, TestClient(platform.app)

def _connect(client, token):
    return client.websocket_connect('/events', headers = {'x-token' : token})

def _recv(ws):
    """ `(message, payload)` of the next frame (`payload` is `None` for a text frame) """
    frame = ws.receive()
    if frame.get('text', None) is not None: return json.loads(frame['text']), None
    return protocol.unpack_frame(frame['bytes'])

def _recv_until(ws, predicate, limit = 20):
    """ Every frame received until (and including) the first one matching `predicate` """
    frames = []
    for _ in range(limit):
        frames.append(_recv(ws))
        if predicate(frames[-1][0]): return frames
    raise AssertionError('No matching frame in {}'.format(frames))

def _is_final(message):
    return message['type'] == 'exchange' and message['status'] in ('done', 'aborted', 'superseded', 'error')

def _send_text(ws, text, exchange_id = 'e1'):
    ws.send_text(json.dumps({'type' : 'input', 'modality' : 'text', 'text' : text, 'exchange_id' : exchange_id}))

def _types(frames):
    return [message['type'] for message, _ in frames]

def _feature(handler_factory, modalities = ('text', )):
    feature = EchoFeature(modalities)
    async def handler(exchange):
        await handler_factory(feature.bot, exchange)
    feature.handler = handler
    return feature

async def _echo_handler(bot, exchange):
    await bot.emit(exchange.origin, MessageEvent(exchange.id, ASSISTANT, 'echo : ' + exchange.text, final = True))


# --- health / session --------------------------------------------------------------

def test_health(tmp_path, asserts):
    _, client = _client(tmp_path, resources = make_resources())
    with client:
        health = client.get('/health').json()

    asserts.assert_equal(protocol.PROTOCOL_VERSION, health['protocol'])
    asserts.assert_equal({'llm' : 'off', 'stt' : 'off', 'tts' : 'off'}, health['models'])
    asserts.assert_equal([], health['capabilities'])

def test_health_without_resources(tmp_path, asserts):
    _, client = _client(tmp_path)
    with client:
        health = client.get('/health').json()

    asserts.assert_equal({}, health['models'])

def test_hello(tmp_path, asserts):
    _, client = _client(tmp_path, resources = make_resources())
    with client, _connect(client, ADMIN) as ws:
        hello, payload = _recv(ws)

    assert payload is None
    asserts.assert_equal('hello', hello['type'])
    asserts.assert_equal(protocol.PROTOCOL_VERSION, hello['protocol'])
    asserts.assert_equal(('Root', True, 1), (hello['user'], hello['is_admin'], hello['seq']))
    asserts.assert_equal([], hello['state']['capabilities'])
    assert hello['session_id']
    asserts.assert_equal({'text' : True, 'voice' : True}, {p : i['loadable'] for p, i in hello['profiles'].items()})
    asserts.assert_equal([], hello['exchanges'])

def test_hello_tells_a_guest_what_it_may_load(tmp_path, asserts):
    _, client = _client(tmp_path, resources = make_resources())
    with client, _connect(client, GUEST) as ws:
        hello, _ = _recv(ws)

    asserts.assert_equal({'text' : True, 'voice' : False}, {p : i['loadable'] for p, i in hello['profiles'].items()})

def test_invalid_token(tmp_path, asserts):
    _, client = _client(tmp_path)
    with client, _connect(client, 'nope') as ws:
        error, _ = _recv(ws)

    asserts.assert_equal(('error', protocol.UNAUTHENTICATED), (error['type'], error['code']))

def test_token_in_first_message(tmp_path, asserts):
    _, client = _client(tmp_path)
    with client, client.websocket_connect('/events') as ws:
        ws.send_text(json.dumps({'token' : GUEST}))
        hello, _ = _recv(ws)

    asserts.assert_equal('guest', hello['user'])


# --- inbound frames ----------------------------------------------------------------

def test_invalid_frame_is_answered_with_an_error(tmp_path, asserts):
    _, client = _client(tmp_path)
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        ws.send_text('{')
        ws.send_text(json.dumps({'text' : '/talk'}))
        first, second = _recv(ws)[0], _recv(ws)[0]

    asserts.assert_equal([protocol.INVALID_FRAME, protocol.UNKNOWN_TYPE], [first['code'], second['code']])
    asserts.assert_equal([2, 3], [first['seq'], second['seq']])

def test_command_answers_with_a_notice(tmp_path, asserts):
    _, client = _client(tmp_path)
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        ws.send_text(json.dumps({'type' : 'command', 'text' : '/hello'}))
        notice, _ = _recv(ws)

    asserts.assert_equal('notice', notice['type'])
    asserts.assert_equal(1, notice['id'])
    assert 'guest' in notice['text']

def test_unsupported_modality(tmp_path, asserts):
    _, client = _client(tmp_path)
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        _send_text(ws, 'hi')
        status, _ = _recv(ws)

    asserts.assert_equal(('exchange', 'e1', 'error', 'unsupported_modality'), (
        status['type'], status['exchange_id'], status['status'], status['error_code']
    ))


def test_a_rejected_input_fails_its_exchange_on_every_device(tmp_path, asserts, monkeypatch):
    """ An input the protocol refuses is a failed exchange : its client stops waiting for it """
    monkeypatch.setattr(protocol, 'MAX_TEXT_LENGTH', 4)
    _, client = _client(tmp_path, features = [_feature(_echo_handler)])
    with client, _connect(client, GUEST) as ws, _connect(client, GUEST) as other:
        _recv(ws), _recv(other)
        _send_text(ws, 'too long', exchange_id = 't1')
        statuses = [_recv(ws)[0], _recv(other)[0]]

    for status in statuses:
        asserts.assert_equal(('exchange', 't1', 'error', protocol.INVALID_MESSAGE), (
            status['type'], status['exchange_id'], status['status'], status['error_code']
        ))


# --- exchanges ---------------------------------------------------------------------

def test_text_exchange(tmp_path, asserts):
    feature = _feature(_echo_handler)
    _, client = _client(tmp_path, [feature])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        _send_text(ws, 'hi')
        frames = _recv_until(ws, _is_final)

    asserts.assert_equal(['exchange', 'message', 'exchange'], _types(frames))
    asserts.assert_equal(['running', 'done'], [frames[0][0]['status'], frames[2][0]['status']])
    asserts.assert_equal('echo : hi', frames[1][0]['text'])
    assert frames[1][0]['final']
    asserts.assert_equal('hi', feature.handled[0].text)

def test_the_thread_goes_to_every_session_of_the_channel(tmp_path, asserts):
    _, client = _client(tmp_path, [_feature(_echo_handler)])
    with client, _connect(client, GUEST) as phone, _connect(client, GUEST) as tablet, _connect(client, OTHER) as other:
        for ws in (phone, tablet, other): _recv(ws)

        _send_text(phone, 'hi')
        on_phone    = _recv_until(phone, _is_final)
        on_tablet   = _recv_until(tablet, _is_final)

        # another user receives nothing of it
        other.send_text(json.dumps({'type' : 'command', 'text' : '/hello'}))
        on_other    = _recv(other)[0]

    asserts.assert_equal(_types(on_phone), _types(on_tablet))
    asserts.assert_equal('echo : hi', on_tablet[1][0]['text'])
    asserts.assert_equal('notice', on_other['type'])

async def _speak_handler(bot, exchange):
    audio = exchange.data['audio']
    await bot.emit(exchange.origin, MessageEvent(exchange.id, USER, 'transcription', final = True))
    await bot.emit(exchange.origin, Segment(exchange.id, 0, 'answer', rate = exchange.data['rate']), payload = audio)
    await bot.emit(exchange.origin, MessageEvent(exchange.id, ASSISTANT, 'answer', final = True))

def test_voice_exchange_and_segment_audience(tmp_path, asserts):
    feature = _feature(_speak_handler, ('voice', ))
    _, client = _client(tmp_path, [feature])
    pcm = np.array([0, 16384, -16384], dtype = 'int16').tobytes()

    with client, _connect(client, GUEST) as phone, _connect(client, GUEST) as tablet:
        _recv(phone), _recv(tablet)

        phone.send_bytes(protocol.pack_frame({
            'type' : 'input', 'modality' : 'voice', 'rate' : 16000, 'exchange_id' : 'v1'
        }, pcm))
        on_phone    = _recv_until(phone, _is_final)
        on_tablet   = _recv_until(tablet, _is_final)

    asserts.assert_equal(['exchange', 'message', 'segment', 'message', 'exchange'], _types(on_phone))
    asserts.assert_equal(['exchange', 'message', 'message', 'exchange'], _types(on_tablet))

    segment, payload = on_phone[2]
    asserts.assert_equal(('answer', 0, 16000, 'int16'), (segment['text'], segment['index'], segment['rate'], segment['dtype']))
    asserts.assert_equal(pcm_to_array(pcm), pcm_to_array(payload), max_err = 1e-3)

    received = feature.inputs[0]
    asserts.assert_equal(16000, received['rate'])
    asserts.assert_equal(np.float32, received['audio'].dtype)

async def _endless_handler(bot, exchange):
    while exchange.is_valid: await asyncio.sleep(0.01)

def test_abort(tmp_path, asserts):
    _, client = _client(tmp_path, [_feature(_endless_handler)])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        _send_text(ws, 'hi')
        asserts.assert_equal('running', _recv(ws)[0]['status'])

        ws.send_text(json.dumps({'type' : 'abort'}))
        frames = _recv_until(ws, _is_final)

    asserts.assert_equal(['aborted'], [message['status'] for message, _ in frames])

def test_text_input_waits_behind_the_running_exchange(tmp_path, asserts):
    _, client = _client(tmp_path, [_feature(_endless_handler)])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        _send_text(ws, 'first', 'e1')
        _recv(ws)
        _send_text(ws, 'second', 'e2')
        queued, _ = _recv(ws)

        ws.send_text(json.dumps({'type' : 'abort', 'exchange_id' : 'e1'}))
        frames = _recv_until(ws, lambda m: m.get('exchange_id') == 'e2' and m['status'] == 'running')

    asserts.assert_equal(('e2', 'queued'), (queued['exchange_id'], queued['status']))
    asserts.assert_equal([('e1', 'aborted'), ('e2', 'running')], [(m['exchange_id'], m['status']) for m, _ in frames])


# --- controls ----------------------------------------------------------------------

def test_load_broadcasts_the_state(tmp_path, asserts):
    _, client = _client(tmp_path, resources = make_resources())
    with client, _connect(client, GUEST) as ws, _connect(client, OTHER) as other:
        _recv(ws), _recv(other)
        ws.send_text(json.dumps({'type' : 'control', 'action' : 'load', 'profile' : 'text'}))

        frames = _recv_until(other, lambda m: m['type'] == 'state' and m['capabilities'])

    asserts.assert_equal('loading', frames[0][0]['models']['llm'])
    asserts.assert_equal(['text'], frames[-1][0]['capabilities'])

def test_private_profile_is_refused_to_a_guest(tmp_path, asserts):
    _, client = _client(tmp_path, resources = make_resources())
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        ws.send_text(json.dumps({'type' : 'control', 'action' : 'load', 'profile' : 'voice'}))
        error, _ = _recv(ws)

    asserts.assert_equal(('error', 'unauthorized'), (error['type'], error['code']))

def test_controls_without_their_backend_are_unsupported(tmp_path, asserts):
    _, client = _client(tmp_path)
    with client, _connect(client, ADMIN) as ws:
        _recv(ws)
        for action in ('new_session', 'release'):
            ws.send_text(json.dumps({'type' : 'control', 'action' : action}))
        codes = [_recv(ws)[0]['code'] for _ in range(2)]

    asserts.assert_equal([protocol.UNSUPPORTED] * 2, codes)

def test_exchange_loads_its_profile(tmp_path, asserts):
    feature = _feature(_echo_handler)
    _, client = _client(tmp_path, [feature], resources = make_resources())
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        _send_text(ws, 'hi')
        frames = _recv_until(ws, _is_final)

    asserts.assert_equal('done', frames[-1][0]['status'])
    states = [message for message, _ in frames if message['type'] == 'state']
    asserts.assert_equal(['text'], states[-1]['capabilities'])
    # the state is ready before the exchange is handled
    assert _types(frames).index('state') < _types(frames).index('message')


# --- uploads -----------------------------------------------------------------------

def _upload(ws, ref = 'u1'):
    ws.send_bytes(protocol.pack_frame({'type' : 'upload', 'id' : PHOTO_ID, 'mime' : 'image/jpeg', 'ref' : ref}, PHOTO))

def test_upload_then_input_referencing_it(tmp_path, asserts):
    feature = _feature(_echo_handler)
    _, client = _client(tmp_path, [feature])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        # no wait for the acknowledgement : the frames of a socket are handled in order
        _upload(ws)
        ws.send_text(json.dumps({
            'type' : 'input', 'modality' : 'text', 'text' : 'regarde', 'exchange_id' : 'e1',
            'attachments' : [PHOTO_ID]
        }))
        frames = _recv_until(ws, _is_final)

    asserts.assert_equal({'type' : 'reply', 'data' : {'id' : PHOTO_ID}, 'ref' : 'u1'}, {k : v for k, v in frames[0][0].items() if k != 'seq'})
    asserts.assert_equal('done', frames[-1][0]['status'])
    exchange = feature.handled[0]
    asserts.assert_equal([PHOTO_ID], exchange.attachments)
    with open(exchange.files[0], 'rb') as file: asserts.assert_equal(PHOTO, file.read())

def test_upload_over_quota_is_refused(tmp_path, asserts):
    _, client = _client(tmp_path, max_size_per_user = 1)
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        _upload(ws, ref = 'u2')
        error, _ = _recv(ws)

    asserts.assert_equal(('error', 'quota', 'u2'), (error['type'], error['code'], error['ref']))

def test_unknown_attachment(tmp_path, asserts):
    _, client = _client(tmp_path, [_feature(_echo_handler)])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        ws.send_text(json.dumps({
            'type' : 'input', 'modality' : 'text', 'text' : 'x', 'exchange_id' : 'e1', 'attachments' : [PHOTO_ID]
        }))
        status, _ = _recv(ws)

    asserts.assert_equal(('error', 'unknown_attachment'), (status['status'], status['error_code']))


# --- refs, sessions, reconnection --------------------------------------------------

def test_a_failed_control_echoes_its_ref(tmp_path, asserts):
    _, client = _client(tmp_path, resources = make_resources())
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        ws.send_text(json.dumps({'type' : 'control', 'action' : 'load', 'profile' : 'voice', 'ref' : 'r7'}))
        error, _ = _recv(ws)

    asserts.assert_equal(('unauthorized', 'r7'), (error['code'], error['ref']))

def test_a_command_notice_echoes_its_ref(tmp_path, asserts):
    _, client = _client(tmp_path)
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        ws.send_text(json.dumps({'type' : 'command', 'text' : '/hello', 'ref' : 'r8'}))
        notice, _ = _recv(ws)

    asserts.assert_equal(('notice', 'r8'), (notice['type'], notice['ref']))

class _Sessions(EchoFeature):
    @command(description = 'Start a new session')
    async def new(self, message):
        await self.bot.emit(message, SessionEvent(action = CLOSED, session_id = 's1', end = 1.0, reason = EXPLICIT))
        return 'new session'

def test_new_session_goes_to_every_device_of_the_channel(tmp_path, asserts):
    _, client = _client(tmp_path, [_Sessions()])
    with client, _connect(client, GUEST) as phone, _connect(client, GUEST) as tablet:
        _recv(phone), _recv(tablet)
        phone.send_text(json.dumps({'type' : 'control', 'action' : 'new_session'}))
        on_phone    = _recv_until(phone, lambda m: m['type'] == 'notice')
        on_tablet   = _recv(tablet)[0]

    asserts.assert_equal(['session', 'notice'], _types(on_phone))
    asserts.assert_equal(('session', 'closed', 's1', 1.0), (
        on_tablet['type'], on_tablet['action'], on_tablet['session_id'], on_tablet['end']
    ))

def test_a_reconnecting_client_gets_the_snapshot_of_its_channel(tmp_path, asserts):
    _, client = _client(tmp_path, [_feature(_echo_handler)])
    with client:
        with _connect(client, GUEST) as ws:
            _recv(ws)
            _send_text(ws, 'hi', 'e1')
            _recv_until(ws, _is_final)

        with _connect(client, GUEST) as ws:
            hello, _ = _recv(ws)

    snapshot, = hello['exchanges']
    asserts.assert_equal(('e1', 'done', 'text'), (snapshot['exchange_id'], snapshot['status'], snapshot['modality']))
    asserts.assert_equal([('assistant', 'echo : hi', True)], [(m['role'], m['text'], m['final']) for m in snapshot['messages']])

def test_a_resent_input_is_not_run_twice(tmp_path, asserts):
    feature = _feature(_echo_handler)
    _, client = _client(tmp_path, [feature])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        _send_text(ws, 'hi', 'e1')
        _recv_until(ws, _is_final)
        _send_text(ws, 'hi', 'e1')
        replayed = _recv_until(ws, _is_final)

    asserts.assert_equal(1, len(feature.handled))
    asserts.assert_equal(['message', 'exchange'], _types(replayed))
    asserts.assert_equal('done', replayed[-1][0]['status'])

def test_a_voice_exchange_is_aborted_when_its_session_closes(tmp_path, asserts):
    feature = _feature(_endless_handler, ('voice', ))
    bot, client = _client(tmp_path, [feature])
    pcm = np.zeros(4, dtype = 'int16').tobytes()

    with client:
        with _connect(client, GUEST) as tablet:
            _recv(tablet)
            with _connect(client, GUEST) as phone:
                _recv(phone)
                phone.send_bytes(protocol.pack_frame({'type' : 'input', 'modality' : 'voice', 'exchange_id' : 'v1'}, pcm))
                asserts.assert_equal('running', _recv(phone)[0]['status'])
            # the phone is gone : nobody hears its answer anymore
            frames = _recv_until(tablet, _is_final)

    asserts.assert_equal(('v1', 'aborted'), (frames[-1][0]['exchange_id'], frames[-1][0]['status']))

def test_a_text_exchange_survives_its_session(tmp_path, asserts):
    release = asyncio.Event()

    async def waiting(bot, exchange):
        while not release.is_set(): await asyncio.sleep(0.01)
        await _echo_handler(bot, exchange)

    _, client = _client(tmp_path, [_feature(waiting)])
    with client:
        with _connect(client, GUEST) as tablet:
            _recv(tablet)
            with _connect(client, GUEST) as phone:
                _recv(phone)
                _send_text(phone, 'hi', 'e1')
                _recv(phone)
            asserts.assert_equal('running', _recv(tablet)[0]['status'])
            client.portal.call(release.set)
            frames = _recv_until(tablet, _is_final)

    asserts.assert_equal('done', frames[-1][0]['status'])


# --- permissions, history, files ---------------------------------------------------

class _Power(EchoFeature):
    @command(admin = True, description = 'Shut down')
    async def shutdown(self, message):
        return 'bye'

def test_a_refused_control_is_an_error_code(tmp_path, asserts):
    _, client = _client(tmp_path, [_Power()])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        ws.send_text(json.dumps({'type' : 'control', 'action' : 'shutdown', 'ref' : 'r9'}))
        error, _ = _recv(ws)

    asserts.assert_equal(('error', 'unauthorized', 'r9'), (error['type'], error['code'], error['ref']))

class _History(EchoFeature):
    def __init__(self, exchanges, ** kwargs):
        super().__init__(** kwargs)
        self.exchanges  = exchanges
        self.origins    = []

    async def history(self, origin):
        self.origins.append(origin.channel_id)
        return self.exchanges

def _past(exchange_id, created, text):
    return {
        'exchange_id' : exchange_id, 'status' : 'done', 'modality' : 'text', 'created' : created,
        'messages' : [{'type' : 'message', 'exchange_id' : exchange_id, 'role' : 'user', 'text' : text, 'final' : True, 'index' : 0}]
    }

def test_the_hello_holds_the_history_of_the_channel(tmp_path, asserts):
    feature = _History([_past('old', 1., 'avant'), _past('e1', 2., 'doublon')], modalities = ('text', ))
    feature.handler = lambda exchange: _echo_handler(feature.bot, exchange)
    _, client = _client(tmp_path, [feature])
    with client:
        with _connect(client, GUEST) as ws:
            first, _ = _recv(ws)
            _send_text(ws, 'hi', 'e1')
            _recv_until(ws, _is_final)

        with _connect(client, GUEST) as ws:
            hello, _ = _recv(ws)

    asserts.assert_equal(['old', 'e1'], [s['exchange_id'] for s in first['exchanges']])
    # the live state of an exchange wins over its persisted one
    asserts.assert_equal(['old', 'e1'], [s['exchange_id'] for s in hello['exchanges']])
    asserts.assert_equal('echo : hi', hello['exchanges'][1]['messages'][-1]['text'])
    asserts.assert_equal(['guest', 'guest'], feature.origins)

def test_a_new_session_empties_the_snapshot(tmp_path, asserts):
    feature = _Sessions()
    feature.handler = lambda exchange: _echo_handler(feature.bot, exchange)
    _, client = _client(tmp_path, [feature])
    with client:
        with _connect(client, GUEST) as ws:
            _recv(ws)
            _send_text(ws, 'hi', 'e1')
            _recv_until(ws, _is_final)
            # longer than the precision of the clock of Windows
            time.sleep(0.03)
            ws.send_text(json.dumps({'type' : 'control', 'action' : 'new_session'}))
            _recv_until(ws, lambda m: m['type'] == 'notice')

        with _connect(client, GUEST) as ws:
            hello, _ = _recv(ws)

    asserts.assert_equal([], hello['exchanges'])

def test_an_input_is_refused_while_the_sessions_are_closed(tmp_path, asserts):
    """ Before the machine powers off : no new input (its client is told, it is not lost silently) """
    bot, client = _client(tmp_path, [_feature(_echo_handler)])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        bot.closing = True
        _send_text(ws, 'hi', 'e1')
        status, _ = _recv(ws)

    asserts.assert_equal(('e1', 'error', 'unavailable'), (status['exchange_id'], status['status'], status['error_code']))

def test_every_account_is_a_conversation_to_close(tmp_path):
    bot, _ = _client(tmp_path)
    origins = bot.conversation_origins()
    assert [(origin.platform, origin.user_id, origin.channel_id, origin.is_dm) for origin in origins] == [
        ('web', user_id, user_id, True) for user_id in ('root', 'guest', 'other')
    ]

def test_files_serves_the_uploads_of_the_user(tmp_path, asserts):
    _, client = _client(tmp_path)
    with client:
        with _connect(client, GUEST) as ws:
            _recv(ws)
            _upload(ws)
            _recv(ws)

        own     = client.get('/files/' + PHOTO_ID, headers = {'x-token' : GUEST})
        other   = client.get('/files/' + PHOTO_ID, headers = {'x-token' : OTHER})
        anonymous   = client.get('/files/' + PHOTO_ID)

    asserts.assert_equal((200, PHOTO), (own.status_code, own.content))
    assert 'immutable' in own.headers['cache-control']
    asserts.assert_equal((404, 401), (other.status_code, anonymous.status_code))


# --- administration of the memory ---------------------------------------------------

class _Memory(EchoFeature):
    """ A memory to administer : records its calls, answers its `spaces`, fails a `retract` """
    def __init__(self, ** kwargs):
        super().__init__(** kwargs)
        self.calls  = []

    async def memory_admin(self, origin, action, ** kwargs):
        self.calls.append((origin.user_id, action, kwargs))
        if action == 'retract': raise ExchangeError(UNKNOWN_LINE, 'no such line')
        if action == 'journal': raise RuntimeError('a broken journal')
        return {'layers' : [{'name' : 'public'}]}

def _admin(ws, action, ref, ** params):
    ws.send_text(json.dumps({'type' : 'admin', 'action' : action, 'ref' : ref, ** params}))

def test_an_admin_reads_the_memory_on_its_session_only(tmp_path, asserts):
    memory = _Memory()
    _, client = _client(tmp_path, [memory])
    with client, _connect(client, ADMIN) as phone, _connect(client, ADMIN) as tablet:
        _recv(phone), _recv(tablet)
        _admin(phone, 'spaces', 'a1')
        answer, _ = _recv(phone)
        # the other device of the account gets nothing : a frame sent to it now comes first
        tablet.send_text(json.dumps({'type' : 'command', 'text' : '/hello', 'ref' : 'n1'}))
        on_tablet, _ = _recv(tablet)

    asserts.assert_equal(
        {'type' : 'reply', 'ref' : 'a1', 'data' : {'layers' : [{'name' : 'public'}]}},
        {k : v for k, v in answer.items() if k != 'seq'}
    )
    asserts.assert_equal(('notice', 'n1'), (on_tablet['type'], on_tablet['ref']))
    asserts.assert_equal([('root', 'spaces', {
        'conv' : None, 'key' : None, 'reason' : None, 'limit' : None, 'layer' : None, 'card' : None, 'line' : None
    })], memory.calls)

def test_the_memory_is_refused_to_a_guest(tmp_path, asserts):
    memory = _Memory()
    _, client = _client(tmp_path, [memory])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        _admin(ws, 'spaces', 'a2')
        error, _ = _recv(ws)

    asserts.assert_equal(('error', 'unauthorized', 'a2'), (error['type'], error['code'], error['ref']))
    asserts.assert_equal([], memory.calls)

def test_a_failed_admin_action_is_an_error_of_its_ref(tmp_path, asserts):
    memory = _Memory()
    _, client = _client(tmp_path, [memory])
    with client, _connect(client, ADMIN) as ws:
        _recv(ws)
        _admin(ws, 'retract', 'a3', key = 'public:S1', reason = 'fuite')
        refused, _ = _recv(ws)
        _admin(ws, 'journal', 'a4')
        broken, _ = _recv(ws)

    asserts.assert_equal(('unknown_line', 'a3'), (refused['code'], refused['ref']))
    asserts.assert_equal(('internal', 'a4', None), (broken['code'], broken['ref'], broken.get('detail', None)))
    asserts.assert_equal({'conv' : None, 'key' : 'public:S1', 'reason' : 'fuite', 'limit' : None, 'layer' : None, 'card' : None, 'line' : None}, memory.calls[0][2])

def test_a_share_reaches_the_memory_with_its_line(tmp_path, asserts):
    memory = _Memory()
    _, client = _client(tmp_path, [memory])
    with client, _connect(client, ADMIN) as ws:
        _recv(ws)
        _admin(ws, 'share', 'a6', layer = 'public', conv = 'anna', card = 'totoro-gouts', line = '- Aime le jazz.', reason = 'ok')
        answer, _ = _recv(ws)

    asserts.assert_equal(('reply', 'a6'), (answer['type'], answer['ref']))
    asserts.assert_equal(('root', 'share', {
        'conv' : 'anna', 'key' : None, 'reason' : 'ok', 'limit' : None, 'layer' : 'public', 'card' : 'totoro-gouts',
        'line' : '- Aime le jazz.'
    }), memory.calls[0])

def test_no_memory_to_administer(tmp_path, asserts):
    _, client = _client(tmp_path)
    with client, _connect(client, ADMIN) as ws:
        _recv(ws)
        _admin(ws, 'spaces', 'a5')
        error, _ = _recv(ws)

    asserts.assert_equal(('unavailable', 'a5'), (error['code'], error['ref']))


# --- the server and the refusals ---------------------------------------------------

def _served(platform, until):
    """ Run a bot on `platform` until `until(bot)` (a coroutine) returns : the bot """
    bot = Bot(name = 'test', directory = '/tmp/unused', platforms = [platform])
    async def main():
        task = asyncio.ensure_future(bot.serve())
        try:
            await until(bot)
        finally:
            await asyncio.wait_for(task, timeout = 10)
    asyncio.run(main())
    return bot

def test_the_server_runs_until_the_bot_stops():
    platform = WebPlatform(host = '127.0.0.1', port = 0, tokens = TOKENS)
    started  = []
    async def until(bot):
        for _ in range(500):
            if platform._server is not None and platform._server.started: break
            await asyncio.sleep(0.01)
        started.append(platform._server is not None and platform._server.started)
        bot.request_stop()

    _served(platform, until)
    assert started == [True] and platform._server is None

def test_a_port_taken_stops_the_platform_for_good():
    import socket

    with socket.socket() as taken:
        taken.bind(('127.0.0.1', 0))
        taken.listen()
        platform = WebPlatform(host = '127.0.0.1', port = taken.getsockname()[1], tokens = TOKENS)
        assert platform.is_permanent_failure(ServerError())
        # the only platform is over : the bot stops by itself
        async def until(bot):
            pass
        _served(platform, until)

def test_a_refused_command_is_answered_with_an_error(tmp_path, asserts):
    # the guest is not a known person : its DM is refused (`account`)
    _, client = _client(tmp_path, people = People({'root' : ['web:root'], 'other' : ['web:other']}))
    with client, _connect(client, GUEST) as ws:
        _recv(ws)                                               # hello
        ws.send_text(json.dumps({'type' : 'command', 'text' : '/hello', 'ref' : 'r1'}))
        message, _ = _recv(ws)
    asserts.assert_equal(('error', 'unauthorized', 'account', 'r1'), (message['type'], message['code'], message.get('detail'), message.get('ref')))


# --- rooms -------------------------------------------------------------------------

class _Speech:
    """ The decision of speech : a message opening with « Totoro » is answered, the others heard """
    def __init__(self):
        self.bot, self.heard = None, []

    def set_bot(self, bot):
        self.bot = bot
        return self

    def speech_decision(self, message):
        return 'name' if message.text.startswith('Totoro') else None

    async def hear_message(self, message, *, exchange_id = None):
        self.heard.append((message.channel_id, message.text, exchange_id))

def _room_client(tmp_path):
    from bots.platforms.web.rooms import WebRooms

    speech  = _Speech()
    platform = WebPlatform(tokens = TOKENS, rooms = WebRooms())
    bot = Bot(
        name = 'test', directory = str(tmp_path), platforms = [platform], resources = make_resources(),
        features = [_feature(_echo_handler), speech]
    )
    return bot, speech, TestClient(platform.app)

def _send(ws, ** message):
    ws.send_text(json.dumps(message))

def _unlock(admin, guest, room_id):
    """ Unlock the room `room_id` (the model loaded), once its member `guest` sees it unlocked """
    _send(admin, type = 'room', action = 'unlock', room = room_id, ref = 'unlock')
    _recv_until(guest, lambda m: m['type'] == 'rooms' and not m['rooms'][0]['locked'])

def _create_room(admin, name = 'Salon', members = ('guest', )):
    _send(admin, type = 'room', action = 'create', name = name, members = list(members), ref = 'c1')
    frames = _recv_until(admin, lambda m: m['type'] == 'reply' and m['ref'] == 'c1')
    return frames[-1][0]['data']['room']

def test_a_room_is_created_and_sent_to_its_members(tmp_path, asserts):
    _, _, client = _room_client(tmp_path)
    with client, _connect(client, ADMIN) as admin, _connect(client, GUEST) as guest, _connect(client, OTHER) as other:
        hello = _recv(admin)[0]
        asserts.assert_equal(([], True, ['root']), (hello['rooms'], hello['dm'], hello['ids']))
        asserts.assert_equal({'root', 'guest', 'other'}, {user['id'] for user in hello['users']})
        assert 'users' not in _recv(guest)[0]
        _recv(other)

        room_id = _create_room(admin)
        asserts.assert_equal('room-salon', room_id)
        rooms = _recv_until(guest, lambda m: m['type'] == 'rooms')[-1][0]['rooms']
        asserts.assert_equal([('room-salon', 'Salon', True, [])], [(r['id'], r['name'], r['locked'], r['exchanges']) for r in rooms])
        asserts.assert_equal(['root', 'guest'], [member['id'] for member in rooms[0]['members']])
        # a session that is not a member receives no room
        asserts.assert_equal([], _recv_until(other, lambda m: m['type'] == 'rooms')[-1][0]['rooms'])

    # a new session receives its rooms in its `hello`
    with client, _connect(client, GUEST) as guest:
        asserts.assert_equal(['room-salon'], [room['id'] for room in _recv(guest)[0]['rooms']])

def test_the_administration_of_the_rooms_is_reserved_to_the_admins(tmp_path, asserts):
    _, _, client = _room_client(tmp_path)
    with client, _connect(client, GUEST) as guest:
        _recv(guest)
        _send(guest, type = 'room', action = 'create', name = 'Salon', ref = 'c1')
        error = _recv_until(guest, lambda m: m['type'] == 'error')[-1][0]
        asserts.assert_equal(('unauthorized', 'c1'), (error['code'], error['ref']))

def test_an_input_of_a_locked_room_is_refused_to_its_author_only(tmp_path, asserts):
    _, speech, client = _room_client(tmp_path)
    with client, _connect(client, ADMIN) as admin, _connect(client, GUEST) as guest:
        _recv(admin), _recv(guest)
        room_id = _create_room(admin)
        _recv_until(guest, lambda m: m['type'] == 'rooms')

        _send(guest, type = 'input', modality = 'text', text = 'Totoro, tu es là ?', exchange_id = 'g1', channel = room_id)
        status = _recv_until(guest, _is_final)[-1][0]
        asserts.assert_equal(('g1', 'error', 'locked', room_id), (status['exchange_id'], status['status'], status['error_code'], status['channel']))
        # its outbox is acknowledged, nothing is opened, nothing is heard : the admin receives nothing
        _send(admin, type = 'command', text = '/hello', ref = 'h')
        frames = _recv_until(admin, lambda m: m['type'] == 'notice')
        assert all(message['type'] != 'exchange' for message, _ in frames)
        asserts.assert_equal([], speech.heard)

def test_a_room_unlocked_speaks_with_its_members(tmp_path, asserts):
    bot, speech, client = _room_client(tmp_path)
    with client, _connect(client, ADMIN) as admin, _connect(client, GUEST) as guest:
        _recv(admin), _recv(guest)
        room_id = _create_room(admin)
        _recv_until(guest, lambda m: m['type'] == 'rooms')

        # only an admin unlocks it
        _send(guest, type = 'room', action = 'unlock', room = room_id, ref = 'u0')
        asserts.assert_equal('unauthorized', _recv_until(guest, lambda m: m['type'] == 'error')[-1][0]['code'])

        _send(admin, type = 'room', action = 'unlock', room = room_id, ref = 'u1')
        unlocking = _recv_until(guest, lambda m: m['type'] == 'rooms')[-1][0]['rooms'][0]
        asserts.assert_equal((True, True), (unlocking['locked'], unlocking['unlocking']))
        unlocked = _recv_until(guest, lambda m: m['type'] == 'rooms' and not m['rooms'][0]['locked'])[-1][0]['rooms'][0]
        asserts.assert_equal(False, unlocked['unlocking'])
        asserts.assert_equal('ready', bot.resources.states['llm'])

        # heard : the message of its author for every member, the status `heard`, never answered
        _send(guest, type = 'input', modality = 'text', text = 'Bonjour à tous', exchange_id = 'g1', channel = room_id)
        frames = _recv_until(admin, lambda m: m['type'] == 'exchange' and m['exchange_id'] == 'g1')
        message = [m for m, _ in frames if m['type'] == 'message'][0]
        asserts.assert_equal(('user', 'Bonjour à tous', 'guest', 'guest', room_id), (message['role'], message['text'], message['user'], message['user_id'], message['channel']))
        asserts.assert_equal('heard', frames[-1][0]['status'])
        asserts.assert_equal([(room_id, 'Bonjour à tous', 'g1')], speech.heard)

        # addressed : answered in the room
        _send(guest, type = 'input', modality = 'text', text = 'Totoro, ça va ?', exchange_id = 'g2', channel = room_id)
        frames = _recv_until(admin, lambda m: _is_final(m) and m['exchange_id'] == 'g2')
        answer = [m for m, _ in frames if m['type'] == 'message' and m['role'] == 'assistant'][0]
        asserts.assert_equal(('echo : Totoro, ça va ?', room_id), (answer['text'], answer['channel']))
        asserts.assert_equal('done', frames[-1][0]['status'])
        _recv_until(guest, lambda m: _is_final(m) and m['exchange_id'] == 'g2')

        # locked again : the next input is refused
        _send(admin, type = 'room', action = 'lock', room = room_id, ref = 'l1')
        _recv_until(guest, lambda m: m['type'] == 'rooms' and m['rooms'][0]['locked'])
        _send(guest, type = 'input', modality = 'text', text = 'Totoro ?', exchange_id = 'g3', channel = room_id)
        asserts.assert_equal('locked', _recv_until(guest, _is_final)[-1][0]['error_code'])

def test_a_room_takes_text_from_its_members_only(tmp_path, asserts):
    bot, _, client = _room_client(tmp_path)
    with client, _connect(client, ADMIN) as admin, _connect(client, OTHER) as other:
        _recv(admin), _recv(other)
        room_id = _create_room(admin)
        bot.platforms['web'].rooms.unlocked.add(room_id)

        _send(other, type = 'input', modality = 'text', text = 'Totoro ?', exchange_id = 'o1', channel = room_id)
        asserts.assert_equal('unauthorized', _recv_until(other, _is_final)[-1][0]['error_code'])

        header = {'type' : 'input', 'modality' : 'voice', 'exchange_id' : 'v1', 'channel' : room_id}
        admin.send_bytes(protocol.pack_frame(header, np.zeros(1600, dtype = np.int16).tobytes()))
        asserts.assert_equal('unsupported_modality', _recv_until(admin, _is_final)[-1][0]['error_code'])

def test_the_files_of_a_room_are_served_to_its_members(tmp_path, asserts):
    bot, _, client = _room_client(tmp_path)
    with client, _connect(client, ADMIN) as admin, _connect(client, GUEST) as guest:
        _recv(admin), _recv(guest)
        room_id = _create_room(admin)
        _recv_until(guest, lambda m: m['type'] == 'rooms')
        upload = protocol.pack_frame(
            {'type' : 'upload', 'id' : PHOTO_ID, 'mime' : 'image/jpeg', 'ref' : 'p', 'channel' : room_id}, PHOTO
        )
        # a locked room takes no upload
        guest.send_bytes(upload)
        error = _recv_until(guest, lambda m: m['type'] == 'error')[-1][0]
        asserts.assert_equal(('locked', 'p'), (error['code'], error['ref']))

        _unlock(admin, guest, room_id)
        guest.send_bytes(upload)
        _recv_until(guest, lambda m: m['type'] == 'reply')
        assert room_id in bot.document_manager.find('guest', PHOTO_ID)

        asserts.assert_equal(200, client.get('/files/' + PHOTO_ID, headers = {'x-token' : ADMIN}).status_code)
        asserts.assert_equal(404, client.get('/files/' + PHOTO_ID, headers = {'x-token' : OTHER}).status_code)

def test_the_files_of_a_dm_are_never_served_to_a_room(tmp_path, asserts):
    """ A member reads the uploads another member sent in their room : an upload of its DM only once sent there """
    bot, _, client = _room_client(tmp_path)
    with client, _connect(client, ADMIN) as admin, _connect(client, GUEST) as guest:
        _recv(admin), _recv(guest)
        room_id = _create_room(admin)
        _unlock(admin, guest, room_id)

        admin.send_bytes(protocol.pack_frame({'type' : 'upload', 'id' : PHOTO_ID, 'mime' : 'image/jpeg', 'ref' : 'p'}, PHOTO))
        _recv_until(admin, lambda m: m['type'] == 'reply')
        asserts.assert_equal(404, client.get('/files/' + PHOTO_ID, headers = {'x-token' : GUEST}).status_code)

        # attached in the room (already uploaded : no new upload) : placed in its folder
        _send(admin, type = 'input', modality = 'text', text = 'Regardez', attachments = [PHOTO_ID], exchange_id = 'a1', channel = room_id)
        _recv_until(guest, lambda m: m['type'] == 'exchange' and m['exchange_id'] == 'a1' and m['status'] == 'heard')
        asserts.assert_equal(200, client.get('/files/' + PHOTO_ID, headers = {'x-token' : GUEST}).status_code)

def test_a_command_message_is_a_command_never_a_free_text(tmp_path, asserts):
    """ A free text in a `command` message would escape the lock of its room : refused """
    bot, speech, client = _room_client(tmp_path)
    with client, _connect(client, ADMIN) as admin, _connect(client, GUEST) as guest:
        _recv(admin), _recv(guest)
        room_id = _create_room(admin)
        _recv_until(guest, lambda m: m['type'] == 'rooms')

        _send(guest, type = 'command', text = 'Totoro, tu es là ?', channel = room_id, ref = 'x')
        error = _recv_until(guest, lambda m: m['type'] == 'error')[-1][0]
        asserts.assert_equal(('invalid_message', 'x'), (error['code'], error['ref']))
        asserts.assert_equal(('off', []), (bot.resources.states['llm'], speech.heard))

def test_a_guest_runs_the_commands_for_everyone_only_in_a_room(tmp_path, asserts):
    from bots.core.bot import UNAUTHORIZED_COMMAND_MESSAGE

    bot, _, client = _room_client(tmp_path)
    with client, _connect(client, ADMIN) as admin, _connect(client, GUEST) as guest:
        _recv(admin), _recv(guest)
        room_id = _create_room(admin)
        _unlock(admin, guest, room_id)

        _send(guest, type = 'command', text = '/hello', channel = room_id, ref = 'h')
        notice = _recv_until(guest, lambda m: m['type'] == 'notice')[-1][0]
        asserts.assert_equal((UNAUTHORIZED_COMMAND_MESSAGE[bot.lang], 'h', room_id), (notice['text'], notice['ref'], notice['channel']))

def test_the_controls_are_admitted_first(tmp_path, asserts):
    """ An account out of the presence has no DM : it loads nothing from it """
    people = People({'root' : ['web:root']}, presence = ['root'], admin_accounts = ['web:root'])
    _, client = _client(tmp_path, resources = make_resources(), people = people)
    with client, _connect(client, GUEST) as guest:
        hello = _recv(guest)[0]
        asserts.assert_equal(False, hello['dm'])
        _send(guest, type = 'control', action = 'load', profile = 'text', ref = 'l')
        error = _recv_until(guest, lambda m: m['type'] == 'error')[-1][0]
        asserts.assert_equal(('unauthorized', 'l'), (error['code'], error['ref']))

def test_a_member_aborts_its_own_exchanges_only(tmp_path, asserts):
    from bots.platforms.web.rooms import WebRooms

    platform = WebPlatform(tokens = TOKENS, rooms = WebRooms())
    bot = Bot(
        name = 'test', directory = str(tmp_path), platforms = [platform], resources = make_resources(),
        features = [_feature(_endless_handler)]
    )
    client = TestClient(platform.app)
    with client, _connect(client, ADMIN) as admin, _connect(client, GUEST) as guest:
        _recv(admin), _recv(guest)
        room_id = _create_room(admin)
        _unlock(admin, guest, room_id)

        _send(admin, type = 'input', modality = 'text', text = 'une question', exchange_id = 'a1', channel = room_id)
        _recv_until(guest, lambda m: m['type'] == 'exchange' and m['exchange_id'] == 'a1' and m['status'] == 'running')
        _send(guest, type = 'abort', exchange_id = 'a1', channel = room_id)
        asserts.assert_equal('unauthorized', _recv_until(guest, lambda m: m['type'] == 'error')[-1][0]['code'])

        _send(admin, type = 'abort', exchange_id = 'a1', channel = room_id)
        asserts.assert_equal('aborted', _recv_until(guest, lambda m: _is_final(m) and m['exchange_id'] == 'a1')[-1][0]['status'])

def test_a_room_takes_the_inputs_of_its_current_members(tmp_path, asserts):
    """ The members of the room decide, not the channels a session receives (e.g. a session opened meanwhile) """
    bot, _, client = _room_client(tmp_path)
    with client, _connect(client, ADMIN) as admin, _connect(client, GUEST) as guest:
        _recv(admin), _recv(guest)
        room_id = _create_room(admin)
        _unlock(admin, guest, room_id)

        bot.platforms['web'].rooms.rooms[room_id].members.remove('guest')
        _send(guest, type = 'input', modality = 'text', text = 'Totoro ?', exchange_id = 'g1', channel = room_id)
        asserts.assert_equal('unauthorized', _recv_until(guest, _is_final)[-1][0]['error_code'])

def test_a_session_ends_with_its_token(tmp_path, asserts):
    from starlette.websockets import WebSocketDisconnect

    tokens = dict(TOKENS)
    platform = WebPlatform(tokens = lambda: tokens)
    Bot(name = 'test', directory = str(tmp_path), platforms = [platform], features = [_feature(_echo_handler)])
    client = TestClient(platform.app)
    with client, _connect(client, GUEST) as guest:
        _recv(guest)
        tokens.pop(GUEST)
        _send_text(guest, 'bonjour')
        with pytest.raises(WebSocketDisconnect) as closed:
            for _ in range(5): guest.receive_text()
        asserts.assert_equal(4401, closed.value.code)

def test_an_idle_session_ends_with_its_token(tmp_path, asserts, monkeypatch):
    from starlette.websockets import WebSocketDisconnect
    from bots.platforms.web import sessions as web_sessions

    monkeypatch.setattr(web_sessions, 'TOKENS_CHECK', 0.05)
    tokens = dict(TOKENS)
    platform = WebPlatform(tokens = lambda: tokens)
    Bot(name = 'test', directory = str(tmp_path), platforms = [platform])
    client = TestClient(platform.app)
    with client, _connect(client, GUEST) as guest:
        _recv(guest)
        tokens.pop(GUEST)
        with pytest.raises(WebSocketDisconnect) as closed:
            guest.receive_text()
        asserts.assert_equal(4401, closed.value.code)

class _RoomMemory:
    """ A provider of the `room_memory` hook : the memory of a room, by its id """
    def set_bot(self, bot):
        return self

    async def room_memory(self, origin):
        return {'cards' : [{'name' : 'nous', 'lines' : ['- {}'.format(origin.channel_id)]}]}

def test_the_members_of_a_room_read_its_memory(tmp_path, asserts):
    from bots.platforms.web.rooms import WebRooms

    platform = WebPlatform(tokens = TOKENS, rooms = WebRooms())
    Bot(name = 'test', directory = str(tmp_path), platforms = [platform], resources = make_resources(), features = [_RoomMemory()])
    client = TestClient(platform.app)
    with client, _connect(client, ADMIN) as admin, _connect(client, GUEST) as guest, _connect(client, OTHER) as other:
        _recv(admin), _recv(guest), _recv(other)
        room_id = _create_room(admin)
        _recv_until(guest, lambda m: m['type'] == 'rooms')

        # a member reads it, locked or not
        _send(guest, type = 'memory', channel = room_id, ref = 'm1')
        answer = _recv_until(guest, lambda m: m['type'] == 'reply')[-1][0]
        asserts.assert_equal(('m1', ['- ' + room_id]), (answer['ref'], answer['data']['cards'][0]['lines']))

        # not a member : refused
        _send(other, type = 'memory', channel = room_id, ref = 'm2')
        error = _recv_until(other, lambda m: m['type'] == 'error')[-1][0]
        asserts.assert_equal(('unauthorized', 'm2'), (error['code'], error['ref']))


# --- inner conversations -------------------------------------------------------------

class _Inner:
    """ The hooks of the inner conversations of a channel : its views, the actions on them (recorded) """
    def __init__(self):
        self.calls = []

    def set_bot(self, bot):
        self.bot = bot
        return self

    async def inner_conversations(self, origin):
        return [{'inner' : 'skill-x', 'status' : 'open', 'exchange_id' : 'e1'}]

    async def history(self, origin):
        if origin.inner is None: return []
        return [{'exchange_id' : 'w1', 'status' : 'done', 'modality' : 'text', 'created' : 1., 'messages' : []}]

    async def inner_action(self, origin, action, *, reason = None, edits = None, reviewed = None):
        self.calls.append((origin.user_id, origin.channel_id, origin.inner, action, reason, edits, reviewed))
        if action == 'review': return {'inner' : origin.inner, 'review' : {'version' : 'v1'}, 'busy' : False}
        if action == 'refuse_close': raise ExchangeError('inner_edits', 'Le SKILL.md est invalide')
        return {'inner' : origin.inner, 'status' : 'delivered'}

def test_the_hello_lists_the_inner_conversations_of_the_dm(tmp_path):
    _, client = _client(tmp_path, [_Inner()])
    with client, _connect(client, GUEST) as ws:
        hello, _ = _recv(ws)

    (inner, ) = hello['inner_conversations']
    assert (inner['inner'], inner['status']) == ('skill-x', 'open')
    assert [e['exchange_id'] for e in inner['exchanges']] == ['w1']

def test_an_action_on_an_inner_conversation_is_answered_to_its_session(tmp_path):
    feature = _Inner()
    _, client = _client(tmp_path, [feature])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        ws.send_text(json.dumps({'type' : 'inner', 'action' : 'approve_close', 'inner' : 'skill-x', 'ref' : 'i1'}))
        answer, _ = _recv(ws)
        ws.send_text(json.dumps({
            'type' : 'inner', 'action' : 'refuse_close', 'inner' : 'skill-x', 'ref' : 'i2', 'edits' : {'SKILL.md' : 'b'},
            'reviewed' : 'v1'
        }))
        refused, _ = _recv(ws)
        ws.send_text(json.dumps({'type' : 'inner', 'action' : 'review', 'inner' : 'skill-x', 'ref' : 'i3'}))
        review, _ = _recv(ws)

    assert (answer['type'], answer['ref'], answer['data']) == ('reply', 'i1', {'inner' : 'skill-x', 'status' : 'delivered'})
    # a refusal tells its reason (the detail of its code)
    assert (refused['type'], refused['code'], refused['ref'], refused['detail']) == (
        'error', 'inner_edits', 'i2', 'Le SKILL.md est invalide'
    )
    assert review['data']['review'] == {'version' : 'v1'}
    assert feature.calls[0] == ('guest', 'guest', 'skill-x', 'approve_close', None, None, None)
    assert feature.calls[1][3 :] == ('refuse_close', None, {'SKILL.md' : 'b'}, 'v1')

def test_the_events_of_an_inner_conversation_name_it(tmp_path):
    _, client = _client(tmp_path, [_feature(_echo_handler)])
    with client, _connect(client, GUEST) as ws:
        _recv(ws)
        ws.send_text(json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'x', 'exchange_id' : 'w2', 'inner' : 'skill-x'}))
        frames = _recv_until(ws, _is_final)

    assert all(message.get('inner', None) == 'skill-x' for message, _ in frames if message['type'] in ('message', 'exchange'))
