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

""" Tests for :mod:`bots.platforms.web.protocol`, the wire format of the web clients. """

import json
import struct

import pytest

from bots.platforms.web import protocol
from bots.platforms.web.protocol import (
    Abort, Admin, Command, Control, Input, ProtocolError, Room, Upload, decode, encode, pack_frame, unpack_frame,
    upload_id
)

PHOTO   = b'\xff\xd8 a jpeg'
PHOTO_ID    = upload_id(PHOTO)


def _error(fn, * args):
    with pytest.raises(ProtocolError) as error:
        fn(* args)
    return error.value.code


# --- frames ------------------------------------------------------------------------

def test_frame_round_trip(asserts):
    header, payload = {'type' : 'segment', 'text' : 'é'}, b'\x00\x01\x02'

    asserts.assert_equal((header, payload), unpack_frame(pack_frame(header, payload)))

def test_frame_layout(asserts):
    frame = pack_frame({'a' : 1}, b'xy')
    size, = struct.unpack('>I', frame[:4])

    asserts.assert_equal({'a' : 1}, json.loads(frame[4 : 4 + size]))
    asserts.assert_equal(b'xy', frame[4 + size :])

def test_frame_without_payload(asserts):
    asserts.assert_equal(({'a' : 1}, b''), unpack_frame(pack_frame({'a' : 1})))

@pytest.mark.parametrize('frame', (
    b'', b'\x00\x00', struct.pack('>I', 100) + b'{}', struct.pack('>I', 2) + b'{x',
    struct.pack('>I', protocol.MAX_HEADER_SIZE + 1) + b'{}' * protocol.MAX_HEADER_SIZE
))
def test_invalid_frames(frame, asserts):
    asserts.assert_equal(protocol.INVALID_FRAME, _error(unpack_frame, frame))

def test_encode(asserts):
    asserts.assert_equal({'type' : 'x'}, json.loads(encode({'type' : 'x'})))
    asserts.assert_equal(({'type' : 'x'}, b'pcm'), unpack_frame(encode({'type' : 'x'}, b'pcm')))


# --- client messages ---------------------------------------------------------------

def test_text_input(asserts):
    message = decode(json.dumps({
        'type' : 'input', 'exchange_id' : 'e1', 'modality' : 'text', 'text' : 'Bonjour',
        'attachments' : [PHOTO_ID]
    }))

    asserts.assert_equal(Input(exchange_id = 'e1', modality = 'text', text = 'Bonjour', attachments = [PHOTO_ID]), message)

def test_voice_input(asserts):
    message = decode(pack_frame({'type' : 'input', 'modality' : 'voice', 'rate' : 48000}, b'\x01\x00'))

    asserts.assert_equal('voice', message.modality)
    asserts.assert_equal(48000, message.rate)
    asserts.assert_equal('int16', message.dtype)
    asserts.assert_equal(b'\x01\x00', message.payload)
    assert message.exchange_id is None

def test_voice_input_default_rate(asserts):
    message = decode(pack_frame({'type' : 'input', 'modality' : 'voice'}, b'\x01\x00'))
    asserts.assert_equal(protocol.DEFAULT_RATE, message.rate)

@pytest.mark.parametrize('frame', (
    # a voice input without its audio
    json.dumps({'type' : 'input', 'modality' : 'voice'}),
    pack_frame({'type' : 'input', 'modality' : 'voice'}),
    # a text input with a payload, or without text
    pack_frame({'type' : 'input', 'modality' : 'text', 'text' : 'x'}, b'x'),
    json.dumps({'type' : 'input', 'modality' : 'text'}),
    json.dumps({'type' : 'input', 'modality' : 'text', 'text' : '  '}),
    json.dumps({'type' : 'input', 'modality' : 'smell', 'text' : 'x'}),
    json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'x', 'attachments' : 'abc'}),
    # an attachment is the id of an upload (its sha-256)
    json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'x', 'attachments' : ['abc']}),
    json.dumps({'type' : 'control', 'action' : 'release', 'ref' : 'x' * 65}),
    json.dumps({'type' : 'command', 'text' : '/help', 'ref' : 3}),
    json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'x', 'exchange_id' : 3}),
    pack_frame({'type' : 'input', 'modality' : 'voice', 'rate' : 0}, b'\x00\x00'),
    pack_frame({'type' : 'input', 'modality' : 'voice', 'rate' : True}, b'\x00\x00'),
    pack_frame({'type' : 'input', 'modality' : 'voice', 'dtype' : 'float64'}, b'\x00\x00'),
    # only an input carries a payload
    pack_frame({'type' : 'abort'}, b'x'),
    json.dumps({'type' : 'control', 'action' : 'explode'}),
    json.dumps({'type' : 'control', 'action' : 'load'}),
    json.dumps({'type' : 'command'}),
    json.dumps(['input'])
))
def test_invalid_messages(frame, asserts):
    asserts.assert_equal(protocol.INVALID_MESSAGE, _error(decode, frame))

def test_attachments_alone_are_a_valid_text_input(asserts):
    message = decode(json.dumps({'type' : 'input', 'modality' : 'text', 'text' : '', 'attachments' : [PHOTO_ID]}))
    asserts.assert_equal([PHOTO_ID], message.attachments)

def test_unknown_type(asserts):
    asserts.assert_equal(protocol.UNKNOWN_TYPE, _error(decode, json.dumps({'type' : 'dance'})))
    asserts.assert_equal(protocol.UNKNOWN_TYPE, _error(decode, json.dumps({'text' : '/talk'})))

def test_invalid_json(asserts):
    asserts.assert_equal(protocol.INVALID_FRAME, _error(decode, '{'))

def test_abort(asserts):
    asserts.assert_equal(Abort(), decode(json.dumps({'type' : 'abort'})))
    asserts.assert_equal(Abort('e1'), decode(json.dumps({'type' : 'abort', 'exchange_id' : 'e1'})))

@pytest.mark.parametrize('action, profile', (
    ('load', 'text'), ('release', None), ('release', 'voice'), ('new_session', None), ('shutdown', None)
))
def test_control(action, profile, asserts):
    message = {'type' : 'control', 'action' : action}
    if profile: message['profile'] = profile

    asserts.assert_equal(Control(action, profile), decode(json.dumps(message)))

def test_command(asserts):
    asserts.assert_equal(Command('/help'), decode(json.dumps({'type' : 'command', 'text' : '/help'})))

@pytest.mark.parametrize('message, expected', (
    ({'action' : 'spaces', 'ref' : 'a1'}, Admin('spaces', ref = 'a1')),
    ({'action' : 'conversation', 'conv' : 'anna'}, Admin('conversation', conv = 'anna')),
    ({'action' : 'journal', 'limit' : 50}, Admin('journal', limit = 50)),
    ({'action' : 'retract', 'key' : 'public:S3', 'reason' : '  une fuite '}, Admin('retract', key = 'public:S3', reason = 'une fuite')),
    ({'action' : 'retract', 'key' : 'public:S3', 'reason' : ' '}, Admin('retract', key = 'public:S3')),
    (
        {'action' : 'share', 'layer' : 'public', 'conv' : 'anna', 'card' : 'totoro-gouts', 'line' : '- Aime le jazz.', 'reason' : ' ok '},
        Admin('share', conv = 'anna', reason = 'ok', layer = 'public', card = 'totoro-gouts', line = '- Aime le jazz.')
    ),
    ({'action' : 'share', 'layer' : 'protected', 'key' : 'public:S3'}, Admin('share', key = 'public:S3', layer = 'protected'))
))
def test_admin(message, expected, asserts):
    asserts.assert_equal(expected, decode(json.dumps({'type' : 'admin', ** message})))

@pytest.mark.parametrize('message', (
    {'action' : 'delete'},
    {'action' : 'conversation'},
    {'action' : 'conversation', 'conv' : '../x'},
    {'action' : 'retract'},
    {'action' : 'retract', 'key' : 'S3'},
    {'action' : 'retract', 'key' : 'a:b:c'},
    {'action' : 'journal', 'limit' : 0},
    {'action' : 'journal', 'limit' : True},
    {'action' : 'retract', 'key' : 'public:S3', 'reason' : 'x' * (protocol.MAX_REASON_LENGTH + 1)},
    {'action' : 'share', 'key' : 'public:S3'},
    {'action' : 'share', 'layer' : 'a:b', 'key' : 'public:S3'},
    {'action' : 'share', 'layer' : 'public'},
    {'action' : 'share', 'layer' : 'public', 'key' : 'S3'},
    {'action' : 'share', 'layer' : 'public', 'key' : 'public:S3', 'conv' : 'anna'},
    {'action' : 'share', 'layer' : 'public', 'conv' : 'anna', 'line' : '- x'},
    {'action' : 'share', 'layer' : 'public', 'conv' : '../x', 'card' : 'agent', 'line' : '- x'},
    {'action' : 'share', 'layer' : 'public', 'conv' : 'anna', 'card' : 'agent', 'line' : ' '},
    {'action' : 'share', 'layer' : 'public', 'conv' : 'anna', 'card' : 'agent', 'line' : 'x' * (protocol.MAX_TEXT_LENGTH + 1)},
    {'action' : 'spaces', 'layer' : 'public'}
))
def test_invalid_admin_messages(message, asserts):
    asserts.assert_equal(protocol.INVALID_MESSAGE, _error(decode, json.dumps({'type' : 'admin', ** message})))

def test_refs_are_kept(asserts):
    control = decode(json.dumps({'type' : 'control', 'action' : 'load', 'profile' : 'voice', 'ref' : 'r1'}))
    command = decode(json.dumps({'type' : 'command', 'text' : '/help', 'ref' : 'r2'}))

    asserts.assert_equal(('r1', 'r2'), (control.ref, command.ref))


# --- uploads -----------------------------------------------------------------------

def _upload(header = None, payload = PHOTO):
    return pack_frame({'type' : 'upload', 'id' : PHOTO_ID, 'mime' : 'image/jpeg', ** (header or {})}, payload)

def test_upload(asserts):
    message = decode(_upload({'ref' : 'u1'}))

    asserts.assert_equal(Upload(id = PHOTO_ID, mime = 'image/jpeg', payload = PHOTO, ref = 'u1'), message)
    asserts.assert_equal('jpg', message.extension)
    asserts.assert_equal(protocol.IMAGE, message.kind)

def test_document_upload(asserts):
    """ A document is uploaded like an image, with the name of its file """
    message = decode(_upload({'mime' : 'application/pdf', 'name' : 'Rapport annuel.pdf'}))
    asserts.assert_equal(('pdf', protocol.DOCUMENT, 'Rapport annuel.pdf'), (message.extension, message.kind, message.name))
    for mime in protocol.DOCUMENT_TYPES:
        assert decode(_upload({'mime' : mime})).kind == protocol.DOCUMENT

def test_upload_id_is_the_sha256_of_the_content(asserts):
    import hashlib
    asserts.assert_equal(hashlib.sha256(PHOTO).hexdigest(), PHOTO_ID)

@pytest.mark.parametrize('frame', (
    # the id does not match the content
    pack_frame({'type' : 'upload', 'id' : upload_id(b'other'), 'mime' : 'image/jpeg'}, PHOTO),
    pack_frame({'type' : 'upload', 'id' : PHOTO_ID.upper(), 'mime' : 'image/jpeg'}, PHOTO),
    pack_frame({'type' : 'upload', 'id' : PHOTO_ID, 'mime' : 'application/zip'}, PHOTO),
    # a name is not empty nor too long
    pack_frame({'type' : 'upload', 'id' : PHOTO_ID, 'mime' : 'application/pdf', 'name' : ' '}, PHOTO),
    pack_frame({'type' : 'upload', 'id' : PHOTO_ID, 'mime' : 'application/pdf', 'name' : 'a' * 256}, PHOTO),
    pack_frame({'type' : 'upload', 'id' : PHOTO_ID, 'mime' : 'image/jpeg'}),
    json.dumps({'type' : 'upload', 'id' : PHOTO_ID, 'mime' : 'image/jpeg'})
))
def test_invalid_uploads(frame, asserts):
    asserts.assert_equal(protocol.INVALID_UPLOAD, _error(decode, frame))

def test_text_length_is_bounded(asserts, monkeypatch):
    monkeypatch.setattr(protocol, 'MAX_TEXT_LENGTH', 4)
    frame = json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'a' * 5})
    asserts.assert_equal(protocol.INVALID_MESSAGE, _error(decode, frame))
    assert decode(json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'a' * 4})).text == 'aaaa'

def test_a_rejected_input_keeps_its_exchange_id(asserts, monkeypatch):
    monkeypatch.setattr(protocol, 'MAX_TEXT_LENGTH', 4)
    frame = json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'a' * 5, 'exchange_id' : 't1'})
    with pytest.raises(protocol.ProtocolError) as error:
        decode(frame)
    asserts.assert_equal((protocol.INVALID_MESSAGE, 't1'), (error.value.code, error.value.exchange_id))

@pytest.mark.parametrize('frame', (
    json.dumps({'type' : 'input', 'modality' : 'text', 'text' : ''}),
    json.dumps({'type' : 'input', 'modality' : 'text', 'text' : '', 'exchange_id' : 42}),
    json.dumps({'type' : 'abort', 'exchange_id' : 3})
))
def test_other_rejected_frames_have_no_exchange_id(frame):
    with pytest.raises(protocol.ProtocolError) as error:
        decode(frame)
    assert error.value.exchange_id is None

def test_the_largest_upload_fits_in_a_frame():
    frame = protocol.pack_frame({'type' : 'upload', 'id' : '0' * 64, 'mime' : 'image/jpeg'}, b'')
    assert len(frame) + protocol.MAX_UPLOAD_SIZE <= protocol.MAX_FRAME_SIZE

def test_upload_size_is_bounded(asserts, monkeypatch):
    monkeypatch.setattr(protocol, 'MAX_UPLOAD_SIZE', 4)
    asserts.assert_equal(protocol.INVALID_UPLOAD, _error(decode, _upload()))


# --- server messages ---------------------------------------------------------------

def test_hello_message(asserts):
    message = protocol.hello_message('s1', 'Anna', is_admin = True, state = {'models' : {}})

    asserts.assert_equal(protocol.HELLO, message['type'])
    asserts.assert_equal(protocol.PROTOCOL_VERSION, message['protocol'])
    asserts.assert_equal(('s1', 'Anna', True), (message['session_id'], message['user'], message['is_admin']))
    asserts.assert_equal(({}, []), (message['profiles'], message['exchanges']))

def test_hello_message_carries_the_profiles_and_the_snapshot(asserts):
    profiles    = {'voice' : {'models' : ['llm'], 'loadable' : False}}
    exchanges   = [{'exchange_id' : 'e1', 'status' : 'done'}]
    message = protocol.hello_message('s1', 'Anna', profiles = profiles, exchanges = exchanges)

    asserts.assert_equal((profiles, exchanges), (message['profiles'], message['exchanges']))

def test_error_message(asserts):
    asserts.assert_equal({'type' : 'error', 'code' : 'x'}, protocol.error_message('x'))
    asserts.assert_equal('why', protocol.error_message('x', 'why')['detail'])
    asserts.assert_equal('r1', protocol.error_message('x', ref = 'r1')['ref'])

def test_reply_message(asserts):
    asserts.assert_equal({'type' : 'reply', 'data' : {'layers' : []}, 'ref' : 'a1'}, protocol.reply_message('a1', {'layers' : []}))
    asserts.assert_equal({'type' : 'reply', 'data' : None}, protocol.reply_message(None))

def test_room_scopes(asserts):
    asserts.assert_equal([protocol.ROOMS_SCOPE, 'web:room:room-salon'], protocol.room_scopes('room-salon'))
    assert protocol.ROOM_ID_RE.match(protocol.ROOM_PREFIX + 'salon')


# --- channels and rooms ------------------------------------------------------------

def test_the_channel_of_a_message(asserts):
    text = decode(json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'x', 'channel' : 'room-salon'}))
    asserts.assert_equal('room-salon', text.channel)
    asserts.assert_equal(None, decode(json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'x'})).channel)
    asserts.assert_equal('room-salon', decode(json.dumps({'type' : 'abort', 'channel' : 'room-salon'})).channel)
    asserts.assert_equal('room-salon', decode(json.dumps({'type' : 'command', 'text' : '/pause', 'channel' : 'room-salon'})).channel)
    upload = decode(pack_frame({'type' : 'upload', 'id' : PHOTO_ID, 'mime' : 'image/jpeg', 'channel' : 'room-salon'}, PHOTO))
    asserts.assert_equal('room-salon', upload.channel)
    control = decode(json.dumps({'type' : 'control', 'action' : 'new_session', 'channel' : 'room-salon', 'ref' : 'r'}))
    asserts.assert_equal(Control(action = 'new_session', ref = 'r', channel = 'room-salon'), control)

def test_a_room_message(asserts):
    room = decode(json.dumps({
        'type' : 'room', 'action' : 'create', 'name' : ' Salon ', 'members' : ['nausicaa', 'pazu', 'nausicaa'], 'ref' : 'c',
        'description' : ' Un salon '
    }))
    asserts.assert_equal(Room(action = 'create', ref = 'c', name = 'Salon', description = 'Un salon', members = ['nausicaa', 'pazu']), room)
    asserts.assert_equal('room-salon', decode(json.dumps({'type' : 'room', 'action' : 'delete', 'room' : 'room-salon'})).room)
    for action in ('lock', 'unlock'):
        asserts.assert_equal(Room(action = action, room = 'room-salon'), decode(json.dumps({'type' : 'room', 'action' : action, 'room' : 'room-salon'})))

@pytest.mark.parametrize('message', (
    {'type' : 'input', 'modality' : 'text', 'text' : 'x', 'channel' : 'a b'},
    {'type' : 'control', 'action' : 'unlock', 'channel' : 'room-salon'},
    {'type' : 'room', 'action' : 'unlock'},
    {'type' : 'room', 'action' : 'lock', 'room' : 'salon'},
    {'type' : 'room', 'action' : 'explode'},
    {'type' : 'room', 'action' : 'create'},
    {'type' : 'room', 'action' : 'create', 'name' : '  '},
    {'type' : 'room', 'action' : 'create', 'name' : 'x' * 65},
    {'type' : 'room', 'action' : 'update', 'name' : 'Salon'},
    {'type' : 'room', 'action' : 'update', 'room' : 'salon'},
    {'type' : 'room', 'action' : 'invite', 'room' : 'room-salon'},
    {'type' : 'room', 'action' : 'invite', 'room' : 'room-salon', 'members' : 'nausicaa'},
    {'type' : 'room', 'action' : 'invite', 'room' : 'room-salon', 'members' : ['a b']},
    {'type' : 'room', 'action' : 'update', 'room' : 'room-salon', 'description' : 'x' * 501}
))
def test_invalid_room_messages(message, asserts):
    asserts.assert_equal(protocol.INVALID_MESSAGE, _error(decode, json.dumps(message)))

def test_the_messages_of_the_rooms(asserts):
    hello = protocol.hello_message('s', 'Nausicaä', user_id = 'nausicaa', dm = False, rooms = [{'id' : 'room-salon'}])
    asserts.assert_equal((['nausicaa'], False, [{'id' : 'room-salon'}]), (hello['ids'], hello['dm'], hello['rooms']))
    assert 'users' not in hello
    asserts.assert_equal([], protocol.hello_message('s', 'Root', users = [])['users'])
    asserts.assert_equal({'type' : 'rooms', 'rooms' : [], 'dm' : True}, protocol.rooms_message([]))


def test_a_memory_message_names_its_room():
    message = protocol.parse_client_message({'type' : 'memory', 'channel' : 'room-salon', 'ref' : 'm1'})
    assert (message.channel, message.ref) == ('room-salon', 'm1')
    for channel in (None, 'anna', 'room-'):
        with pytest.raises(protocol.ProtocolError):
            protocol.parse_client_message({'type' : 'memory', 'channel' : channel, 'ref' : 'm1'})


# --- inner conversations -------------------------------------------------------------

def test_a_message_names_its_inner_conversation():
    message = decode(json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'x', 'inner' : 'skill-x'}))
    assert message.inner == 'skill-x' and message.channel is None
    assert decode(json.dumps({'type' : 'abort', 'inner' : 'skill-x', 'channel' : 'room-a'})).inner == 'skill-x'

def test_an_action_on_an_inner_conversation():
    message = decode(json.dumps({
        'type' : 'inner', 'action' : 'approve_close', 'inner' : 'skill-x', 'ref' : 'r1', 'reason' : ' ok '
    }))
    assert isinstance(message, protocol.Inner)
    assert (message.action, message.inner, message.ref, message.reason) == ('approve_close', 'skill-x', 'r1', 'ok')

def test_a_decision_of_a_delivery_with_its_edits():
    message = decode(json.dumps({
        'type' : 'inner', 'action' : 'refuse_close', 'inner' : 'skill-x', 'ref' : 'r1', 'edits' : {'SKILL.md' : 'b'},
        'reviewed' : 'v1'
    }))
    assert (message.action, message.edits, message.reviewed) == ('refuse_close', {'SKILL.md' : 'b'}, 'v1')
    review = decode(json.dumps({'type' : 'inner', 'action' : 'review', 'inner' : 'skill-x', 'ref' : 'r2'}))
    assert (review.action, review.edits, review.reviewed) == ('review', None, None)

@pytest.mark.parametrize('frame', (
    json.dumps({'type' : 'inner', 'action' : 'approve_close'}),
    json.dumps({'type' : 'inner', 'action' : 'explode', 'inner' : 'skill-x'}),
    json.dumps({'type' : 'inner', 'action' : 'abandon', 'inner' : 'skill x'}),
    json.dumps({'type' : 'inner', 'action' : 'abandon', 'inner' : 'skill-x', 'reason' : 'x' * 501}),
    # the edits of a delivery : a decision of the delivery only, a mapping of texts, bounded
    json.dumps({'type' : 'inner', 'action' : 'abandon', 'inner' : 'skill-x', 'edits' : {'SKILL.md' : 'x'}}),
    json.dumps({'type' : 'inner', 'action' : 'approve_close', 'inner' : 'skill-x', 'edits' : {}}),
    json.dumps({'type' : 'inner', 'action' : 'approve_close', 'inner' : 'skill-x', 'edits' : {'SKILL.md' : 3}}),
    json.dumps({'type' : 'inner', 'action' : 'approve_close', 'inner' : 'skill-x', 'edits' : ['x']}),
    json.dumps({
        'type' : 'inner', 'action' : 'approve_close', 'inner' : 'skill-x',
        'edits' : {'SKILL.md' : 'x' * (protocol.MAX_EDITS_LENGTH + 1)}
    }),
    json.dumps({'type' : 'inner', 'action' : 'review', 'inner' : 'skill-x', 'reviewed' : 'v1'}),
    json.dumps({'type' : 'input', 'modality' : 'text', 'text' : 'x', 'inner' : 'a/b'}),
    # an inner conversation takes text only
    pack_frame({'type' : 'input', 'modality' : 'voice', 'inner' : 'skill-x'}, b'\x00\x00')
))
def test_invalid_inner_messages(frame):
    assert _error(decode, frame) == protocol.INVALID_MESSAGE

def test_the_hello_lists_the_inner_conversations_of_the_dm():
    hello = protocol.hello_message('s1', 'Anna', inner_conversations = [{'inner' : 'skill-x', 'status' : 'open'}])
    assert hello['inner_conversations'] == [{'inner' : 'skill-x', 'status' : 'open'}]
    assert protocol.hello_message('s1', 'Anna')['inner_conversations'] == []
