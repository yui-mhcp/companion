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

"""
    The wire format between a `WebPlatform` and its clients, over the `/events` WebSocket (`PROTOCOL_VERSION`).

    Standard library only : the contract of every party speaking to the bot (the PWA, a test client).

    Frames : a **text** frame is a json message `{"type" : ..., ...}`, a **binary** frame is a json header followed by
    its payload (`u32 big-endian header length | utf-8 json header | payload`).

    Channels : the DM of the user (the default of every message) and the rooms it is a member of (the id `room-…`). A
    message of a room names it (`channel`), in both directions. A channel may hold **inner conversations** (e.g. a
    workshop opened by a tool of the assistant) : a message of one names it as well (`inner`, its name), in both
    directions — its exchanges are its own, its readers those of its channel.

    Requests and their answers : `ref` is an id chosen by the client. A `room`, `memory`, `admin` or `upload` message is
    answered by a `reply {ref, data}` to its session only (never an event, never in a snapshot), a rejected message by
    an `error {code, detail?, ref?}`. A rejected `input` with an `exchange_id` fails that exchange instead (its `error`
    status, for every device of the channel).

    Client -> bot :
        - `input`   : `{exchange_id?, modality : 'text', text, attachments?, channel?, inner?}`, or in a binary frame
                      `{exchange_id?, modality : 'voice', rate?, dtype?, attachments?}` + PCM (the DM only, out of its
                      inner conversations)
        - `upload`  : in a binary frame, `{id, mime, name?, ref?, channel?}` + the file. `id` is the sha-256 of the
                      content, so that the next `input` references it in its `attachments` (a socket keeps the order).
                      `mime` is one of `UPLOAD_TYPES`, `name` is kept for a document. Answered `{id}`
        - `abort`   : `{exchange_id?, channel?, inner?}` (the running exchange of the channel by default)
        - `control` : `{action, profile?, ref?, channel?}`, `action` in `CONTROL_ACTIONS`
        - `command` : `{text, ref?, channel?}`, a command (`/name …`), never a free text
        - `room`    : `{action, ref, room?, name?, description?, members?}`, the rooms of the admins (`ROOM_ACTIONS`).
                      Answered `{room}`
        - `memory`  : `{ref, channel}`, the cards of a room, read only, for its members. Answered `{name, description,
                      participants, names, agent_card, cards : [{name, parent, kind, description, lines, shared}]}`
        - `admin`   : `{action, ref, conv?, key?, reason?, limit?, layer?, card?, line?}`, the administration of the
                      memory (`ADMIN_ACTIONS`), reserved to the admins
        - `accounts`    : `{action, ref}`, the accounts of the admins (`ACCOUNTS_ACTIONS`) : `persons`, the people of the bot
                      an account of the app may be created for (`{persons : [{id, platforms, name}]}`, see
                      `bots.platforms.web.accounts`)
        - `inner`   : `{action, ref, inner, channel?, reason?, edits?, reviewed?}`, an action on an inner conversation
                      (`INNER_ACTIONS` : the approvals of its opening and of its delivery, its abandon, its
                      interruption), for the people its policy names. Answered `{inner, status}`. A decision of its
                      delivery (`approve_close`, `refuse_close`) may name the version of the review it was taken on
                      (`reviewed`) and carry the edits of the delivery (`edits` : `{key : text}`, at most
                      `MAX_EDITS_LENGTH` characters in all). The action `review` reads that review, for the approvers of
                      the delivery : answered `{inner, review, busy}` (`review` : `{preview,
                      editable, version, error?}`, `None` : nothing to review ; `preview` : `{title, blocks}`, made of the
                      blocks below, `error` : why the review could not be prepared ; `busy` : one of its agents works)

    Bot -> client (every message carries `seq`, its position in the session) :
        - `hello`   : the identity, the state of the models, the profiles the user may load, the snapshot of the DM
                      (`dm` : whether the user may write in it), its rooms with their snapshots, and for an admin the
                      accounts it may invite (`users`). The DM and each room list their inner conversations
                      (`inner_conversations` : the fields of an `inner` event, with the snapshot of their `exchanges`)
        - `rooms`   : `{rooms, dm}`, the rooms of the user after a change, a room new to the session with its snapshot
        - `reply` / `error` : the answers (see above)
        - the events of `bots.core.events` : `state`, `exchange`, `message`, `segment`, `notice`, `session`, `activity`,
          `display` (what a call of the assistant shows beside the conversation, `{exchange_id, call_id, tool, display}`,
          its `display` made of the blocks below ; the snapshot of its exchange lists them : `displays`),
          `inner` (what happens to an inner conversation of the channel : its state, its journal `events` with the
          names of their authors, the `event` that changed it, what its tool shows of it (`display` :
          `{title, summary, blocks}`, alone with its name in an event sent during a turn). A block is a `text`
          (`{text, format, label}`, `format` in `text`, `markdown`, `mono`), a `media` (`{id, kind, alt, label}`,
          served at `/files/{id}`), `facts` (`{facts : [{label, values, warn}]}`), a `note` (`{text, warn}`), a
          `grid` (`{rows : [[{text, tone, mark}]], label}`, a neutral cell written as its text), `tiles`
          (`{tiles : [{title, icon, alt, value, detail, tone}], label}`, `icon` drawn by the client) or a `diff` (`{text}`, a
          unified difference), its keys at their default left out, an unknown block skipped). In a room and in an inner conversation, the `message`
          of a user names its author (`user`, `user_id`, an agent by its id `agent:…`) ; in a room, an input the
          assistant heard without answering it is closed `heard`. A snapshot of an exchange whose turn opened an inner
          conversation names it (`opens`), the resumption after it is an exchange without user message naming it
          (`resumes`, in its snapshot and its `exchange` events)
"""

import re
import json
import struct
import hashlib

from dataclasses import dataclass, field

# the modalities are the platform-agnostic ones of the events (standard library only as well)
from ...core.events import (
    ADMIN_ACTIONS, CONVERSATION, DOCUMENT, IMAGE, INNER_ACTIONS, MODALITIES, RETRACT, REVIEW, SHARE, VOICE
)

PROTOCOL_VERSION    = 12

HEADER_FORMAT   = '>I'
HEADER_SIZE     = struct.calcsize(HEADER_FORMAT)
MAX_HEADER_SIZE = 64 * 1024

MAX_REF_LENGTH  = 64
MAX_NAME_LENGTH = 255
MAX_TEXT_LENGTH = 16 * 1024
MAX_UPLOAD_SIZE = 16 * 1024 ** 2
MAX_REASON_LENGTH   = 500
# the characters of the texts of the edits of a delivery (an `inner` request), in all, and their keys
MAX_EDITS_LENGTH    = 32 * 1024
MAX_EDIT_KEY_LENGTH = 128
MAX_ADMIN_LIMIT = 2000
MAX_ROOM_NAME_LENGTH    = 64
MAX_DESCRIPTION_LENGTH  = 500
MAX_MEMBERS     = 64
# the largest frame a server must accept : an upload of the maximal size with its header
MAX_FRAME_SIZE  = HEADER_SIZE + MAX_HEADER_SIZE + MAX_UPLOAD_SIZE

""" Message types """

INPUT   = 'input'
UPLOAD  = 'upload'
ABORT   = 'abort'
CONTROL = 'control'
COMMAND = 'command'
ADMIN   = 'admin'
ROOM    = 'room'
MEMORY  = 'memory'
INNER   = 'inner'
ACCOUNTS    = 'accounts'

HELLO   = 'hello'
REPLY   = 'reply'
ERROR   = 'error'
ROOMS   = 'rooms'

""" Control actions """

LOAD    = 'load'
RELEASE = 'release'
NEW_SESSION = 'new_session'
SHUTDOWN    = 'shutdown'

CONTROL_ACTIONS = (LOAD, RELEASE, NEW_SESSION, SHUTDOWN)

""" The administration of the rooms """

CREATE  = 'create'
UPDATE  = 'update'
DELETE  = 'delete'
INVITE  = 'invite'
REMOVE  = 'remove'
UNLOCK  = 'unlock'
LOCK    = 'lock'

ROOM_ACTIONS    = (CREATE, UPDATE, DELETE, INVITE, REMOVE, UNLOCK, LOCK)
# the actions naming no room
ROOM_FREE_ACTIONS   = (CREATE, )

""" The accounts of the admins """

PERSONS = 'persons'

ACCOUNTS_ACTIONS    = (PERSONS, )

""" Modalities and audio formats """

# the modalities whose input content is the binary payload
BINARY_MODALITIES   = (VOICE, )

PCM_DTYPES  = ('int16', )
DEFAULT_RATE    = 16000

# the accepted uploads, and the extension of the stored file
IMAGE_TYPES     = {
    'image/jpeg'    : 'jpg',
    'image/png'     : 'png',
    'image/webp'    : 'webp',
    'image/gif'     : 'gif'
}
DOCUMENT_TYPES  = {
    'application/pdf'   : 'pdf',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document'  : 'docx',
    'text/plain'    : 'txt',
    'text/markdown' : 'md',
    'text/x-markdown'   : 'md',
    'text/html'     : 'html'
}
UPLOAD_TYPES    = {** IMAGE_TYPES, ** DOCUMENT_TYPES}
UPLOAD_ID_RE    = re.compile(r'^[0-9a-f]{64}$')
# the key of a line of a shared layer (`{layer}:{id}`), the id of a conversation
LINE_KEY_RE     = re.compile(r'^[^:\s]{1,64}:[^:\s]{1,64}$')
CONV_ID_RE      = re.compile(r'^[^/\\\s]{1,128}$')
# the name of a shared layer, the name of a card
LAYER_RE        = re.compile(r'^[^:/\\\s]{1,64}$')
CARD_RE         = re.compile(r'^[^/\\\s]{1,255}$')
# a channel named by a message : the id of an account (`web.users.USER_ID_RE`, the same) or of a room
CHANNEL_RE      = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}$')
# the name of an inner conversation (a slug, the `inner_id` of an `InnerConversation` of `models.nlu.conversations`)
INNER_RE        = re.compile(r'^[A-Za-z0-9_.\-]{1,64}$')

""" Rooms """

# the ids of the rooms (never the id of an account : `web.users.RESERVED_PREFIX`, the same)
ROOM_PREFIX     = 'room-'
ROOM_ID_RE      = re.compile(r'^' + ROOM_PREFIX + r'[a-z0-9][a-z0-9-]{0,47}$')
# the scope of every room of the web (`bots.core.people.People(rooms = …)`), and of one of them
ROOMS_SCOPE     = 'web:rooms'
ROOM_SCOPE      = 'web:room:{}'

""" Authentication """

# the header the reverse proxy injects once it authenticated the client (`web.auth.TOKEN_HEADER`, the same)
TOKEN_HEADER    = 'X-Token'

""" Wire error codes (the exchange error codes are in `bots.core.events`) """

INVALID_FRAME   = 'invalid_frame'
INVALID_MESSAGE = 'invalid_message'
UNKNOWN_TYPE    = 'unknown_type'
UNAUTHENTICATED = 'unauthenticated'
UNSUPPORTED = 'unsupported'
INVALID_UPLOAD  = 'invalid_upload'
INTERNAL    = 'internal'

class ProtocolError(ValueError):
    """
        A frame that does not respect the protocol, rejected with `code`. A rejected `input`
        that carries its `exchange_id` keeps it : the input is then answered as a failed
        exchange, which its client can match with what it sent (e.g. to stop re-sending it)
    """
    def __init__(self, code, detail = None, *, exchange_id = None):
        super().__init__(detail or code)
        self.code   = code
        self.detail = detail
        self.exchange_id    = exchange_id

@dataclass
class Input:
    exchange_id : str
    modality    : str
    text    : str   = None
    attachments : list  = field(default_factory = list)
    rate    : int   = None
    dtype   : str   = None
    payload : bytes = field(default = None, repr = False)
    channel : str   = None
    inner   : str   = None

@dataclass
class Upload:
    id  : str
    mime    : str
    payload : bytes = field(default = None, repr = False)
    ref : str   = None
    name    : str   = None
    channel : str   = None

    @property
    def extension(self):
        return UPLOAD_TYPES[self.mime]

    @property
    def kind(self):
        return DOCUMENT if self.mime in DOCUMENT_TYPES else IMAGE

@dataclass
class Abort:
    exchange_id : str   = None
    channel : str   = None
    inner   : str   = None

@dataclass
class Control:
    action  : str
    profile : str   = None
    ref : str   = None
    channel : str   = None

@dataclass
class Command:
    text    : str
    ref : str   = None
    channel : str   = None

@dataclass
class Room:
    action  : str
    ref : str   = None
    room    : str   = None
    name    : str   = None
    description : str   = None
    members : list  = None

@dataclass
class Memory:
    channel : str
    ref : str   = None

@dataclass
class Inner:
    action  : str
    inner   : str
    ref : str   = None
    channel : str   = None
    reason  : str   = None
    edits   : dict  = None
    reviewed    : str   = None

@dataclass
class Accounts:
    action  : str
    ref : str   = None

@dataclass
class Admin:
    action  : str
    ref : str   = None
    conv    : str   = None
    key : str   = None
    reason  : str   = None
    limit   : int   = None
    layer   : str   = None
    card    : str   = None
    line    : str   = None

def pack_frame(header, payload = b''):
    """ A binary frame : `u32 header length | json header | payload` """
    header = json.dumps(header, ensure_ascii = False).encode('utf-8')
    return struct.pack(HEADER_FORMAT, len(header)) + header + bytes(payload)

def unpack_frame(data):
    """ `(header, payload)` of a binary frame (see `pack_frame`), or a `ProtocolError` """
    if len(data) < HEADER_SIZE:
        raise ProtocolError(INVALID_FRAME, 'The frame is too short')

    size, = struct.unpack_from(HEADER_FORMAT, data)
    if size > MAX_HEADER_SIZE or HEADER_SIZE + size > len(data):
        raise ProtocolError(INVALID_FRAME, 'Invalid header length : {}'.format(size))

    header = _loads(bytes(data[HEADER_SIZE : HEADER_SIZE + size]))
    return header, bytes(data[HEADER_SIZE + size :])

def encode(message, payload = None):
    """ The frame of an outgoing `message` (a `dict`) : text, or binary with a `payload` """
    if payload is None: return json.dumps(message, ensure_ascii = False)
    return pack_frame(message, payload)

def decode(frame):
    """ The typed client message of a raw frame (`str` : text, `bytes` : binary) """
    if isinstance(frame, str):
        return parse_client_message(_loads(frame))
    elif isinstance(frame, (bytes, bytearray, memoryview)):
        return parse_client_message(* unpack_frame(frame))
    raise ProtocolError(INVALID_FRAME, 'Unsupported frame : {}'.format(type(frame).__name__))

def parse_client_message(message, payload = None):
    """
        Validate a client message (its json content + the payload of a binary frame) and
        return its typed form (`Input`, `Upload`, `Abort`, `Control`, `Command`, `Admin`, `Room`, `Memory` or `Inner`)
    """
    if not isinstance(message, dict):
        raise ProtocolError(INVALID_MESSAGE, 'A message must be a json object')

    kind = message.get('type', None)
    if kind == INPUT:
        try:
            return _parse_input(message, payload)
        except ProtocolError as e:
            if e.exchange_id is None: e.exchange_id = _input_id(message)
            raise
    elif kind == UPLOAD:
        return _parse_upload(message, payload)
    elif payload is not None:
        raise ProtocolError(INVALID_MESSAGE, 'A `{}` message has no payload'.format(kind))
    elif kind == ABORT:
        return Abort(
            exchange_id = _optional(message, 'exchange_id', str), channel = _channel(message), inner = _inner(message)
        )
    elif kind == CONTROL:
        action = _required(message, 'action', str)
        if action not in CONTROL_ACTIONS:
            raise ProtocolError(INVALID_MESSAGE, 'Unknown control action : {!r}'.format(action))
        if action == LOAD and not message.get('profile', None):
            raise ProtocolError(INVALID_MESSAGE, 'A `{}` needs a `profile`'.format(action))
        return Control(
            action = action, profile = _optional(message, 'profile', str), ref = _ref(message), channel = _channel(message)
        )
    elif kind == COMMAND:
        return Command(text = _required(message, 'text', str), ref = _ref(message), channel = _channel(message))
    elif kind == ADMIN:
        return _parse_admin(message)
    elif kind == ROOM:
        return _parse_room(message)
    elif kind == MEMORY:
        channel = _channel(message)
        if channel is None or not ROOM_ID_RE.match(channel):
            raise ProtocolError(INVALID_MESSAGE, 'A `{}` names its room (`channel`)'.format(MEMORY))
        return Memory(channel = channel, ref = _ref(message))
    elif kind == INNER:
        return _parse_inner(message)
    elif kind == ACCOUNTS:
        action = _required(message, 'action', str)
        if action not in ACCOUNTS_ACTIONS:
            raise ProtocolError(INVALID_MESSAGE, 'Unknown accounts action : {!r}'.format(action))
        return Accounts(action = action, ref = _ref(message))

    raise ProtocolError(UNKNOWN_TYPE, 'Unknown message type : {!r}'.format(kind))

def hello_message(session_id,
                  user,
                  *,
                  is_admin  = False,
                  state = None,
                  profiles  = None,
                  exchanges = None,
                  user_id   = None,
                  ids   = None,
                  dm    = True,
                  rooms = None,
                  users = None,
                  inner_conversations   = None
                 ):
    """
        The first message of a session :
            - protocol  : the protocol version (a client detects a stale front-end with it)
            - session_id / user / is_admin  : the identity
            - state     : the state of the models (the content of a `state` event)
            - profiles  : `{profile : {'models' : [...], 'loadable' : bool}}`, what the user may
                          load (see `ResourceManager.get_profiles`)
            - exchanges : the snapshot of the exchanges of the channel (see
                          `ExchangeRegistry.snapshot`) : the persisted ones of the current
                          conversation session, the recent and the open ones, oldest first. It
                          (re)builds the thread of a (re)connecting client (its DM)
            - user_id / ids : the id of the account, and the ids its messages may carry as their author
            - dm        : whether the user may write in its DM (an account out of the presence of the bot
                          only writes in its rooms)
            - rooms     : its rooms (see the module docstring), each with the snapshot of its `exchanges`
            - users     : `[{id, name}]`, the accounts an admin may invite in a room (`None` : not an admin)
            - inner_conversations   : the inner conversations of the DM (see the module docstring)
    """
    message = {
        'type'  : HELLO,
        'protocol'  : PROTOCOL_VERSION,
        'session_id'    : session_id,
        'user'  : user,
        'user_id'   : user_id,
        'ids'   : list(ids or ([user_id] if user_id is not None else [])),
        'is_admin'  : is_admin,
        'state' : state,
        'profiles'  : profiles or {},
        'exchanges' : exchanges or [],
        'dm'    : dm,
        'rooms' : rooms or [],
        'inner_conversations'   : inner_conversations or []
    }
    if users is not None: message['users'] = users
    return message

def rooms_message(rooms, dm = True):
    """ The rooms of a user after a change (see the module docstring) """
    return {'type' : ROOMS, 'rooms' : rooms, 'dm' : dm}

def reply_message(ref, data = None):
    """ The answer `data` to the request `ref` (a `room`, `memory`, `admin` or `upload` message) """
    message = {'type' : REPLY, 'data' : data}
    if ref: message['ref'] = ref
    return message

def error_message(code, detail = None, ref = None):
    """ A rejected message : its `code`, its `detail`, the `ref` of the request it answers """
    message = {'type' : ERROR, 'code' : code}
    if detail: message['detail'] = detail
    if ref: message['ref'] = ref
    return message

def room_scopes(room_id):
    """ The scopes of the room `room_id` (`Platform.room_scopes`) """
    return [ROOMS_SCOPE, ROOM_SCOPE.format(room_id)]

def upload_id(data):
    """ The id of an upload : the sha-256 of its content (hex) """
    return hashlib.sha256(bytes(data)).hexdigest()

def _parse_input(message, payload):
    modality = _required(message, 'modality', str)
    if modality not in MODALITIES:
        raise ProtocolError(INVALID_MESSAGE, 'Unknown modality : {!r}'.format(modality))

    attachments = message.get('attachments', None) or []
    if not isinstance(attachments, list) or not all(isinstance(a, str) for a in attachments):
        raise ProtocolError(INVALID_MESSAGE, '`attachments` must be a list of ids')
    elif not all(UPLOAD_ID_RE.match(a) for a in attachments):
        raise ProtocolError(INVALID_MESSAGE, 'An attachment id is the sha-256 of an upload')

    kwargs = {
        'exchange_id'   : _optional(message, 'exchange_id', str),
        'modality'  : modality,
        'attachments'   : attachments,
        'channel'   : _channel(message),
        'inner'     : _inner(message)
    }
    if modality in BINARY_MODALITIES:
        if kwargs['inner'] is not None:
            raise ProtocolError(INVALID_MESSAGE, 'An inner conversation takes text only')
        elif not payload:
            raise ProtocolError(INVALID_MESSAGE, 'A `{}` input needs a binary payload'.format(modality))

        rate    = _optional(message, 'rate', int)
        dtype   = _optional(message, 'dtype', str) or PCM_DTYPES[0]
        if rate is None: rate = DEFAULT_RATE
        if rate <= 0:
            raise ProtocolError(INVALID_MESSAGE, 'Invalid rate : {}'.format(rate))
        elif dtype not in PCM_DTYPES:
            raise ProtocolError(INVALID_MESSAGE, 'Unsupported dtype : {!r}'.format(dtype))
        kwargs.update({'rate' : rate, 'dtype' : dtype, 'payload' : payload})
    else:
        if payload is not None:
            raise ProtocolError(INVALID_MESSAGE, 'A `{}` input has no payload'.format(modality))

        text = _required(message, 'text', str)
        if not text.strip() and not attachments:
            raise ProtocolError(INVALID_MESSAGE, 'Empty input')
        elif len(text) > MAX_TEXT_LENGTH:
            raise ProtocolError(INVALID_MESSAGE, 'The text exceeds {} characters'.format(MAX_TEXT_LENGTH))
        kwargs['text'] = text

    return Input(** kwargs)

def _input_id(message):
    """ The `exchange_id` of a rejected input, when it is a usable one (`None` otherwise) """
    exchange_id = message.get('exchange_id', None)
    if isinstance(exchange_id, str) and 0 < len(exchange_id) <= MAX_REF_LENGTH: return exchange_id
    return None

def _parse_upload(message, payload):
    ref = _ref(message)
    if not payload:
        raise ProtocolError(INVALID_UPLOAD, 'An upload needs a binary payload')
    elif len(payload) > MAX_UPLOAD_SIZE:
        raise ProtocolError(INVALID_UPLOAD, 'The upload exceeds {} bytes'.format(MAX_UPLOAD_SIZE))

    file_id = _required(message, 'id', str)
    mime    = _required(message, 'mime', str)
    name    = _optional(message, 'name', str)
    if name is not None and (not name.strip() or len(name) > MAX_NAME_LENGTH):
        raise ProtocolError(INVALID_UPLOAD, 'The name of an upload has 1 to {} characters'.format(MAX_NAME_LENGTH))
    elif not UPLOAD_ID_RE.match(file_id):
        raise ProtocolError(INVALID_UPLOAD, 'The id of an upload is the sha-256 of its content')
    elif mime not in UPLOAD_TYPES:
        raise ProtocolError(INVALID_UPLOAD, 'Unsupported type : {!r}'.format(mime))
    elif upload_id(payload) != file_id:
        raise ProtocolError(INVALID_UPLOAD, 'The id does not match the content')

    return Upload(id = file_id, mime = mime, payload = payload, ref = ref, name = name, channel = _channel(message))

def _parse_admin(message):
    action = _required(message, 'action', str)
    if action not in ADMIN_ACTIONS:
        raise ProtocolError(INVALID_MESSAGE, 'Unknown admin action : {!r}'.format(action))

    conv    = _optional(message, 'conv', str)
    key     = _optional(message, 'key', str)
    reason  = _optional(message, 'reason', str)
    limit   = _optional(message, 'limit', int)
    layer   = _optional(message, 'layer', str)
    card    = _optional(message, 'card', str)
    line    = _optional(message, 'line', str)
    if action == CONVERSATION and (conv is None or not CONV_ID_RE.match(conv)):
        raise ProtocolError(INVALID_MESSAGE, 'A `{}` needs the id of a conversation'.format(action))
    elif action == RETRACT and (key is None or not LINE_KEY_RE.match(key)):
        raise ProtocolError(INVALID_MESSAGE, 'A `{}` needs the key `layer:id` of a line'.format(action))
    elif action == SHARE:
        _check_share(layer, key, conv, card, line)
    elif any(value is not None for value in (layer, card, line)):
        raise ProtocolError(INVALID_MESSAGE, '`layer`, `card` and `line` belong to a `{}`'.format(SHARE))
    elif reason is not None and len(reason) > MAX_REASON_LENGTH:
        raise ProtocolError(INVALID_MESSAGE, 'The reason exceeds {} characters'.format(MAX_REASON_LENGTH))
    elif limit is not None and not 0 < limit <= MAX_ADMIN_LIMIT:
        raise ProtocolError(INVALID_MESSAGE, '`limit` is between 1 and {}'.format(MAX_ADMIN_LIMIT))

    return Admin(
        action = action, ref = _ref(message), conv = conv, key = key, reason = (reason or '').strip() or None, limit = limit,
        layer = layer, card = card, line = line
    )

def _check_share(layer, key, conv, card, line):
    """ A `share` names its layer, then a line of a layer (`key`) or a line of a conversation (`conv`, `card`, `line`) """
    if layer is None or not LAYER_RE.match(layer):
        raise ProtocolError(INVALID_MESSAGE, 'A `{}` needs the name of a layer'.format(SHARE))
    elif key is not None:
        if not LINE_KEY_RE.match(key) or any(value is not None for value in (conv, card, line)):
            raise ProtocolError(INVALID_MESSAGE, 'A `{}` of a shared line names its key `layer:id` only'.format(SHARE))
    elif conv is None or not CONV_ID_RE.match(conv) or card is None or not CARD_RE.match(card):
        raise ProtocolError(INVALID_MESSAGE, 'A `{}` needs a conversation and a card, or the key of a line'.format(SHARE))
    elif not line or not line.strip() or len(line) > MAX_TEXT_LENGTH:
        raise ProtocolError(INVALID_MESSAGE, 'A `{}` needs the text of a line'.format(SHARE))

def _parse_room(message):
    action = _required(message, 'action', str)
    if action not in ROOM_ACTIONS:
        raise ProtocolError(INVALID_MESSAGE, 'Unknown room action : {!r}'.format(action))

    room    = _optional(message, 'room', str)
    name    = _optional(message, 'name', str)
    description = _optional(message, 'description', str)
    members = message.get('members', None)
    if room is not None and not ROOM_ID_RE.match(room):
        raise ProtocolError(INVALID_MESSAGE, 'Invalid room id : {!r}'.format(room))
    elif action not in ROOM_FREE_ACTIONS and room is None:
        raise ProtocolError(INVALID_MESSAGE, 'A `{}` names its `room`'.format(action))
    elif name is not None and not 0 < len(name.strip()) <= MAX_ROOM_NAME_LENGTH:
        raise ProtocolError(INVALID_MESSAGE, 'The name of a room has 1 to {} characters'.format(MAX_ROOM_NAME_LENGTH))
    elif action == CREATE and name is None:
        raise ProtocolError(INVALID_MESSAGE, 'A `{}` needs a `name`'.format(action))
    elif description is not None and len(description) > MAX_DESCRIPTION_LENGTH:
        raise ProtocolError(INVALID_MESSAGE, 'The description exceeds {} characters'.format(MAX_DESCRIPTION_LENGTH))
    elif members is not None and (
        not isinstance(members, list) or len(members) > MAX_MEMBERS
        or not all(isinstance(m, str) and CHANNEL_RE.match(m) for m in members)
    ):
        raise ProtocolError(INVALID_MESSAGE, '`members` is a list of at most {} account ids'.format(MAX_MEMBERS))
    elif action in (INVITE, REMOVE) and not members:
        raise ProtocolError(INVALID_MESSAGE, 'A `{}` needs `members`'.format(action))

    return Room(
        action = action, ref = _ref(message), room = room, name = name.strip() if name is not None else None,
        description = description.strip() if description is not None else None,
        members = list(dict.fromkeys(members)) if members is not None else None
    )

def _parse_inner(message):
    action = _required(message, 'action', str)
    if action not in INNER_ACTIONS and action != REVIEW:
        raise ProtocolError(INVALID_MESSAGE, 'Unknown action on an inner conversation : {!r}'.format(action))
    inner  = _inner(message)
    reason = _optional(message, 'reason', str)
    if inner is None:
        raise ProtocolError(INVALID_MESSAGE, 'An `{}` names its inner conversation (`inner`)'.format(INNER))
    elif reason is not None and len(reason) > MAX_REASON_LENGTH:
        raise ProtocolError(INVALID_MESSAGE, 'The reason exceeds {} characters'.format(MAX_REASON_LENGTH))
    edits, reviewed = _edits(message), _optional(message, 'reviewed', str)
    if (edits is not None or reviewed is not None) and action not in ('approve_close', 'refuse_close'):
        raise ProtocolError(INVALID_MESSAGE, 'Only a decision of the delivery carries `edits` / `reviewed`')
    if reviewed is not None and len(reviewed) > MAX_REF_LENGTH:
        raise ProtocolError(INVALID_MESSAGE, '`reviewed` is too long')
    return Inner(
        action = action, inner = inner, ref = _ref(message), channel = _channel(message),
        reason = (reason or '').strip() or None, edits = edits, reviewed = reviewed
    )

def _edits(message):
    """ The edits of a delivery an `inner` request carries (`{key : text}`, `None` : none) """
    edits = message.get('edits', None)
    if edits is None: return None
    if not isinstance(edits, dict) or not edits:
        raise ProtocolError(INVALID_MESSAGE, '`edits` is a non-empty mapping {key : text}')
    total = 0
    for key, text in edits.items():
        if not key or len(key) > MAX_EDIT_KEY_LENGTH or not isinstance(text, str):
            raise ProtocolError(INVALID_MESSAGE, 'Invalid edit {!r}'.format(key))
        total += len(text)
    if total > MAX_EDITS_LENGTH:
        raise ProtocolError(INVALID_MESSAGE, 'The edits exceed {} characters'.format(MAX_EDITS_LENGTH))
    return dict(edits)

def _inner(message):
    """ The inner conversation a message names (`None` : the conversation of its channel) """
    inner = _optional(message, 'inner', str)
    if inner is not None and not INNER_RE.match(inner):
        raise ProtocolError(INVALID_MESSAGE, 'Invalid inner conversation : {!r}'.format(inner))
    return inner

def _channel(message):
    """ The channel a message names (`None` : the DM) """
    channel = _optional(message, 'channel', str)
    if channel is not None and not CHANNEL_RE.match(channel):
        raise ProtocolError(INVALID_MESSAGE, 'Invalid channel : {!r}'.format(channel))
    return channel

def _ref(message):
    ref = _optional(message, 'ref', str)
    if ref is not None and len(ref) > MAX_REF_LENGTH:
        raise ProtocolError(INVALID_MESSAGE, '`ref` is too long')
    return ref

def _loads(data):
    try:
        return json.loads(data)
    except (ValueError, UnicodeDecodeError) as e:
        raise ProtocolError(INVALID_FRAME, 'Invalid json : {}'.format(e))

def _required(message, key, kind):
    value = message.get(key, None)
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ProtocolError(INVALID_MESSAGE, '`{}` must be a {}'.format(key, kind.__name__))
    return value

def _optional(message, key, kind):
    value = message.get(key, None)
    if value is None: return None
    if not isinstance(value, kind) or isinstance(value, bool):
        raise ProtocolError(INVALID_MESSAGE, '`{}` must be a {}'.format(key, kind.__name__))
    return value
