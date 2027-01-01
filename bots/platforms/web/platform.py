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

import sys
import contextlib
import dataclasses

from ..platform import Platform
from ...core.audio import PCM_DTYPE, array_to_pcm
from ...core.events import ALL, LOCKED, ORIGIN, UNAUTHORIZED, Notice
from ...core.exchange import ExchangeError
from ...core.message import Message, channel_key
from ...core.people import account_key
from . import protocol
from .accounts import token_digest
from .requests import WebRequests
from .session import WebSession
from .sessions import WebSessions
from .windows import handle_resets

DEFAULT_HOST    = '0.0.0.0'
DEFAULT_PORT    = 8000

class ServerError(RuntimeError):
    """ The HTTP server could not start (e.g. its port is taken) """

class WebPlatform(Platform):
    """
        The web platform : an HTTP / WebSocket API (`app`, see `api.build_app`) for the PWA, speaking the typed protocol
        of `protocol`. What the clients send is handled by its `WebRequests` (`requests`).

        - **Sessions** (`WebSessions`) : a client is authenticated by its token, injected by the reverse proxy once the
          human logged in on the gateway (`web/gateway/`).
        - **Channels** : one DM per account, shared by its devices (refused to an account out of the presence of the
          bot), and the rooms (`WebRooms`) its account is a member of, text only.
        - **Events** go to their audience : the thread to every session of the channel, the media and the notices to
          the session that asked, the `state` of the models to everyone.

        Everything runs on the loop of the bot : the features use the async APIs only, the blocking work goes to
        `Bot._execute`.

        Arguments :
            - host / port   : the uvicorn binding
            - log_level     : the level of the logs of uvicorn (`None` : its default, one line per request)
            - tokens    : the accepted clients (see `WebSessions`), the admin ones are the admins of the platform
            - origin_bound  : the modalities whose exchanges are aborted when their session closes
            - rooms     : its `WebRooms` (`None` : no room), registered as a provider of the bot
            - accounts  : its `WebAccounts` (`None` : the accounts are `tokens`), which then gives the tokens
    """
    name    = 'web'
    inner_conversations = True
    displays    = True

    def __init__(self, * , host = DEFAULT_HOST, port = DEFAULT_PORT, tokens = None, origin_bound = (protocol.VOICE, ),
                 rooms = None, accounts = None, log_level = None):
        super().__init__()
        self.host   = host
        self.port   = port
        self.log_level  = log_level
        self.origin_bound   = tuple(origin_bound)
        self.rooms  = rooms
        self.accounts_registry  = accounts
        if rooms is not None: rooms.platform = self
        if accounts is not None:
            if tokens is not None: raise ValueError('The tokens of a platform with `accounts` are those of its accounts')
            accounts.platform = self
            tokens = accounts.tokens

        self.sessions   = WebSessions(
            tokens,
            is_admin    = lambda user_id: self.bot.is_admin_account(self.name, user_id),
            digest      = token_digest if accounts is not None else None
        )

        self.requests   = WebRequests(self)

        self._app   = None
        self._server    = None

    @property
    def tokens(self):
        """ `{token : {'user_id', 'user', 'is_admin'}}` : the accepted clients """
        return self.sessions.tokens

    @property
    def admin_ids(self):
        return tuple(str(infos['user_id']) for infos in self.tokens.values() if infos.get('is_admin', False))

    @property
    def app(self):
        """ The FastAPI application of the platform (built at first use) """
        if self._app is None: self._app = self._build_app()
        return self._app

    def set_bot(self, bot):
        """ Run for `bot` : its rooms become one of its providers (their hooks), its accounts get their people """
        super().set_bot(bot)
        if self.rooms is not None and self.rooms not in bot.features: bot.register_feature(self.rooms)
        if self.accounts_registry is not None: self.accounts_registry.set_bot(bot)
        return self

    def accounts(self):
        """ `{user_id : name}` of every account of the platform """
        return self.sessions.accounts()

    def is_room(self, channel_id):
        return self.rooms is not None and channel_id in self.rooms

    """ What the platform knows of a message """

    def known_origins(self):
        """ One conversation per account, connected or not, and one per room """
        origins = [self._message(name, user_id) for user_id, name in self.accounts().items()]
        if self.rooms is not None: origins.extend(self.room_origin(room_id) for room_id in self.rooms.rooms)
        return origins

    def room_origin(self, room_id, author = None):
        """ A bare message of the room `room_id`, of `author` (a message, else its first member) """
        room = self.rooms.get(room_id)
        user_id = getattr(author, 'user_id', None) or (room.members[0] if room.members else None)
        user    = getattr(author, 'user', None) or self.accounts().get(user_id, user_id)
        return self._message(user, user_id, room, context = getattr(author, 'context', None))

    def input_refusal(self, origin):
        """ `locked` for an input of a locked room """
        if not self._is_room_message(origin): return None
        return LOCKED if self.rooms.refuses_input(origin.channel_id) else None

    def channel_members(self, origin):
        """ The members of a room (`None` : not a room) """
        if self.rooms is None or origin.is_dm: return None
        return self.rooms.members(origin.channel_id)

    def room_scopes(self, origin):
        """ The scopes of a room (`protocol.room_scopes`), `[]` otherwise """
        return protocol.room_scopes(origin.channel_id) if self._is_room_message(origin) else []

    """ Running """

    async def serve(self):
        """ Serve the application with uvicorn until `aclose` : the signals are the bot's (see `Bot.serve`) """
        import uvicorn

        class _Server(uvicorn.Server):
            @contextlib.contextmanager
            def capture_signals(self):
                yield

        # beyond `ws_max_size`, uvicorn closes the socket : the largest frame of the protocol must go through
        config = uvicorn.Config(
            self.app,
            host    = self.host,
            port    = self.port,
            log_level   = self.log_level,
            ws_max_size = protocol.MAX_FRAME_SIZE
        )
        self._server = _Server(config)
        try:
            with handle_resets() if sys.platform == 'win32' else contextlib.nullcontext():
                await self._server.serve()
        except SystemExit as e:
            # uvicorn exits when it cannot bind its socket
            raise ServerError('The web server could not start on {}:{}'.format(self.host, self.port)) from e
        finally:
            self._server = None

    async def aclose(self):
        if self._server is not None: self._server.should_exit = True

    def is_permanent_failure(self, error):
        return isinstance(error, ServerError)

    def _build_app(self):
        # imported lazily : the platform stays importable without `fastapi`
        from .api import build_app
        return build_app(self)

    """ What the application and the requests ask """

    def open_session(self, token, ws):
        """ A new `WebSession` for `token` (`None` : not accepted), its DM and its channels resolved """
        session = self.sessions.authenticate(token, ws)
        if session is None: return None
        # an account out of the presence of the bot only writes in its rooms
        session.dm = self.bot.refusal(self.to_message(session)) is None
        session.channels = self._channels_of(session)
        return session

    async def hello(self, session):
        """ The `hello` of `session` : the histories of its channels read, then the snapshots built at once """
        origin = self.to_message(session)
        dm     = await self._read_channel(origin) if session.dm else None
        rooms  = await self._read_rooms(lambda: self._channels_of(session) - {session.user_id})
        # its rooms may have changed since the session was opened
        session.channels = self._channels_of(session)

        resources = self.bot.resources
        person    = self.bot.people.person_of(self.name, session.user_id)
        return protocol.hello_message(
            session.id,
            session.user,
            user_id     = session.user_id,
            ids         = list(dict.fromkeys(str(i) for i in (session.user_id, person) if i is not None)),
            is_admin    = session.is_admin,
            state   = self.models_state(),
            profiles    = resources.get_profiles(origin) if resources is not None else {},
            dm      = session.dm,
            rooms   = [self._room_view(room_id, rooms[room_id]) for room_id in session.rooms],
            users   = [{'id' : i, 'name' : name} for i, name in self.accounts().items()] if session.is_admin else None,
            ** (self._snapshot(dm) if dm is not None else {})
        )

    def models_state(self):
        """ The state of the models (the content of a `state` event) """
        if self.bot.resources is None: return {'models' : {}, 'capabilities' : []}
        return self.bot.resources.get_status()

    def find_file(self, user_id, file_id):
        """ An upload of `user_id`, else one a member of one of its rooms sent in that room (never of a DM) """
        documents = self.bot.document_manager
        path = documents.find(user_id, file_id)
        if path is not None or self.rooms is None: return path
        for room_id in self.rooms.rooms_of(user_id):
            for member in self.rooms.members(room_id):
                if member == str(user_id): continue
                path = documents.find(member, file_id, channel_id = room_id)
                if path is not None: return path
        return None

    def channel_id(self, session, channel):
        """ The channel a message of `session` names (`None` : the DM), `None` when it may not : a room its account
            is a member of now """
        if channel is None or channel == session.user_id: return session.user_id
        members = self.rooms.members(channel) if self.is_room(channel) else None
        return channel if members is not None and str(session.user_id) in members else None

    def to_message(self, session, text = '', *, data = None, channel = None, inner = None):
        """ A message of `session` in its DM or in the room `channel` (an `ExchangeError` `unauthorized` when its
            account is not a member of it), in its inner conversation `inner` (`None` : the conversation of the
            channel) """
        channel_id = self.channel_id(session, channel)
        if channel_id is None:
            raise ExchangeError(UNAUTHORIZED, 'Not a room of {} : {!r}'.format(session.user_id, channel))
        room = self.rooms.get(channel_id) if channel_id != session.user_id else None
        return self._message(session.user, session.user_id, room, context = session, text = text, data = data, inner = inner)

    """ Outbound """

    async def render(self, origin, event, payload = None):
        """ Send `event` to its audience, as a typed message (with its `channel` in a room) """
        sessions = self._audience(origin, event.audience)
        if not sessions: return

        message = event.to_dict()
        if origin is not None:
            if not origin.is_dm: message['channel'] = origin.channel_id
            if origin.inner is not None: message['inner'] = origin.inner
        if payload is not None:
            # the raw PCM of a signal (or of already encoded bytes)
            message = {** message, 'dtype' : PCM_DTYPE}
            payload = bytes(payload) if isinstance(payload, (bytes, bytearray)) else array_to_pcm(payload)

        for session in sessions: session.send(message, payload)

    async def send(self, message, text, ** kwargs):
        """ Reply to `message` with a `notice` (e.g. the answer of a command) : its id """
        session = message.context
        msg_id  = session.next_message_id() if isinstance(session, WebSession) else None

        await self.bot.emit(message, Notice(text = text, id = msg_id, ref = message.data.get('ref', None)))
        return msg_id

    async def edit(self, message, response, text, ** kwargs):
        """ Edit `response` (a notice id returned by `send`) """
        await self.bot.emit(message, Notice(text = text, id = response, ref = message.data.get('ref', None)))
        return response

    async def refused(self, message, code):
        """ A refused message (see `Bot.refusal`) : its client is told, by the `ref` of its request """
        session = message.context
        if isinstance(session, WebSession) and not session.closed:
            session.send(protocol.error_message(UNAUTHORIZED, code, message.data.get('ref', None)))

    async def rooms_changed(self):
        """ The rooms changed (created, renamed, deleted, their members, their lock) : each session receives the rooms
            of its user again — with the snapshot of a room new to it —, a room it left no longer sent to it """
        if self.rooms is None or not len(self.sessions): return
        # the rooms new to a session, asked again after each read : anything may change meanwhile
        snapshots = await self._read_rooms(
            lambda: set().union(* (self._channels_of(session) - session.channels for session in self.sessions))
        )
        for session in self.sessions:
            known, session.channels = session.channels, self._channels_of(session)
            session.send(protocol.rooms_message(
                [self._room_view(room_id, None if room_id in known else snapshots[room_id]) for room_id in session.rooms],
                dm = session.dm
            ))

    def _audience(self, origin, audience):
        if audience == ALL:
            return list(self.sessions)
        elif origin is None:
            return []
        elif audience == ORIGIN:
            session = origin.context
            return [session] if isinstance(session, WebSession) and not session.closed else []
        return self.sessions.of_channel(origin.channel_id)

    """ Helpers """

    async def _read_channel(self, origin):
        """ `[(origin, history, view)]` : what the snapshot of the channel of `origin` is built from (`_snapshot`), its
            own conversation (without `view`) then its inner ones (`Bot.inner_conversations`) """
        conversations = [(origin, await self.bot.get_history(origin), None)]
        for view in await self.bot.inner_conversations(origin):
            inner = dataclasses.replace(origin, inner = view['inner'])
            conversations.append((inner, await self.bot.get_history(inner), view))
        return conversations

    async def _read_rooms(self, wanted):
        """ `{room_id : _read_channel}` of the rooms `wanted()`, asked again after each read : once this returns, none
            is missing whatever changed meanwhile """
        read = {}
        while missing := wanted() - read.keys():
            room_id = missing.pop()
            read[room_id] = await self._read_channel(self.room_origin(room_id))
        return read

    def _snapshot(self, conversations):
        """ The snapshot of a channel (`_read_channel`) : its exchanges, and its inner conversations with theirs """
        exchanges = [self.bot.exchanges.snapshot(channel_key(origin), history) for origin, history, _ in conversations]
        return {
            'exchanges' : exchanges[0],
            'inner_conversations'   : [
                {** view, 'exchanges' : inner} for (_, _, view), inner in zip(conversations[1 :], exchanges[1 :])
            ]
        }

    def _room_view(self, room_id, conversations = None):
        """ `{id, name, description, members, locked, unlocking}` of a room, with its snapshot when its `conversations`
            are given (`_read_channel`) """
        room, accounts, state = self.rooms.get(room_id), self.accounts(), self.rooms.state(room_id)
        return {
            'id'    : room.id,
            'name'  : room.name,
            'description'   : room.description,
            'members'   : [{'id' : member, 'name' : accounts.get(member, member)} for member in room.members],
            'locked'    : state != 'unlocked',
            'unlocking' : state == 'unlocking',
            ** (self._snapshot(conversations) if conversations is not None else {})
        }

    def _channels_of(self, session):
        """ The channels `session` receives : its DM, its rooms """
        rooms = self.rooms.rooms_of(session.user_id) if self.rooms is not None else []
        return {session.user_id, * rooms}

    def _is_room_message(self, origin):
        return not origin.is_dm and self.is_room(origin.channel_id)

    def _message(self, user, user_id, room = None, *, context = None, text = '', data = None, inner = None):
        """ A `Message` of `user_id` in its DM, or in `room` (in their inner conversation `inner`). The DM is the channel
            of its account : the conversation, the documents and the files of a user are its own, whatever its device """
        return Message(
            platform    = self.name,
            context = context,
            text    = text or '',
            user    = user,
            user_id = user_id,
            channel = room.name if room is not None else user,
            channel_id  = room.id if room is not None else user_id,
            server  = self.rooms.server if room is not None else None,
            is_dm   = room is None,
            data    = {k : v for k, v in (data or {}).items() if v is not None},
            inner   = inner
        )

    @staticmethod
    def admin_accounts(tokens):
        """ The accounts (`web:{user_id}`) of the admins of `tokens` (see `bots.core.people.People`) """
        return [account_key(WebPlatform.name, infos['user_id']) for infos in tokens.values() if infos.get('is_admin', False)]
