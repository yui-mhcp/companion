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

import asyncio
import logging
import contextlib
import dataclasses

from ..platform import Platform
from ...core.audio import PCM_DTYPE, array_to_pcm, pcm_to_array
from ...core.commands import command_name
from ...core.document_manager import DocumentManager
from ...core.events import ALL, ERROR, LOCKED, ORIGIN, UNAUTHORIZED, UNSUPPORTED_MODALITY, ExchangeStatus, Notice
from ...core.exchange import ExchangeError
from ...core.message import Message, channel_key
from ...core.people import account_key
from . import protocol
from .accounts import MAX_PUSH, SIGNATURE_HEADER, Rejected, token_digest
from .session import WebSession
from .sessions import WebSessions

logger = logging.getLogger(__name__)

DEFAULT_HOST    = '0.0.0.0'
DEFAULT_PORT    = 8000

# The files of the threads are written by the users and served on the origin of the app : a file a browser would render
# actively (an html page) is downloaded, never shown in place, and every file is shown without scripts (`sandbox` : an
# origin of its own, no access to the session of the app). A pdf keeps the viewer of the browser, which the sandbox
# would block : its scripts run in the viewer, never in the origin of the app
INLINE_FILES    = ('jpg', 'jpeg', 'png', 'webp', 'gif', 'pdf', 'txt', 'md')
SANDBOX_POLICY  = "sandbox; default-src 'none'; img-src 'self'; style-src 'unsafe-inline'"
FILE_HEADERS    = {
    'sandboxed' : {'X-Content-Type-Options' : 'nosniff', 'Content-Security-Policy' : SANDBOX_POLICY},
    'viewer'    : {'X-Content-Type-Options' : 'nosniff'}
}

# the control actions served by a regular command (its permissions included)
CONTROL_COMMANDS    = {
    protocol.NEW_SESSION    : 'new',
    protocol.SHUTDOWN   : 'shutdown'
}

class ServerError(RuntimeError):
    """ The HTTP server could not start (e.g. its port is taken) """

class WebPlatform(Platform):
    """
        The web platform : an HTTP / WebSocket API (`app`, served by uvicorn) for the PWA, speaking the typed protocol
        of `protocol` on `WS /events`.

        - **Authentication** : the token of the `X-Token` header of the handshake, injected by the reverse proxy once
          the human logged in on the gateway (`web/gateway.py`) — a first `{token}` message without proxy. The sessions
          and their tokens are kept by `WebSessions`.
        - **Channels** : one DM per account, shared by its devices (refused to an account out of the presence of the
          bot), and the rooms of `rooms` (a `WebRooms`) its account is a member of. Every request is admitted by the
          bot first (`Bot.refusal`).
        - **Inputs** become exchanges (`Bot.open_exchange`). In a room : text only, through the decision of speech,
          refused `locked` while the room is locked (an upload too). A member aborts its own exchanges only (an admin,
          any of them). The exchanges of an `origin_bound` modality are aborted when their session closes.
        - **Requests** (`upload`, `room`, `memory`, `admin`, `inner`) are answered to their session only (`reply` /
          `error`). A `command` message is a command, never a free text (it would escape the lock of a room).
        - **Inner conversations** (`Message.inner`) : an input or an abort naming one is of its exchanges (text only,
          through the decision of speech : the bot answers every input of an inner conversation of a single person), an
          `inner` request is an action on it (`Bot.inner_action`). The `hello` and the snapshot of a room list the
          inner conversations of their channel (`Bot.inner_conversations`), each with the snapshot of its exchanges.
        - **Events** go to their audience : the thread to every session of the channel, the media and the notices to
          the session that asked, the `state` of the models to everyone.
        - **Files** : `GET /files/{sha256}` serves the uploads of the user, and those a member of one of its rooms sent
          in that room : passively (an html page downloaded, every file without scripts, see `FILE_HEADERS`).
        - **Accounts** : with `accounts` (a `WebAccounts`), the accounts are the ones its gateway pushes on
          `/internal/accounts` (a route of the LAN, never routed by the reverse proxy), known by the digests of their
          tokens. An admin asks which people an account may be created for (an `accounts` request).

        Everything runs on the loop of the bot : the features use the async APIs only, the blocking work goes to
        `Bot._execute`.

        Arguments :
            - host / port   : the uvicorn binding
            - tokens    : the accepted clients (see `WebSessions`), the admin ones are the admins of the platform
            - origin_bound  : the modalities whose exchanges are aborted when their session closes
            - rooms     : its `WebRooms` (`None` : no room), registered as a provider of the bot
            - accounts  : its `WebAccounts` (`None` : the accounts are `tokens`), which then gives the tokens
    """
    name    = 'web'
    inner_conversations = True
    displays    = True

    def __init__(self, * , host = DEFAULT_HOST, port = DEFAULT_PORT, tokens = None, origin_bound = (protocol.VOICE, ),
                 rooms = None, accounts = None):
        super().__init__()
        self.host   = host
        self.port   = port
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

        self._app   = None
        self._server    = None
        self._handlers  = {
            protocol.Input  : self._input,
            protocol.Upload : self._upload,
            protocol.Abort  : self._abort,
            protocol.Control    : self._control,
            protocol.Command    : self._command,
            protocol.Admin  : self._admin,
            protocol.Room   : self._room,
            protocol.Memory : self._memory,
            protocol.Inner  : self._inner,
            protocol.Accounts   : self._accounts
        }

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
        return LOCKED if self.rooms.is_locked(origin.channel_id) else None

    def channel_members(self, origin):
        """ The members of a room (`None` : not a room) """
        if self.rooms is None or getattr(origin, 'is_dm', False): return None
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
        config = uvicorn.Config(self.app, host = self.host, port = self.port, ws_max_size = protocol.MAX_FRAME_SIZE)
        self._server = _Server(config)
        try:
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
        # imported lazily : the module stays importable without `fastapi`
        from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
        from fastapi.responses import FileResponse, JSONResponse

        @contextlib.asynccontextmanager
        async def lifespan(app):
            # the results of the model sub-processes are handed back to the loop that serves the app
            self.bot.bind_loop()
            watcher = asyncio.ensure_future(self.sessions.watch())
            try:
                yield
            finally:
                watcher.cancel()
                await self.sessions.close_all()

        app = FastAPI(title = self.bot.name, lifespan = lifespan)

        @app.get('/health')
        async def health():
            """ Whether the bot is up, and the state of its models (polled by the gateway : answering at all tells the
                PWA that the machine booted) """
            return {
                'name'  : self.bot.name,
                'protocol'  : protocol.PROTOCOL_VERSION,
                'sessions'  : len(self.sessions),
                ** self._get_state()
            }

        @app.get('/files/{file_id}')
        async def files(file_id : str, request : Request):
            """ A file of the thread of the authenticated user, by its content id : cached for good """
            infos = self.sessions.account_of(request.headers.get(protocol.TOKEN_HEADER, None))
            if infos is None: raise HTTPException(status_code = 401)

            path = self._find_file(infos['user_id'], file_id)
            if path is None: raise HTTPException(status_code = 404)
            # a document is opened under the name of its file
            info = DocumentManager.upload_info(path) or {}
            return FileResponse(
                path, filename = info.get('name', None), content_disposition_type = file_disposition(path),
                headers = {'Cache-Control' : 'private, max-age=31536000, immutable', ** FILE_HEADERS[file_policy(path)]}
            )

        registry = self.accounts_registry
        if registry is not None and registry.receives:
            @app.get('/internal/accounts')
            async def accounts_state(challenge : str = ''):
                """ The state of the copy of the accounts, for the gateway (see `WebAccounts`) """
                try:
                    body, value = registry.challenge(challenge)
                except Rejected as e:
                    return JSONResponse({'error' : str(e)}, status_code = e.status)
                return Response(body, media_type = 'application/json', headers = {SIGNATURE_HEADER : value})

            @app.put('/internal/accounts')
            async def accounts_push(request : Request):
                """ The accounts pushed by the gateway (see `WebAccounts`) """
                body = b''
                async for chunk in request.stream():
                    body += chunk
                    if len(body) > MAX_PUSH: return JSONResponse({'error' : 'too large'}, status_code = 413)
                try:
                    body, value = await registry.receive(body, request.headers.get(SIGNATURE_HEADER, None))
                except Rejected as e:
                    return JSONResponse({'error' : str(e)}, status_code = e.status)
                return Response(body, media_type = 'application/json', headers = {SIGNATURE_HEADER : value})

        @app.websocket('/events')
        async def events(ws : WebSocket):
            await ws.accept()

            session = None
            try:
                # the proxy authenticates the handshake with a header, a direct client with a first `{token}` message
                token = ws.headers.get(protocol.TOKEN_HEADER, None)
                if not token: token = (await ws.receive_json()).get('token', None)

                session = self._open_session(token, ws)
                if session is None:
                    await ws.send_text(protocol.encode(protocol.error_message(protocol.UNAUTHENTICATED, 'invalid token')))
                    await ws.close()
                    return

                # nothing is awaited between the snapshot and the registration : the `hello` is exactly the state the
                # next events of its channels build on
                hello = await self._hello(session)
                self.sessions.add(session)
                session.start()
                session.send(hello)
                logger.info('Session {} opened for user {}'.format(session.id, session.user))

                while True:
                    frame = await ws.receive()
                    if frame['type'] == 'websocket.disconnect': break

                    data = frame.get('text', None)
                    if data is None: data = frame.get('bytes', None)
                    if data is not None: await self._dispatch(session, data)
            except WebSocketDisconnect:
                pass
            except Exception as e:
                logger.warning('WebSocket error : {}'.format(e))
            finally:
                if session is not None:
                    self.sessions.remove(session)
                    await session.close()
                    logger.info('Session {} closed'.format(session.id))
                    await self._abort_orphans(session)

        return app

    """ Inbound """

    async def _dispatch(self, session, frame):
        """ Handle a raw client frame, in the order of the socket : what changes the exchanges of a channel (an input,
            an abort, an upload) is applied here, the long work is scheduled. A session whose token is no longer
            accepted is closed instead """
        if not self.sessions.is_valid(session):
            await self.sessions.revoke(session)
            return
        try:
            message = protocol.decode(frame)
        except protocol.ProtocolError as e:
            logger.info('Rejected a frame of session {} : {}'.format(session.id, e))
            if e.exchange_id is not None:
                # a refused input is a failed exchange for every device of the channel : its client stops re-sending it
                await self.bot.emit(self._to_message(session), ExchangeStatus(
                    exchange_id = e.exchange_id, status = ERROR, error_code = e.code
                ))
            else:
                session.send(protocol.error_message(e.code, e.detail))
            return

        try:
            await self._handlers[type(message)](session, message)
        except Exception as e:
            # a failing message never closes the socket (and the session)
            logger.error('Failed to handle {} : {}'.format(message, e), exc_info = e)
            session.send(protocol.error_message(protocol.INTERNAL, str(e)))

    async def _answer(self, session, request, fn, *, reply = True):
        """ Run `fn()` for the request `request` of `session` : its result answered to `session` (a `reply` when
            `reply`), its failure an `error` with the `ref` of the request """
        try:
            data = await fn()
        except ExchangeError as e:
            logger.info('{} of session {} refused : {}'.format(type(request).__name__, session.id, e))
            session.send(protocol.error_message(e.code, e.detail, request.ref))
            return
        except Exception as e:
            # the client waits for the answer of its `ref` : a failure is one too
            logger.error('{} of session {} failed'.format(type(request).__name__, session.id), exc_info = e)
            session.send(protocol.error_message(getattr(e, 'code', None) or protocol.INTERNAL, None, request.ref))
            return
        if reply: session.send(protocol.reply_message(request.ref, data))

    async def _input(self, session, message):
        exchange = await self._open_input(session, message)
        if exchange is not None: self.bot.schedule(self.bot.run_exchange(exchange))

    async def _open_input(self, session, message):
        try:
            origin = self._to_message(session, message.text or '', channel = message.channel, inner = message.inner)
            if not origin.is_dm and message.modality in protocol.BINARY_MODALITIES:
                raise ExchangeError(UNSUPPORTED_MODALITY, 'A room takes text only')
            self._check_input(origin)
        except ExchangeError as e:
            # told to the session only : the members of a room never see an input that was not opened
            logger.info('Input of session {} refused : {}'.format(session.id, e))
            status = ExchangeStatus(
                exchange_id = message.exchange_id, status = ERROR, modality = message.modality, error_code = e.code
            ).to_dict()
            if message.channel is not None: status['channel'] = message.channel
            if message.inner is not None: status['inner'] = message.inner
            session.send(status)
            return None

        if message.modality in protocol.BINARY_MODALITIES:
            data = {'audio' : pcm_to_array(message.payload, message.dtype), 'rate' : message.rate}
        else:
            data = {'text' : message.text}

        return await self.bot.open_exchange(
            origin, message.modality,
            exchange_id = message.exchange_id,
            data    = data,
            attachments = message.attachments,
            speech  = not origin.is_dm or origin.inner is not None
        )

    async def _upload(self, session, upload):
        """ Awaited (never scheduled) : the `input` following it may reference it """
        async def store():
            origin = self._admitted(session, data = {'ref' : upload.ref}, channel = upload.channel)
            self._check_input(origin)
            await self.bot.save_upload(origin, upload.id, upload.payload, upload.extension, name = upload.name)
            return {'id' : upload.id}

        await self._answer(session, upload, store)

    async def _abort(self, session, message):
        """ Abort an exchange of a channel of `session` (its running one by default) : in a room, one of its user —
            any of them for an admin """
        channel_id = self._channel_id(session, message.channel)
        if channel_id is None: return
        key = channel_key(Message(context = None, text = '', channel_id = channel_id, inner = message.inner))
        exchange = self.bot.exchanges.get(key, message.exchange_id)
        if exchange is None: return
        if channel_id != session.user_id and str(exchange.user_id) != str(session.user_id) and not session.is_admin:
            logger.info('Session {} may not abort the exchange {} of {}'.format(session.id, exchange.id, exchange.user_id))
            session.send(protocol.error_message(UNAUTHORIZED, 'Not your exchange'))
            return
        await self.bot.exchanges.abort(key, exchange.id)

    async def _control(self, session, control):
        async def run():
            origin = self._admitted(session, data = {'ref' : control.ref}, channel = control.channel)
            if control.action in CONTROL_COMMANDS:
                command = CONTROL_COMMANDS[control.action]
                if command not in self.bot.commands:
                    raise ExchangeError(protocol.UNSUPPORTED, 'No `{}` command'.format(command))
                # refused with a code (never the text of a notice) : the client reacts to it. A new session of a room
                # is an admin's
                if not self.bot.may_run(origin, self.bot.commands[command]) or (
                    not origin.is_dm and not self.bot.is_admin(origin)
                ):
                    raise ExchangeError(UNAUTHORIZED, 'Not allowed to `{}`'.format(command))
                return await self.bot.execute_command(origin, command)

            resources = self.bot.resources
            if resources is None: raise ExchangeError(protocol.UNSUPPORTED, 'No resource manager')
            if control.action == protocol.LOAD:
                await resources.ensure(control.profile, origin)
            else:
                await resources.release(control.profile, origin)

        # its effect shows in the events (the state of the models, a notice) : only a failure is answered
        self.bot.schedule(self._answer(session, control, run, reply = False))

    async def _command(self, session, message):
        try:
            if command_name(message.text) is None:
                raise ExchangeError(protocol.INVALID_MESSAGE, 'A `command` is a command (`/name ...`)')
            origin = self._to_message(session, message.text, data = {'ref' : message.ref}, channel = message.channel)
        except ExchangeError as e:
            session.send(protocol.error_message(e.code, e.detail, message.ref))
            return
        self.bot.schedule(self.bot.handle_message(origin))

    async def _admin(self, session, admin):
        """ An action of the administration of the memory (`Bot.memory_admin`) """
        def run():
            origin = self._to_message(session, data = {'ref' : admin.ref})
            return self.bot.memory_admin(
                origin, admin.action, conv = admin.conv, key = admin.key, reason = admin.reason, limit = admin.limit,
                layer = admin.layer, card = admin.card, line = admin.line
            )

        self.bot.schedule(self._answer(session, admin, run))

    async def _accounts(self, session, message):
        """ The accounts of the admins : `persons`, the people an account of the app may be created for """
        async def run():
            origin = self._to_message(session, data = {'ref' : message.ref})
            if self.accounts_registry is None: raise ExchangeError(protocol.UNSUPPORTED, 'No accounts on this platform')
            if not self.bot.is_admin(origin):
                raise ExchangeError(UNAUTHORIZED, 'The accounts are reserved to the admins')
            return {'persons' : self.accounts_registry.persons()}

        self.bot.schedule(self._answer(session, message, run))

    async def _memory(self, session, message):
        """ The memory of a room of `session` (`Bot.room_memory`) """
        def run():
            return self.bot.room_memory(self._to_message(session, data = {'ref' : message.ref}, channel = message.channel))

        self.bot.schedule(self._answer(session, message, run))

    async def _inner(self, session, message):
        """ An action on an inner conversation of a channel of `session` (`Bot.inner_action`) : answered `{inner, status}` """
        def run():
            origin = self._to_message(session, data = {'ref' : message.ref}, channel = message.channel, inner = message.inner)
            return self.bot.inner_action(
                origin, message.action, reason = message.reason, edits = message.edits, reviewed = message.reviewed
            )

        self.bot.schedule(self._answer(session, message, run))

    async def _room(self, session, message):
        """ An action of the administration of the rooms (the admins) : answered `{room}` """
        async def run():
            origin = self._to_message(session, data = {'ref' : message.ref})
            if self.rooms is None: raise ExchangeError(protocol.UNSUPPORTED, 'No room on this platform')
            if not self.bot.is_admin(origin):
                raise ExchangeError(UNAUTHORIZED, 'The administration of the rooms is reserved to the admins')

            action = message.action
            if action == protocol.CREATE:
                room = await self.rooms.create(session.user_id, message.name, message.members or (), message.description)
            elif action == protocol.UPDATE:
                room = await self.rooms.update(message.room, name = message.name, description = message.description)
            elif action == protocol.INVITE:
                room = await self.rooms.invite(message.room, message.members)
            elif action == protocol.REMOVE:
                room = await self.rooms.remove(message.room, message.members)
            elif action == protocol.UNLOCK:
                room = await self.rooms.unlock(message.room, origin)
            elif action == protocol.LOCK:
                room = await self.rooms.lock(message.room, origin)
            else:
                room = await self.rooms.delete(message.room, origin)
            return {'room' : room.id}

        self.bot.schedule(self._answer(session, message, run))

    async def _abort_orphans(self, session):
        """ Abort the exchanges of `session` whose output nobody else receives """
        if not self.origin_bound: return
        await self.bot.exchanges.abort_all(
            self.origin_bound, where = lambda exchange: exchange.origin.context is session
        )

    """ Outbound """

    async def render(self, origin, event, payload = None):
        """ Send `event` to its audience, as a typed message (with its `channel` in a room) """
        sessions = self._audience(origin, event.audience)
        if not sessions: return

        message = event.to_dict()
        if origin is not None and not getattr(origin, 'is_dm', True): message['channel'] = origin.channel_id
        if getattr(origin, 'inner', None) is not None: message['inner'] = origin.inner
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
        sessions = list(self.sessions)
        added = {session.id : set(self._channels_of(session)) - session.channels for session in sessions}

        histories, inner = {}, {}
        for room_id in set().union(* added.values()):
            histories[room_id] = await self.bot.get_history(self.room_origin(room_id))
            inner[room_id] = await self._inner_histories(self.room_origin(room_id))

        for session in sessions:
            if session.closed: continue
            session.channels = self._channels_of(session)
            session.send(protocol.rooms_message(
                [
                    self._room_view(room_id, histories, inner) if room_id in added[session.id] else self._room_view(room_id)
                    for room_id in session.rooms
                ],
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

    def _open_session(self, token, ws):
        """ A new `WebSession` for `token` (`None` : not accepted), its DM and its channels resolved """
        session = self.sessions.authenticate(token, ws)
        if session is None: return None
        # an account out of the presence of the bot only writes in its rooms
        session.dm = self.bot.refusal(self._to_message(session)) is None
        session.channels = self._channels_of(session)
        return session

    def _get_state(self):
        if self.bot.resources is None: return {'models' : {}, 'capabilities' : []}
        return self.bot.resources.get_status()

    async def _hello(self, session):
        """ The `hello` of `session` : the histories of its channels read, then the snapshots built at once """
        origin = self._to_message(session)
        history = await self.bot.get_history(origin) if session.dm else []
        inner   = await self._inner_histories(origin) if session.dm else None
        histories = {room_id : await self.bot.get_history(self.room_origin(room_id)) for room_id in session.rooms}
        inners    = {room_id : await self._inner_histories(self.room_origin(room_id)) for room_id in session.rooms}

        resources = self.bot.resources
        person    = self.bot.people.person_of(self.name, session.user_id)
        return protocol.hello_message(
            session.id,
            session.user,
            user_id     = session.user_id,
            ids         = list(dict.fromkeys(str(i) for i in (session.user_id, person) if i is not None)),
            is_admin    = session.is_admin,
            state   = self._get_state(),
            profiles    = resources.get_profiles(origin) if resources is not None else {},
            exchanges   = self.bot.exchanges.snapshot(session.user_id, history) if session.dm else [],
            dm      = session.dm,
            rooms   = [self._room_view(room_id, histories, inners) for room_id in session.rooms],
            users   = [{'id' : i, 'name' : name} for i, name in self.accounts().items()] if session.is_admin else None,
            inner_conversations = self._inner_views(inner) if inner is not None else []
        )

    async def _inner_histories(self, origin):
        """ `(origin, [(view, history)])` : the inner conversations of the channel of `origin` (`Bot.inner_conversations`)
            and their histories, read before their snapshots are built (`_inner_views`) """
        views = await self.bot.inner_conversations(origin)
        return origin, [
            (view, await self.bot.get_history(dataclasses.replace(origin, inner = view['inner']))) for view in views
        ]

    def _inner_views(self, histories):
        """ The inner conversations of `_inner_histories`, each with the snapshot of its exchanges """
        origin, views = histories
        return [
            {** view, 'exchanges' : self.bot.exchanges.snapshot(
                channel_key(dataclasses.replace(origin, inner = view['inner'])), history
            )} for view, history in views
        ]

    def _room_view(self, room_id, histories = None, inner = None):
        """ `{id, name, description, members, locked, unlocking}` of a room, with the snapshot of its exchanges when
            its history is in `histories`, and its inner conversations when they are in `inner` """
        room, accounts = self.rooms.get(room_id), self.accounts()
        state = self.rooms.state(room_id)
        view  = {
            'id'    : room.id,
            'name'  : room.name,
            'description'   : room.description,
            'members'   : [{'id' : member, 'name' : accounts.get(member, member)} for member in room.members],
            'locked'    : state != 'unlocked',
            'unlocking' : state == 'unlocking'
        }
        if histories is not None and room_id in histories:
            view['exchanges'] = self.bot.exchanges.snapshot(room_id, histories[room_id])
        if inner is not None and room_id in inner:
            view['inner_conversations'] = self._inner_views(inner[room_id])
        return view

    def _channels_of(self, session):
        """ The channels `session` receives : its DM, its rooms """
        rooms = self.rooms.rooms_of(session.user_id) if self.rooms is not None else []
        return {session.user_id, * rooms}

    def _channel_id(self, session, channel):
        """ The channel a message of `session` names (`None` : the DM), `None` when it may not : a room its account
            is a member of now """
        if channel is None or channel == session.user_id: return session.user_id
        members = self.rooms.members(channel) if self.is_room(channel) else None
        return channel if members is not None and str(session.user_id) in members else None

    def _is_room_message(self, origin):
        return not getattr(origin, 'is_dm', True) and self.is_room(getattr(origin, 'channel_id', None))

    def _find_file(self, user_id, file_id):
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

    def _check_input(self, origin):
        """ An `ExchangeError` when the input `origin` is refused by its channel (a locked room) """
        code = self.input_refusal(origin)
        if code is not None: raise ExchangeError(code, 'The room {} is {}'.format(origin.channel_id, code))

    def _admitted(self, session, data = None, channel = None):
        """ A bare message of `session` in `channel`, admitted by the bot (`Bot.refusal`, else an `ExchangeError`
            `unauthorized`) """
        origin = self._to_message(session, data = data, channel = channel)
        code = self.bot.refusal(origin)
        if code is not None: raise ExchangeError(UNAUTHORIZED, 'Refused ({})'.format(code))
        return origin

    def _to_message(self, session, text = '', *, data = None, channel = None, inner = None):
        """ A message of `session` in its DM or in the room `channel` (an `ExchangeError` `unauthorized` when its
            account is not a member of it), in its inner conversation `inner` (`None` : the conversation of the
            channel) """
        channel_id = self._channel_id(session, channel)
        if channel_id is None:
            raise ExchangeError(UNAUTHORIZED, 'Not a room of {} : {!r}'.format(session.user_id, channel))
        room = self.rooms.get(channel_id) if channel_id != session.user_id else None
        return self._message(session.user, session.user_id, room, context = session, text = text, data = data, inner = inner)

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

def file_extension(path):
    return path.rpartition('.')[2].lower() if '.' in path.rpartition('/')[2] else ''

def file_disposition(path):
    """ `inline` for a file the browser shows passively (an image, a pdf, a text), else `attachment` (downloaded) """
    return 'inline' if file_extension(path) in INLINE_FILES else 'attachment'

def file_policy(path):
    """ The headers of a served file (`FILE_HEADERS`) : the viewer of the browser for a pdf, sandboxed otherwise """
    return 'viewer' if file_extension(path) == 'pdf' else 'sandboxed'
