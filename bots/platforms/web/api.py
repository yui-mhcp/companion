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
    The HTTP / WebSocket application of a `WebPlatform` (`build_app`) : its routes only, what they do is in the platform,
    its `WebRequests` and its `WebAccounts`. The only module of the package needing `fastapi`.
"""

import os
import asyncio
import logging
import contextlib

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from ...core.document_manager import DocumentManager
from . import protocol
from .accounts import MAX_PUSH, SIGNATURE_HEADER, Rejected

logger = logging.getLogger(__name__)

# The files of the threads are written by the users and served on the origin of the app : a file a browser would render
# actively (an html page) is downloaded, never shown in place, and every file is shown without scripts (`sandbox` : an
# origin of its own, no access to the session of the app). A pdf keeps the viewer of the browser, which the sandbox
# would block : its scripts run in the viewer, never in the origin of the app
INLINE_FILES    = ('jpg', 'jpeg', 'png', 'webp', 'gif', 'pdf', 'txt', 'md')
VIEWER_HEADERS  = {
    'Cache-Control' : 'private, max-age=31536000, immutable',
    'X-Content-Type-Options'    : 'nosniff'
}
SANDBOX_HEADERS = {
    ** VIEWER_HEADERS,
    'Content-Security-Policy'   : "sandbox; default-src 'none'; img-src 'self'; style-src 'unsafe-inline'"
}

def build_app(platform):
    """
        The FastAPI application of `platform` :
            - `GET /health`     : whether the bot is up, and the state of its models
            - `GET /files/{id}` : the files of the threads, for an authenticated client
            - `WS /events`      : the sessions, speaking the typed protocol of `protocol`
            - `/internal/accounts`  : the reception of the accounts, when the platform has a `WebAccounts` receiving them
              (a route of the LAN, never routed by the reverse proxy)
    """
    @contextlib.asynccontextmanager
    async def lifespan(app):
        # the results of the model sub-processes are handed back to the loop that serves the app
        platform.bot.bind_loop()
        watcher = asyncio.ensure_future(platform.sessions.watch())
        try:
            yield
        finally:
            watcher.cancel()
            await platform.sessions.close_all()

    app = FastAPI(title = platform.bot.name, lifespan = lifespan)

    @app.get('/health')
    async def health():
        """ Polled by the gateway : answering at all tells the PWA that the machine booted """
        return {
            'name'  : platform.bot.name,
            'protocol'  : protocol.PROTOCOL_VERSION,
            'sessions'  : len(platform.sessions),
            ** platform.models_state()
        }

    @app.get('/files/{file_id}')
    async def files(file_id : str, request : Request):
        """ A file of the threads of the authenticated user, by its content id : cached for good """
        infos = platform.sessions.account_of(request.headers.get(protocol.TOKEN_HEADER, None))
        if infos is None: raise HTTPException(status_code = 401)

        path = platform.find_file(infos['user_id'], file_id)
        if path is None: raise HTTPException(status_code = 404)
        return _file_response(path)

    @app.websocket('/events')
    async def events(ws : WebSocket):
        await ws.accept()

        session = None
        try:
            # the proxy authenticates the handshake with a header, a direct client with a first `{token}` message
            token = ws.headers.get(protocol.TOKEN_HEADER, None)
            if not token: token = (await ws.receive_json()).get('token', None)

            session = platform.open_session(token, ws)
            if session is None:
                await ws.send_text(protocol.encode(protocol.error_message(protocol.UNAUTHENTICATED, 'invalid token')))
                await ws.close()
                return

            # nothing is awaited between the snapshot and the registration : the `hello` is exactly the state the
            # next events of its channels build on
            hello = await platform.hello(session)
            platform.sessions.add(session)
            session.start()
            session.send(hello)
            logger.info('Session {} opened for user {}'.format(session.id, session.user))

            while True:
                frame = await ws.receive()
                if frame['type'] == 'websocket.disconnect': break

                data = frame.get('text', None)
                if data is None: data = frame.get('bytes', None)
                if data is not None: await platform.requests.handle(session, data)
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.warning('WebSocket error : {}'.format(e))
        finally:
            if session is not None:
                platform.sessions.remove(session)
                await session.close()
                logger.info('Session {} closed'.format(session.id))
                await platform.requests.abort_orphans(session)

    accounts = platform.accounts_registry
    if accounts is not None and accounts.receives: _add_accounts_routes(app, accounts)
    return app

def _add_accounts_routes(app, accounts):
    """ The reception of the accounts pushed by the gateway (see `WebAccounts`) """
    def signed(answer):
        body, signature = answer
        return Response(body, media_type = 'application/json', headers = {SIGNATURE_HEADER : signature})

    @app.exception_handler(Rejected)
    async def rejected(request : Request, error : Rejected):
        return JSONResponse({'error' : str(error)}, status_code = error.status)

    @app.get('/internal/accounts')
    async def accounts_state(challenge : str = ''):
        return signed(accounts.challenge(challenge))

    @app.put('/internal/accounts')
    async def accounts_push(request : Request):
        body = b''
        async for chunk in request.stream():
            body += chunk
            # refused before it is read whole
            if len(body) > MAX_PUSH: raise Rejected(413, 'The push is too large')
        return signed(await accounts.receive(body, request.headers.get(SIGNATURE_HEADER, None)))

def _file_response(path):
    """ The file `path`, opened under the name of its upload : shown passively, or downloaded (see `INLINE_FILES`) """
    info = DocumentManager.upload_info(path) or {}
    extension = os.path.splitext(path)[1].lstrip('.').lower()
    return FileResponse(
        path,
        filename    = info.get('name', None),
        content_disposition_type    = 'inline' if extension in INLINE_FILES else 'attachment',
        headers = VIEWER_HEADERS if extension == 'pdf' else SANDBOX_HEADERS
    )
