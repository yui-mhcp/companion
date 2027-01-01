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
    The PWA served by the bot itself, for a single user on a single machine : no gateway, no reverse proxy, no login
    (see `companion.py`). The bot must listen on `HOST` only.

    `mount_local` adds to the application of the bot what the gateway gives otherwise :
        - the PWA (`create_router`), told that it is a local one : it hides what only a gateway or a shared machine offers ;
        - ``GET /status`` : the bot answers, so its machine is `ready` ;
        - the token of the user, added to its requests by the server (`LocalGuard`) : it never reaches the browser.

    Security : without login, whoever reaches the bot is its user. The loopback keeps the other machines out, the guard
    keeps out the pages of the other sites opened in the same browser, which reach the loopback as well :
        - a `Host` other than this machine is refused (a domain name pointing to the loopback) ;
        - so is a request sent by a page of another origin (`Origin`, `Sec-Fetch-Site`), except the opening of a page (a
          link), whose content that site cannot read ;
        - a WebSocket must tell its `Origin` : the browsers do not restrict it otherwise.

    The other programs of the machine are trusted. Standard library + `fastapi` only, like the whole `web` package.
"""

from . import create_router
from .auth import TOKEN_HEADER
from .security import security_headers

# the only address a bot without login listens on
HOST    = '127.0.0.1'
# the names of this machine in a browser
LOCAL_NAMES = ('localhost', '127.0.0.1')

FORBIDDEN   = b'{"error": "forbidden_origin"}'

class LocalGuard:
    """
        The ASGI middleware of a local bot : it refuses the requests of the other sites, adds the token of the user to
        the others, and the security headers to every answer

        Arguments :
            - app   : the ASGI application
            - token : the token of the only user, which replaces any token sent by the client
            - port  : the port of the bot
    """
    def __init__(self, app, *, token, port):
        self.app    = app
        self.header = (TOKEN_HEADER.lower().encode(), token.encode())
        self.hosts  = {'{}:{}'.format(name, port) for name in LOCAL_NAMES}
        # a browser omits the default port
        if int(port) == 80: self.hosts.update(LOCAL_NAMES)

    async def __call__(self, scope, receive, send):
        if scope['type'] not in ('http', 'websocket'): return await self.app(scope, receive, send)

        headers = {key.lower() : value.decode('latin-1') for key, value in scope['headers']}
        if not self.is_allowed(scope, headers): return await self.refuse(scope, receive, send)

        added = [(key.lower().encode(), value.encode()) for key, value in security_headers(headers[b'host']).items()]
        async def secured(message):
            if message['type'] == 'http.response.start':
                # the policy of a route (e.g. the sandbox of a file) is stricter : kept
                present = {key.lower() for key, _ in message.get('headers', ())}
                message = {** message, 'headers' : [
                    * message.get('headers', ()), * (header for header in added if header[0] not in present)
                ]}
            await send(message)

        kept = [(key, value) for key, value in scope['headers'] if key.lower() != self.header[0]]
        await self.app({** scope, 'headers' : [* kept, self.header]}, receive, secured)

    def is_allowed(self, scope, headers):
        """ Whether a request comes from a page of this bot, or from no page at all (the address bar, a program) """
        host, origin = headers.get(b'host', None), headers.get(b'origin', None)
        if host not in self.hosts: return False
        if origin is not None and origin != 'http://' + host: return False
        if scope['type'] == 'websocket': return origin is not None
        if headers.get(b'sec-fetch-site', 'none') in ('none', 'same-origin'): return True
        return (
            scope['method'] == 'GET'
            and headers.get(b'sec-fetch-mode', None) == 'navigate'
            and headers.get(b'sec-fetch-dest', None) == 'document'
        )

    async def refuse(self, scope, receive, send):
        if scope['type'] == 'websocket':
            await receive()
            # closed before its opening : the client gets a 403
            return await send({'type' : 'websocket.close', 'code' : 1008})
        await send({
            'type' : 'http.response.start', 'status' : 403, 'headers' : [(b'content-type', b'application/json')]
        })
        await send({'type' : 'http.response.body', 'body' : FORBIDDEN})

def mount_local(app, *, token, port, ** kwargs):
    """
        Serve the PWA from `app`, the application of a bot listening on `HOST` (see the module docstring)

        Arguments :
            - app   : the `FastAPI` application of the bot, not started yet
            - token : the token its only user is known by
            - port  : the port of the bot
            - kwargs    : the deployment of the PWA (`create_router` : `name`, `icon`, `accent`, `theme`, `lang`, `avatar`)
    """
    app.include_router(create_router(local = True, ** kwargs))

    @app.get('/status')
    async def status():
        return {'state' : 'ready', 'can_wake' : False, 'is_admin' : False}

    app.add_middleware(LocalGuard, token = token, port = port)
    return app
