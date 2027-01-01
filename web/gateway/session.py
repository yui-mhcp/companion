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

""" The routes of the session : the login, the logout, the check of the reverse proxy, the elevation of an admin. """

import time
import logging

from ..auth import TOKEN_HEADER, verify_login, verify_password
from .pages import login_content
from .state import ELEVATION_TTL, Refused, client_of, json_body

logger = logging.getLogger(__name__)

def add_session_routes(app, state, page):
    """ `state` : the `GatewayState`, `page` : see `auth_page` """
    from fastapi import Form, Request, Response
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

    attempts, throttle = state.attempts, state.throttle
    content = login_content(state.locale)

    def form(error = None, status = 200):
        return HTMLResponse(page('login.subtitle', content, error), status_code = status)

    def is_limited(client, username):
        return attempts.is_limited(client) or throttle.wait(username) > 0

    def failed(client, username):
        attempts.failed(client)
        throttle.failed(username)

    @app.get('/login', response_class = HTMLResponse)
    async def login_form(request : Request):
        return RedirectResponse('/', status_code = 303) if state.session_user(request) is not None else form()

    @app.post('/login')
    async def login(request : Request, username : str = Form(...), password : str = Form(...)):
        client = client_of(request)
        if is_limited(client, username):
            logger.warning('Too many login attempts from {} (account `{}`)'.format(client, username))
            return form('login.too_many_attempts', 429)

        infos = await state.hash(verify_login, state.get_users(), username, password)
        if infos is None:
            failed(client, username)
            logger.info('Failed login for `{}` from {}'.format(username, client))
            return form('login.invalid', 401)

        throttle.succeeded(username)
        logger.info('User `{}` logged in from {}'.format(username, client))
        response = RedirectResponse('/', status_code = 303)
        state.open_session(response, username, infos)
        return response

    @app.post('/logout')
    async def logout():
        response = RedirectResponse('/login', status_code = 303)
        state.close_session(response)
        return response

    @app.get('/auth/verify')
    async def verify(request : Request):
        """ The `forward_auth` target of the reverse proxy : 204 with the `X-Token` header to copy onto the request
            forwarded to the bot, or 401 """
        username = state.session_user(request)
        if username is None: raise Refused('unauthenticated', 401)
        return Response(status_code = 204, headers = {TOKEN_HEADER : state.account(username)['token']})

    @app.post('/admin/elevate')
    async def elevate(request : Request):
        """ A proof of the password of the admin : the actions on the accounts are open for `ELEVATION_TTL` seconds """
        client, username = client_of(request), state.admin(request)
        password = (await json_body(request)).get('password', None)
        if is_limited(client, username): raise Refused('too_many_attempts', 429)

        infos = state.account(username)
        if not isinstance(password, str) or not await state.hash(verify_password, infos.get('password', ''), password):
            failed(client, username)
            logger.warning('Failed elevation of `{}` from {}'.format(username, client))
            raise Refused('wrong_password', 403)

        throttle.succeeded(username)
        logger.info('Elevation of `{}` from {}'.format(username, client))
        response = JSONResponse({'until' : int(time.time()) + ELEVATION_TTL})
        state.elevate(response, username, infos)
        return response
