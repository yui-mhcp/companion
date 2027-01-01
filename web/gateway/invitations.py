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

""" The routes of an invitation : its page, whose it is, the password its person chooses. """

import hmac
import time
import logging

from ..auth import hash_password, invite_digest, password_problem
from .pages import invite_content
from .state import Refused, client_of, json_body

logger = logging.getLogger(__name__)

MAX_CODE_LENGTH = 128

def add_invitation_routes(app, state, page):
    """ `state` : the `GatewayState`, `page` : see `auth_page` """
    from fastapi import Request
    from fastapi.responses import HTMLResponse, JSONResponse

    content = invite_content(state.locale)

    def invited(request, code):
        """ `(username, infos)` of the invitation `code` of a client, else a `Refused` (counted as a failure) """
        client = client_of(request)
        if state.attempts.is_limited(client): raise Refused('too_many_attempts', 429)
        username = find_invite(state.get_users(), code)
        infos    = state.account(username)
        if username is not None and not is_expired(infos): return username, infos

        state.attempts.failed(client)
        logger.info('Refused an invitation from {} ({})'.format(client, 'expired' if username else 'unknown'))
        raise Refused('expired_invite', 410) if username else Refused('invalid_invite', 404)

    @app.get('/invite', response_class = HTMLResponse)
    async def invite_form():
        """ The page of an invitation : its code is in the fragment of the link, read by the page (`invite.js`) """
        return HTMLResponse(page('invite.subtitle', content))

    @app.post('/invite/check')
    async def invite_check(request : Request):
        """ Whose invitation a code is : `{username, name}` """
        username, infos = invited(request, (await json_body(request)).get('code', None))
        return {'username' : username, 'name' : infos.get('name', username)}

    @app.post('/invite')
    async def invite_accept(request : Request):
        """ Choose the password of an invitation : the account is activated, its person logged in """
        if state.store is None: raise Refused('unavailable', 503)
        data = await json_body(request)
        code, password = data.get('code', None), data.get('password', None)
        username, infos = invited(request, code)
        problem = password_problem(password, username, infos.get('name', None))
        if problem: raise Refused('weak_password', 400, problem)

        stored = await state.hash(hash_password, password)
        client = client_of(request)

        def accept(users, retired):
            # read again under the lock : the invitation may have been used or replaced meanwhile
            infos = users.get(username, None)
            if find_invite(users, code) != username or is_expired(infos): raise Refused('invalid_invite', 404)
            infos.pop('invite')
            infos['password']   = stored
            infos['activated']  = {'at' : int(time.time()), 'ip' : client}
            return infos

        infos = await state.update(accept)
        logger.info('Invitation of `{}` accepted from {}'.format(username, client))
        response = JSONResponse({'ok' : True})
        state.open_session(response, username, infos)
        return response

def find_invite(users, code):
    """ The username of the invitation `code` (expired or not), `None` when it is no invitation """
    if not isinstance(code, str) or not 0 < len(code) <= MAX_CODE_LENGTH: return None
    digest, found = invite_digest(code), None
    for username, infos in users.items():
        # every pending invitation is compared, in constant time
        invite = infos.get('invite', None)
        if invite and hmac.compare_digest(str(invite.get('hash', '')), digest): found = username
    return found

def is_expired(infos):
    return infos['invite']['expires'] <= time.time()
