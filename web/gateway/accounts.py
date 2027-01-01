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

""" The routes of the accounts, for the admins of the gateway : list them, invite a guest, renew its invitation, delete it. """

import time
import logging

from ..auth import generate_token
from ..i18n import Problem
from ..users import INVITE_TTL, MAX_ACCOUNTS, MAX_INVITES, account_problem, clean_name, new_account, new_invite, retire
from .state import Refused, json_body

logger = logging.getLogger(__name__)

def add_account_routes(app, state, name):
    """ `state` : the `GatewayState`, `name` : the assistant (no account takes its name) """
    from fastapi import Request

    @app.get('/accounts')
    async def accounts(request : Request):
        """ The accounts, as their admins see them (never a password, a token nor an invitation code) """
        admin = state.admin(request)
        refusals, names, now = state.sync.state.get('refused', {}), set(state.sync.state.get('names', ())), time.time()
        listed = []
        for username, infos in state.get_users().items():
            invite = infos.get('invite', None)
            status = 'invited' if invite and invite['expires'] > now else 'expired' if invite else (
                'active' if infos.get('password', None) else 'inactive'
            )
            listed.append({
                'username'  : username,
                'user_id'   : infos['user_id'],
                'name'      : infos.get('name', username),
                'is_admin'  : bool(infos.get('is_admin', False)),
                'me'        : username == admin,
                'status'    : status,
                'expires'   : invite['expires'] if invite else None,
                'activated' : infos.get('activated', None),
                'created'   : infos.get('created', None),
                'person'    : infos.get('person', None),
                'refused'   : refusals.get(str(infos['user_id']), None),
                'name_skipped'  : str(infos['user_id']) in names
            })
        listed.sort(key = lambda account: (not account['is_admin'], account['name'].lower()))
        return {
            'accounts'  : listed,
            'sync'      : {'state' : state.sync.state['state'], 'at' : state.sync.state.get('at', None)},
            'elevated'  : state.cookie_user(request, state.elevation_cookie) == admin,
            'limits'    : {'accounts' : MAX_ACCOUNTS, 'invites' : MAX_INVITES, 'invite_ttl' : INVITE_TTL}
        }

    @app.post('/accounts')
    async def create_account(request : Request):
        """ A new guest account `{user_id, name, person?}` and its invitation : `{username, code, expires}` """
        admin = state.admin(request, elevated = True)
        data  = await json_body(request)
        user_id, person = data.get('user_id', None), data.get('person', None) or None
        display = clean_name(data.get('name', None)) or data.get('name', None)

        def create(users, retired):
            problem = account_problem(user_id, display, users, retired, person = person, reserved = (name, ))
            if problem: raise Refused('invalid_account', 400, problem)
            # a person already reached by an account of the app is never given another one (the bot checks it too)
            if person and any(str(infos['user_id']) == person for infos in users.values()):
                raise Refused('invalid_account', 400, Problem('problems.person_has_account'))
            now = time.time()
            if len(users) >= MAX_ACCOUNTS:
                raise Refused('too_many_accounts', 409, Problem('problems.too_many_accounts', max = MAX_ACCOUNTS))
            if sum(1 for infos in users.values() if (infos.get('invite') or {}).get('expires', 0) > now) >= MAX_INVITES:
                raise Refused('too_many_invites', 409, Problem('problems.too_many_invites', max = MAX_INVITES))
            users[user_id] = new_account(user_id, display, token = generate_token(), by = admin, person = person)
            return invitation(user_id, users[user_id], admin)

        result = await state.change(create)
        logger.info('Account `{}` created by `{}`{}'.format(user_id, admin, ' for the person `{}`'.format(person) if person else ''))
        return result

    @app.post('/accounts/{username}/invite')
    async def renew_account(username : str, request : Request):
        """ A new invitation for a guest : its password, its sessions and its token are revoked at once """
        admin = state.admin(request, elevated = True)

        def renew(users, retired):
            infos = guest_of(users, username, admin)
            for key in ('password', 'activated'): infos.pop(key, None)
            infos['token'] = generate_token()
            return invitation(username, infos, admin)

        result = await state.change(renew)
        logger.info('New invitation of `{}` by `{}` (its access revoked)'.format(username, admin))
        return result

    @app.delete('/accounts/{username}')
    async def delete_account(username : str, request : Request):
        """ Delete a guest account : its id is retired (never given to another account) """
        admin = state.admin(request, elevated = True)

        def delete(users, retired):
            guest_of(users, username, admin)
            retire(users, username, retired)

        await state.change(delete)
        logger.info('Account `{}` deleted by `{}`'.format(username, admin))
        return {'username' : username}

def guest_of(users, username, admin):
    """ The infos of the guest account `username` : never an admin, never the account of the admin itself """
    infos = users.get(username, None)
    if infos is None: raise Refused('unknown_account', 404)
    if infos.get('is_admin', False) or username == admin:
        raise Refused('forbidden', 403, Problem('problems.guests_only'))
    return infos

def invitation(username, infos, admin):
    """ A new invitation of the account `username`, as its admin gets it : its code is shown once """
    code = new_invite(infos, admin)
    return {'username' : username, 'code' : code, 'expires' : infos['invite']['expires']}
