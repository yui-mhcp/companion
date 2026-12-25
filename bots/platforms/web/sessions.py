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
    `WebSessions` : the open sessions of a `WebPlatform`, authenticated by their token. A session lives as long as its
    token is accepted for the same account with the same rights : checked at each of its frames (`is_valid`) and every
    `TOKENS_CHECK` seconds (`watch`), else closed with `REVOKED_CLOSE_CODE` (its client goes back to the login).
"""

import uuid
import asyncio
import logging

from .session import WebSession

logger = logging.getLogger(__name__)

TOKENS_CHECK    = 30.
REVOKED_CLOSE_CODE  = 4401

class WebSessions:
    """
        Arguments :
            - tokens    : `{token : {'user_id', 'user', 'is_admin'}}`, the accepted clients, or a callable returning
                          them, asked at each use (e.g. `web.users.UsersFile.tokens`, read again when its file changes)
            - is_admin  : `is_admin(user_id)`, whether an account is an admin one now
            - digest    : `digest(token)`, the key of a token in `tokens` (e.g. `accounts.token_digest` : the bot knows
                          the digests of the tokens only), `None` : the token itself
    """
    def __init__(self, tokens = None, *, is_admin = None, digest = None):
        self._tokens    = tokens if callable(tokens) else dict(tokens or {})
        self._is_admin  = is_admin or (lambda user_id: False)
        self._digest    = digest
        self._sessions  = {}

    @property
    def tokens(self):
        return (self._tokens() or {}) if callable(self._tokens) else self._tokens

    def __len__(self):
        return len(self._sessions)

    def __iter__(self):
        return iter(list(self._sessions.values()))

    def accounts(self):
        """ `{user_id : name}` of every accepted account """
        accounts = {}
        for infos in self.tokens.values():
            accounts.setdefault(str(infos['user_id']), infos.get('user', None) or str(infos['user_id']))
        return accounts

    def account_of(self, token):
        """ `{'user_id', 'user', 'is_admin'}` of `token`, `None` when it is not accepted """
        return self.tokens.get(self.key_of(token), None) if token else None

    def key_of(self, token):
        """ The key of `token` in the tokens (its digest, see `digest`) : what a session keeps """
        if not token or not isinstance(token, str): return None
        return self._digest(token) if self._digest is not None else token

    def authenticate(self, token, ws):
        """ A new (not yet registered) `WebSession` for `token`, `None` when it is not accepted """
        infos = self.account_of(token)
        if infos is None:
            logger.warning('Rejected a connection with an invalid token')
            return None
        return WebSession(
            id  = uuid.uuid4().hex,
            ws  = ws,
            user    = infos.get('user', infos['user_id']),
            user_id = infos['user_id'],
            is_admin    = self._is_admin(infos['user_id']),
            token   = self.key_of(token)
        )

    def add(self, session):
        self._sessions[session.id] = session

    def remove(self, session):
        self._sessions.pop(session.id, None)

    def of_channel(self, channel_id):
        """ The open sessions receiving `channel_id` (the devices of a user, the members of a room) """
        return [session for session in self._sessions.values() if channel_id in session.channels]

    def is_valid(self, session):
        """ Whether the token of `session` is still accepted, for the same account with the same rights """
        infos = self.tokens.get(session.token, None) if session.token else None
        if infos is None or str(infos['user_id']) != str(session.user_id): return False
        return self._is_admin(infos['user_id']) == session.is_admin

    async def revoke(self, session):
        """ Close `session` and its socket (`REVOKED_CLOSE_CODE`) : its token is no longer accepted """
        logger.warning('Session {} of {} closed : its token is no longer accepted'.format(session.id, session.user_id))
        self.remove(session)
        await session.close()
        try:
            await session.ws.close(code = REVOKED_CLOSE_CODE)
        except Exception as e:
            logger.info('The socket of session {} was already closed : {}'.format(session.id, e))

    async def watch(self):
        """ Revoke the sessions whose token is no longer accepted, every `TOKENS_CHECK` seconds (until cancelled) """
        while True:
            await asyncio.sleep(TOKENS_CHECK)
            try:
                for session in [s for s in self if not self.is_valid(s)]:
                    await self.revoke(session)
            except Exception as e:
                logger.error('The check of the tokens failed : {}'.format(repr(e)))

    async def close_all(self):
        sessions, self._sessions = list(self._sessions.values()), {}
        for session in sessions: await session.close()
