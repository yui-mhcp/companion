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

from .protocol import encode

logger = logging.getLogger(__name__)

class WebSession:
    """
        A connected client : its WebSocket, the account of its token, the channels it receives (its DM, its rooms), and
        its outbound queue drained by a single writer task. Each outbound message gets its `seq` (its position in the
        session) when it is written : the order of the socket is the order of the sequence numbers

        Arguments :
            - id / ws   : the id of the session, its WebSocket
            - user / user_id    : the name and the id of its account
            - is_admin  : whether its account is an admin one
            - token     : the token it was opened with (the session lives as long as it is accepted)
    """
    def __init__(self, id, ws, user, user_id, *, is_admin = False, token = None):
        self.id = id
        self.ws = ws
        self.user   = user
        self.user_id    = user_id
        self.is_admin   = is_admin
        self.token  = token

        # whether the user may write in its DM, and the channels whose events it receives (its DM, its rooms)
        self.dm = True
        self.channels   = {user_id}

        self.queue  = asyncio.Queue()

        self._seq   = 0
        self._msg_id    = 0
        self._closed    = False
        self._writer    = None

    @property
    def rooms(self):
        """ The rooms whose events the session receives """
        return sorted(channel for channel in self.channels if channel != self.user_id)

    @property
    def closed(self):
        return self._closed

    def __repr__(self):
        return '<WebSession id={} user={}>'.format(self.id, self.user)

    def next_message_id(self):
        self._msg_id += 1
        return self._msg_id

    def send(self, message, payload = None):
        """ Queue an outbound `message` (a `dict`) with an optional binary `payload` (one binary frame, see
            `protocol.pack_frame`). Never blocks and never raises : a gone client never breaks the feature talking
            to it """
        if self._closed: return
        self.queue.put_nowait((message, payload))

    def start(self):
        self._writer = asyncio.ensure_future(self._write())
        return self._writer

    async def close(self):
        """ Stop the writer once the already queued messages are sent """
        if not self._closed:
            self._closed = True
            self.queue.put_nowait((None, None))
        if self._writer is not None:
            try:
                await self._writer
            except asyncio.CancelledError:
                pass

    async def _write(self):
        """ The single writer of the socket : the messages sent one at a time, in order """
        while True:
            message, payload = await self.queue.get()
            if message is None: break   # put by `close`

            self._seq += 1
            frame = encode({** message, 'seq' : self._seq}, payload)
            try:
                if isinstance(frame, str):
                    await self.ws.send_text(frame)
                else:
                    await self.ws.send_bytes(frame)
            except Exception as e:
                logger.info('Session {} writer stopped : {}'.format(self.id, e))
                self._closed = True
                break
