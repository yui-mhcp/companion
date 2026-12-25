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

from .platform import Platform
from ..core.message import Message

QUIT    = ('', 'quit', 'q', 'exit')

class JupyterPlatform(Platform):
    """ The standard input as a platform (e.g. to try the features from a notebook) : one line per message, until an
        empty line or `quit` ; the answers printed """
    name    = 'jupyter'

    async def serve(self):
        loop = asyncio.get_running_loop()
        while True:
            text = await loop.run_in_executor(None, input)
            if text in QUIT: return
            await self.bot.handle_message(self._to_message(text))

    def _to_message(self, text):
        """ Build a normalized `Message` from a raw stdin line """
        return Message(
            platform    = self.name,
            context = None,

            text    = text,

            user    = 'jupyter',
            user_id = 'jupyter',

            channel = 'jupyter',
            channel_id  = 'jupyter',

            server  = None,
            server_id   = None,

            is_dm   = True,
            files   = []
        )

    async def send(self, message, text, ** kwargs):
        """ Print the answer """
        print(text)

    async def edit(self, message, response, text, ** kwargs):
        """ Print the edited answer """
        print('[EDIT] {}'.format(text))
