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

from telegram import Update
from telegram.error import InvalidToken
from telegram.ext import ApplicationBuilder, MessageHandler, ContextTypes, filters

from loggers import set_level
from .platform import Platform
from ..core.message import Message

set_level('warning', 'httpx')
set_level('warning', 'telegram')

logger = logging.getLogger(__name__)

class TelegramPlatform(Platform):
    """
        The Telegram platform : its text messages, polled until `aclose`. A private chat is a DM

        Arguments (in addition to `Platform`) :
            - token : the token of the bot on Telegram
    """
    name    = 'telegram'
    # a chat : a text opening with a prefix is often plain text (see `Platform.strict_commands`)
    strict_commands = False

    def __init__(self, token = None, ** kwargs):
        super().__init__(** kwargs)
        self.token  = token
        self._stopped   = None

    async def serve(self):
        """ Poll the updates until `aclose`, the commands of the bot published to Telegram first """
        app = ApplicationBuilder().token(self.token).build()
        app.add_handler(MessageHandler(filters.TEXT, self._on_message))

        self._stopped = asyncio.Event()
        async with app:
            await app.bot.set_my_commands([
                (name, cmd.get_doc(self.lang)) for name, cmd in self.bot.commands.available(self.name, is_admin = True).items()
            ])
            await app.start()
            await app.updater.start_polling(allowed_updates = Update.ALL_TYPES)
            logger.info('{} with ID {} started !'.format(app.bot.username, app.bot.id))
            try:
                await self._stopped.wait()
            finally:
                await app.updater.stop()
                await app.stop()

    async def aclose(self):
        if self._stopped is not None: self._stopped.set()

    def is_permanent_failure(self, error):
        return isinstance(error, InvalidToken)

    async def _on_message(self, update : Update, context : ContextTypes.DEFAULT_TYPE):
        """ Handle incoming messages """
        return await self.bot.handle_message(self._to_message(update))

    def _to_message(self, update : Update):
        """ Build a normalized `Message` from a telegram `Update` """
        user = update.effective_user
        chat = update.effective_chat
        is_dm   = chat.type == 'private'

        return Message(
            platform    = self.name,
            context = update,

            text    = update.message.text or "",

            user    = user.first_name or user.username,
            user_id = str(user.id),

            channel = chat.first_name or chat.title or '',
            channel_id  = str(chat.id),

            server  = None if is_dm else chat.title,
            server_id   = None if is_dm else str(chat.id),

            is_dm   = is_dm
        )

    async def send(self, message, text, ** kwargs):
        """ Reply to the received message """
        return await message.context.message.reply_text(text, ** kwargs)

    async def edit(self, message, response, text, ** kwargs):
        """ Edit a previously sent message """
        return await response.edit_text(text, ** kwargs)
