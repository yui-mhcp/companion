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
    `Platform` : what a bot runs on (the web, Discord, Telegram, …), an adapter between the platform and a `Bot`.
"""

import logging

from abc import ABC, abstractmethod

from ..core.events import ASLEEP, ASSISTANT, ERROR, TOO_LONG, ExchangeStatus, MessageEvent, Notice
from ..core.translation import Translation

logger = logging.getLogger(__name__)

EXCHANGE_ERROR_MESSAGE  = Translation(
    en  = "I could not answer ({code})",
    fr  = "Je n'ai pas pu répondre ({code})"
)
# the text of a failed exchange on a chat platform, by its code (`EXCHANGE_ERROR_MESSAGE` for the others), formatted
# with the name of the bot (`agent`)
EXCHANGE_ERROR_TEXTS    = {
    TOO_LONG    : Translation(
        en  = "Your message is too long for me : send it in several parts (fewer photos at once).",
        fr  = "Ton message est trop long pour moi : envoie-le en plusieurs fois (moins de photos à la fois)."
    ),
    ASLEEP  : Translation(
        en  = "{agent} is asleep : an admin has to wake her up first.",
        fr  = "{agent} dort : un admin doit d'abord la réveiller."
    )
}

class Platform(ABC):
    """
        A platform of a `Bot` (`Bot.add_platform`) : it runs on the loop of the bot (`serve` until `aclose`), turns what
        it receives into `Message`s for the bot (`Bot.handle_message`, `Bot.open_exchange`), and renders what the bot
        emits for them (`render`, `send`, `edit`, `react`). It tells the bot what it knows of a message : the members of
        its channel, the scopes of its room, its admins.

        The default rendering is the one of a chat : the notices, the final answers and the failed exchanges as plain
        messages.

        Arguments :
            - admin_ids : the ids of the admin accounts of the platform (the people admins are added by the bot)
    """
    # the name of the platform : the prefix of the accounts of its users (`bots.core.people`), copied in
    # `Message.platform`
    name    = None
    # whether every text written as a command is one : on a chat platform (`False`), an unknown command, or the command
    # of a user who is not an admin in a room, is a free text
    strict_commands = True
    # whether its clients show the inner conversations of a channel (a workshop opened by a tool of the agent) : where
    # they do not, the agent is never offered a tool opening one
    inner_conversations = False
    # whether its clients show the views of the calls of the agent beside the conversation (`DisplayEvent`, e.g. the
    # weather it read) : where they do not, the views are never made
    displays    = False

    def __init__(self, *, admin_ids = ()):
        self._admin_ids = tuple(str(admin) for admin in admin_ids or ())
        self.bot    = None

    @property
    def admin_ids(self):
        """ The ids of the admin accounts of the platform """
        return self._admin_ids

    @property
    def lang(self):
        return self.bot.lang

    def set_bot(self, bot):
        if self.bot is not None and self.bot is not bot:
            raise ValueError('The platform {!r} already runs a bot'.format(self.name))
        self.bot = bot
        return self

    def is_admin(self, user_id):
        """ Whether `user_id` is an admin account of the platform """
        return str(user_id) in self.admin_ids

    """ Running """

    @abstractmethod
    async def serve(self):
        """ Run the platform until `aclose` (a failure is tried again by the bot, see `Bot._serve_platform`) """

    async def aclose(self):
        """ Stop the platform : `serve` returns """

    def is_permanent_failure(self, error):
        """ Whether the `error` of `serve` is one no other try solves : none by default """
        return False

    """ Rendering """

    @abstractmethod
    async def send(self, message, text, ** kwargs):
        """ Send `text` in reply to `message` : what was sent (what `edit` takes) """

    @abstractmethod
    async def edit(self, message, response, text, ** kwargs):
        """ Edit `response` (what `send` returned) with `text` """

    async def react(self, message, emoji):
        """ React to `message` with `emoji` : a platform without reactions does nothing (`False`) """
        return False

    async def render(self, origin, event, payload = None):
        """ Render an event as a chat does : the notices, the final answers and the failed exchanges as plain messages
            (nothing for a bot-level event) """
        if origin is None: return

        if isinstance(event, Notice):
            await self.send(origin, event.text)
        elif isinstance(event, MessageEvent) and event.role == ASSISTANT and event.final:
            await self.send(origin, event.text)
        elif isinstance(event, ExchangeStatus) and event.status == ERROR:
            text = EXCHANGE_ERROR_TEXTS.get(event.error_code, None)
            text = EXCHANGE_ERROR_MESSAGE.format(code = event.error_code) if text is None else text.format(agent = self.bot.name)
            await self.send(origin, self.bot.resolve(text))

    async def refused(self, message, code):
        """ A message the bot refused : nothing is answered on a chat """

    """ What the platform knows of a message """

    def channel_members(self, origin):
        """ The ids of the members of the channel of `origin` (`None` : unknown) """
        return None

    def room_scopes(self, origin):
        """ The scopes of the room of `origin` (e.g. `discord:private:<guild_id>`, `[]` : none) """
        return []

    def input_refusal(self, origin):
        """ The code refusing an input of `origin` (a text, an exchange) whose author is admitted, `None` : accepted
            (e.g. a locked room, see `Bot.input_refusal`) """
        return None

    def known_origins(self):
        """ A bare `Message` of each conversation the platform always has, even without message since the bot started
            (see `Bot.conversation_origins`) """
        return []
