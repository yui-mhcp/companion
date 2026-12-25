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

import io
import time
import asyncio
import discord
import logging
import numpy as np

from threading import Event

from discord import app_commands

from utils import Stream
from loggers import set_level
from ..voice import Audio, VoicePlatform
from ...core.audio import to_integer
from ...core.message import Message
from ...core.events import ASSISTANT, FINAL_STATUSES, RUNNING, WAITING, Activity, ExchangeStatus, MessageEvent
from .messages import addressing, get_username, room_scopes, split_message

for module in ('discord', 'discord.client', 'discord.gateway', 'discord.ext.voice_recv.reader'):
    set_level('warning', module)

logger = logging.getLogger(__name__)

# how long the typing indicator lasts at most for an exchange, in seconds
TYPING_MAX  = 300.
# the close codes of the gateway no reconnection solves : authentication, sharding, API version, intents
FATAL_CLOSE_CODES   = (4004, 4010, 4011, 4012, 4013, 4014)

class DiscordPlatform(VoicePlatform):
    """
        The Discord platform : a text channel of a server is a room, a private channel a DM (`Message.is_dm`). Its
        messages tell how they address the people of the channel (`addressing`), their text is the clean content of
        Discord (a mention `<@id>` written `@Name`), and the messages of the other bots are ignored.

        What it sends : an answer longer than a Discord message is split (`split_message`, a code block closed and
        opened again), no mention notifies anyone (`@everyone` written by the agent stays text), and the typing
        indicator shows while an exchange runs. A text written as a command is one only when it is registered, and in a
        room only for an admin (`strict_commands = False`).

        Its **slash commands** are those of the providers of the bot exposing `app_commands(platform)` (e.g.
        `DiscordRooms`) : commands of each of its servers, synchronized when it connects and when it joins a server
        (`sync_commands`). An interaction never goes through `Bot.handle_message` : the command checks its author itself.

        The scopes of a room (`room_scopes`, matched by `People(rooms = …)`) : `discord:guild:<id>`,
        `discord:channel:<id>`, `discord:category:<id>` and, for a channel `@everyone` cannot see,
        `discord:private:<guild id>`. A thread, a group DM and a DM have none.

        Arguments (in addition to `Platform`) :
            - token : the token of the bot on Discord
            - members_intent    : whether the privileged intent `members` is used (to be enabled for the application on
              Discord) : the members of a channel known (`channel_members`), e.g. for a rule of presence
    """
    name    = 'discord'
    strict_commands = False

    def __init__(self, token = None, *, members_intent = False, ** kwargs):
        super().__init__(** kwargs)
        self.token  = token
        self.members_intent = members_intent

        self.client = None
        self.tree   = None
        self._typing    = {}
        self._synced    = set()     # the servers whose slash commands are synchronized

        self._voice_client  = None
        self.audio_player   = None
        self.not_playing    = Event()

    @property
    def user(self):
        return self.client.user if self.client is not None else None

    @property
    def fps(self):
        return 50

    @property
    def rate(self):
        return 48000

    def channel_members(self, origin):
        """ The ids of the members of the channel of `origin` (a message of Discord) — the bots left out (the agent
            itself, the other bots) —, `None` without the intent `members` (the cache of the members is then partial),
            for a thread or for a channel without members """
        if not self.members_intent: return None
        channel = getattr(getattr(origin, 'context', None), 'channel', None)
        if channel is None or isinstance(channel, discord.Thread): return None
        members = getattr(channel, 'members', None)
        if members is None: return None
        return [str(member.id) for member in members if not getattr(member, 'bot', False)]

    def room_scopes(self, origin):
        return room_scopes(getattr(getattr(origin, 'context', None), 'channel', None))

    """ Running """

    def build(self):
        """ A new client of discord.py (a client is never logged in twice), with the slash commands of the bot """
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = bool(self.members_intent)

        self.client = discord.Client(intents = intents)
        self.tree   = self._command_tree()

        @self.client.event
        async def on_ready():
            logger.info("{} with ID {} started !".format(self.user.name, self.user.id))
            await self.sync_commands()

        @self.client.event
        async def on_guild_join(guild):
            await self.sync_commands(guild)

        @self.client.event
        async def on_message(message):
            if message.author == self.client.user or getattr(message.author, 'bot', False):
                return

            await self.bot.handle_message(self._to_message(message))

        return self

    async def serve(self):
        """ Connected until `aclose`. Once connected, discord.py reconnects by itself ; a failure before (its login :
            e.g. no network yet) closes the client, then raises — the bot tries again (`Bot._serve_platform`) with a
            new client """
        if self.client is None or self.client.is_closed(): self.build()
        try:
            await self.client.start(self.token)
        except Exception:
            await self.client.close()
            raise

    def is_permanent_failure(self, error):
        """ A wrong token, an intent the application may not use, a close of the gateway no try solves """
        if isinstance(error, (discord.LoginFailure, discord.PrivilegedIntentsRequired)): return True
        return isinstance(error, discord.ConnectionClosed) and error.code in FATAL_CLOSE_CODES

    async def aclose(self):
        for task in list(self._typing.values()): task.cancel()
        self._typing = {}
        if self.client is not None and not self.client.is_closed(): await self.client.close()

    async def sync_commands(self, * guilds):
        """ The slash commands made commands of each server of `guilds` (default : every server of the bot) in the tree
            of the client, then synchronized there — at once, unlike global commands ; a server left without command
            loses its old ones. A server is synchronized once (`on_ready` comes again after a reconnection, a new client
            after a failed connection), unless it is named. A failure is logged, never raised """
        if self.tree is None: return
        for guild in guilds or self.client.guilds:
            self.tree.copy_global_to(guild = guild)
            if not guilds and guild.id in self._synced: continue
            try:
                synced = await self.tree.sync(guild = guild)
                self._synced.add(guild.id)
                logger.info('{} slash command(s) synchronized on the server {}'.format(len(synced), guild.id))
            except discord.HTTPException as e:
                logger.error('The slash commands of the server {} are not synchronized ({}) : the bot needs the scope '
                             '`applications.commands`'.format(guild.id, e))

    def _command_tree(self):
        """ The tree of the slash commands of the providers of the bot exposing `app_commands(platform)` """
        tree = app_commands.CommandTree(self.client)
        for app_commands_of in self.bot.hooks('app_commands'):
            for command in app_commands_of(self) or (): tree.add_command(command)
        return tree

    def _to_message(self, message):
        """ Build a normalized `Message` from a `discord.Message` (how it addresses the people of its channel included) """
        server = getattr(message.author, 'guild', None)
        return Message(
            platform    = self.name,
            context = message,

            # the mentions written as names (`<@123>` -> `@Name`) : the text the model reads
            text    = getattr(message, 'clean_content', None) or message.content or '',

            user    = get_username(message.author),
            user_id = str(message.author.id),
            username    = getattr(message.author, 'name', None),

            channel = getattr(message.channel, 'name', 'private'),
            channel_id  = str(message.channel.id),

            server  = server.name if server is not None else None,
            server_id   = str(server.id) if server is not None else None,

            is_dm   = not hasattr(message.channel, 'name'),
            files   = message.attachments,

            ** addressing(message, self.user)
        )

    """ Rendering """

    async def render(self, origin, event, payload = None):
        """ The rendering of a chat (`Platform.render`), with the typing indicator of the exchanges """
        if isinstance(event, ExchangeStatus):
            if event.status == RUNNING:             self._start_typing(origin, event.exchange_id)
            elif event.status in FINAL_STATUSES:    self._stop_typing(event.exchange_id)
        elif isinstance(event, MessageEvent) and event.role == ASSISTANT and event.final:
            self._stop_typing(event.exchange_id)
        elif isinstance(event, Activity) and event.action == WAITING:
            self._stop_typing(event.exchange_id)
        await super().render(origin, event, payload)

    async def send(self, message, text, ** kwargs):
        """ Send `text` in the channel of `message` (the original message received), in as many messages as it needs :
            the sent messages (what `edit` updates) """
        return await self._send(message, split_message(text), [])

    async def edit(self, message, response, text, ** kwargs):
        """ Update `response` (the messages sent by `send`) with `text`, sending the parts it did not have yet """
        return await self._send(message, split_message(text), list(response or []))

    async def react(self, message, emoji):
        """ Add the reaction `emoji` to the original message of `message` (a failure raises : see `Bot.react`) """
        context = getattr(message, 'context', None)
        if not callable(getattr(context, 'add_reaction', None)): return False
        await context.add_reaction(emoji)
        return True

    async def _send(self, message, parts, sent):
        channel = message.context.channel
        for i, part in enumerate(parts):
            if i < len(sent):
                if getattr(sent[i], 'content', None) != part:
                    await sent[i].edit(content = part, allowed_mentions = discord.AllowedMentions.none())
            else:
                sent.append(await channel.send(part, allowed_mentions = discord.AllowedMentions.none()))
        return sent

    def _start_typing(self, origin, key):
        channel = getattr(getattr(origin, 'context', None), 'channel', None)
        if channel is None or key is None or key in self._typing: return
        self._typing[key] = asyncio.ensure_future(self._type(channel, key))

    def _stop_typing(self, key):
        task = self._typing.pop(key, None)
        if task is not None: task.cancel()

    async def _type(self, channel, key):
        try:
            async with channel.typing():
                await asyncio.sleep(TYPING_MAX)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.debug('The typing indicator failed : {}'.format(e))
        finally:
            if self._typing.get(key, None) is asyncio.current_task(): self._typing.pop(key, None)

    """ Voice channels """

    async def connect_voice(self, message, callback):
        """ Join the voice channel of the author of `message` """
        from discord.ext import voice_recv

        def voice_callback(user, data):
            if user is None or user == self.user: return

            # discord delivers 48kHz 16-bit stereo interleaved PCM : downmix to mono so
            # that each 20ms packet yields `chunk_size` (= rate / fps) samples
            pcm = np.frombuffer(data.pcm, 'int16').reshape(-1, 2)

            return callback(Audio(
                user    = get_username(user),
                user_id = str(user.id),

                channel = message.channel,
                channel_id  = message.channel_id,

                server  = message.server,
                server_id   = message.server_id,

                audio   = pcm.mean(axis = -1).astype('int16')
            ))

        self._voice_client  = await message.context.channel.connect(cls = voice_recv.VoiceRecvClient)
        if self._voice_client is not None:
            sink    = voice_recv.BasicSink(voice_callback)
            self._voice_client.listen(sink)

            self.audio_player   = Stream(self._play_audio, max_workers = 1)

        return self._voice_client

    async def disconnect_voice(self, message):
        """ Leave the voice channel """
        client, self._voice_client = self._voice_client, None
        if client is not None:
            client.stop_listening()
            await client.disconnect()
            self.audio_player.stop()

        return client

    def play_audio(self, audio, audio_time, rate = None):
        return self.audio_player(audio, audio_time, rate)

    def _play_audio(self, audio, audio_time, rate = None):
        """ Play an audio in a voice call """
        if isinstance(audio, str):
            source = discord.FFmpegPCMAudio(audio)
        else:
            assert isinstance(audio, np.ndarray), 'Got {}'.format(audio)

            if rate and rate != self.rate:
                from utils.audio import resample_audio

                audio, _ = resample_audio(audio, rate, self.rate)

            audio = to_integer(audio, 'int16')
            # Discord plays 16-bit stereo
            if audio.ndim == 1: audio = np.stack([audio, audio], axis = -1)

            source = discord.PCMAudio(io.BytesIO(audio.tobytes()))

        self._voice_client.play(source)
        self.not_playing.clear()
        self.not_playing.wait(audio_time)
        time.sleep(0.1)

    def stop_playing(self):
        """ Stop playing audio """
        if self._voice_client is not None and self._voice_client.is_playing():
            self._voice_client.stop_playing()
            self.audio_player.clear()
            self.not_playing.set()
