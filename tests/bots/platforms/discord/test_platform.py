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

""" Tests for the Discord platform : how a message addresses the people of its channel (`addressing`), the split of an
answer, what is sent, the slash commands, the failures of a connection. """

from types import SimpleNamespace

import pytest

pytest.importorskip('discord')

from bots.platforms.discord.messages import addressing

def _user(user_id):
    return SimpleNamespace(id = user_id)

def test_a_mention_and_a_reply_of_the_bot():
    bot     = _user(1)
    message = SimpleNamespace(mentions = [bot, _user(2)], reference = SimpleNamespace(resolved = SimpleNamespace(author = bot)))
    assert addressing(message, bot) == {'mentions_agent' : True, 'reply_to_agent' : True, 'mentions' : ['2'], 'reply_to' : '1'}

def test_a_mention_of_the_role_of_the_bot():
    """ The own role of the bot (the one Discord gives it) mentioned is a mention of the bot, never another role """
    bot  = _user(1)
    role = lambda bot_id: SimpleNamespace(tags = SimpleNamespace(bot_id = bot_id))
    message = SimpleNamespace(mentions = [], role_mentions = [role(1)], reference = None)
    assert addressing(message, bot)['mentions_agent'] is True
    for roles in ([role(2)], [SimpleNamespace(tags = None)]):
        assert addressing(SimpleNamespace(mentions = [], role_mentions = roles, reference = None), bot)['mentions_agent'] is False

def test_a_message_for_someone_else():
    message = SimpleNamespace(mentions = [], reference = SimpleNamespace(resolved = SimpleNamespace(author = _user(3))))
    assert addressing(message, _user(1)) == {'mentions_agent' : False, 'reply_to_agent' : False, 'mentions' : [], 'reply_to' : '3'}
    assert addressing(SimpleNamespace(mentions = [], reference = None), _user(1))['reply_to'] is None

import asyncio

import discord

from bots.core.bot import Bot
from bots.platforms.discord import DiscordPlatform
from bots.platforms.discord.messages import MAX_LENGTH, get_username, room_scopes, split_message
from bots.core.events import ASSISTANT, DONE, RUNNING, ExchangeStatus, MessageEvent

def _platform(token = None, features = ()):
    """ A `DiscordPlatform` of a bot named Totoro """
    platform = DiscordPlatform(token)
    Bot(name = 'Totoro', directory = '/tmp/unused', features = list(features), platforms = [platform])
    return platform


# --- the split of a long answer -------------------------------------------------------

def test_a_short_answer_is_one_message():
    assert split_message('  Bonjour !  ') == ['Bonjour !'] and split_message('') == [] and split_message(None) == []

def test_a_long_answer_is_cut_at_its_paragraphs():
    paragraph = ' '.join(['mot'] * 300)
    parts = split_message('\n\n'.join([paragraph] * 3))
    assert len(parts) == 3 and parts == [paragraph] * 3

def test_every_part_fits_and_nothing_is_lost():
    text  = ' '.join('phrase {}.'.format(i) for i in range(1500))
    parts = split_message(text)
    assert all(len(part) <= MAX_LENGTH for part in parts) and len(parts) > 1
    assert ' '.join(parts).split() == text.split()
    assert all(len(part) <= MAX_LENGTH for part in split_message('a' * 4500))

def test_a_code_block_cut_is_closed_and_opened_again():
    code  = '```python\n' + '\n'.join('x = {}'.format(i) for i in range(600)) + '\n```'
    parts = split_message('Voici :\n' + code)
    assert len(parts) > 1 and all(len(part) <= MAX_LENGTH for part in parts)
    assert all(part.count('```') % 2 == 0 for part in parts)
    assert all(part.startswith('```python') for part in parts[1 :])


# --- the rooms and the names ----------------------------------------------------------

class _Permissions:
    def __init__(self, view_channel):
        self.view_channel = view_channel

def _channel(channel_id = 10, *, guild = 1, category = 5, private = True):
    everyone = object()
    return SimpleNamespace(
        id = channel_id, category_id = category, guild = SimpleNamespace(id = guild, default_role = everyone) if guild else None,
        permissions_for = lambda role: _Permissions(not (private and role is everyone))
    )

def test_the_scopes_of_a_room():
    assert room_scopes(_channel()) == ['discord:guild:1', 'discord:channel:10', 'discord:category:5', 'discord:private:1']
    assert room_scopes(_channel(private = False, category = None)) == ['discord:guild:1', 'discord:channel:10']
    # a DM, a group DM, a thread : no room scope
    assert room_scopes(_channel(guild = None)) == [] and room_scopes(None) == []
    assert room_scopes(object.__new__(discord.Thread)) == []

def test_the_name_of_an_author():
    assert get_username(SimpleNamespace(nick = 'Nausicaä2', global_name = 'x', name = 'nausicaa', id = 1)) == 'Nausicaä'
    assert get_username(SimpleNamespace(nick = None, global_name = None, name = 'pazu', id = 1)) == 'pazu'
    assert get_username(SimpleNamespace(nick = None, global_name = '1234', name = 'n', id = 1)) == '1234'
    assert get_username(SimpleNamespace(id = 7)) == '7'

def test_a_message_reads_the_clean_content_and_keeps_the_handle():
    bot = _platform()
    author  = SimpleNamespace(id = 3, nick = None, global_name = 'Nausicaä', name = 'nausicaa_99', guild = None)
    message = SimpleNamespace(
        content = '<@1> salut', clean_content = '@Totoro salut', author = author, channel = SimpleNamespace(id = 4),
        attachments = [], mentions = [], reference = None
    )
    result = bot._to_message(message)
    assert (result.text, result.user, result.username, result.user_id, result.is_dm) == ('@Totoro salut', 'Nausicaä', 'nausicaa_99', '3', True)


# --- what is sent ---------------------------------------------------------------------

class _Sent:
    def __init__(self, content):
        self.content = content
        self.edits   = []

    async def edit(self, content, ** kwargs):
        assert kwargs['allowed_mentions'].everyone is False
        self.edits.append(content)
        self.content = content

class _Channel:
    def __init__(self):
        self.sent   = []
        self.typing_count = 0
        self.typing_open  = 0

    async def send(self, content, ** kwargs):
        # no mention notifies anyone
        mentions = kwargs['allowed_mentions']
        assert mentions.everyone is False and mentions.users is False and mentions.roles is False
        self.sent.append(_Sent(content))
        return self.sent[-1]

    def typing(self):
        channel = self
        class _Typing:
            async def __aenter__(self):
                channel.typing_count += 1
                channel.typing_open  += 1
            async def __aexit__(self, * args):
                channel.typing_open  -= 1
        return _Typing()

def _origin(channel):
    return SimpleNamespace(context = SimpleNamespace(channel = channel), platform = 'discord', channel_id = '4')

def test_a_long_answer_is_sent_in_parts_then_edited():
    bot, channel = _platform(), _Channel()

    async def main():
        sent = await bot.send(_origin(channel), 'a' * 2500)
        assert [len(part.content) for part in sent] == [len(split_message('a' * 2500)[0]), 2500 - len(split_message('a' * 2500)[0])]
        sent = await bot.edit(_origin(channel), sent, 'b' * 10)
        return sent

    sent = asyncio.run(main())
    # the first message edited, the second one kept (an edit never sends a part twice)
    assert len(channel.sent) == 2 and sent[0].edits == ['b' * 10]

def test_the_typing_indicator_lasts_while_the_exchange_runs():
    bot, channel = _platform(), _Channel()
    origin = _origin(channel)

    async def main():
        await bot.render(origin, ExchangeStatus('x', RUNNING))
        await asyncio.sleep(0)
        opened = channel.typing_open
        await bot.render(origin, MessageEvent('x', ASSISTANT, 'Bonjour', final = True))
        await asyncio.sleep(0)
        await bot.render(origin, ExchangeStatus('x', DONE))
        return opened

    assert asyncio.run(main()) == 1
    assert channel.typing_open == 0 and [part.content for part in channel.sent] == ['Bonjour'] and bot._typing == {}


# --- the slash commands ---------------------------------------------------------------

class _Provider:
    """ A feature exposing slash commands """
    def __init__(self, * names):
        self.names = names

    def set_bot(self, bot):
        self.bot = bot

    def app_commands(self, platform):
        async def callback(interaction): pass
        return [discord.app_commands.Command(name = name, description = name, callback = callback) for name in self.names]

class _Tree:
    """ A tree of commands recording its synchronizations, refused on the servers `refused` """
    def __init__(self, refused = ()):
        self.refused = set(refused)
        self.synced  = []

    def copy_global_to(self, guild):
        pass

    async def sync(self, guild):
        if guild.id in self.refused:
            raise discord.Forbidden(SimpleNamespace(status = 403, reason = 'Forbidden'), 'Missing Access')
        self.synced.append(guild.id)
        return ['room']

def test_the_slash_commands_are_those_of_the_providers():
    bot = _platform(features = [_Provider('room', 'name'), _Provider('invite')])
    bot.build()
    assert sorted(command.name for command in bot.tree.get_commands()) == ['invite', 'name', 'room']

def test_the_slash_commands_are_synchronized_once_per_server():
    bot = _platform()
    bot.tree   = _Tree(refused = {2})
    guilds     = [SimpleNamespace(id = 1), SimpleNamespace(id = 2)]
    bot.client = SimpleNamespace(guilds = guilds)

    async def main():
        await bot.sync_commands()           # the refused server is logged, never raised
        await bot.sync_commands()           # `on_ready` again : the refused server only, tried again
        await bot.sync_commands(guilds[0])  # a server named : synchronized again

    asyncio.run(main())
    assert bot.tree.synced == [1, 1] and bot._synced == {1}

def test_a_new_client_copies_the_commands_without_synchronizing_again():
    """ A new client (after a failed connection) has its own tree : the commands copied to its servers, never sent again """
    bot = _platform()
    copied = []
    bot.tree, bot._synced = _Tree(), {1}
    bot.tree.copy_global_to = lambda guild: copied.append(guild.id)
    bot.client = SimpleNamespace(guilds = [SimpleNamespace(id = 1)])
    asyncio.run(bot.sync_commands())
    assert copied == [1] and bot.tree.synced == []

def test_a_reaction_on_the_original_message():
    bot = _platform()
    reactions = []
    async def add_reaction(emoji):
        reactions.append(emoji)
    async def forbidden(emoji):
        raise discord.Forbidden(SimpleNamespace(status = 403, reason = 'Forbidden'), 'Missing Permissions')

    origin = lambda add: SimpleNamespace(context = SimpleNamespace(add_reaction = add), platform = 'discord', channel_id = '4')
    assert asyncio.run(bot.bot.react(origin(add_reaction), '⏸️')) is True and reactions == ['⏸️']
    # refused by Discord : logged, the caller told
    assert asyncio.run(bot.bot.react(origin(forbidden), '⏸️')) is False


class _Client:
    """ A client of discord.py whose `start` fails with `error` """
    def __init__(self, error = None):
        self.error, self.closed = error, False

    async def start(self, token):
        if self.error is not None: raise self.error

    async def close(self):
        self.closed = True

    def is_closed(self):
        return self.closed

def test_a_failed_connection_closes_its_client_then_a_new_one_tries():
    bot = _platform('x')
    failed, new = _Client(OSError('Temporary failure in name resolution')), _Client()
    bot.client = failed
    bot.build  = lambda: setattr(bot, 'client', new)

    with pytest.raises(OSError):
        asyncio.run(bot.serve())
    assert failed.closed and not bot.is_permanent_failure(OSError())
    asyncio.run(bot.serve())
    assert bot.client is new

def test_the_permanent_failures_of_discord():
    bot = _platform()
    closed = lambda code: discord.ConnectionClosed(SimpleNamespace(close_code = code), shard_id = None, code = code)
    assert bot.is_permanent_failure(discord.LoginFailure('Improper token'))
    assert bot.is_permanent_failure(discord.PrivilegedIntentsRequired(None))
    assert bot.is_permanent_failure(closed(4004)) and not bot.is_permanent_failure(closed(1006))


# --- the members of a channel ---------------------------------------------------------

def test_the_members_of_a_channel_leave_the_bots_out():
    platform = _platform()
    platform.members_intent = True
    members  = [SimpleNamespace(id = 1, bot = True), SimpleNamespace(id = 2, bot = False), SimpleNamespace(id = 3)]
    channel  = SimpleNamespace(members = members)
    assert platform.channel_members(_origin(channel)) == ['2', '3']
    platform.members_intent = False
    assert platform.channel_members(_origin(channel)) is None
