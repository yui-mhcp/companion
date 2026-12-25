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

""" The rooms of an agent on Discord (`bots.platforms.discord.rooms`) : the parsing of the commands, the members they
name, the room created (private, in its category, the tables updated, a welcome), the access given (the newcomers
welcomed) and taken back, the name of a member, and the slash commands (their options, reserved to the admins, answered
to the admin only) — on fake objects of Discord. """

import asyncio

from types import SimpleNamespace

import pytest

pytest.importorskip('discord')

from bots.core.bot import Bot
from bots.platforms.discord.rooms import (
    DiscordRooms, FAILED_MESSAGE, NOT_A_ROOM_MESSAGE, ROOM_USAGE_MESSAGE, UNAUTHORIZED_MESSAGE, is_agent_room,
    resolve_members, room_overwrites, split_command
)

class _Member:
    def __init__(self, id, name, display_name = None, *, global_name = None, bot = False):
        self.id, self.name, self.bot = id, name, bot
        self.global_name  = global_name
        self.display_name = display_name or global_name or name
        self.nick = display_name

    @property
    def mention(self):
        return '<@{}>'.format(self.id)

class _Category:
    def __init__(self, name):
        self.name = name
        self.text_channels = []

class _Channel:
    def __init__(self, id, name, guild, category = None, overwrites = None, topic = None):
        self.id, self.name, self.guild, self.category, self.topic = id, name, guild, category, topic
        self.overwrites = dict(overwrites or {})
        self.sent = []

    @property
    def mention(self):
        return '<#{}>'.format(self.id)

    def permissions_for(self, role):
        overwrite = self.overwrites.get(role, None)
        return SimpleNamespace(view_channel = overwrite is None or overwrite.view_channel is not False)

    def overwrites_for(self, member):
        return self.overwrites.get(member, None) or SimpleNamespace(view_channel = None)

    async def set_permissions(self, member, overwrite = None, reason = None):
        if overwrite is None: self.overwrites.pop(member, None)
        else: self.overwrites[member] = overwrite

    async def send(self, content, allowed_mentions = None):
        self.sent.append((content, allowed_mentions))

class _Guild:
    def __init__(self, members):
        self.id = 1
        self.default_role = object()
        self.me = members[0]
        self.members = members
        self.categories = []
        self._ids = 100

    def get_member(self, member_id):
        return next((member for member in self.members if member.id == member_id), None)

    async def create_category(self, name, overwrites = None, reason = None):
        self.categories.append(_Category(name))
        return self.categories[-1]

    async def create_text_channel(self, name, category = None, topic = None, overwrites = None, reason = None):
        self._ids += 1
        channel = _Channel(self._ids, name, self, category, overwrites, topic)
        category.text_channels.append(channel)
        return channel

AGENT, ADMIN, NAUSICAA, PAZU = _Member(9, 'totoro', bot = True), _Member(1, 'claude'), _Member(2, 'nausicaa_7', 'Nausicaä'), _Member(3, 'pazu')

def _setup(* others, skipped = None):
    guild   = _Guild([AGENT, ADMIN, NAUSICAA, PAZU, * others])
    updates = []
    async def update_tables(names = None, channels = None, overwrite = True):
        if names and any(name == 'Totoro' for name in names.values()) and overwrite:
            raise ValueError('the name of the agent')
        updates.append({'names' : names, 'channels' : channels, 'overwrite' : overwrite})
        return {'added' : {}, 'skipped' : dict(skipped or {})}

    feature = DiscordRooms(category = 'Rooms')
    feature.bot = SimpleNamespace(
        name = 'Totoro', lang = 'en', update_tables = update_tables,
        is_admin = lambda origin: origin.user_id == '1',
        is_admin_account = lambda platform, user_id: platform == 'discord' and str(user_id) == '1',
        platform_of = lambda message: SimpleNamespace(client = SimpleNamespace(guilds = [guild])),
        resolve = lambda text, ** kwargs: Bot.resolve(SimpleNamespace(lang = 'en'), text, ** kwargs)
    )
    return feature, guild, updates

def _message(content, channel = None, *, guild = None):
    context = SimpleNamespace(content = content, guild = guild, channel = channel)
    return SimpleNamespace(context = context, text = content, user = 'Claude', user_id = '1', platform = 'discord')

def _run(coro):
    return asyncio.run(coro)

##############################
#      Parsing, members      #
##############################

def test_a_command_splits_into_a_name_its_targets_and_a_text():
    assert split_command('.room maths <@2> @pazu Révisions de maths', with_name = True) == (
        'maths', ['<@2>', '@pazu'], 'Révisions de maths'
    )
    assert split_command('.name <@!2> Nausicaä Martin') == (None, ['<@!2>'], 'Nausicaä Martin')
    assert split_command('.room', with_name = True) == (None, [], '') and split_command('.invite @ x') == (None, [], '@ x')
    # an id is a member, a short number is a text
    assert split_command('.invite 123456789012345678 2027') == (None, ['123456789012345678'], '2027')

def test_the_members_are_found_by_mention_or_by_name():
    guild = _Guild([AGENT, ADMIN, NAUSICAA, PAZU, _Member(4, 'pazu2', 'Pazu'), _Member(123456789012345678, 'tom')])
    members, unknown, ambiguous = resolve_members(guild, ['<@2>', '@nausicaa', '@NAUSICAÄ', '@inconnu', '@pazu', '<@77>'])
    assert members == [NAUSICAA] and unknown == ['@inconnu', '<@77>'] and ambiguous == ['@pazu']
    assert resolve_members(guild, ['123456789012345678', '@nausicaa_7'])[0] == [guild.members[-1], NAUSICAA]

##############################
#          `room`            #
##############################

def test_a_room_is_private_in_its_category_with_its_guests():
    feature, guild, updates = _setup()
    admin_channel = _Channel(50, 'admin', guild)
    answer = _run(feature.room(_message('.room Maths <@2> @pazu Révisions de maths', admin_channel, guild = guild)))

    category = guild.categories[0]
    channel  = category.text_channels[0]
    assert category.name == 'Rooms' and channel.name == 'maths' and channel.topic == 'Révisions de maths'
    # hidden from everyone, open to the agent, the admin and the guests
    assert channel.overwrites[guild.default_role].view_channel is False
    assert all(channel.overwrites[member].send_messages for member in (AGENT, ADMIN, NAUSICAA, PAZU))
    assert not channel.permissions_for(guild.default_role).view_channel and is_agent_room(channel, 'Rooms')
    # the tables : the names of the guests (kept when known), the description of the room
    assert updates == [
        {'names' : {'2' : 'Nausicaä', '3' : 'pazu'}, 'channels' : None, 'overwrite' : False},
        {'names' : None, 'channels' : {str(channel.id) : 'Révisions de maths'}, 'overwrite' : True}
    ]
    # the welcome mentions the guests and notifies them only
    (welcome, mentions), = channel.sent
    assert '<@2>' in welcome and '<@3>' in welcome and '<@9>' in welcome and '<@1>' in welcome
    assert mentions.everyone is False and [user.id for user in mentions.users] == [2, 3]
    assert channel.mention in answer

def test_a_room_from_a_dm_and_without_guest():
    feature, guild, updates = _setup()
    _run(feature.room(_message('.room admin', None)))
    channel = guild.categories[0].text_channels[0]
    assert channel.name == 'admin' and channel.sent == [] and updates == []
    # the category is reused, a room of the same name refused
    answer = _run(feature.room(_message('.room Admin', None)))
    assert len(guild.categories) == 1 and len(guild.categories[0].text_channels) == 1 and channel.mention in answer

def test_a_room_tells_what_it_could_not_do():
    feature, guild, updates = _setup(skipped = {'3' : 'Totoro'})
    assert _run(feature.room(_message('.room', None))) == ROOM_USAGE_MESSAGE['en']
    assert '@inconnu' in _run(feature.room(_message('.room x @inconnu', None)))
    assert guild.categories == []
    answer = _run(feature.room(_message('.room x <@3>', None)))
    assert '<@3> (Totoro)' in answer

##############################
#  `invite`, `remove`, `name` #
##############################

def _room(guild, * members):
    category = _Category('Rooms')
    guild.categories.append(category)
    channel = _Channel(60, 'room', guild, category, room_overwrites(guild, members))
    category.text_channels.append(channel)
    return channel

def test_the_access_to_a_room_is_given_and_taken_back():
    feature, guild, updates = _setup()
    channel = _room(guild, ADMIN, NAUSICAA)
    _run(feature.invite(_message('.invite <@3>', channel, guild = guild)))
    assert channel.overwrites[PAZU].view_channel and updates[-1]['names'] == {'3' : 'pazu'}
    # the newcomer welcomed, notified alone
    (welcome, mentions), = channel.sent
    assert '<@3>' in welcome and '<@1>' in welcome and [user.id for user in mentions.users] == [3]

    # a member already in the room is not welcomed again
    _run(feature.invite(_message('.invite <@3> <@2>', channel, guild = guild)))
    assert len(channel.sent) == 1

    answer = _run(feature.remove(_message('.remove <@2> <@1> <@9>', channel, guild = guild)))
    assert NAUSICAA not in channel.overwrites and ADMIN in channel.overwrites and AGENT in channel.overwrites
    assert '<@1>' in answer.split('\n')[-1] and '<@9>' in answer.split('\n')[-1]

def test_the_access_is_changed_in_a_room_of_the_agent_only():
    feature, guild, _ = _setup()
    other = _Channel(70, 'general', guild, _Category('Text'))
    answer = _run(feature.invite(_message('.invite <@3>', other, guild = guild)))
    assert answer == NOT_A_ROOM_MESSAGE.format(agent = 'Totoro')['en'] and PAZU not in other.overwrites

def test_the_name_of_a_member():
    feature, guild, updates = _setup()
    assert 'Nausicaä Martin' in _run(feature.set_name(_message('.name <@2> Nausicaä Martin', None)))
    assert updates[-1] == {'names' : {'2' : 'Nausicaä Martin'}, 'channels' : None, 'overwrite' : True}
    assert 'agent' in _run(feature.set_name(_message('.name <@2> Totoro', None)))
    assert 'Usage' in _run(feature.set_name(_message('.name <@2>', None)))

##############################
#       Slash commands       #
##############################

class _Interaction:
    """ A slash command run by `user` in `channel` : what it answered (`answers` : `(kind, content, kwargs)`) """
    def __init__(self, user, guild, channel = None):
        self.user, self.guild, self.channel = user, guild, channel
        self.command  = SimpleNamespace(name = 'test')
        self.answers  = []
        self.response = SimpleNamespace(send_message = self._answer('message'), defer = self._answer('defer'))
        self.followup = SimpleNamespace(send = self._answer('followup'))

    def _answer(self, kind):
        async def answer(content = None, ** kwargs):
            self.answers.append((kind, content, kwargs))
        return answer

def _slash(feature, name):
    return next(command for command in feature.app_commands(None) if command.name == name).callback

def test_the_slash_commands_and_their_options():
    feature, _, _ = _setup()
    commands = {command.name : command for command in feature.app_commands(None)}
    assert sorted(commands) == ['invite', 'name', 'remove', 'room']
    assert all(command.guild_only and command.default_permissions.manage_channels for command in commands.values())
    options = lambda name: [(p.name, p.type.name, p.required) for p in commands[name].parameters]
    assert options('room') == [('name', 'string', True)] + [('guest{}'.format(i), 'user', False) for i in range(1, 6)] + [
        ('description', 'string', False)
    ]
    assert options('invite')[0] == ('member1', 'user', True) and options('invite')[-1] == ('channel', 'channel', False)
    assert all(len(p.description) <= 100 for command in commands.values() for p in command.parameters)

def test_a_room_by_a_slash_command():
    """ The guests chosen in the server (each one once), the answer seen by the admin only, without notification """
    feature, guild, updates = _setup()
    interaction = _Interaction(ADMIN, guild, _Channel(50, 'general', guild))
    _run(_slash(feature, 'room')(interaction, 'Maths', NAUSICAA, None, NAUSICAA, PAZU, None, 'Révisions'))

    channel = guild.categories[0].text_channels[0]
    assert channel.topic == 'Révisions' and all(channel.overwrites[member].view_channel for member in (ADMIN, NAUSICAA, PAZU))
    (welcome, mentions), = channel.sent
    assert [user.id for user in mentions.users] == [2, 3] and '<@1>' in welcome
    (kind, _, deferred), (followup, answer, sent) = interaction.answers
    assert (kind, deferred['ephemeral'], followup, sent['ephemeral']) == ('defer', True, 'followup', True)
    assert channel.mention in answer and sent['allowed_mentions'].users is False

def test_the_slash_commands_in_a_room():
    feature, guild, updates = _setup()
    channel = _room(guild, ADMIN, NAUSICAA)
    _run(_slash(feature, 'invite')(_Interaction(ADMIN, guild, channel), PAZU))
    assert channel.overwrites[PAZU].view_channel and len(channel.sent) == 1
    # another channel given as option : the room it names
    _run(_slash(feature, 'remove')(_Interaction(ADMIN, guild, _Channel(70, 'general', guild)), PAZU, channel = channel))
    assert PAZU not in channel.overwrites
    _run(_slash(feature, 'name')(_Interaction(ADMIN, guild), NAUSICAA, 'Nausicaä Martin'))
    assert updates[-1]['names'] == {'2' : 'Nausicaä Martin'}

def test_a_slash_command_of_a_member_or_failing():
    """ Refused to anyone but an admin (nothing done), a failure told to the admin """
    feature, guild, updates = _setup()
    interaction = _Interaction(PAZU, guild)
    _run(_slash(feature, 'name')(interaction, NAUSICAA, 'Nausicaä'))
    (kind, answer, kwargs), = interaction.answers
    assert (kind, answer, kwargs) == ('message', UNAUTHORIZED_MESSAGE.format(agent = 'Totoro')['en'], {'ephemeral' : True})
    assert updates == []

    async def fail(* args, ** kwargs):
        raise RuntimeError('down')
    feature.bot.update_tables = fail
    interaction = _Interaction(ADMIN, guild)
    _run(_slash(feature, 'name')(interaction, NAUSICAA, 'Nausicaä'))
    assert interaction.answers[-1][1] == FAILED_MESSAGE.format(error = 'down')['en']
