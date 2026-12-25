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
    `DiscordRooms` : the rooms of an agent on Discord, administered by its admins — each room a **private** channel of a
    server (`@everyone` cannot see it), with the agent, the admin who creates it and its guests, in one category.

    The operations (`create_room`, `give_access`, `take_access`, `give_name`, each one answering the admin) :
        - a new room in the category (created when missing), its guests given its access. Its description is the topic
          of the channel and its entry of the table `channels` ; the names of the guests join the table `names` (an
          existing or a reserved name kept, and told). A notice welcomes the guests : who is there, how to address the
          agent, that the admin may read the conversation again and step in, and how to pause the agent (the command
          `pause` of `TextChat`) — sent as is, never by the model (the agent never reads its own messages) ;
        - in a room of the agent, the access given to members (the new ones welcomed as in a new room) or taken back
          (neither from the agent nor from an admin) ;
        - the name given to the model for a member (the table `names`, `Bot.update_tables`).

    A provider of the bot (`Bot(features = [...])`, like a feature) with two faces, on Discord only, for the admins only :
        - the **slash commands** (`app_commands`, registered by `DiscordPlatform` on each of its servers) : `/room`, `/invite`,
          `/remove`, `/name`. Their members are options of Discord, chosen among every member of the server (not only
          the members of the channel), their answer is seen by the admin only, and they never reach the agent : no
          admission, no conversation ;
        - the **text commands** (`@command(platform = 'discord')`), in a DM or a channel the admin is admitted in :
          `room <name> @guest … [description…]`, `invite @x …` / `remove @x …` (in the room), `name @x <name…>`. A member
          is a mention `<@id>`, an id, or `@Name` (its nickname, global name or username, found in the server : in a
          DM, the only server of the agent).

    The bot needs the permissions *Manage Channels* (to create a room) and *Manage Roles* (to change the access to one).
"""

import re
import logging

from dataclasses import dataclass

from ...core import Translation, command
from ...core.names import normalize
from .messages import get_username

logger = logging.getLogger(__name__)

PLATFORM    = 'discord'
# what the agent, the admin and the guests may do in a room
ROOM_PERMISSIONS    = ('view_channel', 'send_messages', 'read_message_history', 'attach_files', 'add_reactions')
# a member in the raw text of a command : its mention (`<@123>`, `<@!123>`) or its id (a snowflake)
MEMBER_REF  = re.compile(r'^(?:<@!?(\d+)>|(\d{15,21}))$')
# how many members a slash command takes (Discord has no variadic option)
MAX_MEMBERS = 5
# the longest description of a slash command or of an option on Discord
MAX_DESCRIPTION = 100

DEFAULT_CATEGORY    = Translation(
    en  = "{agent}'s rooms",
    fr  = 'Salons de {agent}'
)

NO_GUILD_MESSAGE    = Translation(
    en  = 'I cannot tell which server : write this command in a channel of the server.',
    fr  = 'Je ne sais pas de quel serveur il s\'agit : écris cette commande dans un salon du serveur.'
)
ROOM_USAGE_MESSAGE  = Translation(
    en  = 'Usage : `.room <name> @guest ... [description]`',
    fr  = 'Usage : `.room <nom> @invité ... [description]`'
)
INVITE_USAGE_MESSAGE    = Translation(
    en  = 'Usage : `.{command} @member ...`, in a room',
    fr  = 'Usage : `.{command} @membre ...`, dans un salon'
)
NAME_USAGE_MESSAGE  = Translation(
    en  = 'Usage : `.name @member <name>`',
    fr  = 'Usage : `.name @membre <nom>`'
)
UNKNOWN_MEMBERS_MESSAGE = Translation(
    en  = 'Nobody on the server is named {names} : mention them.',
    fr  = 'Personne sur le serveur ne s\'appelle {names} : mentionne-les.'
)
AMBIGUOUS_MEMBERS_MESSAGE   = Translation(
    en  = 'Several members are named {names} : mention them.',
    fr  = 'Plusieurs membres s\'appellent {names} : mentionne-les.'
)
ROOM_EXISTS_MESSAGE = Translation(
    en  = 'The room {channel} exists already.',
    fr  = 'Le salon {channel} existe déjà.'
)
ROOM_CREATED_MESSAGE    = Translation(
    en  = 'Room {channel} created with {guests}.',
    fr  = 'Salon {channel} créé avec {guests}.'
)
NO_GUEST    = Translation(
    en  = 'no guest',
    fr  = 'aucun invité'
)
NAMES_SKIPPED_MESSAGE   = Translation(
    en  = 'These names were not kept (already the name of someone else, or of {agent}) : {names}. Give them one with `.name @member <name>`.',
    fr  = 'Ces noms n\'ont pas été gardés (déjà le nom de quelqu\'un d\'autre, ou de {agent}) : {names}. Donne-leur un nom avec `.name @membre <nom>`.'
)
NOT_A_ROOM_MESSAGE  = Translation(
    en  = 'This channel is not a room of {agent}.',
    fr  = 'Ce salon n\'est pas un salon de {agent}.'
)
INVITED_MESSAGE = Translation(
    en  = '{members} can now take part in this room.',
    fr  = '{members} peuvent maintenant participer à ce salon.'
)
REMOVED_MESSAGE = Translation(
    en  = '{members} no longer have access to this room.',
    fr  = '{members} n\'ont plus accès à ce salon.'
)
NOT_REMOVED_MESSAGE = Translation(
    en  = '{members} cannot be removed (the agent or an admin).',
    fr  = '{members} ne peuvent pas être retirés (l\'agent ou un admin).'
)
NAMED_MESSAGE   = Translation(
    en  = '{member} is now named {name}.',
    fr  = '{member} s\'appelle maintenant {name}.'
)
NAME_REFUSED_MESSAGE    = Translation(
    en  = 'This name was not given : {error}',
    fr  = 'Ce nom n\'a pas été donné : {error}'
)
FORBIDDEN_MESSAGE   = Translation(
    en  = 'A permission of the server is missing ({error}) : I need Manage Channels and Manage Roles.',
    fr  = 'Il me manque une permission du serveur ({error}) : j\'ai besoin de Gérer les salons et Gérer les rôles.'
)
UNAUTHORIZED_MESSAGE    = Translation(
    en  = 'This command is reserved to the admins of {agent}.',
    fr  = 'Cette commande est réservée aux admins de {agent}.'
)
FAILED_MESSAGE  = Translation(
    en  = 'The command failed : {error}',
    fr  = 'La commande a échoué : {error}'
)
WELCOME_MESSAGE = Translation(
    en  = 'Welcome {guests} ! Here you talk with {agent} and {admin}. To talk to {name}, mention {agent} or start your message with « {name} ». {admin} may read this conversation again and step in if there is a problem. If you have a question about {name}, you can tag {admin}, or write `.pause` to pause {agent}.',
    fr  = 'Bienvenue {guests} ! Ici, vous parlez avec {agent} et {admin}. Pour vous adresser à {name}, mentionnez {agent} ou commencez votre message par « {name} ». {admin} peut relire cette conversation et intervenir en cas de problème. Si vous avez une question sur {name}, vous pouvez taguer {admin}, ou écrire `.pause` pour mettre {agent} en pause.'
)

# the texts of the slash commands and of their options (at most `MAX_DESCRIPTION` characters)
SLASH_TEXTS = {
    'room'      : Translation(en = 'Create a private room of the agent with its guests', fr = 'Crée un salon privé de l\'agent avec ses invités'),
    'invite'    : Translation(en = 'Give members access to a room of the agent', fr = 'Donne accès à un salon de l\'agent'),
    'remove'    : Translation(en = 'Take back the access of members to a room of the agent', fr = 'Retire l\'accès à un salon de l\'agent'),
    'name'      : Translation(en = 'Give a member the name the agent knows them by', fr = 'Donne à un membre le nom sous lequel l\'agent le connaît'),
    'room_name' : Translation(en = 'The name of the channel', fr = 'Le nom du salon'),
    'guest'     : Translation(en = 'A guest of the room', fr = 'Un invité du salon'),
    'description'   : Translation(en = 'What the room is (its topic, told to the agent)', fr = 'Ce qu\'est le salon (son sujet, dit à l\'agent)'),
    'member'    : Translation(en = 'A member of the server', fr = 'Un membre du serveur'),
    'channel'   : Translation(en = 'The room (default : this channel)', fr = 'Le salon (par défaut : celui-ci)'),
    'new_name'  : Translation(en = 'The name given to the agent', fr = 'Le nom donné à l\'agent')
}

@dataclass(frozen = True)
class Author:
    """ The admin running a command : its `id`, its `member` on the server (`None` : unknown there) and how a welcome
        names it (`label` : its mention, else its name) """
    id      : str
    label   : str
    member  : object    = None

class DiscordRooms:
    """
        Arguments :
            - category  : the name of the category of the rooms (default : `DEFAULT_CATEGORY`, named after the agent)
    """
    def __init__(self, *, category = None):
        self.category = category
        self.bot    = None

    @property
    def agent(self):
        return getattr(self.bot, 'name', None) or 'Assistant'

    @property
    def lang(self):
        return getattr(self.bot, 'lang', None) or 'en'

    @property
    def category_name(self):
        return self.category or DEFAULT_CATEGORY.format(agent = self.agent)[self.lang]

    def set_bot(self, bot):
        self.bot = bot
        return self

    ##############################
    #       Text commands        #
    ##############################

    @command(name = 'room', admin = True, platform = PLATFORM, description = Translation(
        en  = 'Create a private room with the guests mentioned : `.room <name> @guest ... [description]`',
        fr  = 'Crée un salon privé avec les invités mentionnés : `.room <nom> @invité ... [description]`'
    ))
    async def room(self, message, * _, ** __):
        """ A new room (see the module docstring) """
        name, targets, description = split_command(_raw_text(message), with_name = True)
        if not name: return self.bot.resolve(ROOM_USAGE_MESSAGE)
        guild = self._guild(message)
        if guild is None: return self.bot.resolve(NO_GUILD_MESSAGE)
        guests, error = self._members(guild, targets)
        if error is not None: return error
        return await self.create_room(guild, self._message_author(message, guild), name, guests, description)

    @command(name = 'invite', admin = True, platform = PLATFORM, description = Translation(
        en  = 'Give the members mentioned access to this room : `.invite @member ...`',
        fr  = 'Donne accès à ce salon aux membres mentionnés : `.invite @membre ...`'
    ))
    async def invite(self, message, * _, ** __):
        """ Give the members mentioned the access to the room of `message` """
        channel, members, error = self._room_targets(message, 'invite')
        if error is not None: return error
        return await self.give_access(channel, members, self._message_author(message, channel.guild))

    @command(name = 'remove', admin = True, platform = PLATFORM, description = Translation(
        en  = 'Take back the access of the members mentioned to this room : `.remove @member ...`',
        fr  = 'Retire l\'accès à ce salon aux membres mentionnés : `.remove @membre ...`'
    ))
    async def remove(self, message, * _, ** __):
        """ Take back the access of the members mentioned to the room of `message` """
        channel, members, error = self._room_targets(message, 'remove')
        if error is not None: return error
        return await self.take_access(channel, members, self._message_author(message, channel.guild))

    @command(name = 'name', admin = True, platform = PLATFORM, description = Translation(
        en  = 'Give a member the name the agent knows them by : `.name @member <name>`',
        fr  = 'Donne à un membre le nom sous lequel l\'agent le connaît : `.name @membre <nom>`'
    ))
    async def set_name(self, message, * _, ** __):
        """ The name of the member mentioned in the table `names` (overwritten) """
        _, targets, name = split_command(_raw_text(message))
        if len(targets) != 1 or not name: return self.bot.resolve(NAME_USAGE_MESSAGE)
        guild = self._guild(message)
        if guild is None: return self.bot.resolve(NO_GUILD_MESSAGE)
        members, error = self._members(guild, targets)
        if error is not None: return error
        return await self.give_name(members[0], name)

    ##############################
    #       Slash commands       #
    ##############################

    def app_commands(self, platform):
        """ The slash commands of the rooms (see the module docstring), registered by `platform` (a `DiscordPlatform`) on its
            servers : hidden from the members without *Manage Channels*, refused to anyone but an admin """
        import discord

        from discord import app_commands

        text = lambda key: SLASH_TEXTS[key][self.lang][: MAX_DESCRIPTION]

        @app_commands.command(name = 'room', description = text('room'))
        @app_commands.describe(name = text('room_name'), description = text('description'), ** {
            'guest{}'.format(i) : text('guest') for i in range(1, MAX_MEMBERS + 1)
        })
        async def room(interaction, name : str, guest1 : discord.Member = None, guest2 : discord.Member = None,
                       guest3 : discord.Member = None, guest4 : discord.Member = None, guest5 : discord.Member = None,
                       description : str = None):
            guests = _given(guest1, guest2, guest3, guest4, guest5)
            await self._slash(interaction, lambda author: self.create_room(interaction.guild, author, name, guests, description))

        @app_commands.command(name = 'invite', description = text('invite'))
        @app_commands.describe(channel = text('channel'), ** {
            'member{}'.format(i) : text('member') for i in range(1, MAX_MEMBERS + 1)
        })
        async def invite(interaction, member1 : discord.Member, member2 : discord.Member = None,
                         member3 : discord.Member = None, member4 : discord.Member = None, member5 : discord.Member = None,
                         channel : discord.TextChannel = None):
            members = _given(member1, member2, member3, member4, member5)
            await self._slash(interaction, lambda author: self.give_access(channel or interaction.channel, members, author))

        @app_commands.command(name = 'remove', description = text('remove'))
        @app_commands.describe(channel = text('channel'), ** {
            'member{}'.format(i) : text('member') for i in range(1, MAX_MEMBERS + 1)
        })
        async def remove(interaction, member1 : discord.Member, member2 : discord.Member = None,
                         member3 : discord.Member = None, member4 : discord.Member = None, member5 : discord.Member = None,
                         channel : discord.TextChannel = None):
            members = _given(member1, member2, member3, member4, member5)
            await self._slash(interaction, lambda author: self.take_access(channel or interaction.channel, members, author))

        @app_commands.command(name = 'name', description = text('name'))
        @app_commands.describe(member = text('member'), name = text('new_name'))
        async def name(interaction, member : discord.Member, name : str):
            await self._slash(interaction, lambda author: self.give_name(member, name))

        return [_admin_only(command) for command in (room, invite, remove, name)]

    async def _slash(self, interaction, operation):
        """ Run `operation(author)` (an operation of the rooms) for the author of the slash command `interaction` :
            refused to anyone but an admin, acknowledged at once (Discord waits 3 seconds at most), answered to the
            admin only """
        import discord

        if not self._is_admin(interaction.user):
            logger.info('[rooms] slash command of {} refused : not an admin'.format(interaction.user.id))
            return await interaction.response.send_message(self.bot.resolve(UNAUTHORIZED_MESSAGE, agent = self.agent), ephemeral = True)

        await interaction.response.defer(ephemeral = True, thinking = True)
        try:
            answer = await operation(Author(str(interaction.user.id), interaction.user.mention, interaction.user))
        except Exception as e:
            logger.error('[rooms] The slash command {} failed : {}'.format(_command_name(interaction), repr(e)), exc_info = e)
            answer = self.bot.resolve(FAILED_MESSAGE, error = e)
        await interaction.followup.send(answer, ephemeral = True, allowed_mentions = discord.AllowedMentions.none())

    ##############################
    #         Operations         #
    ##############################

    async def create_room(self, guild, author, name, guests, description = None):
        """ The room `name` of `guild`, open to the agent, to `author` (an `Author`) and to the members `guests` (the
            bots left out), its `description` the topic of the channel and its entry of the table `channels`, the guests
            named and welcomed : the answer to the admin """
        import discord

        guests = [member for member in guests if not member.bot and member != author.member]
        try:
            category = await self._category(guild)
            channel_name = name.lower()
            existing = next((c for c in category.text_channels if c.name == channel_name), None)
            if existing is not None: return self.bot.resolve(ROOM_EXISTS_MESSAGE, channel = existing.mention)

            members = [author.member] + guests if author.member is not None else guests
            channel = await guild.create_text_channel(
                channel_name,
                category    = category,
                topic       = description or None,
                overwrites  = room_overwrites(guild, members),
                reason      = 'room created by {}'.format(author.id)
            )
        except discord.Forbidden as e:
            return self.bot.resolve(FORBIDDEN_MESSAGE, error = e)

        skipped = await self._name_guests(guests)
        if description: await self.bot.update_tables(channels = {str(channel.id) : description})
        await self._welcome(channel, guests, author)

        logger.info('Room {} created by {} with {} guests'.format(channel.id, author.id, len(guests)))
        answer = self.bot.resolve(ROOM_CREATED_MESSAGE,
            channel = channel.mention, guests = _mentions(guests) if guests else NO_GUEST[self.lang]
        )
        return answer + self._skipped(skipped)

    async def give_access(self, channel, members, author):
        """ The access to the room `channel` given to `members` (the bots left out), named, the members who had none
            welcomed : the answer to the admin """
        import discord

        if not is_agent_room(channel, self.category_name): return self.bot.resolve(NOT_A_ROOM_MESSAGE, agent = self.agent)
        members = [member for member in members if not member.bot]
        newcomers = [member for member in members if not has_access(channel, member)]
        try:
            for member in members:
                await channel.set_permissions(member, overwrite = _allow(), reason = 'invited by {}'.format(author.id))
        except discord.Forbidden as e:
            return self.bot.resolve(FORBIDDEN_MESSAGE, error = e)

        skipped = await self._name_guests(members)
        await self._welcome(channel, newcomers, author)
        return self.bot.resolve(INVITED_MESSAGE, members = _mentions(members)) + self._skipped(skipped)

    async def take_access(self, channel, members, author):
        """ The access to the room `channel` taken back from `members` — never from the agent nor from an admin : the
            answer to the admin """
        import discord

        if not is_agent_room(channel, self.category_name): return self.bot.resolve(NOT_A_ROOM_MESSAGE, agent = self.agent)
        kept    = [member for member in members if member == channel.guild.me or self._is_admin(member)]
        members = [member for member in members if member not in kept]
        try:
            for member in members:
                await channel.set_permissions(member, overwrite = None, reason = 'removed by {}'.format(author.id))
        except discord.Forbidden as e:
            return self.bot.resolve(FORBIDDEN_MESSAGE, error = e)

        answers = []
        if members: answers.append(self.bot.resolve(REMOVED_MESSAGE, members = _mentions(members)))
        if kept:    answers.append(self.bot.resolve(NOT_REMOVED_MESSAGE, members = _mentions(kept)))
        return '\n'.join(answers)

    async def give_name(self, member, name):
        """ The name of `member` in the table `names` (overwritten ; refused when it is the name of someone else or of
            the agent) : the answer to the admin """
        try:
            await self.bot.update_tables(names = {str(member.id) : name})
        except ValueError as e:
            return self.bot.resolve(NAME_REFUSED_MESSAGE, error = e)
        return self.bot.resolve(NAMED_MESSAGE, member = member.mention, name = name)

    ##############################
    #          Helpers           #
    ##############################

    def _guild(self, message):
        """ The server of `message`, else (a DM) the only server of the client of its platform """
        guild = getattr(getattr(message, 'context', None), 'guild', None)
        if guild is not None: return guild
        client = getattr(self.bot.platform_of(message), 'client', None)
        guilds = list(getattr(client, 'guilds', None) or [])
        return guilds[0] if len(guilds) == 1 else None

    def _message_author(self, message, guild):
        """ The `Author` of the text command `message` (its member in `guild`, when it is one) """
        member = guild.get_member(int(message.user_id)) if str(message.user_id).isdigit() else None
        return Author(str(message.user_id), member.mention if member is not None else message.user, member)

    def _members(self, guild, targets):
        """ `(members, error)` : the members of `guild` the `targets` of a text command name (`split_command`) """
        members, unknown, ambiguous = resolve_members(guild, targets)
        if unknown:     return [], self.bot.resolve(UNKNOWN_MEMBERS_MESSAGE, names = ', '.join(unknown))
        if ambiguous:   return [], self.bot.resolve(AMBIGUOUS_MEMBERS_MESSAGE, names = ', '.join(ambiguous))
        return members, None

    def _room_targets(self, message, command):
        """ `(channel, members, error)` of a text command run in a channel of a server on the members it names (the
            operation checks that the channel is a room of the agent) """
        channel = getattr(getattr(message, 'context', None), 'channel', None)
        guild   = getattr(channel, 'guild', None)
        if guild is None: return channel, [], self.bot.resolve(NOT_A_ROOM_MESSAGE, agent = self.agent)
        _, targets, _ = split_command(_raw_text(message))
        if not targets: return channel, [], self.bot.resolve(INVITE_USAGE_MESSAGE, command = command)
        members, error = self._members(guild, targets)
        return channel, members, error

    async def _category(self, guild):
        """ The category of the rooms in `guild`, created (private) when missing """
        import discord

        for category in guild.categories:
            if category.name == self.category_name: return category
        return await guild.create_category(self.category_name, overwrites = {
            guild.default_role : discord.PermissionOverwrite(view_channel = False), guild.me : _allow()
        }, reason = 'the rooms of {}'.format(self.agent))

    async def _welcome(self, channel, members, author):
        """ The welcome of `members` in the room `channel` (see the module docstring), notifying them only """
        import discord

        if not members: return
        await channel.send(self.bot.resolve(WELCOME_MESSAGE,
            guests  = _mentions(members),
            agent   = channel.guild.me.mention,
            admin   = author.label,
            name    = self.agent
        ), allowed_mentions = discord.AllowedMentions(everyone = False, roles = False, users = list(members)))

    async def _name_guests(self, members):
        """ The names of the `members` added to the table `names` (an existing one kept) : the names skipped """
        if not members: return {}
        result = await self.bot.update_tables(
            names = {str(member.id) : get_username(member) for member in members}, overwrite = False
        )
        return (result or {}).get('skipped', None) or {}

    def _skipped(self, skipped):
        if not skipped: return ''
        return '\n' + self.bot.resolve(NAMES_SKIPPED_MESSAGE,
            agent = self.agent, names = ', '.join('<@{}> ({})'.format(user_id, name) for user_id, name in skipped.items())
        )

    def _is_admin(self, member):
        return self.bot.is_admin_account(PLATFORM, str(member.id))

def split_command(text, *, with_name = False):
    """
        `(name, targets, rest)` of the raw text of a command : its first word after the command when `with_name` (the
        name of a room), then the members it names at its start (a mention `<@id>`, an id or `@Name`), then the rest of
        its text
    """
    words = (text or '').split()[1 :]
    name  = words.pop(0) if with_name and words else None
    targets = []
    while words and (MEMBER_REF.match(words[0]) or (words[0].startswith('@') and len(words[0]) > 1)):
        targets.append(words.pop(0))
    return name, targets, ' '.join(words)

def resolve_members(guild, targets):
    """ `(members, unknown, ambiguous)` : the members of `guild` named by `targets` (a mention `<@id>`, an id, or `@Name`
        compared without case nor accents with their nickname, global name and username) """

    members, unknown, ambiguous = [], [], []
    for target in targets:
        match = MEMBER_REF.match(target)
        if match:
            member = guild.get_member(int(match.group(1) or match.group(2)))
            if member is None: unknown.append(target)
            elif member not in members: members.append(member)
            continue
        key = normalize(target[1 :])
        found = [
            member for member in guild.members
            if key in {normalize(n) for n in (member.name, getattr(member, 'global_name', None), member.display_name) if n}
        ]
        if not found:       unknown.append(target)
        elif len(found) > 1: ambiguous.append(target)
        elif found[0] not in members: members.append(found[0])
    return members, unknown, ambiguous

def room_overwrites(guild, members):
    """ The permissions of a room : hidden from `@everyone`, open to the agent and to `members` """
    import discord

    overwrites = {guild.default_role : discord.PermissionOverwrite(view_channel = False), guild.me : _allow()}
    for member in members: overwrites[member] = _allow()
    return overwrites

def is_agent_room(channel, category_name):
    """ Whether `channel` is a room of the agent : a private channel of its category """
    guild    = getattr(channel, 'guild', None)
    category = getattr(channel, 'category', None)
    if guild is None or category is None or category.name != category_name: return False
    return not channel.permissions_for(guild.default_role).view_channel

def has_access(channel, member):
    """ Whether `member` was given the access to the room `channel` (its own overwrite) """
    return channel.overwrites_for(member).view_channel is True

def _allow():
    import discord
    return discord.PermissionOverwrite(** {permission : True for permission in ROOM_PERMISSIONS})

def _admin_only(command):
    """ The slash command `command` of a server only, hidden from the members without *Manage Channels* (a default the
        server may change : `_slash` checks the admins anyway) """
    from discord import app_commands

    return app_commands.guild_only()(app_commands.default_permissions(manage_channels = True)(command))

def _given(* members):
    """ The members given as options of a slash command, once each, in order """
    return list(dict.fromkeys(member for member in members if member is not None))

def _mentions(members):
    return ', '.join(member.mention for member in members)

def _command_name(interaction):
    return getattr(getattr(interaction, 'command', None), 'name', None)

def _raw_text(message):
    """ The raw text of a message of Discord (its mentions `<@id>` kept), else its text """
    return getattr(getattr(message, 'context', None), 'content', None) or getattr(message, 'text', '') or ''
