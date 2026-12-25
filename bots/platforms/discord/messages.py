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
    The messages of Discord : how a message addresses the people of its channel (`addressing`), the name of an author
    (`get_username`), the scopes of a room (`room_scopes`) and the split of a long answer (`split_message`).
"""

import re

# the longest message Discord accepts (in characters) : a longer text is sent in several messages (`split_message`)
MAX_LENGTH  = 2000
# the room kept in a part for the fence of a code block closed at its end and opened again in the next one
FENCE_ROOM  = 32

def get_username(user):
    """ The name of `user` : its nickname, else its global name, else its username — without digits when some letters
        remain """
    name = getattr(user, 'nick', None) or getattr(user, 'global_name', None) or getattr(user, 'name', None) or ''
    letters = ''.join([c for c in name if not c.isdigit()]).strip()
    return letters or name or str(getattr(user, 'id', ''))

def room_scopes(channel):
    """ The scopes of the Discord `channel` as a room (see `DiscordPlatform`) : `[]` for a thread, a DM or a group DM """
    import discord

    guild = getattr(channel, 'guild', None)
    if channel is None or guild is None or isinstance(channel, discord.Thread): return []
    scopes = ['discord:guild:{}'.format(guild.id), 'discord:channel:{}'.format(channel.id)]
    category = getattr(channel, 'category_id', None)
    if category is not None: scopes.append('discord:category:{}'.format(category))
    everyone = channel.permissions_for(guild.default_role)
    if not everyone.view_channel: scopes.append('discord:private:{}'.format(guild.id))
    return scopes

def split_message(text, limit = MAX_LENGTH):
    """ `text` in parts of at most `limit` characters, cut at a paragraph, else a line, a sentence, a word : a code
        block left open at the end of a part is closed there and opened again (its fence) at the start of the next """
    text, parts = (text or '').strip(), []
    while text:
        if len(text) <= limit:
            parts.append(text)
            break
        cut = _cut(text, limit - FENCE_ROOM)
        part, text = text[: cut].rstrip(), text[cut :].lstrip()
        fences = re.findall(r'```[^\s`]{0,16}', part)
        if len(fences) % 2:
            part += '\n```'
            text = fences[-1] + '\n' + text
        parts.append(part)
    return parts

def addressing(message, agent):
    """ How the `discord.Message` `message` addresses the people of its channel (the fields of `Message`) : the bot user
        `agent` mentioned (itself, or its own role, the one Discord gives a bot), the message replied to written by it,
        the other users mentioned, the author replied to """
    agent_id = str(agent.id) if agent is not None else None
    mentioned = [str(user.id) for user in getattr(message, 'mentions', None) or ()]
    agent_role = any(_is_role_of(role, agent_id) for role in getattr(message, 'role_mentions', None) or ())
    reference = getattr(message, 'reference', None)
    replied   = getattr(reference, 'resolved', None) if reference is not None else None
    author    = getattr(replied, 'author', None)
    reply_to  = str(author.id) if author is not None else None
    return {
        'mentions_agent'    : agent_id is not None and (agent_id in mentioned or agent_role),
        'reply_to_agent'    : agent_id is not None and reply_to == agent_id,
        'mentions'  : [user for user in mentioned if user != agent_id],
        'reply_to'  : reply_to
    }

def _cut(text, limit):
    """ Where to cut `text` before `limit` : the last paragraph, line, sentence or word ending in its second half """
    window = text[: limit + 1]
    for pattern in (r'\n\s*\n', r'\n', r'[.!?…](?=\s)', r'\s'):
        ends = [match.end() for match in re.finditer(pattern, window)]
        ends = [end for end in ends if limit // 2 <= end <= limit]
        if ends: return ends[-1]
    return limit

def _is_role_of(role, bot_id):
    """ Whether `role` is the own role of the bot `bot_id` (its tags : the role Discord gives a bot) """
    tag = getattr(getattr(role, 'tags', None), 'bot_id', None)
    return bot_id is not None and tag is not None and str(tag) == bot_id
