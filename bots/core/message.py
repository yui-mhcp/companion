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
    `Message` : a message received by a bot, normalized by its platform, and what it tells of its conversation.
"""

import time

from typing import Any
from dataclasses import dataclass, field

# the kinds of a conversation (`Conversation.kind` of `models.nlu.conversations`) : a DM, or a room of several people
DM_KIND     = 'dm'
GROUP_KIND  = 'group'

# the separator of the key of an inner conversation within its channel (`channel_key`), and of its conversation within
# the conversation of its channel (`Bot.conversation_key`)
INNER_SEPARATOR = '~'

@dataclass
class Message:
    """
        A message of a platform (`Platform.name`), or a command / input of a client

        Arguments :
            - context   : the raw object of the platform (e.g. a `discord.Message`, a `WebSession`)
            - text      : its text
            - user / user_id    : the display name and the id of its author on its platform
            - username  : the handle of its author, when it differs from its display name (e.g. a Discord username)
            - channel / channel_id, server / server_id  : where it was sent
            - is_dm     : whether it is a direct message
            - files     : the attachments of the platform, saved by the `DocumentManager`
            - platform  : the platform of the message (`web`, `discord`, …) : with `user_id`, the account of its author
            - mentions_agent / reply_to_agent / mentions / reply_to : how it addresses the people of its channel (a
              mention of the bot, a reply to the bot, the ids of the mentioned users, the author it replies to),
              filled by the platforms that know it
            - data      : a raw payload consumed by a feature (e.g. the PCM of a push-to-talk), never saved as a file
            - inner     : the name of the **inner conversation** of its channel it belongs to (`None` : the conversation
              of the channel itself) — a place of conversation anchored in the conversation of its channel (e.g. a
              workshop opened by a tool of the agent), with the audience of its channel : its exchanges, its lock and
              its history are its own (`channel_key`, `Bot.conversation_key`), its files and its readers those of its
              channel
            - agent     : the id of the agent who wrote it (an agent member of an inner conversation, e.g.
              `agent:claude`), `None` : a person. Its account (`user_id`) is the one of its channel
    """
    context : Any

    text    : str
    timestamp   : float = field(default_factory = time.time)

    user    : str   = None
    user_id : str   = None

    channel : str   = None
    channel_id  : str   = None

    server  : str   = None
    server_id   : str   = None

    is_dm   : bool  = False
    files   : list  = field(default_factory = list)
    platform    : str   = None
    username    : str   = None

    mentions_agent  : bool  = False
    reply_to_agent  : bool  = False
    mentions    : list  = field(default_factory = list)
    reply_to    : str   = None

    data    : dict  = field(default_factory = dict)
    inner   : str   = None
    agent   : str   = None

def channel_key(origin):
    """ The key of the exchanges of `origin` : its `channel_id`, or `{channel_id}~{inner}` in an inner conversation """
    inner = getattr(origin, 'inner', None)
    if inner is None: return origin.channel_id
    return '{}{}{}'.format(origin.channel_id, INNER_SEPARATOR, inner)

def conversation_kind(origin):
    """ The kind of the conversation of a message `origin` : a DM, else a room """
    return DM_KIND if getattr(origin, 'is_dm', False) else GROUP_KIND

def room_name(origin):
    """ A readable name of the room of `origin` (« server / #channel »), `None` for a DM or an unnamed channel """
    if origin is None or getattr(origin, 'is_dm', False): return None
    channel, server = getattr(origin, 'channel', None), getattr(origin, 'server', None)
    if not channel: return None
    return '{} / #{}'.format(server, channel) if server else '#{}'.format(channel)
