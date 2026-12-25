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
    `SpeechRule` : the **decision of speech** of an agent on a chat platform — whether a message calls for an answer.
    In a room, every message is not for the agent : it answers when it is addressed, and stays silent otherwise. The
    rule is deterministic (no model call), and the message it leaves is not given to the model.

    The agent answers (the name of the rule that retained the message) :
        - `dm`      : a direct message (a conversation of a single user) ;
        - `mention` : a message mentioning the agent (`Message.mentions_agent`, filled by the platform) ;
        - `reply`   : a reply of the platform to a message of the agent (`Message.reply_to_agent`) ;
        - `name`    : a message opening with a name of the agent, possibly after a call (« Totoro, … », « Dis Totoro … ») —
          for a message of an agent, its last paragraph as well (« Anna, it is ready. ⏎⏎ Totoro, try it. ») ;
        - `thread`  : the thread of the exchange — the message of the interlocutor of the agent (the user it has just
          answered) that **directly** follows its answer, within `thread_window` seconds, without addressing someone
          else (a mention of another user, a reply to another one's message, the name of another recent speaker). The
          thread is broken as soon as someone else speaks in between, or beyond the delay : an explicit address is then
          needed again. A message of someone else arriving while the agent answers breaks it as well : the answer does
          not open the thread then (`answered(since = …)`).

    The state of a channel is kept by its key (`message.channel_key` : an inner conversation of a channel has its own),
    and the author of a message is its agent when an agent wrote it (`Message.agent`, e.g. a coding agent taking part in
    an inner conversation) : a speaker like the others, whose name breaks the thread of an exchange. A message of an
    agent is answered only when it addresses the agent explicitly (a mention, a reply, its name), never by the thread
    of an exchange : two agents never answer each other for ever.

    The **kind** of the speech (`decide(kind = …)`) is the one of the conversation of the message by default (a DM : the
    rule `dm`) : the caller gives it for an inner conversation (a single person : `dm`, several speakers : a room).

    A **pause** (`pause`, e.g. the command `pause` of `TextChat`) breaks the thread of a channel : the agent answers
    there only when it is addressed again (a mention, a reply, its name), its answer in progress, if any, opening no
    thread. Nothing else changes : the messages it leaves are heard as before, and an address resumes the exchange.

    The state of each channel is kept here (its last message, the interlocutor of the agent, its recent speakers) :
    every message of the channel goes through `decide`, every answer of the agent through `answered`. Each decision is
    logged by its metadata only (the rule, the ids, the time, the length), never the text of the message.
"""

import re
import time
import logging

from dataclasses import dataclass, field
from typing import Any, Dict

from ..core.message import DM_KIND, GROUP_KIND, channel_key
from ..core.names import normalize

logger = logging.getLogger(__name__)

# the rules retaining a message (`SpeechRule.decide`), `None` : the agent stays silent
DM      = 'dm'
MENTION = 'mention'
REPLY   = 'reply'
NAME    = 'name'
THREAD  = 'thread'

# the words that may precede the name of the agent in a call (« Dis Totoro », « Hey Totoro »), normalized (no accent)
CALLS   = ('dis', 'he', 'hey', 'eh', 'oh', 'ok', 'okay', 'salut', 'coucou', 'bonjour', 'bonsoir', 'hello', 'hi', 'yo', 'say')

# how long the thread of an exchange lasts after an answer of the agent, in seconds
THREAD_WINDOW   = 300.

# the recent speakers of a channel kept (their names break the thread of an exchange)
MAX_SPEAKERS    = 32

@dataclass
class _Channel:
    """ The state of a channel : its last message (`last_user`, `last_time`, `last_is_agent`), the interlocutor of the
        agent (the user of its last answer), the time of its last pause, the names of its recent speakers
        `{user_id : name}` """
    last_user       : Any   = None
    last_time       : float = None
    last_is_agent   : bool  = False
    interlocutor    : Any   = None
    paused          : float = None
    speakers        : Dict[str, str]    = field(default_factory = dict)

class SpeechRule:
    """
        Arguments :
            - names : the names of the agent (« Totoro ») : a message opening with one of them is addressed to it
            - calls : the words that may precede its name (see `CALLS`, compared without case nor accent)
            - thread_window : how long the thread of an exchange lasts after an answer, in seconds (`None` : no thread)
    """
    def __init__(self, names = (), *, calls = CALLS, thread_window = THREAD_WINDOW):
        if isinstance(names, str): names = [names]
        self.names  = [name for name in names if name]
        self.calls  = tuple(calls)
        self.thread_window  = thread_window

        self._channels  = {}
        self._pattern   = _opening_pattern(self.names, self.calls) if self.names else None

    def __repr__(self):
        return '<SpeechRule names={} thread_window={}>'.format(self.names, self.thread_window)

    def decide(self, message, now = None, *, kind = None):
        """ The rule retaining `message` (see the module docstring), `None` : the agent stays silent — the message joins
            the state of its channel either way. `kind` : the kind of the speech (`dm` / `group`, `None` : the kind of
            the conversation of the message) """
        now     = now if now is not None else (getattr(message, 'timestamp', None) or time.time())
        key     = channel_key(message)
        channel = self._channel(key)
        author  = author_of(message)
        rule    = self._rule(message, channel, now, kind)

        channel.last_user, channel.last_time, channel.last_is_agent = author, now, False
        if message.user:
            channel.speakers.pop(author, None)
            channel.speakers[author] = message.user
            while len(channel.speakers) > MAX_SPEAKERS: channel.speakers.pop(next(iter(channel.speakers)))

        logger.info('[speech] channel {} : message of {} ({} chars) -> {}'.format(
            key, author, len(message.text or ''), rule or 'silent'
        ))
        return rule

    def answered(self, channel_id, user_id, now = None, *, since = None):
        """ The agent has answered `user_id` (its author, see `author_of`) in `channel_id` (the key of the channel, see
            `message.channel_key`) at `now` (the message it answered being of time `since`) : the
            user is its interlocutor, and the thread opens — unless someone else spoke after `since`, or the channel was
            paused since (while the agent was answering : the thread is broken, an explicit address is needed again) """
        channel = self._channel(channel_id)
        spoken  = (
            not channel.last_is_agent and channel.last_time is not None and channel.last_time > since
            and channel.last_user is not None and channel.last_user != str(user_id)
        ) if since is not None else False
        interrupted = spoken or (since is not None and channel.paused is not None and channel.paused >= since)
        channel.interlocutor = str(user_id) if user_id is not None else None
        if interrupted: return
        channel.last_user, channel.last_time, channel.last_is_agent = None, now if now is not None else time.time(), True

    def pause(self, channel_id, user_id = None, now = None):
        """ `user_id` pauses the agent in `channel_id` at `now` : the thread is broken (see the module docstring) """
        channel = self._channel(channel_id)
        channel.paused  = now if now is not None else time.time()
        channel.last_is_agent = False
        logger.info('[speech] channel {} : paused by {}'.format(channel_id, user_id))

    def opens_with_name(self, text):
        """ Whether `text` opens with a name of the agent, possibly after a call (« Totoro, … », « Dis Totoro … ») """
        return bool(self._pattern is not None and text and self._pattern.match(normalize(text)))

    def _rule(self, message, channel, now, kind = None):
        if kind is None: kind = DM_KIND if getattr(message, 'is_dm', False) else GROUP_KIND
        if kind == DM_KIND:                         return DM
        if getattr(message, 'mentions_agent', False): return MENTION
        if getattr(message, 'reply_to_agent', False): return REPLY
        if self.opens_with_name(message.text):      return NAME
        if getattr(message, 'agent', None) is not None and self.opens_with_name(last_paragraph(message.text)): return NAME
        # an agent is answered when it addresses the agent explicitly only
        if getattr(message, 'agent', None) is None and self._in_thread(message, channel, now): return THREAD
        return None

    def _in_thread(self, message, channel, now):
        """ Whether `message` continues the exchange of the agent with its interlocutor (see the module docstring) """
        if self.thread_window is None or not channel.last_is_agent or channel.last_time is None: return False
        if channel.interlocutor is None or author_of(message) != channel.interlocutor: return False
        if now - channel.last_time > self.thread_window: return False
        return not self._addresses_another(message, channel)

    def _addresses_another(self, message, channel):
        """ Whether `message` addresses someone else than the agent : a mention of another user, a reply to another one's
            message, or the name of another recent speaker """
        author = author_of(message)
        if any(str(user) != author for user in getattr(message, 'mentions', None) or ()): return True
        reply_to = getattr(message, 'reply_to', None)
        if reply_to is not None and str(reply_to) != author: return True

        text   = normalize(message.text or '')
        others = [name for user, name in channel.speakers.items() if user != author and name]
        return any(re.search(r'\b{}\b'.format(re.escape(normalize(name))), text) for name in others)

    def _channel(self, channel_id):
        key = str(channel_id)
        if key not in self._channels: self._channels[key] = _Channel()
        return self._channels[key]

def last_paragraph(text):
    """ The last paragraph of `text` (its paragraphs separated by an empty line), `''` : none """
    paragraphs = [part.strip() for part in re.split(r'\n\s*\n', text or '') if part.strip()]
    return paragraphs[-1] if paragraphs else ''

def author_of(message):
    """ The author of `message` for the decision of speech : its agent (`Message.agent`), else its user """
    agent = getattr(message, 'agent', None)
    return str(agent) if agent is not None else str(message.user_id)

def _opening_pattern(names, calls):
    """ The pattern of a text opening with one of `names`, possibly after one of `calls` """
    names = '|'.join(re.escape(normalize(name)) for name in sorted(names, key = len, reverse = True))
    calls = '|'.join(re.escape(normalize(call)) for call in calls)
    return re.compile(r'^\W*(?:(?:{})\W+)?(?:{})\b'.format(calls, names) if calls else r'^\W*(?:{})\b'.format(names))
