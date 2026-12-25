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
    The turns of a session, as the memories see them (pure helpers, read-only).

    A **turn** is opened by a user message and holds the messages following it, up to the next
    user message (the agent's answer, and any non-user message). The **copies** of a resumed
    session (`Message.copied_from`) are not turns : they were already turns of the original
    session (no `turn_end` is ever emitted for them). Neither are the **heard** messages
    (`Message.heard`, recorded by `BaseLLM.observe` : what the agent listened to in a room without
    answering it).

    An **exchange** is a turn with the heard messages before it : the heard messages, the message
    addressed to the agent and its answer (`group_turns`, `exchanges`). Its key is the message of its
    turn, else (heard messages left without answer, at the end of a session) its first message
    (`exchange_key`). A session without heard message has exactly one exchange per turn.

    Also : the visible text of a message (`message_text`, a `Message` or a message `dict`) and its
    length in tokens (`TokenCounter`, the budgets of the memories), and the names of the speakers :
    the user of a turn (`turn_user`, `last_user_name`) and the agent (`turn_agent`, the `agent` kwarg
    of the turn, symmetrical to its `user` ; `DEFAULT_AGENT` when none is given) ; the settings of the
    last turns, read back by a rebuilt memory (`last_user_metadata`).
"""

from ...conversations import HEARD, content_text

# the estimated number of characters per token, without tokenizer (`TokenCounter`)
CHARS_PER_TOKEN = 4

# the name of the agent in the prompts of the memories when none is given (`turn_agent`, `MemoryTask`)
DEFAULT_AGENT   = 'Assistant'

class TokenCounter:
    """
        The length in tokens of messages, cached by message id (a message never changes once its
        turn is complete) : measured with `tokenizer` (an object with a `tokenize(text)` method),
        else estimated (`CHARS_PER_TOKEN` characters per token). With `measure`
        (`callable(message) -> int`, e.g. `BaseLLM.count_message`), a message is measured as it is
        rendered in the prompt (its tool items, its images) instead of its visible text
    """
    def __init__(self, tokenizer = None, measure = None):
        self.tokenizer  = tokenizer
        self.measure    = measure
        self._cache     = {}

    def __repr__(self):
        return '<TokenCounter {} cached={}>'.format(
            'estimated' if self.tokenizer is None else 'tokenizer', len(self._cache)
        )

    def count(self, message):
        """ The number of tokens of `message` : its visible text, or its `measure` """
        key = str(message.id)
        if key not in self._cache:
            self._cache[key] = self.measure(message) if self.measure is not None else self.count_text(message_text(message))
        return self._cache[key]

    def count_text(self, text):
        """ The number of tokens of `text` (not cached) """
        if not text: return 0
        if self.tokenizer is not None: return len(self.tokenizer.tokenize(text))
        return -(-len(text) // CHARS_PER_TOKEN)

def message_get(message, key, default = None):
    """ The field `key` of a `Message` or of a message `dict` """
    if isinstance(message, dict): return message.get(key, default)
    return getattr(message, key, default)

def message_text(message, tool_outputs = True):
    """ The visible text of a `Message` (or message `dict`, or `str`) : multimodal parts and
        reasoning dropped. `tool_outputs` : whether the outputs of the tools given back to the
        memories are part of it (the `VISIBLE` tool results, e.g. the outcome of an inner conversation) """
    if isinstance(message, str): return message
    if not isinstance(message, dict):
        if tool_outputs or not isinstance(message.content, list): return message.text or ''
        content = message.content
    else:
        content = message.get('content', message.get('text', ''))
    if isinstance(content, str): return content
    return content_text([c for c in content if isinstance(c, dict)], visible = tool_outputs)

def is_heard(message):
    """ Whether `message` (a `Message` or a message `dict`) was heard by the agent without being addressed to it """
    if isinstance(message, dict): return bool(message.get(HEARD, None) or (message.get('metadata', None) or {}).get(HEARD, None))
    return bool(getattr(message, HEARD, False))

def is_turn_message(message):
    """ Whether `message` opens a turn : a user message that is neither a copy nor heard """
    return message.role == 'user' and message.copied_from is None and not is_heard(message)

def turn_messages(session):
    """ The user messages opening the turns of `session`, in order """
    return [msg for msg in session.messages if is_turn_message(msg)]

def last_turn_message(session):
    """ The user message of the last turn of `session` (`None` on an empty session) """
    for message in reversed(session.messages):
        if is_turn_message(message): return message
    return None

def turn_of(session, message):
    """ The messages of the turn opened by the user `message` : itself, then the messages
        following it up to the next user message (`[]` if `message` is not in `session`) """
    messages = []
    for msg in session.messages:
        if messages:
            if msg.role == 'user': break
            messages.append(msg)
        elif msg is message:
            messages.append(msg)
    return messages

def answer_of(session, message):
    """ The answer to the user `message` : the last assistant message of its turn — its only one, or the resumption of a
        turn suspended on an inner conversation (`None` if not answered yet) """
    return next((msg for msg in reversed(turn_of(session, message)[1 :]) if msg.role == 'assistant'), None)

def history_before(session, message):
    """ The session messages preceding `message` (a copy, snapshot for a worker) """
    history = []
    for msg in session.messages:
        if msg is message: break
        history.append(msg)
    return history

def turn_agent(turn):
    """ The name of the agent given to `turn` (its `agent` kwarg), `None` if none """
    return (getattr(turn, 'kwargs', None) or {}).get('agent', None) or None

def turn_user(turn):
    """ The name of the user of `turn` : its `user` kwarg, else the `user` of the last user message of
        its session (`None` if none) """
    return (getattr(turn, 'kwargs', None) or {}).get('user', None) or last_user_name(getattr(turn.session, 'messages', None))

def last_user_name(messages):
    """ The `user` of the last user message of `messages` that has one (`None` if none) """
    for message in reversed(list(messages or [])):
        if message_get(message, 'role') == 'user' and message_get(message, 'user'): return message_get(message, 'user')
    return None

def last_user_metadata(session, key):
    """ The `key` metadata of the last user message of `session` that has one (`None` if none) : the
        `lang` / `agent` of the last turns, taken back by a memory rebuilt by `load` """
    for message in reversed(session.messages):
        if message.role == 'user' and message.metadata.get(key, None): return message.metadata[key]
    return None

def group_turns(messages):
    """ `messages` grouped into exchanges : a user message and the messages following it (leading
        non-user messages form a turn of their own), the heard messages joining the exchange that follows them
        (see the module docstring) """
    turns = []
    for msg in messages:
        if not turns or (msg.role == 'user' and not waits_for_turn(turns[-1])): turns.append([msg])
        else:                                                           turns[-1].append(msg)
    return turns

def exchange_key(exchange):
    """ The key message of `exchange` (a group of `group_turns`) : the message of its turn, else its first message """
    return next((msg for msg in exchange if is_turn_message(msg)), exchange[0])

def exchanges(session):
    """ The exchanges of `session`, `{key id : messages}` in order (see `exchange_key`) """
    return {str(exchange_key(group).id) : group for group in group_turns(session.messages)}

def exchange_of(session, message):
    """ The messages of the exchange holding `message` (a `Message` or an id) : the heard messages before its turn,
        then its turn (`[]` if `message` is not in `session`) """
    key = str(getattr(message, 'id', message))
    for group in group_turns(session.messages):
        if any(str(msg.id) == key for msg in group): return group
    return []

def waits_for_turn(group):
    """ Whether `group` (a group of `group_turns`) is made of heard messages only : the exchange still waits for its
        turn (e.g. the heard messages ending a session) """
    return all(msg.role == 'user' and is_heard(msg) for msg in group)

def trailing_heard(session):
    """ The key message of the heard messages ending `session` without answer (`None` : it ends with a turn), the copied
        messages excluded """
    groups = group_turns([msg for msg in session.messages if msg.copied_from is None])
    if not groups or not waits_for_turn(groups[-1]): return None
    return exchange_key(groups[-1])
