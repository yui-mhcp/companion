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

import time
import uuid
import logging

from typing import Dict, Any, Union, List
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# the keys of the `kwargs` of a new message holding its content (see `pop_content`). The `document` items (the mention
# of an attached document, see `Memory.get_content`) come first : the text of the message follows its mention
CONTENT_KEYS    = ('document', 'text', 'image', 'audio', 'video', 'image_url', 'audio_url', 'video_url')

# `type` of the content items that are **not** part of the visible answer : they are kept in
# the log (and re-rendered by the chat templates that support them) but excluded from `text`
REASONING   = 'reasoning'
# the blocks of the tool-calling loop (a call, its result), see `models.nlu.tools.tool_calls`
TOOL_CALL   = 'tool_call'
TOOL_RESULT = 'tool_result'
TOOL_TYPES  = frozenset({TOOL_CALL, TOOL_RESULT})
_HIDDEN_TYPES   = frozenset({REASONING}) | TOOL_TYPES
# the key of a hidden item that is part of the text nonetheless (`content_text`, what the memories see), never of the
# visible answer of its turn nor of the prompts : the outcome of an inner conversation given back to its conversation on
# its resumption (a `tool_result`)
VISIBLE = 'visible'

# the metadata of a user message **heard** by the agent without being addressed to it (see `BaseLLM.observe`) :
# recorded only when true, so that the log of a conversation without any is unchanged
HEARD   = 'heard'

def content_text(content, *, visible = True):
    """
        The visible text of a message `content` (`str` or list of items) : the `text` entries
        of every item (multimodal captions / transcriptions included), **except** the hidden
        ones (the `reasoning`, the tool calls / results) — a hidden item marked `visible` is part of it, unless
        `visible = False` (the answer of a turn). This is what the memories and the selectors see
    """
    if content is None: return ''
    if isinstance(content, str): return content
    return '\n'.join(
        item['text'] for item in content
        if item.get('text', None) and (
            item.get('type', 'text') not in _HIDDEN_TYPES or (visible and item.get(VISIBLE, False))
        )
    )

def content_reasoning(content):
    """ The reasoning of a message `content` (its `reasoning` items), `None` if it has none """
    if not content or isinstance(content, str): return None
    parts = [
        item['text'] for item in content
        if item.get('type', 'text') == REASONING and item.get('text', None)
    ]
    return '\n\n'.join(parts) if parts else None

@dataclass
class Message:
    """
        A `Message` is a simple unit in a conversation.
        It can contain any kind of data (text, image, ...)
        
        Arguments :
            - role      : the role of the message sender ('user', 'assistant', 'system', ...)
            - content   : the message content, either a string (raw text) either a list of items
                          Each item should be a `dict` with a `type` entry
                          - text    : text content, should have a "text" entry
                          - image   : image file, should have a "image" or "image_url" entry
                          - audio   : audio file, should have a "audio" or "audio_url" entry
                          - video   : video file, should have a "video" or "video_url" entry
                          Each of the multimodal content can have a "text" entry used for text-only models (e.g., a caption or the transcription)
                          - reasoning   : the reasoning of the assistant (should have a "text" entry),
                                          stored before its answer. It is **excluded** from `text`
                                          (see `reasoning`) : the memories only see the answer
                          - tool_call / tool_result : a tool call of the assistant and its result
                                          (tool-calling loop, see `models.nlu.tools.tool_calls`),
                                          **excluded** from `text` as well
            - attachments   : list of filename(s) attached to this message

            - user  : the display name of the sender (`None` if `role != 'user'`)
            - user_id   : the **stable** id of the sender (platform id, or the id of another
                          agent), unlike `user` which may change. It is the key of the emitter
                          in the durable memories

            - id    : the message unique id
            - conv_id   : the id of the `Conversation` (the permanent place : channel, DM, ...)
            - session_id    : the id of the `Session` (the continuous interaction) it belongs to
            - copied_from   : id of the original message when this one is a **copy**, made when
                              a closed session is resumed (see `Session.add_copies`). A copy is
                              counted once by the conversation-wide history, and never
                              re-processed by the memories

            - time  : the time at which the message was sent
            - metadata  : additional information (`heard` : a user message the agent heard without answering it, see
                          the `heard` property)
    """
    role    : str
    content : Union[str, List[Dict[str, str]]]
    attachments : List[str] = field(default_factory = list, repr = False)

    user    : str = field(default = None)
    user_id : Any = field(default = None, repr = False)

    id      : Any = field(default_factory = uuid.uuid4, repr = False)
    conv_id : Any = field(default = None, repr = False)
    session_id  : Any = field(default = None, repr = False)
    copied_from : Any = field(default = None, repr = False)

    time    : float = field(default_factory = time.time, repr = False)
    metadata    : Dict[str, Any]    = field(default_factory = dict, repr = False)
    
    @property
    def text(self):
        """ The visible text of the message (the `reasoning` is excluded, see `content_text`) """
        return content_text(self.content)

    @property
    def reasoning(self):
        """ The reasoning of the message (`None` if it has none, see `content_reasoning`) """
        return content_reasoning(self.content)

    @property
    def heard(self):
        """ Whether the message was **heard** by the agent without being addressed to it (a message of a room the agent
            listens to, see `BaseLLM.observe`) : it is part of the history, never a turn of its own """
        return bool(self.metadata.get(HEARD, False))
    
    def __getitem__(self, key):
        if key == 'text':           return self.text
        elif key in self.__dict__:  return self.__dict__[key]
        elif key in self.metadata:     return self.metadata[key]
        else: raise KeyError('`Message` has no attribute {}'.format(key))
    
    def __setitem__(self, key, value):
        if key == 'text':   self.content = value
        elif key in self.__dataclass_fields__: setattr(self, key, value)
        else: self.metadata[key] = value
    
    def __contains__(self, key):
        return key == 'text' or key in self.__dict__ or key in self.metadata
    
    def get(self, key, * args):
        if args and key not in self: return args[0]
        return self[key]
        
    def to_json(self):
        data = self.__dict__.copy()
        data.update(data.pop('metadata'))
        return data

    @classmethod
    def from_dict(cls, data):
        """
            Builds a `Message` from a (possibly flattened) dict, routing any key that is not a dataclass field into
            `metadata` : the counterpart of `to_json` (which flattens `metadata` to the top level), the round-trip
            being lossless for any metadata key
        """
        fields   = cls.__dataclass_fields__
        kwargs   = {k : v for k, v in data.items() if k in fields}
        metadata = dict(kwargs.pop('metadata', None) or {})
        metadata.update({k : v for k, v in data.items() if k not in fields})
        kwargs['metadata'] = metadata
        return cls(** kwargs)

def pop_content(kwargs):
    """
        The `content` of a new message, popped out of its `kwargs` (see `Session.add_message`) : its `content` entry as
        is, else the content keys (`CONTENT_KEYS`) — a plain `str` for a text only, else the list of their items
    """
    if 'content' in kwargs: return kwargs.pop('content')

    contents = {
        k : kwargs.pop(k) for k in CONTENT_KEYS if kwargs.get(k, None) is not None
    }

    if len(contents) == 0:
        raise RuntimeError('At least one content key should be provided : {}'.format(CONTENT_KEYS))
    elif len(contents) == 1 and 'text' in contents:
        return contents['text']

    content = []
    for k, v in contents.items():
        if not isinstance(v, (list, tuple)): v = [v]

        for vi in v:
            if isinstance(vi, str):
                content.append({k : vi, 'type' : k.replace('_url', '')})
            elif isinstance(vi, dict):
                content.append(vi)
            else:
                logger.error('Unsupported {} type : {}'.format(k, vi))
    return content
