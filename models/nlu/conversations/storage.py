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
    The layout of the conversations of an agent on the disk :

        {directory}/conversations/{conv_id}/config.json                     the conversation (`Conversation.save`)
        {directory}/conversations/{conv_id}/{session_id}/config.json        a session, without its messages
        {directory}/conversations/{conv_id}/{session_id}/messages.jsonl     its messages (append-only)
        {directory}/conversations/{conv_id}/inner/{inner_id}/               an inner conversation of the conversation, laid out
                                                                            like a conversation (`InnerConversation`)

    A directory is a conversation (a session) when it holds its `config.json` : what makes it loadable. The other
    sub-directories (e.g. `memory/`, the data of the conversation-scoped memories) are not.
"""

import os

from utils import load_json

CONVERSATIONS_DIR   = 'conversations'
INNER_DIR           = 'inner'
CONFIG_FILE         = 'config.json'
MESSAGES_FILE       = 'messages.jsonl'

def conversations_dir(directory):
    """ The directory of the conversations of the agent `directory` """
    return os.path.join(directory, CONVERSATIONS_DIR)

def conversation_dir(directory, conv_id):
    """ The directory of the conversation `conv_id` of the agent `directory` """
    return os.path.join(directory, CONVERSATIONS_DIR, str(conv_id))

def conversation_ids(directory, *, require_config = True):
    """ The ids of the conversations of the agent `directory` (sorted) : the persisted ones, every sub-directory without
        `require_config` (e.g. a conversation holding only the data of its memories) """
    if not directory: return []
    root = conversations_dir(directory)
    if not os.path.isdir(root): return []
    return sorted(
        name for name in os.listdir(root)
        if (_has_config if require_config else os.path.isdir)(os.path.join(root, name))
    )

def inner_dir(conv_dir, inner_id):
    """ The directory of the inner conversation `inner_id` of the conversation directory `conv_dir` """
    return os.path.join(conv_dir, INNER_DIR, str(inner_id))

def inner_ids(conv_dir):
    """ The ids of the persisted inner conversations of the conversation directory `conv_dir` (sorted) """
    root = os.path.join(conv_dir, INNER_DIR) if conv_dir else None
    if not root or not os.path.isdir(root): return []
    return sorted(name for name in os.listdir(root) if _has_config(os.path.join(root, name)))

def session_ids(conv_dir):
    """ The ids of the persisted sessions in the conversation directory `conv_dir` (unsorted) """
    if not conv_dir or not os.path.isdir(conv_dir): return []
    return [name for name in os.listdir(conv_dir) if _has_config(os.path.join(conv_dir, name))]

def load_config(directory, default = None):
    """ The `config.json` of a conversation / session `directory` (`default` without one) """
    return load_json(os.path.join(directory, CONFIG_FILE), default = default)

def _has_config(directory):
    return os.path.isfile(os.path.join(directory, CONFIG_FILE))
