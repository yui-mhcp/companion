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

""" Tests for :mod:`models.nlu.conversations.storage` : the layout of the conversations of an agent on the disk. """

import os

from models.nlu.conversations import Conversation
from models.nlu.conversations.storage import (
    CONFIG_FILE, conversation_dir, conversation_ids, conversations_dir, load_config, session_ids
)

from ._base import T0, persist

def test_the_directories_of_an_agent(agent_dir):
    assert conversations_dir(agent_dir) == os.path.join(agent_dir, 'conversations')
    assert conversation_dir(agent_dir, 42) == os.path.join(agent_dir, 'conversations', '42')
    assert Conversation(id = 42, directory = agent_dir).conv_dir == conversation_dir(agent_dir, 42)

def test_a_conversation_is_a_directory_holding_its_config(agent_dir):
    Conversation(id = 'b', directory = agent_dir).save()
    Conversation(id = 'a', directory = agent_dir).save()
    os.makedirs(os.path.join(conversation_dir(agent_dir, 'memory-only'), 'memory'))

    assert conversation_ids(agent_dir) == ['a', 'b']
    assert conversation_ids(agent_dir, require_config = False) == ['a', 'b', 'memory-only']
    assert conversation_ids(None) == [] and conversation_ids(os.path.join(agent_dir, 'missing')) == []

def test_a_session_is_a_directory_holding_its_config(agent_dir):
    conv = Conversation(id = 'c', directory = agent_dir)
    session, _ = conv.resolve_session(T0)
    session.add_message(text = 'hi', role = 'user', time = T0)
    persist(conv)
    os.makedirs(os.path.join(conv.conv_dir, 'memory'))

    assert session_ids(conv.conv_dir) == [session.id]
    assert session_ids(None) == []
    assert load_config(conv.get_session_dir(session.id))['id'] == session.id
    assert load_config(os.path.join(conv.conv_dir, 'memory')) is None
    assert load_config(os.path.join(conv.conv_dir, 'memory'), default = {}) == {}
    assert os.path.isfile(os.path.join(conv.conv_dir, CONFIG_FILE))
