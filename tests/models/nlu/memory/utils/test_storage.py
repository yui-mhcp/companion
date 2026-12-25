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

""" The storage layout of the memories (``models.nlu.memory.utils.storage``) : the memory directory
of each scope, the persisted configuration of a session and the append-only logs. """

import os

import pytest

from utils import load_data
from utils.databases import Database
from models.nlu.memory.utils import (
    SESSION_SCOPE, CONVERSATION_SCOPE, get_memory_dir, get_memory_path, get_memory_log, has_memory,
    load_config, save_config
)

from .._helpers import open_session


def test_memory_dir_layout(tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    memory_dir = os.path.join(conv.get_session_dir(session.id), 'memory')

    assert get_memory_dir(conv, session) == get_memory_dir(conv, session.id) == memory_dir
    assert get_memory_dir(conv, scope = CONVERSATION_SCOPE) == os.path.join(conv.conv_dir, 'memory')
    assert get_memory_path(conv, 'segments', session) == os.path.join(memory_dir, 'segments')
    assert get_memory_path(conv, 'episodic', scope = CONVERSATION_SCOPE) == os.path.join(conv.conv_dir, 'memory', 'episodic')

    assert not has_memory(conv, session) and load_config(conv, session) is None
    os.makedirs(memory_dir)
    assert has_memory(conv, session)

def test_unknown_scope_raises():
    conv, session = open_session()
    with pytest.raises(ValueError):
        get_memory_dir(conv, session, scope = 'agent')

def test_in_memory_conversation_has_no_memory_dir():
    conv, session = open_session()
    assert get_memory_dir(conv, session) is None and not has_memory(conv, session)
    assert get_memory_dir(conv, scope = CONVERSATION_SCOPE) is None
    assert get_memory_path(conv, 'segments', session, scope = SESSION_SCOPE) is None
    assert load_config(conv, session) is None

def test_config_round_trip(tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    config = {'session_memory' : {'classifier' : False}, 'memory_workers' : 0}

    save_config(get_memory_dir(conv, session), config)
    assert load_config(conv, session) == config

def test_memory_log_is_a_private_instance(tmp_path):
    """ Never cached : a reader of the logs written by another process is never stale """
    path = os.path.join(str(tmp_path), 'events')
    log  = get_memory_log(path)
    log.append([{'id' : 'a'}])
    log.save_data()

    assert get_memory_log(path) is not log and len(get_memory_log(path)) == 1
    assert Database._instances == {}
    assert load_data(os.path.join(path, 'data.jsonl')) == [{'id' : 'a'}]

def test_in_memory_log():
    log = get_memory_log(None)
    log.append([{'id' : 'a'}, {'id' : 'a'}])           # idempotent append
    assert log.data_file is None and len(log) == 1
    log.save_data()                                     # nothing to write
