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

""" Tests for ``models.nlu.memory.base_memory`` : the ``Memory`` base interface, its logs and the
registry of the memories (``models.nlu.memory.__init__``).

``Memory`` : the events are dispatched to the ``on_{name}`` handlers a memory defines ; the
lifecycle hooks are no-ops by default (the end of the cooperative ``super()`` chain). Its logs are
``JSONLDatabase`` stored in its own directory (see ``utils/test_storage.py``). The question asked
on every turn is the ``QuestionMemory``'s (``test_question_memory.py``).
"""

import os

import pytest

from utils import load_data
from models.nlu.memory import (
    SESSION_SCOPE, Memory, QuestionMemory, SegmentMemory, SessionMemory, WorkingMemory,
    get_memory_class, get_memory_names, register_memory
)

from ._helpers import T0, open_session, user_turn


# --- registry ----------------------------------------------------------------------

def test_the_package_memories_are_registered():
    assert {'session_memory', 'working_memory', 'segments'} <= set(get_memory_names())
    assert get_memory_class('session_memory') is SessionMemory
    assert get_memory_class('working_memory') is WorkingMemory
    assert get_memory_class('segments') is SegmentMemory

def test_the_base_classes_are_not_registered():
    from models.nlu.memory.cards import CardMemoryBase, CardMemoryReader, CardMemoryWriter

    bases = {Memory, QuestionMemory, CardMemoryBase, CardMemoryReader, CardMemoryWriter}
    assert all(cls.name is None for cls in bases)
    assert not bases & set(get_memory_class(name) for name in get_memory_names())

def test_unknown_memory_raises():
    with pytest.raises(ValueError):
        get_memory_class('unknown_memory')

def test_register_is_idempotent_and_names_are_unique():
    assert register_memory(WorkingMemory) is WorkingMemory

    class _Clash(Memory):
        name = 'working_memory'

    class _Anonymous(Memory):
        pass

    for cls in (_Clash, _Anonymous):
        with pytest.raises(ValueError):
            register_memory(cls)
    assert get_memory_class('working_memory') is WorkingMemory


# --- Memory : default interface ----------------------------------------------------

def test_memory_defaults():
    conv, session = open_session()
    memory = Memory(conv, session)

    assert (memory.conv, memory.session, memory.directory) == (conv, session, None)
    assert memory.scope == SESSION_SCOPE
    assert memory.memories is None and memory.model is None
    assert memory.get_selectors(None) == {} and memory.get_tools(None) == []
    assert memory.surface() == {} and memory.get_config() == {}
    assert session.id in repr(memory)
    memory.load()
    memory.save()

def test_memory_has_no_question():
    """ The question is a `QuestionMemory` feature : a plain memory rejects its kwargs """
    conv, session = open_session()
    memory = Memory(conv, session)
    assert not hasattr(memory, 'question') and not hasattr(memory, 'classifier')

    with pytest.raises(TypeError):
        Memory(conv, session, classifier = False)

def test_memory_get_path(tmp_path):
    conv, session = open_session()
    assert Memory(conv, session).get_path('decisions') is None

    memory = Memory(conv, session, directory = str(tmp_path))
    assert memory.get_path('decisions') == os.path.join(str(tmp_path), 'decisions')


# --- Memory : logs -----------------------------------------------------------------

def test_memory_get_session():
    """ The current session by its id (an `int` or a `str`), `None` for an unknown one """
    conv, session = open_session()
    memory = Memory(conv, session)
    assert memory.get_session(session.id) is session and memory.get_session(str(session.id)) is session
    assert memory.get_session('unknown') is None

def test_open_log_is_stored_in_the_memory_directory(tmp_path):
    conv, session = open_session()
    memory = Memory(conv, session, directory = str(tmp_path))

    log = memory.open_log('events')
    log.append([{'id' : 'a'}])
    log.save_data()

    assert memory.open_log('events') is not log and len(memory.open_log('events')) == 1
    assert load_data(os.path.join(str(tmp_path), 'events', 'data.jsonl')) == [{'id' : 'a'}]

def test_save_persists_every_open_log(tmp_path):
    """ The logs opened by a memory are all flushed by `save` (no override needed) """
    conv, session = open_session()
    memory = Memory(conv, session, directory = str(tmp_path))
    first, second = memory.open_log('first'), memory.open_log('second')
    first.append([{'id' : 'a'}])
    second.append([{'id' : 'b'}])

    memory.save()
    assert load_data(os.path.join(str(tmp_path), 'first', 'data.jsonl')) == [{'id' : 'a'}]
    assert load_data(os.path.join(str(tmp_path), 'second', 'data.jsonl')) == [{'id' : 'b'}]

def test_a_log_is_read_when_opened(tmp_path):
    """ `load` reads the logs opened in `__init__` : they hold what was on disk at that time """
    conv, session = open_session()
    writer = Memory(conv, session, directory = str(tmp_path))
    writer.open_log('events').append([{'id' : 'a'}])
    writer.save()

    assert len(Memory(conv, session, directory = str(tmp_path)).open_log('events')) == 1

def test_lifecycle_events_are_noops_by_default():
    conv, session = open_session()
    memory = Memory(conv, session)
    turn   = user_turn(session, 'hello', T0)

    for name, data in (('session_open', session), ('turn_begin', turn), ('turn_end', turn), ('session_close', session)):
        memory.on_event(name, data)


# --- Memory : event dispatch -------------------------------------------------------

class _Recorder(Memory):
    """ Defines only the handlers it uses """
    name = 'recorder'

    def __init__(self, * args, ** kwargs):
        super().__init__(* args, ** kwargs)
        self.seen = []

    def on_turn_end(self, turn):
        super().on_turn_end(turn)
        self.seen.append(('turn_end', turn.message.text))

    def on_custom(self, data):
        self.seen.append(('custom', data))

def test_dispatch_to_the_defined_handlers_only():
    conv, session = open_session()
    memory = _Recorder(conv, session)
    turn   = user_turn(session, 'hello', T0)

    memory.on_event('turn_end', turn)
    memory.on_event('custom', 42)
    memory.on_event('unknown', 'ignored')           # no handler : nothing happens

    assert memory.seen == [('turn_end', 'hello'), ('custom', 42)]
