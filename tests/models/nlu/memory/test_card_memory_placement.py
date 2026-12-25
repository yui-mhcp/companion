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

""" The placement of the store of the ``cards`` memory (`CardMemoryBase`, option ``store``) : the store of the agent
(shared by its conversations, for one user : the admission of a single participant, ``owner``) or of the conversation
(the default, always persisted : nothing of a conversation in another one : cards, index, documents) ; a room (a
conversation of kind ``group``) read only (``groups``) ; a store moved with its folder (the change of placement) and the guard of a store moved without
its data (`MigrationNeeded`). """

import os
import shutil

from types import SimpleNamespace

import pytest

from models.nlu.memory import MemoryAdmissionError, MemoryManager, build_memories
from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.base import MigrationNeeded
from models.nlu.memory.library import DocumentLibrary

from ._helpers import REVIEW, T0, card_memories, close_session, open_session, play_turn, program

_NAUSICAA = program('write("nausicaa", "Nausicaa, la soeur de anna", "- Soeur de anna.", kind="person", evidence=[T1])')

def _write_nausicaa(model, memories, start = T0):
    """ Two turns, a unit written at the close : the card `nausicaa` """
    model.model.calls.clear()
    model.model.reply_text = [_NAUSICAA, REVIEW]
    play_turn(memories, 'Ma soeur Nausicaa est pharmacienne', start)
    play_turn(memories, 'Elle vit a Rennes', start + 60)
    close_session(memories.conv, memories, now = start + 120)

def _release(* directories):
    for directory in directories:
        CardStore.release(directory)
        DocumentLibrary.release(directory)

def test_a_store_per_conversation(tool_llm, tmp_path):
    """ `store : conversation` : the store of each conversation is in its folder, a card of `a` is never in `b` """
    directory = str(tmp_path / 'agent')
    a = card_memories(tool_llm, conv_id = 'a', directory = directory)
    b = card_memories(tool_llm, conv_id = 'b', directory = directory, store = 'conversation')
    try:
        assert a['cards'].store is not b['cards'].store
        assert a['cards'].store.path == os.path.join(os.path.abspath(a.conv.conv_dir), 'memory', 'cards')
        _write_nausicaa(tool_llm, a)
        assert a['cards'].store.get('nausicaa') is not None and b['cards'].store.get('nausicaa') is None
        assert a['cards'].get_config()['store'] == 'conversation'
        assert card_memories(tool_llm, store = 'agent')['cards'].get_config()['store'] == 'agent'
    finally:
        _release(a.conv.conv_dir, b.conv.conv_dir)

def test_the_documents_follow_the_store(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    a = card_memories(tool_llm, conv_id = 'a', directory = directory, store = 'conversation', documents = True)
    b = card_memories(tool_llm, conv_id = 'b', directory = directory, store = 'agent', documents = True)
    try:
        assert a['cards'].library.path == os.path.join(a.conv.conv_dir, 'memory', 'library')
        assert b['cards'].library.path == os.path.join(directory, 'memory', 'library')
        assert a['cards'].reading is not b['cards'].reading
    finally:
        _release(a.conv.conv_dir, directory)

def test_an_unknown_placement_or_an_owner_of_a_conversation_is_refused(tool_llm):
    with pytest.raises(ValueError): card_memories(tool_llm, store = 'user')
    with pytest.raises(ValueError): card_memories(tool_llm, store = 'conversation', owner = ['anna'])

##############################
#          Admission         #
##############################

def test_a_store_of_the_agent_admits_one_participant_per_session(tool_llm):
    manager = MemoryManager()
    conv, session = open_session()
    session.add_message(text = 'Bonjour', role = 'user', user = 'anna', time = T0)
    config  = {'cards' : {'store' : 'agent'}}
    assert manager.admit(conv, config, now = T0 + 1, participant = 'anna') is None
    with pytest.raises(MemoryAdmissionError) as error:
        manager.admit(conv, config, now = T0 + 1, participant = 'pazu')
    assert error.value.code == 'multi_users'
    # a store of the conversation admits several participants ; an unknown participant is admitted
    assert manager.admit(conv, {'cards' : {'store' : 'conversation'}}, now = T0 + 1, participant = 'pazu') is None
    assert manager.admit(conv, config, now = T0 + 1) is None

def test_the_owner_of_a_store_of_the_agent(tool_llm):
    manager = MemoryManager()
    conv, _ = open_session()
    config  = {'cards' : {'store' : 'agent', 'owner' : ['anna', 'anna@discord']}}
    assert manager.admit(conv, config, now = T0, participant = 'anna@discord') is None
    with pytest.raises(MemoryAdmissionError) as error:
        manager.admit(conv, config, now = T0, participant = 'pazu')
    assert error.value.code == 'owner'

def test_the_owner_ids_are_compared_as_strings(tool_llm):
    """ A platform id written as a number in a configuration is the id of the participant (a string) """
    manager = MemoryManager()
    conv, _ = open_session()
    assert manager.admit(conv, {'cards' : {'store' : 'agent', 'owner' : [123456789]}}, now = T0, participant = '123456789') is None

def test_a_store_of_the_agent_admits_no_room(tool_llm):
    manager = MemoryManager()
    conv, _ = open_session(kind = 'group')
    with pytest.raises(MemoryAdmissionError) as error:
        manager.admit(conv, {'cards' : {'store' : 'agent'}}, now = T0, participant = 'anna')
    assert error.value.code == 'multi_users'
    assert manager.admit(conv, {'cards' : {'store' : 'conversation'}}, now = T0, participant = 'anna') is None

def test_a_room_is_read_only_without_groups(tool_llm):
    """ The kind of the conversation decides, from its first turn (alone in the session) : a room is written with
    `groups` only, a conversation of undeclared kind is written whatever its participants """
    for kind, groups, units in (('group', False, 0), ('group', True, 2), (None, False, 2)):
        memories = card_memories(tool_llm, store = 'conversation', groups = groups, kind = kind, writer = {'max_turns' : 1})
        tool_llm.model.calls.clear()
        tool_llm.model.reply_text = [_NAUSICAA, REVIEW] * 3
        play_turn(memories, 'Ma soeur Nausicaa est pharmacienne', T0, user = 'anna')
        play_turn(memories, 'Et moi je suis pazu', T0 + 60, user = 'pazu')
        play_turn(memories, 'Fin', T0 + 120, user = 'pazu')
        assert len(memories['cards'].unit_log) == units, (kind, groups)
        assert len(memories['cards'].segmenter) == (1 if units else 0)

##############################
#          Migration         #
##############################

def _agent_sessions(model, directory):
    """ The conversation `home` of an agent with a store of the agent : two sessions, a card written in each """
    os.makedirs(directory, exist_ok = True)
    memory_dir = os.path.join(directory, 'm')
    memories = card_memories(model, conv_id = 'home', directory = directory, memory_dir = memory_dir, store = 'agent')
    conv = memories.conv
    _write_nausicaa(model, memories)
    session = conv.resolve_session(T0 + 10_000, new_session = True)[0]
    memories = build_memories(conv, session, {'cards' : {'store' : 'agent'}}, model = model, directory = memory_dir)
    memories.load()
    model.model.calls.clear()
    model.model.reply_text = [program('write("velo", "Le velo de anna", "- Velo bleu.", evidence=[T1])'), REVIEW]
    play_turn(memories, 'Mon velo est bleu', T0 + 10_000, is_new_session = True)
    play_turn(memories, 'Je le garde', T0 + 10_060)
    close_session(conv, memories, now = T0 + 10_120)
    return conv, memories

def _turn(memories):
    return SimpleNamespace(session = memories.session, kwargs = {'user' : 'anna'}, now = T0 + 20_000)

def test_moving_the_folder_changes_the_placement(tool_llm, tmp_path):
    """ The store of the agent moved into the folder of its single conversation : the same cards and frozen sections """
    directory = str(tmp_path / 'agent')
    conv, memories = _agent_sessions(tool_llm, directory)
    before   = memories['cards'].store.state
    memories['cards']._stale = True
    sections = memories['cards'].frozen(_turn(memories)).items
    memories['cards'].save()
    _release(directory)

    target = os.path.join(conv.conv_dir, 'memory', 'cards')
    for name in os.listdir(os.path.join(directory, 'memory', 'cards')):
        shutil.move(os.path.join(directory, 'memory', 'cards', name), os.path.join(target, name))

    moved = build_memories(conv, memories.session, {'cards' : {'store' : 'conversation'}}, model = tool_llm, directory = memories.directory)
    moved.load()
    try:
        store = moved['cards'].store
        assert store.path == os.path.abspath(target) and store.state.cards == before.cards
        assert moved['cards'].frozen(_turn(moved)).items == sections
    finally:
        _release(conv.conv_dir)

def test_a_store_moved_without_its_data_is_refused(tool_llm, tmp_path):
    """ The decisions of two sessions, an empty store (the placement changed, the store not moved) : `MigrationNeeded` """
    directory = str(tmp_path / 'agent')
    conv, memories = _agent_sessions(tool_llm, directory)
    _release(directory)
    rebuilt = build_memories(conv, memories.session, {'cards' : {'store' : 'conversation'}}, model = tool_llm, directory = memories.directory)
    try:
        with pytest.raises(MigrationNeeded): rebuilt.load()
    finally:
        _release(conv.conv_dir)

##############################
#     End to end (`infer`)   #
##############################

_SEED = {'cards' : [{'name' : 'nausicaa', 'kind' : 'person', 'description' : 'Nausicaä, la sœur de anna', 'content' : '- Vit à Rennes.'}]}

def test_nothing_of_a_conversation_reaches_another_one(tool_llm, tmp_path):
    """ A card of the conversation `a` (its own seed) is in no prompt of `b`, an agent of stores per conversation """
    directory = str(tmp_path / 'agent')
    config = lambda ** cards: {'cards' : {'store' : 'conversation', 'writer' : False, ** cards}, 'memory_workers' : 0}
    try:
        a = tool_llm.infer('Que devient Nausicaä ?', conv_id = 'a', directory = directory, now = T0, memory = config(seed = _SEED),
                           lang = 'fr', agent = 'Totoro', user = 'anna')
        b = tool_llm.infer('Que devient Nausicaä ?', conv_id = 'b', directory = directory, now = T0 + 60, memory = config(),
                           lang = 'fr', agent = 'Totoro', user = 'pazu')
        assert 'Rennes' in a['prompt'] and 'nausicaa' in a['prompt']
        assert 'Rennes' not in b['prompt'] and 'nausicaa —' not in b['prompt']
    finally:
        _release(os.path.join(directory, 'conversations', 'a'), os.path.join(directory, 'conversations', 'b'))

def test_a_refused_turn_leaves_the_conversation_untouched(tool_llm, tmp_path):
    """ A second participant in a session of a store of the agent : the turn is refused before its session is resolved """
    directory = str(tmp_path / 'agent')
    config = {'cards' : {'store' : 'agent', 'writer' : False}, 'memory_workers' : 0}
    try:
        tool_llm.infer('Bonjour', conv_id = 'a', directory = directory, now = T0, memory = config, lang = 'fr', user = 'anna')
        conv = tool_llm.conv_manager.get_conv(conv_id = 'a', directory = directory)
        n_messages = len(conv.active_session.messages)
        with pytest.raises(MemoryAdmissionError):
            tool_llm.infer('Salut', conv_id = 'a', directory = directory, now = T0 + 60, memory = config, lang = 'fr', user = 'pazu')
        assert len(conv.active_session.messages) == n_messages
    finally:
        _release(directory)
