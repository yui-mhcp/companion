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

""" The `cards` memory of the inner conversations (`cards/inner/`) : the families of cards the tools declare to the
agent, the cards of an inner conversation in the store of its parent and its single writing pass on its root (named by
the inner conversation, its units waiting for its name), the families of the inner conversations hidden from the passes
of the parent — and what an inner conversation reads of its parent besides (its state), what the memories read of the
outcome of an inner conversation (`tool_outputs`). """

import os

import pytest

from models.nlu.conversations import VISIBLE, Conversation, InnerConversation, Message, Session, InnerPolicy
from models.nlu.memory import MemoryManager, build_memories
from models.nlu.memory.cards import CardStore
from models.nlu.memory.library import DocumentLibrary
from models.nlu.memory.cards.inner import (
    FAMILIES_FILE, FAMILY_PREFIX, INNER_PASS, INNER_TASK, declare_families, declared_families, inner_root,
    release_families, inner_root_of
)
from models.nlu.memory.cards.inner.families import check_spec
from models.nlu.memory.episodic_memory import _turn_unit
from models.nlu.memory.state_memory import StateMemory
from models.nlu.memory.utils import StateUpdate, message_text
from models.nlu.tools import InnerTool, tool_families

T0  = 1_800_000_000.0

SKILL   = {'name' : 'skill', 'kind' : 'skill', 'description' : 'a skill'}

@pytest.fixture
def agent(tmp_path):
    directory = str(tmp_path / 'agent')
    yield directory
    release_families(directory)

def _parent(agent, conv_id = 'dm'):
    conv = Conversation(id = conv_id, directory = agent, kind = 'dm')
    session, _ = conv.resolve_session(T0)
    conv.save(session)
    return conv, session

def _inner(agent, family = 'skill', parent = 'dm', name = 'skill-get-weather', named = None):
    inner = InnerConversation(
        parent = parent, inner_id = name, name = named, directory = agent, description = 'learn the weather',
        policy = InnerPolicy(family = family).resolve()
    )
    session, _ = inner.resolve_session(T0)
    return inner, session

def _cards(conv, session, ** options):
    memories = build_memories(conv, session, {'cards' : {'writer' : {}, ** options}})
    memories.load()
    return memories, memories['cards']


# ===================================================================================
#  the families declared to the agent
# ===================================================================================

def test_the_families_are_declared_once_and_persisted(agent):
    assert declare_families(agent, [SKILL, 'post'])
    assert not declare_families(agent, [SKILL])
    assert os.path.isfile(os.path.join(agent, 'memory', FAMILIES_FILE))

    release_families(agent)
    assert [spec['name'] for spec in declared_families(agent)] == ['post', 'skill']
    assert declare_families(agent, [{** SKILL, 'description' : 'another'}])

def test_a_family_has_known_keys_only():
    with pytest.raises(ValueError):
        check_spec({'name' : 'skill', 'roots' : False})
    with pytest.raises(ValueError):
        check_spec({'kind' : 'skill'})

def test_the_tools_declare_the_family_of_their_inner_conversations():
    class Learn(InnerTool):
        name    = 'learn'
        policy  = InnerPolicy(family = SKILL)

        def call(self):
            return self.open_inner()

    assert tool_families([Learn()]) == [SKILL]
    assert Learn.policy.resolve()['family'] == 'skill'
    with pytest.raises(ValueError):
        InnerPolicy(family = {'kind' : 'skill'})

def test_the_root_of_a_inner_conversation():
    assert inner_root('skill', 'skill-get-weather') == 'skill-get-weather'
    assert inner_root('post', 'create_post-1') == 'post-create-post-1'

def test_the_root_of_an_inner_conversation_follows_its_name(agent):
    _parent(agent)
    inner, _ = _inner(agent, name = 'create_skill-1')
    assert inner_root_of('skill', inner) == 'skill-create-skill-1'
    inner.set_name('get_weather')
    assert inner_root_of('skill', inner) == 'skill-get-weather'

def test_the_configuration_of_every_conversation_has_the_declared_families(agent):
    conv, _ = _parent(agent)
    manager = MemoryManager()
    assert 'inner_families' not in manager.config_for({'cards' : {}}, conv)['cards']

    assert manager.declare_families(agent, [SKILL])
    config = {'cards' : {}}
    assert manager.config_for(config, conv)['cards']['inner_families'] == [SKILL]
    assert config == {'cards' : {}}


# ===================================================================================
#  an inner conversation and its parent
# ===================================================================================

def test_an_inner_conversation_writes_its_root_in_the_store_of_its_parent(agent):
    _parent(agent)
    inner, session = _inner(agent)
    _, cards = _cards(inner, session, inner_families = [SKILL, {'name' : 'post'}], lenses = {
        'feelings' : {'template' : {'system' : {'fr' : 'x'}, 'tools' : {'fr' : 'x'}, 'query' : {'fr' : 'x'}}, 'family' : 'nous'}
    }, documents = {})

    assert cards.store.own is CardStore.open(os.path.join(agent, 'conversations', 'dm'))
    assert cards.writer.scope.family.name == 'skill-get-weather'
    assert cards.writer.template == INNER_TASK
    assert {family.name for family in cards.writer.scope.hidden} == {'post', 'doc'}
    # no lens, the documents of its parent (their library, their cards)
    assert cards.lenses == {} and cards.documents
    assert cards.library is DocumentLibrary.open(os.path.join(agent, 'conversations', 'dm'))
    assert cards.document_writer.scope.family.name == 'doc'
    assert cards.theme_blocked('user') and not cards.theme_blocked('skill-get-weather-api')

def test_an_inner_conversation_named_later_is_written_under_its_name(agent):
    _parent(agent)
    inner, session = _inner(agent, name = 'create_skill-1')
    _, cards = _cards(inner, session)
    assert cards.writer.scope.family.name == 'skill-create-skill-1'
    # without name, its units wait while its session is open
    cards._queue.append(({'id' : 'u1', 'session' : session.id, 'turns' : []}, None))
    assert cards.writing_held() and cards._next_pass() is None and len(cards._queue) == 1

    # named : the configuration of its memories changes (they are rebuilt), its root is its name
    manager = MemoryManager()
    assert 'inner_name' not in manager.config_for({'cards' : {}}, inner)['cards']
    inner.set_name('get_weather')
    config = manager.config_for({'cards' : {}}, inner)['cards']
    assert config['inner_name'] == 'get_weather'
    _, named = _cards(inner, session, inner_name = 'get_weather')
    assert named.writer.scope.family.name == 'skill-get-weather' and not named.writing_held()
    assert named.get_config()['inner_name'] == 'get_weather'

def test_the_units_of_an_inner_conversation_without_name_are_written_at_its_close(agent):
    _parent(agent)
    inner, session = _inner(agent, name = 'create_skill-1')
    _, cards = _cards(inner, session)
    assert cards.writing_held()
    session.close(T0 + 10, 'explicit')
    assert not cards.writing_held()
    # a parent never waits
    conv, parent_session = _parent(agent, conv_id = 'dm2')
    _, parent_cards = _cards(conv, parent_session)
    assert not parent_cards.writing_held()

def test_an_inner_conversation_without_family_writes_nothing(agent):
    _parent(agent)
    inner, session = _inner(agent, family = None)
    _, cards = _cards(inner, session)
    assert cards.writer is None

def test_the_template_of_the_pass_of_an_inner_conversation_is_configured(agent):
    _parent(agent)
    inner, session = _inner(agent)
    _, cards = _cards(inner, session, inner = {'template' : 'my_workshop', 'max_rounds' : 2})
    assert cards.writer.template == 'my_workshop' and cards.writer.max_rounds == 2

def test_the_parent_never_writes_the_families_of_its_inner_conversations(agent):
    conv, session = _parent(agent)
    _, cards = _cards(conv, session, inner_families = [SKILL])

    assert cards.writer.scope.family is None
    assert [family.name for family in cards.writer.scope.hidden] == ['skill']
    assert FAMILY_PREFIX + 'skill' in cards.families and INNER_PASS not in cards.families
    assert cards.theme_blocked('skill-get-weather') and not cards.theme_blocked('user')

def test_the_state_of_an_inner_conversation_is_the_state_of_its_parent(agent):
    conv, session = _parent(agent)
    state = StateMemory(conv, session, directory = os.path.join(conv.conv_dir, 'memory', 'state'), tracker = False)
    state.updates.append([StateUpdate(message = 'm1', changes = {'user' : 'at home'}, time = T0).to_record()])
    state.save()

    inner, inner_session = _inner(agent)
    inner_state = StateMemory(inner, inner_session, directory = os.path.join(inner.conv_dir, 'memory', 'state'))
    inner_state.load()
    assert inner_state.read_only and inner_state.tracker is None
    assert inner_state.state()['user']['value'] == 'at home'

    inner_state.save()
    assert not os.path.exists(os.path.join(inner.conv_dir, 'memory', 'state'))


# ===================================================================================
#  the outcome of an inner conversation, read by the memories
# ===================================================================================

def _resumed_session():
    session = Session(id = 's1', conv_id = 'dm', start = T0)
    message = session.add_message(text = 'learn the weather', role = 'user', time = T0)
    session.add_message(content = [
        {'type' : 'tool_result', 'id' : 'call_1', 'name' : 'learn', 'text' : 'Status: delivered', VISIBLE : True},
        {'type' : 'text', 'text' : 'I can do it now.'}
    ], role = 'assistant', time = T0 + 10)
    return session, message

def test_the_episodic_memory_indexes_a_turn_without_the_outcome_of_a_inner_conversation():
    session, message = _resumed_session()
    assert 'Status' not in _turn_unit(session, message)['answer_text']
    assert 'Status' in _turn_unit(session, message, tool_outputs = True)['answer_text']

def test_the_text_of_a_message_with_or_without_the_outputs_of_the_tools():
    session, _ = _resumed_session()
    answer = session.messages[-1]
    assert isinstance(answer, Message)
    assert 'Status' in message_text(answer) and 'Status' not in message_text(answer, tool_outputs = False)
    assert 'Status' not in message_text({'role' : 'assistant', 'content' : answer.content}, False)
