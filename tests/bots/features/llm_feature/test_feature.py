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

""" Tests for the memory-related plumbing of :class:`bots.features.llm_feature.LLMFeature`.

  - the model entries of the sub-process configuration (`resolve_model_config`) : the legacy
    TRT-LLM engine naming, or a registered model name used as is ;
  - the `new` command : the **next** request of the channel (and only it) opens a new session
    (`prepare_config` adds `new_session = True`), whatever the platform path (text / voice) ;
  - the session boundaries : the active session an input closes for inactivity, read from the disk
    (`session_boundary`, `announce_boundary`), and the explicit close of a session by the model
    sub-process (`close_session`, `close_sessions` before the machine powers off) ;
  - the `memory` command : the working memory of the active session, rebuilt from disk without
    any LLM call (`load_working_memory`).
"""

import json
import asyncio
import collections

from types import SimpleNamespace

import pytest

from bots.core.message import Message
from bots.core.people import People
from bots.core.events import CLOSED, EXPLICIT, INACTIVITY
from bots.features.llm_feature import LLMFeature
from bots.features.llm_feature.config import load_experiment_config, memory_embedders, resolve_model_config
from bots.features.llm_feature.feature import (
    handover_message, SUSPENDED_MESSAGE, SUSPENDED_UNNAMED_MESSAGE, NEW_SESSION_MESSAGE, NO_SESSION_MESSAGE, NO_MEMORY_MESSAGE, HANDOVER_MESSAGE, HANDOVER_FAILED_MESSAGE,
    NO_HANDOVER_MESSAGE
)
from bots.features.llm_feature.sessions import load_working_memory, session_boundary
from models.nlu.base_llm import CLOSE_SESSION, HAND_OVER, OBSERVE
from models.nlu.conversations import ConversationManager

T0  = 1_800_000_000.0


def _feature(directory = None, ** config):
    """ An `LLMFeature` bound to a minimal bot : its people of `accounts`, `presence` and `rooms`, the `members` and
        the `scopes` of every room """
    members = config.pop('members', None)
    scopes  = config.pop('scopes', None)
    people  = People(config.pop('accounts', None), presence = config.pop('presence', None), rooms = config.pop('rooms', None))
    feature = LLMFeature(use_documents = False, ** config)
    events, locks = [], collections.defaultdict(asyncio.Lock)
    async def emit(origin, event, payload = None):
        events.append(event)

    async def execute(fn, * args, ** kwargs):
        return fn(* args, ** kwargs)

    def identity(origin):
        return people.identity(
            origin, platform = origin.platform, room_scopes = lambda _: list(scopes or []), channel_members = lambda _: members
        )

    def audience(origin):
        return people.audience(origin, platform = origin.platform, channel_members = lambda _: members)

    def conversation_key(origin):
        try:
            return identity(origin)[0]
        except Exception:
            return origin.channel_id

    hooked = collections.defaultdict(list)
    feature.set_bot(SimpleNamespace(
        channels_dir = directory, lang = 'fr', executor = None, loop = None, events = events, people = people,
        hooked = hooked, hooks = lambda name: hooked[name],
        emit = emit, document_manager = SimpleNamespace(get_new_files = lambda * args, ** kwargs: {}), _execute = execute,
        identity = identity, audience = audience, conversation_key = conversation_key, conversation_lock = lambda origin: locks[conversation_key(origin)]
    ))
    return feature

def _agent(directory, conv_id = 'c1', start = T0, *, closed = False):
    """ An agent on disk whose conversation `conv_id` has a session opened (and last active) at `start` """
    manager = ConversationManager()
    conv    = manager.get_conv(conv_id = conv_id, directory = str(directory))
    session, _ = manager.resolve_session(conv, start)
    if closed: conv.close_session()
    manager.save(conv, session)
    return session

class _Process:
    """ The sub-process of the model : records the requests, answers each with the next result """
    def __init__(self, * results):
        self.results    = list(results)
        self.requests   = []
        self.alive  = True

    def is_alive(self):
        return self.alive

    def __call__(self, request, loop = None):
        self.requests.append(request)
        result = self.results.pop(0)

        class _Result:
            async def aget(self):
                if isinstance(result, Exception): raise result
                return result
        return _Result()

def _origin(channel_id = 'c1'):
    return Message(context = None, text = '', channel_id = channel_id)


# --- resolve_model_config ------------------------------------------------------------------

def test_load_experiment_config(tmp_path, asserts):
    path = tmp_path / 'agent.yaml'
    path.write_text(
        'name: agent\n'
        'templates: templates/agent.yaml\n'
        'roles:\n'
        '  conversation:\n'
        '    model: some-model\n'
        '    gen_params: {task: agent, agent: Agent, max_new_tokens: 512}\n'
        'components:\n'
        '  memory: {summaries: {}}\n'
        '  tool_packages: [capabilities.tools]\n'
    )

    asserts.assert_equal({
        'model' : 'some-model', 'task' : 'agent', 'agent' : 'Agent', 'max_new_tokens' : 512,
        'memory' : {'summaries' : {}}, 'templates' : ['templates/agent.yaml'], 'tool_packages' : ['capabilities.tools']
    }, load_experiment_config(str(path)))

def test_experiment_without_model_is_refused(tmp_path):
    path = tmp_path / 'agent.yaml'
    path.write_text('roles: {conversation: {gen_params: {}}}\n')
    with pytest.raises(ValueError):
        load_experiment_config(str(path))

def test_load_experiment_config_preloads_the_memory_embedders(tmp_path):
    path = tmp_path / 'agent.yaml'
    path.write_text(
        'roles: {conversation: {model: some-model}}\n'
        'components:\n'
        '  memory:\n'
        '    episodic: {embedder: emb-a, k: 20}\n'
        '    cards: {embedder: emb-a, writer: {max_turns: 10}}\n'
        '    other: [{embedder: emb-b}]\n'
    )
    assert load_experiment_config(str(path))['preload'] == ['emb-a', 'emb-b']

def test_memory_embedders_ignores_what_is_not_a_name():
    assert memory_embedders({'a' : {'embedder' : None}, 'b' : {'embedder' : {'name' : 'x'}}}) == []

def test_from_experiment_kwargs_override_the_config(tmp_path):
    """ An override of a key of the config (e.g. the sampling of a live chat) replaces it """
    path = tmp_path / 'agent.yaml'
    path.write_text('roles: {conversation: {model: some-model, gen_params: {temperature: 0, top_k: 1}}}\n')

    feature = LLMFeature.from_experiment(str(path), use_documents = False, temperature = 0.7)
    assert (feature.config['temperature'], feature.config['top_k']) == (0.7, 1)
    assert feature.use_trtllm is False and feature.use_documents is False

def test_the_speaker_keeps_its_name_whatever_the_configured_user():
    """ The `user` of the configuration is the default of a request without speaker : it never renames a speaker (a
    room has several of them) """
    config = _feature(user = 'Anna').prepare_config('hi', 'u', 'c1', attachments = {}, user = 'Pazu')
    assert config['user'] == 'Pazu'

def test_a_known_speaker_is_named_by_the_names(tmp_path):
    """ `names` : the name of a known account prevails over the one of its platform, the others keep theirs """
    feature = _feature(names = {'42' : 'Anna'})
    assert feature.prepare_config('hi', 42, 'c1', attachments = {}, user = 'sophie')['user'] == 'Anna'
    assert feature.prepare_config('hi', 'u', 'c1', attachments = {}, user = 'Pazu')['user'] == 'Pazu'

    path = tmp_path / 'names.json'
    path.write_text('{"42" : "Anna"}')
    assert _feature(names = str(path)).tables.speaker_name('42') == 'Anna'
    with pytest.raises(ValueError):
        _feature(names = {'42' : ''})

def test_a_described_channel_gives_the_description_of_its_conversation(tmp_path):
    """ `channels` : what a channel is, the `description` of its conversation ; nothing for the other channels """
    feature = _feature(channels = {'room' : "salon d'entraide pour les révisions"})
    assert feature.prepare_config('hi', 'u', 'room', attachments = {})['description'] == "salon d'entraide pour les révisions"
    assert 'description' not in feature.prepare_config('hi', 'u', 'c1', attachments = {})

    path = tmp_path / 'channels.json'
    path.write_text('{"42" : "discussion générale"}', encoding = 'utf-8')
    assert _feature(channels = str(path)).tables.channels == {'42' : 'discussion générale'}
    with pytest.raises(ValueError):
        _feature(channels = {'room' : ''})

def test_the_account_names_the_user_without_configured_user():
    config = _feature().prepare_config('hi', 'u', 'c1', attachments = {}, user = 'Pazu')
    assert config['user'] == 'Pazu'

def test_registered_model_is_used_as_is():
    assert resolve_model_config('qwen3.8-27b-nvfp4', use_trtllm = False) == {'model' : 'qwen3.8-27b-nvfp4'}

def test_legacy_trtllm_naming():
    assert resolve_model_config(
        'mistral_small_3.1_24b_instruct_2503', use_trtllm = True, quantization = '_int4', trtllm_version = '1.1.0'
    ) == {
        'model' : {
            'name'  : 'trtllm-1.1.0_mistral_small_3.1_24b_instruct_2503_int4',
            'kv_cache_free_gpu_memory'  : 1024
        },
        'gpu_memory'    : 256
    }


# --- new session -----------------------------------------------------------------------------

def test_new_session_is_consumed_by_the_next_request_of_the_channel_only():
    feature = _feature()
    feature.request_new_session('c1')

    assert 'new_session' not in feature.prepare_config('hi', 'u', 'c2', attachments = {})
    assert feature.prepare_config('hi', 'u', 'c1', attachments = {})['new_session'] is True
    assert 'new_session' not in feature.prepare_config('again', 'u', 'c1', attachments = {})

def test_prepare_config_routes_the_channel_to_its_conversation(tmp_path):
    config = _feature(str(tmp_path)).prepare_config('hi', 'u', 'c1', attachments = {})
    assert (config['directory'], config['conv_id'], config['text'], config['lang']) == (str(tmp_path), 'c1', 'hi', 'fr')

def test_new_command_flags_the_channel(tmp_path):
    session = _agent(tmp_path)
    feature = _feature(str(tmp_path))
    result  = asyncio.run(feature.new(_origin()))

    assert result is NEW_SESSION_MESSAGE
    assert feature.consume_new_session('c1') and not feature.consume_new_session('c1')
    # every client of the channel is told : the active session ends there (a boundary of the thread)
    assert [(e.type, e.action, e.session_id, e.end, e.reason) for e in feature.bot.events] == [
        ('session', CLOSED, session.id, T0, EXPLICIT)
    ]

def test_new_command_without_active_session_announces_nothing(tmp_path):
    feature = _feature(str(tmp_path))
    asyncio.run(feature.new(_origin()))
    assert feature.bot.events == [] and feature.has_new_session('c1')


# --- session boundaries ----------------------------------------------------------------------

def test_session_boundary_follows_the_inactivity_rule_of_the_model(tmp_path):
    session = _agent(tmp_path)
    agent   = str(tmp_path)

    assert session_boundary(agent, 'c1', T0 + 1800) is None          # resumed : `<= inactivity`
    assert session_boundary(agent, 'c1', T0 + 1801) == {'session_id' : session.id, 'end' : T0}
    assert session_boundary(agent, 'c1', T0 + 61, inactivity = 60) is not None
    assert session_boundary(agent, 'c1') == {'session_id' : session.id, 'end' : T0}     # any active one

def test_session_boundary_reads_the_inactivity_of_the_agent(tmp_path):
    _agent(tmp_path)
    (tmp_path / 'config.json').write_text(json.dumps({'inactivity' : 60}))
    assert session_boundary(str(tmp_path), 'c1', T0 + 61) is not None

def test_no_boundary_without_active_session(tmp_path):
    _agent(tmp_path, closed = True)
    assert session_boundary(str(tmp_path), 'c1', T0 + 10_000) is None
    assert session_boundary(str(tmp_path), 'unknown', T0) is None
    assert session_boundary(None, 'c1', T0) is None

def test_announce_boundary_tells_the_channel_before_the_input(tmp_path):
    session = _agent(tmp_path)
    feature = _feature(str(tmp_path))

    assert asyncio.run(feature.announce_boundary(_origin(), T0 + 10)) is None
    boundary = asyncio.run(feature.announce_boundary(_origin(), T0 + 3600))

    assert boundary == {'session_id' : session.id, 'end' : T0}
    assert [(e.action, e.session_id, e.reason) for e in feature.bot.events] == [(CLOSED, session.id, INACTIVITY)]

def test_a_requested_new_session_was_already_announced(tmp_path):
    _agent(tmp_path)
    feature = _feature(str(tmp_path))
    feature.request_new_session('c1')

    assert asyncio.run(feature.announce_boundary(_origin(), T0 + 3600)) is None
    assert feature.bot.events == []


# --- explicit close (the model sub-process) --------------------------------------------------

CLOSED_SESSION  = {'conv_id' : 'c1', 'session_id' : 's1', 'start' : T0, 'end' : T0 + 5, 'reason' : EXPLICIT}

def test_close_session_asks_the_model_then_tells_the_channel(tmp_path):
    feature = _feature(str(tmp_path))
    feature._process = _Process(CLOSED_SESSION)
    feature.request_new_session('c1')

    assert asyncio.run(feature.close_session(_origin())) == CLOSED_SESSION
    assert feature._process.requests == [{'action' : CLOSE_SESSION, 'conv_id' : 'c1', 'directory' : str(tmp_path)}]
    assert [(e.action, e.session_id, e.end, e.reason) for e in feature.bot.events] == [(CLOSED, 's1', T0 + 5, EXPLICIT)]
    # the close fulfils a pending new-session request
    assert not feature.has_new_session('c1')

def test_close_session_without_active_session(tmp_path):
    feature = _feature(str(tmp_path))
    feature._process = _Process(None)

    assert asyncio.run(feature.close_session(_origin())) is None
    assert feature.bot.events == []

def test_close_sessions_needs_a_running_model(tmp_path):
    feature = _feature(str(tmp_path))
    assert asyncio.run(feature.close_sessions([_origin('c1')])) == []         # no process at all

    feature._process = _Process(CLOSED_SESSION)
    feature._process.alive = False
    assert asyncio.run(feature.close_sessions([_origin('c1')])) == []
    assert feature._process.requests == []

def test_close_sessions_goes_on_after_a_failure(tmp_path):
    feature = _feature(str(tmp_path))
    feature._process = _Process(RuntimeError('boom'), {** CLOSED_SESSION, 'conv_id' : 'c2'})

    closed = asyncio.run(feature.close_sessions([_origin('c1'), _origin('c2')]))
    assert [session['conv_id'] for session in closed] == ['c2']
    assert [request['conv_id'] for request in feature._process.requests] == ['c1', 'c2']

# --- handover (a shared memory) ----------------------------------------------------------------

HANDED  = {'conv_id' : 'c1', 'session_id' : 's1', 'end' : T0 + 5, 'surface' : {
    'cards_gate' : {'shared' : 2, 'private' : 3}, 'cards_occupant' : None
}}

def test_hand_over_asks_the_model_then_tells_the_channel(tmp_path):
    feature = _feature(str(tmp_path))
    feature._process = _Process(HANDED)
    feature.request_new_session('c1')

    assert asyncio.run(feature.hand_over(_origin())) == HANDED
    assert feature._process.requests == [{'action' : HAND_OVER, 'conv_id' : 'c1', 'directory' : str(tmp_path)}]
    assert [(e.action, e.session_id, e.end, e.reason) for e in feature.bot.events] == [(CLOSED, 's1', T0 + 5, EXPLICIT)]
    assert not feature.has_new_session('c1')

def test_claim_hands_the_occupant_over_under_its_lock(tmp_path):
    """ The occupant read, then the claim of the room sent under the lock of the occupant : its clients told that its
        session closed, the turns waiting for the agent asked again """
    from models.nlu.base_llm import CLAIM, OCCUPANT

    locks, held = collections.defaultdict(asyncio.Lock), []
    class _Locked(_Process):
        def __call__(self, request, loop = None):
            held.append(locks['c1'].locked())
            return super().__call__(request, loop)

    feature = _feature(str(tmp_path))
    feature.bot.channel_locks = locks
    feature.bot.conversation_origins = lambda: [_origin('c1')]
    feature._process = _Locked('c1', {'conv_id' : 'room-salon', 'closed' : [{'conv_id' : 'c1', 'session_id' : 's1', 'end' : T0}]})
    room = Message(context = None, text = '', user_id = 'u1', channel = 'salon', channel_id = 'room-salon', server = 'PWA', is_dm = False)

    async def main():
        waiting = asyncio.ensure_future(feature.wait_release())
        await asyncio.sleep(0)
        result = await feature.claim(room)
        await asyncio.sleep(0)
        return result, waiting.done()

    result, released = asyncio.run(main())
    assert result['closed'][0]['conv_id'] == 'c1' and released
    assert [request['action'] for request in feature._process.requests] == [OCCUPANT, CLAIM]
    claim = feature._process.requests[1]
    assert (claim['conv_id'], claim['kind'], claim['conv_name']) == ('room-salon', 'group', 'PWA / #salon')
    assert held == [False, True]
    assert [(e.action, e.session_id, e.reason) for e in feature.bot.events] == [(CLOSED, 's1', EXPLICIT)]

def test_claim_tells_the_conversations_it_took_the_agent_from(tmp_path):
    feature = _feature(str(tmp_path))
    feature.bot.conversation_origins = lambda: [_origin('c1')]
    handed = []
    async def on_handed(conv_ids):
        handed.append(conv_ids)
    feature.bot.hooked['handed_over'].append(on_handed)
    feature._process = _Process(None, {'conv_id' : 'room-b', 'closed' : [], 'handed' : ['room-a']})
    room = Message(context = None, text = '', user_id = 'u1', channel = 'b', channel_id = 'room-b', is_dm = False)

    asyncio.run(feature.claim(room))
    assert handed == [['room-a']] and feature.bot.events == []

def test_a_handover_by_a_turn_tells_the_clients_and_the_hooks(tmp_path):
    """ The occupants a turn took the agent from : their closed sessions told (`inactivity`), the hooks called """
    feature = _feature(str(tmp_path))
    feature.bot.conversation_origins = lambda: [_origin('c1'), _origin('room-a')]
    handed = []
    feature.bot.hooked['handed_over'].append(handed.append)
    feature.bot.hooked['handed_over'].append(lambda conv_ids: 1 / 0)    # a failing hook is logged

    asyncio.run(feature._handed_over({
        'closed' : [{'conv_id' : 'room-a', 'session_id' : 's1', 'end' : T0}], 'handed' : ['room-a', 'room-b']
    }, INACTIVITY))
    assert handed == [['room-a', 'room-b']]
    assert [(e.action, e.session_id, e.reason) for e in feature.bot.events] == [(CLOSED, 's1', INACTIVITY)]

def test_claim_without_occupant(tmp_path):
    feature = _feature(str(tmp_path))
    feature._process = _Process(None, {'conv_id' : 'room-salon', 'closed' : []})
    room = Message(context = None, text = '', user_id = 'u1', channel = 'salon', channel_id = 'room-salon', is_dm = False)
    assert asyncio.run(feature.claim(room))['closed'] == [] and feature.bot.events == []

# --- a heard message (a room) ------------------------------------------------------------------

def test_observe_sends_the_heard_message_to_the_model(tmp_path):
    feature = _feature(str(tmp_path), names = {'u2' : 'Pazu'})
    feature._process = _Process({'heard' : True})
    message = Message(context = None, text = ' Bonjour ', user = 'pazu_42', user_id = 'u2', channel_id = 'room', is_dm = False)

    assert asyncio.run(feature.observe(message, now = T0)) == {'heard' : True}
    assert feature._process.requests == [{
        'action' : OBSERVE, 'conv_id' : 'room', 'directory' : str(tmp_path), 'text' : 'Bonjour', 'now' : T0,
        'user' : 'Pazu', 'user_id' : 'u2', 'kind' : 'group', 'conv_name' : None, 'audience' : None, 'lang' : 'fr'
    }]

def test_observe_sends_nothing_without_model_text_or_session(tmp_path):
    feature = _feature(str(tmp_path))
    message = Message(context = None, text = 'Bonjour', user = 'pazu', user_id = 'u2', channel_id = 'room', is_dm = False)
    assert asyncio.run(feature.observe(message)) is None             # no process

    feature._process = _Process()
    assert asyncio.run(feature.observe(Message(context = None, text = '  ', channel_id = 'room'))) is None
    feature.request_new_session('room')
    assert asyncio.run(feature.observe(message)) is None
    assert feature._process.requests == []

def test_the_message_of_a_handover():
    assert handover_message(HANDED)['fr'] == HANDOVER_MESSAGE.format(shared = 2, private = 3)['fr']
    held = {** HANDED, 'surface' : {** HANDED['surface'], 'cards_occupant' : 'c1'}}
    assert handover_message(held) == HANDOVER_FAILED_MESSAGE
    assert handover_message({'conv_id' : 'c1', 'session_id' : None, 'end' : None, 'surface' : None}) == NO_HANDOVER_MESSAGE


# --- memory command --------------------------------------------------------------------------

MEMORY = {
    'session_memory'    : {
        'max_items' : 10, 'max_length' : None, 'include_answer' : False, 'min_turns' : 3, 'max_turns' : 15,
        'classifier'    : {'context_turns' : 3, 'max_new_tokens' : 1, 'agent_name' : 'Pazu'}
    },
    'memory_workers'    : 1
}

def _persist_session_with_pin(agent_dir, conv_id = 'c1', config = MEMORY):
    """ A persisted conversation whose active session pinned its first user message """
    from models.nlu.conversations import ConversationManager
    from models.nlu.memory import Decision
    from models.nlu.memory import build_memories, get_memory_dir

    manager = ConversationManager()
    conv    = manager.get_conv(conv_id = conv_id, directory = agent_dir)
    session, _ = manager.resolve_session(conv, T0)
    deposit = session.add_message(text = 'Retiens le code 4827', role = 'user', time = T0)
    session.add_message(text = 'Noté !', role = 'assistant', time = T0)
    session.add_message(text = 'Et sinon, il fait beau ?', role = 'user', time = T0 + 10)
    session.add_message(text = 'Plutôt, oui.', role = 'assistant', time = T0 + 10)
    manager.save(conv, session)

    memories = build_memories(conv, session, config, directory = get_memory_dir(conv, session))
    for memory in memories:
        values = {key : key == 'pin' for key in memory.question.keys}
        memory._receive(Decision(message = str(deposit.id), answer = '2', values = values, time = T0))
    memories.save()
    return session

def test_load_working_memory_from_disk(tmp_path):
    session = _persist_session_with_pin(str(tmp_path))
    assert load_working_memory(str(tmp_path), 'c1', MEMORY) == (session.id, ['Retiens le code 4827'])
    assert load_working_memory(str(tmp_path), 'unknown', MEMORY) is None

def test_load_working_memory_of_the_split_configuration(tmp_path):
    split = {'working_memory' : {}, 'segments' : {}}
    session = _persist_session_with_pin(str(tmp_path), config = split)
    assert load_working_memory(str(tmp_path), 'c1', split) == (session.id, ['Retiens le code 4827'])

def test_load_working_memory_with_the_default_configuration(tmp_path):
    session = _persist_session_with_pin(str(tmp_path), config = {'session_memory' : {}})
    assert load_working_memory(str(tmp_path), 'c1', True) == (session.id, ['Retiens le code 4827'])

def test_load_working_memory_writes_nothing(tmp_path):
    import os

    _persist_session_with_pin(str(tmp_path))
    snapshot = lambda: sorted(
        (root, name, os.path.getsize(os.path.join(root, name)))
        for root, _, files in os.walk(str(tmp_path)) for name in files
    )
    before = snapshot()
    load_working_memory(str(tmp_path), 'c1', MEMORY)
    assert snapshot() == before

def test_memory_command(tmp_path):
    _persist_session_with_pin(str(tmp_path))

    async def call(feature, channel_id):
        feature.bot.loop = asyncio.get_running_loop()
        return await feature.memory(SimpleNamespace(channel_id = channel_id))

    feature = _feature(str(tmp_path), memory = MEMORY)
    assert 'Retiens le code 4827' in asyncio.run(call(feature, 'c1'))['fr']
    assert asyncio.run(call(feature, 'c2')) is NO_SESSION_MESSAGE
    assert asyncio.run(call(_feature(str(tmp_path)), 'c1')) is NO_MEMORY_MESSAGE


# --- administration of the shared identity ------------------------------------------------------

def test_retract_asks_the_model_which_holds_the_stores(tmp_path):
    from models.nlu.base_llm import RETRACT

    feature = _feature(str(tmp_path))
    result  = {'key' : 'public:S1', 'conv' : 'a', 'card' : 'agent', 'line' : '- Aime le jazz.'}
    feature._process = _Process(result)
    assert asyncio.run(feature.retract('public:S1', reason = 'une fuite')) == result
    assert feature._process.requests == [{'action' : RETRACT, 'key' : 'public:S1', 'reason' : 'une fuite', 'directory' : str(tmp_path)}]

def test_the_memory_is_read_from_the_disk_without_the_model(tmp_path):
    """ `memory_admin` : the spaces (the conversations by their counts), the cards of a conversation and the journal are
        read from the disk — no request to the model """
    from bots.core.exchange import ExchangeError

    _agent(tmp_path, 'c1')
    feature = _feature(str(tmp_path))
    feature._process = _Process()
    spaces  = asyncio.run(feature.memory_admin(_origin(), 'spaces'))
    assert [conv['id'] for conv in spaces['conversations']] == ['c1'] and spaces['layers'] == []
    assert spaces['conversations'][0]['cards'] == [] and spaces['conversations'][0]['counts']['cards'] == 0
    assert asyncio.run(feature.memory_admin(_origin(), 'conversation', conv = 'c1'))['cards'] == []
    assert asyncio.run(feature.memory_admin(_origin(), 'journal', limit = 5)) == {'events' : [], 'total' : 0}
    with pytest.raises(ExchangeError) as error:
        asyncio.run(feature.memory_admin(_origin(), 'conversation', conv = 'c2'))
    assert error.value.code == 'unknown_conversation' and feature._process.requests == []

def test_a_retract_of_the_admin_starts_the_model_then_asks_it(tmp_path):
    """ `memory_admin('retract')` : the model started first (it holds the stores), then its failures as codes — a line
        out of the layers, a line of a seed or of an admin """
    from bots.core.exchange import ExchangeError

    result  = {'key' : 'public:S1', 'conv' : 'a', 'card' : 'agent', 'line' : '- Aime le jazz.'}
    feature = _feature(str(tmp_path))
    feature._process = _Process(result, None, ValueError('a seed'))
    started = []
    async def ensure_started(origin = None): started.append(origin)
    feature.ensure_started = ensure_started

    assert asyncio.run(feature.memory_admin(_origin(), 'retract', key = 'public:S1', reason = 'fuite')) == result
    assert len(started) == 1 and feature._process.requests[0]['reason'] == 'fuite'
    for code in ('unknown_line', 'not_retractable'):
        with pytest.raises(ExchangeError) as error:
            asyncio.run(feature.memory_admin(_origin(), 'retract', key = 'public:S9'))
        assert error.value.code == code

def test_a_line_of_the_journal():
    from bots.features.llm_feature.admin import journal_line

    event = {'t' : T0, 'key' : 'public:S1', 'op' : 'add', 'card' : 'agent', 'after' : '- Aime le jazz.', 'before' : None,
             'source' : {'kind' : 'gate', 'conv' : 'a', 'decision' : {'stage' : 'llm', 'answer' : 'a'}}}
    line  = journal_line(event)
    assert '`public:S1`' in line and 'add' in line and 'gate a (llm, a)' in line
    assert journal_line({** event, 'op' : 'remove', 'after' : None, 'before' : '- x', 'source' : {'kind' : 'retract'}}).endswith('retract')

def test_the_admin_reads_the_known_names_of_the_participants(tmp_path):
    manager = ConversationManager()
    conv    = manager.get_conv(conv_id = 'room', directory = str(tmp_path), kind = 'group', conv_name = 'Totoro / #salon')
    for participant in ('anna', '7'): conv.add_participant(participant)
    session, _ = manager.resolve_session(conv, T0)
    manager.save(conv, session)

    feature = _feature(str(tmp_path), names = {'anna' : 'Anna'})
    feature._process = _Process()
    spaces  = asyncio.run(feature.memory_admin(_origin(), 'spaces'))
    assert [(c['name'], c['names']) for c in spaces['conversations']] == [('Totoro / #salon', {'anna' : 'Anna'})]
    assert asyncio.run(feature.memory_admin(_origin(), 'conversation', conv = 'room'))['names'] == {'anna' : 'Anna'}

def test_the_memory_of_a_room_for_its_members(tmp_path, monkeypatch):
    """ The cards of a room, read only : nothing of what the gate decided (statuses, layers, levels, overrides) """
    import models.nlu.memory.cards.admin as cards_admin

    full = {
        'id' : 'room-salon', 'name' : 'PWA / #salon', 'kind' : 'group', 'description' : 'Le salon', 'participants' : ['anna'],
        'agenda' : 2, 'agent_card' : 'totoro',
        'cards' : [{
            'name' : 'nous', 'parent' : None, 'kind' : 'lens', 'description' : 'Le salon', 'lines' : ['- On rit.'],
            'overrides' : {'public:S1' : ['hide']}, 'gate' : {'- On rit.' : {'status' : 'private'}}, 'pointers' : [],
            'shared' : [{'line' : '- Aime le jazz.', 'key' : 'public:S2', 'layer' : 'public', 'version' : 1, 'pointer' : False}],
            'shareable' : ['public'], 'level' : 'open'
        }]
    }
    asked = []
    def conversation_cards(directory, conv_id, agent = None):
        asked.append((conv_id, agent))
        return full if conv_id == 'room-salon' else None
    monkeypatch.setattr(cards_admin, 'conversation_cards', conversation_cards)

    feature = _feature(str(tmp_path), names = {'anna' : 'Anna'}, agent = 'Totoro')
    feature._process = _Process()
    room = Message(context = None, text = '', user_id = 'anna', channel = 'salon', channel_id = 'room-salon', is_dm = False)
    memory = asyncio.run(feature.room_memory(room))
    assert memory == {
        'name' : 'PWA / #salon', 'description' : 'Le salon', 'participants' : ['anna'], 'names' : {'anna' : 'Anna'},
        'agent_card' : 'totoro',
        'cards' : [{'name' : 'nous', 'parent' : None, 'kind' : 'lens', 'description' : 'Le salon', 'lines' : ['- On rit.'], 'shared' : ['- Aime le jazz.']}]
    }
    assert asked == [('room-salon', 'Totoro')] and feature._process.requests == []

    # a room without memory yet : no card
    other = Message(context = None, text = '', user_id = 'anna', channel = 'autre', channel_id = 'room-autre', is_dm = False)
    assert asyncio.run(feature.room_memory(other))['cards'] == []

def test_a_room_gives_its_name_to_the_model():
    feature = _feature()
    room = Message(context = None, text = 'hi', user = 'Pazu', user_id = '7', channel = 'salon', channel_id = 'c9',
                   server = 'Totoro', is_dm = False, platform = 'discord')
    assert feature.prepare_config('hi', '7', 'c9', attachments = {}, origin = room)['conv_name'] == 'Totoro / #salon'
    dm = Message(context = None, text = 'hi', user = 'Pazu', user_id = '7', channel = 'private', channel_id = 'd1', is_dm = True)
    assert 'conv_name' not in feature.prepare_config('hi', '7', 'd1', attachments = {}, origin = dm)

def test_the_audience_of_a_conversation_is_given_to_the_model(tmp_path):
    feature = _feature(accounts = {'anna' : ['discord:1']}, members = ['1', '7'])
    room = Message(context = None, text = 'hi', user = 'Pazu', user_id = '7', channel_id = 'c9', is_dm = False, platform = 'discord')
    assert feature.prepare_config('hi', '7', 'c9', attachments = {}, origin = room)['audience'] == ['anna', '7']
    dm = Message(context = None, text = 'hi', user = 'Anna', user_id = '1', channel_id = 'd1', is_dm = True, platform = 'discord')
    assert feature.prepare_config('hi', '1', 'd1', attachments = {}, origin = dm)['audience'] == ['anna']
    # unknown members : nothing declared (the audience the conversation persisted is kept)
    unknown = _feature(members = None)
    assert 'audience' not in unknown.prepare_config('hi', '7', 'c9', attachments = {}, origin = room)

    feature = _feature(str(tmp_path), members = ['1', '7'])
    feature._process = _Process({'heard' : True})
    asyncio.run(feature.observe(room, now = T0))
    assert feature._process.requests[0]['audience'] == ['1', '7']

def test_a_share_of_the_admin_starts_the_model_then_asks_it(tmp_path):
    """ `memory_admin('share')` : the model started first (it holds the stores), the request with the name of the agent,
        then its refusals as their codes — a line not where it is said to be, a share refused by the model """
    from bots.core.exchange import ExchangeError
    from models.nlu.base_llm import SHARE
    from models.nlu.memory.cards.admin import ShareRefused

    result  = {'conv' : 'a', 'card' : 'agent', 'line' : '- Aime le jazz.', 'layer' : 'public', 'key' : 'public:S1', 'previous' : 'private'}
    feature = _feature(str(tmp_path))
    feature._process = _Process(result, None, ShareRefused('not_retractable', 'a seed'), ValueError('refused'))
    started = []
    async def ensure_started(origin = None): started.append(origin)
    feature.ensure_started = ensure_started

    assert asyncio.run(feature.memory_admin(
        _origin(), 'share', layer = 'public', conv = 'a', card = 'agent', line = '- Aime le jazz.', reason = 'ok'
    )) == result
    request = feature._process.requests[0]
    assert len(started) == 1 and request['action'] == SHARE and request['directory'] == str(tmp_path)
    assert (request['layer'], request['conv_id'], request['card'], request['line'], request['key'], request['reason']) == (
        'public', 'a', 'agent', '- Aime le jazz.', None, 'ok'
    )
    assert request['agent'] == feature.config.get('agent', None)
    for code in ('unknown_line', 'not_retractable', 'not_shareable'):
        with pytest.raises(ExchangeError) as error:
            asyncio.run(feature.memory_admin(_origin(), 'share', layer = 'protected', key = 'public:S9'))
        assert error.value.code == code

def test_the_session_commands_are_refused_while_the_conversation_waits_for_its_workshop(tmp_path):
    """ `new`, `close` and `handover` are refused on a conversation suspended on an inner conversation, sent from the
        conversation or from the inner conversation itself """
    import dataclasses

    feature = _feature(str(tmp_path))
    feature.inner._suspended = {'c1' : {'inner' : 'skill-x', 'call_id' : 'call_1', 'tool' : 'learn', 'exchange_id' : None}}
    for origin in (_origin(), dataclasses.replace(_origin(), inner = 'skill-x')):
        for command in (feature.new, feature.close, feature.handover):
            result = asyncio.run(command(origin))
            assert result == SUSPENDED_UNNAMED_MESSAGE
    assert not feature.has_new_session('c1')

    # named by the name of the workshop, never by its id
    feature.inner._views[('c1', 'skill-x')] = {'inner' : 'skill-x', 'name' : 'get_weather'}
    result = asyncio.run(feature.new(_origin()))
    assert result['fr'] == SUSPENDED_MESSAGE.format(inner = 'get_weather')['fr'] and 'skill-x' not in result['fr']

def test_load_experiment_config_preloads_the_declared_models(tmp_path):
    """ `components.models` : created by their config, before the embedders only given by their name """
    path = tmp_path / 'exp.yaml'
    path.write_text(
        'roles: {conversation: {model: m}}\n'
        'components:\n    models: [{name: emb-a, runtime: llama_cpp}]\n'
        '    memory: [{embedder: emb-a}, {embedder: emb-b}]\n', encoding = 'utf-8'
    )
    assert load_experiment_config(str(path))['preload'] == [{'name' : 'emb-a', 'runtime' : 'llama_cpp'}, 'emb-b']

def test_load_experiment_config_finds_the_templates_next_to_it(tmp_path):
    (tmp_path / 'persona.yaml').write_text('{}')
    path = tmp_path / 'exp.yaml'
    path.write_text('templates: persona.yaml\nroles: {conversation: {model: m}}\n', encoding = 'utf-8')
    assert load_experiment_config(str(path))['templates'] == [str(tmp_path / 'persona.yaml')]

def test_the_views_are_asked_where_the_clients_show_them():
    from types import SimpleNamespace

    feature = _feature()
    def shown(platform):
        feature.bot.platform_of = lambda origin: platform
        return feature.shows_displays(object())
    assert shown(SimpleNamespace(displays = True)) and not shown(SimpleNamespace(displays = False)) and not shown(SimpleNamespace())
