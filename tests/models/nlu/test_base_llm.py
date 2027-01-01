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

""" Tests for :class:`models.nlu.base_llm.BaseLLM` — the generation orchestration.

Keras-free : ``BaseLLM`` is instantiated through its inference-only code path, backed by a
:class:`tests.models.nlu._helpers.FakeLLMRuntime` (see that module and the package ``conftest``).
This is what lets the wrapper logic be exercised without a real engine — the same approach the
``models.core`` suite takes for ``BaseModel``.

Areas :
  - the pure-ish builders ``_get_generation_config`` (capability gating) and
    ``_resolve_max_input_length`` (token-budget margins) ;
  - ``_resolve_session`` (the ``save`` flag inference, agent directory defaults, session
    resolution, memories, ``Turn`` wiring) ;
  - the **memory events** of ``infer`` (``session_open`` -> ``turn_begin`` -> selectors ->
    ``turn_end``, never for an aborted turn, and no rollback of the memories) ;
  - the **injectable-clock contract** : a single injected ``now`` stamps *both* the user and the
    assistant message of a turn (they deliberately share one timestamp — see
    ``test_single_now_stamps_both_messages``) ;
  - the **scripted turns** (``infer(scripted_answer = ...)``) : both messages appended and
    tagged, nothing generated, the generation configuration ignored ;
  - ``_add_query``, the per-turn step shared by both kinds of turn (memory selectors once and
    before the message, context selection skipped for a scripted turn) ;
  - the abort protocol of the steps (``_generate`` / ``_finalize_turn`` poll the request) ;
  - the session close (``close_session``) and its notification to the memory layer, including
    after a restart (the memory manager is then built only if the session has memory data).
"""

import os
import time
import queue

import pytest

from utils import load_data
from models.nlu.turn import Turn
from models.nlu.memory import Memory, MemoryList, SessionMemory
from models.nlu.conversations import Conversation, EXPLICIT, INACTIVITY, TurnRefused
from models.nlu.base_llm import CLOSE_SESSION
from models.nlu.request_controller import RequestController


# the memories without their LLM call, inline : enough to exercise the events and the session close
_NO_GATE = {'session_memory' : {'classifier' : False}, 'memory_workers' : 0}


# ===================================================================================
#  _get_generation_config : capability gating (a pure builder, dict in -> dict out)
# ===================================================================================

def test_generation_config_minimal(llm, asserts):
    cfg = llm._get_generation_config(streaming = False, max_new_tokens = 64)
    asserts.assert_equal({'streaming' : False, 'max_new_tokens' : 64}, cfg)


def test_generation_config_min_new_tokens(llm):
    """ Only above 1 (the runtimes' default), capped by the generation budget """
    assert llm._get_generation_config(max_new_tokens = 64, min_new_tokens = 2)['min_new_tokens'] == 2
    assert llm._get_generation_config(max_new_tokens = 3, min_new_tokens = 8)['min_new_tokens'] == 3
    assert llm._get_generation_config(min_new_tokens = 8)['min_new_tokens'] == 8
    # a 1-token generation (a classification) keeps its single token ; `None` / `1` : nothing
    for kwargs in ({'max_new_tokens' : 1, 'min_new_tokens' : 2}, {'max_new_tokens' : 64, 'min_new_tokens' : 1}, {'max_new_tokens' : 64}):
        assert 'min_new_tokens' not in llm._get_generation_config(** kwargs)


def test_infer_forbids_an_empty_answer_by_default(llm):
    """ `min_new_tokens = 2` : the end of the message cannot be the first token """
    llm.infer(text = 'hi', conv = Conversation(id = 'c'), save = False, _add_prompts = False)
    assert llm.model.calls[-1]['min_new_tokens'] == 2
    llm.infer(text = 'hi', conv = Conversation(id = 'c'), save = False, _add_prompts = False, min_new_tokens = None)
    assert 'min_new_tokens' not in llm.model.calls[-1]


def test_generation_config_streaming_requires_capability(llm):
    llm.model.supports_streaming = False
    with pytest.raises(NotImplementedError):
        llm._get_generation_config(streaming = True, max_new_tokens = 1)


def test_generation_config_streaming_supported(llm, asserts):
    # the default `FakeLLMRuntime` supports every capability
    cfg = llm._get_generation_config(streaming = True, max_new_tokens = 1)
    asserts.assert_equal(True, cfg['streaming'])


def test_generation_config_guided_requires_capability(llm):
    llm.model.supports_guided_decoding = False
    with pytest.raises(NotImplementedError):
        llm._get_generation_config(possible_answers = ['yes', 'no'])


def test_generation_config_guided_encodes_allowed_tokens(llm):
    cfg = llm._get_generation_config(possible_answers = ['yes', 'no'])
    allowed = cfg['allowed_tokens']
    # one padded row of token ids per possible answer (guided decoding)
    assert hasattr(allowed, 'shape'), 'allowed_tokens should be a padded array'
    assert allowed.shape[0] == 2


def test_generation_config_stop_requires_capability(llm):
    llm.model.supports_stop_condition = False
    with pytest.raises(NotImplementedError):
        llm._get_generation_config(stop_words = 'STOP')


def test_stop_words_condition():
    from models.nlu.parsers import stop_words_condition

    # a single string is one stop word, the condition matches on membership
    cond = stop_words_condition('STOP')
    assert cond('please STOP now') is True
    assert cond('keep going') is False
    cond = stop_words_condition(['aaa', 'bbb'])
    assert cond('...bbb...') is True
    assert cond('nothing here') is False


def test_the_stop_words_are_a_condition_of_each_pass(llm):
    """ The stop condition is built per pass (`_get_pass_config`), never in the generation config of the turn """
    from types import SimpleNamespace

    assert 'stop_condition' not in llm._get_generation_config(stop_words = 'STOP')
    turn = SimpleNamespace(
        pass_max_new_tokens = None, runtime_kwargs = {}, repetition_guard = None, in_reasoning = False, tools = [],
        stop_words = ['STOP']
    )
    assert llm._get_pass_config(turn)['stop_condition']('please STOP now')
    turn.stop_words = None
    assert 'stop_condition' not in llm._get_pass_config(turn)


# ===================================================================================
#  _resolve_max_input_length : the token budget (negative value = margin below the limit)
# ===================================================================================

def test_resolve_max_input_length_unbounded(llm, asserts):
    # no explicit budget and no model limit -> unbounded
    asserts.assert_equal(float('inf'), llm._resolve_max_input_length(None))


def test_resolve_max_input_length_clamped_to_model_limit(llm, asserts):
    llm.model.max_input_length = 100

    asserts.assert_equal(100, llm._resolve_max_input_length(None))   # None -> inf -> min(inf, 100)
    asserts.assert_equal(50,  llm._resolve_max_input_length(50))     # min(50, 100)
    asserts.assert_equal(100, llm._resolve_max_input_length(200))    # min(200, 100)


def test_resolve_max_input_length_negative_is_a_margin(llm, asserts):
    llm.model.max_input_length = 100
    # a negative value is a margin *subtracted* from the model's own limit
    asserts.assert_equal(90, llm._resolve_max_input_length(-10))


def test_resolve_max_input_length_leaves_the_generation_within_max_seq_len(llm, asserts):
    # chunked prefill : the prompt is only bound by `max_seq_len`, which the generation shares
    llm.model.max_seq_len = 1000
    asserts.assert_equal(800, llm._resolve_max_input_length(None, generation_tokens = 200))
    asserts.assert_equal(500, llm._resolve_max_input_length(500, generation_tokens = 200))
    asserts.assert_equal(700, llm._resolve_max_input_length(-100, generation_tokens = 200))
    # the smallest of the bounds
    llm.model.max_input_length = 600
    asserts.assert_equal(600, llm._resolve_max_input_length(None, generation_tokens = 200))
    # a scripted turn (no generation) : `max_seq_len` alone is not an input bound
    llm.model.max_input_length = None
    asserts.assert_equal(float('inf'), llm._resolve_max_input_length(None))


def test_resolve_max_input_length_without_model_limit(llm, asserts):
    # no model limit : the explicit budget is used as-is (no clamp)
    assert llm.model.max_input_length is None
    asserts.assert_equal(50, llm._resolve_max_input_length(50))


# ===================================================================================
#  _resolve_session : save-flag inference, directory defaults, Turn wiring
# ===================================================================================

def test_resolve_session_no_persistence_by_default(llm, asserts):
    # neither `conv` nor `conv_id` -> the in-memory `'cli'` conversation, nothing persisted
    turn = llm._resolve_session(now = 1.0)

    assert isinstance(turn, Turn)
    asserts.assert_equal(1.0, turn.now)
    assert turn.conv.id == 'cli' and not turn.conv.is_persisted
    assert turn.conv_dir is None and turn.mm_dir is None
    assert isinstance(turn.controller, RequestController)
    # the session of the turn is resolved (a new one, starting at `now`)
    assert turn.session is turn.conv.active_session and turn.session.start == 1.0
    assert len(turn.memories) == 0 and turn.is_new_session


def test_resolve_session_conv_id_enables_persistence(llm):
    turn = llm._resolve_session(now = 1.0, conv_id = 'x')

    # `conv_id` implies `save` : the agent directory defaults to `agent_dir`
    assert turn.conv.directory == llm.agent_dir
    assert turn.conv_dir == os.path.join(llm.agent_dir, 'conversations', 'x')
    assert turn.mm_dir == os.path.join(llm.agent_dir, 'multimodal')


def test_resolve_session_explicit_directory(llm, tmp_path):
    agent = str(tmp_path / 'agent')
    turn  = llm._resolve_session(now = 1.0, conv_id = 'x', directory = agent)
    assert turn.conv.directory == agent and turn.mm_dir == os.path.join(agent, 'multimodal')


def test_resolve_session_explicit_conv_is_used_as_is(llm):
    # `Conversation()` is a throw-away, in-memory conversation (gate, judge, warmup)
    conv = Conversation(id = 'given')
    turn = llm._resolve_session(now = 1.0, conv = conv)

    assert turn.conv is conv and not conv.is_persisted
    assert turn.conv_dir is None and turn.mm_dir is None
    assert turn.session is conv.active_session


def test_resolve_session_save_false_overrides_conv_id(llm):
    # an explicit `save = False` wins over the `conv_id`-implied persistence
    turn = llm._resolve_session(now = 1.0, conv_id = 'x', save = False)
    assert turn.conv.directory is None and turn.conv_dir is None


def test_resolve_session_declares_the_kind_and_records_the_participant(llm):
    turn = llm._resolve_session(now = 1.0, conv_id = 'x', kind = 'dm', user_id = 'anna')
    assert turn.conv.kind == 'dm' and turn.conv.participants == ['anna']
    assert 'anna' in turn.conv.get_config()['participants']


def test_resolve_session_refuses_a_second_participant_in_a_dm(llm):
    conv = Conversation(id = 'c', kind = 'dm')
    llm._resolve_session(now = 1.0, conv = conv, user_id = 'anna')
    n_sessions = len(conv.session_ids)
    with pytest.raises(TurnRefused) as error:
        llm._resolve_session(now = 2.0, conv = conv, user_id = 'pazu', new_session = True)
    assert error.value.code == 'dm'
    # refused before its session is resolved : nothing recorded, no session opened
    assert conv.participants == ['anna'] and len(conv.session_ids) == n_sessions


def test_resolve_session_refuses_a_contradicting_kind(llm):
    llm._resolve_session(now = 1.0, conv_id = 'x', kind = 'group')
    with pytest.raises(TurnRefused) as error:
        llm._resolve_session(now = 2.0, conv_id = 'x', kind = 'dm')
    assert error.value.code == 'kind'


def test_resolve_session_resumes_then_expires(llm):
    conv  = Conversation(id = 'c')
    first = llm._resolve_session(now = 1.0, conv = conv).session

    assert llm._resolve_session(now = 2.0, conv = conv).session is first
    # no activity for more than `session_inactivity` : closed, a new session opens
    later = llm._resolve_session(now = 2.0 + llm.session_inactivity + 1, conv = conv).session
    assert later is not first and first.is_closed and first.reason == INACTIVITY


def test_resolve_session_forwards_the_session_arguments(llm):
    conv   = Conversation(id = 'c')
    first  = llm._resolve_session(now = 1.0, conv = conv).session
    second = llm._resolve_session(now = 2.0, conv = conv, new_session = True).session
    assert second is not first and first.reason == EXPLICIT

    third  = llm._resolve_session(now = 3.0, conv = conv, session_id = first.id).session
    assert third.continues == first.id and second.is_closed

    # the conversation's inactivity is overridden by the `inactivity` argument
    assert llm._resolve_session(now = 10.0, conv = conv, inactivity = 1.).session is not third


def test_resolve_session_memory(llm):
    turn = llm._resolve_session(now = 1.0)
    assert len(turn.memories) == 0 and llm._memory_manager is None     # never built

    turn = llm._resolve_session(now = 2.0, memory = _NO_GATE)
    assert isinstance(turn.memories, MemoryList) and turn.memories.session is turn.session
    assert isinstance(turn.memories['session_memory'], SessionMemory)
    # the agent is the memories' model (e.g. for their classifiers)
    assert turn.memories.model is llm


def test_resolve_session_flags_the_new_sessions(llm):
    conv = Conversation(id = 'c')
    assert llm._resolve_session(now = 1.0, conv = conv).is_new_session
    assert not llm._resolve_session(now = 2.0, conv = conv).is_new_session
    assert llm._resolve_session(now = 3.0, conv = conv, new_session = True).is_new_session


def test_resolve_session_metadata(llm):
    """ `session_metadata` describes the session the turn **opens** (the id of the external
        benchmark session being replayed, ...), and is ignored when one is resumed """
    conv = Conversation(id = 'c')

    turn = llm._resolve_session(now = 1.0, conv = conv, session_metadata = {'source_session_id' : 's1'})
    assert turn.session.metadata == {'source_session_id' : 's1'}

    resumed = llm._resolve_session(now = 2.0, conv = conv, session_metadata = {'source_session_id' : 's2'})
    assert resumed.session is turn.session and turn.session.metadata == {'source_session_id' : 's1'}

    opened = llm._resolve_session(
        now = 3.0, conv = conv, new_session = True, session_metadata = {'source_session_id' : 's2'}
    )
    assert opened.session.metadata == {'source_session_id' : 's2'}


def test_session_metadata_is_persisted_with_the_session(llm, tmp_path):
    agent = str(tmp_path / 'agent')
    llm.infer(
        text = 'hi', now = 1_800_000_000.0, conv_id = 'c', directory = agent,
        session_metadata = {'source_session_id' : 's1'}, _add_prompts = False
    )

    conv = llm.conv_manager.get_conv(conv_id = 'c', directory = agent)
    config = load_data(os.path.join(conv.get_session_dir(conv.last_session), 'config.json'))
    assert config['metadata'] == {'source_session_id' : 's1'}


def test_resolve_session_never_attaches_the_memories(llm, monkeypatch):
    """ The memories are not rolled back : before the commit of a turn, they only apply facts of
        the turns already finished (a rollback would lose them for good) """
    attached = []
    attach   = RequestController.attach_state

    def spy_attach(self, participant, /, state = None):
        attached.append(participant)
        return attach(self, participant, state)

    monkeypatch.setattr(RequestController, 'attach_state', spy_attach)

    turn = llm._resolve_session(now = 1.0, memory = _NO_GATE)
    assert attached == [turn.conv, turn.session]


def test_resolve_session_wires_turn_state(llm, asserts):
    turn = llm._resolve_session(now = 1.0, foo = 'bar')

    # free-form kwargs are kept on the Turn (routed to prompt / metadata / runtime downstream)
    asserts.assert_equal('bar', turn.kwargs.get('foo'))
    assert turn.controller is not None and not turn.controller.streaming


def test_infer_configures_the_turn(llm, asserts, monkeypatch):
    """ The configuration of the turn is set before its query : `max_input_length` resolved (clamped to the model
        limit), its generation budget (none for a scripted turn) """
    llm.model.max_input_length = 100
    turns, add_query = [], llm._add_query
    monkeypatch.setattr(llm, '_add_query', lambda turn, text: (turns.append(turn), add_query(turn, text))[-1])

    llm.infer(
        'hi', conv = Conversation(id = 'c'), save = False, max_input_length = 200,
        max_new_tokens = 16, foo = 'bar', _add_prompts = False
    )
    turn = turns[-1]
    asserts.assert_equal(100, turn.max_input_length)
    asserts.assert_equal(16, turn.generation_tokens)
    assert 'max_input_length' not in turn.kwargs and turn.kwargs['foo'] == 'bar'

    llm.infer('hi', conv = Conversation(id = 'c'), save = False, scripted_answer = 'ok', _add_prompts = False)
    assert turns[-1].scripted and turns[-1].generation_tokens is None


# ===================================================================================
#  Injectable clock : a single `now` stamps BOTH messages of the turn (F2 / F3)
# ===================================================================================

def test_single_now_stamps_both_messages(llm, asserts):
    """ The turn's `now` is the single source of time : it stamps the user **and** the assistant
        message with the **same** timestamp. This equality is intentional (a turn is one logical
        instant) — the variable, wall-clock inference latency is kept in the message metadata
        instead, so the log stays deterministically replayable. """
    conv = Conversation(id = 'c')
    now  = 1_700_000_000.0

    out = llm.infer(text = 'hi', now = now, conv = conv, save = False, _add_prompts = False)

    asserts.assert_equal('ok', out['predicted'])
    session = conv.active_session
    asserts.assert_equal(2, len(session))

    user, assistant = session.messages
    asserts.assert_equal('user', user.role)
    asserts.assert_equal('hi', user.text)
    asserts.assert_equal('assistant', assistant.role)
    asserts.assert_equal('ok', assistant.text)
    # the single injected `now` stamps both messages identically
    asserts.assert_equal(now, user.time)
    asserts.assert_equal(now, assistant.time)


def test_now_defaults_to_wallclock(llm):
    """ Without an injected `now`, the turn reads the wall-clock **once** and shares it. """
    conv   = Conversation(id = 'c')
    before = time.time()
    llm.infer(text = 'hi', conv = conv, save = False, _add_prompts = False)
    after  = time.time()

    user, assistant = conv.active_session.messages
    # the session starts at the turn's `now` too
    assert conv.active_session.start == user.time
    assert user.time == assistant.time
    assert before <= user.time <= after


def test_finalize_turn_stamps_assistant_with_now(llm, asserts):
    """ Granular counterpart : the assistant-stamping path in isolation (no runtime forward). """
    conv = Conversation(id = 'c')
    turn = llm._resolve_session(now = 42.0, conv = conv, save = False)
    turn.answer = 'ok'

    result = llm._finalize_turn(turn)

    asserts.assert_equal('ok', result['predicted'])
    asserts.assert_equal(1, len(turn.session))
    asserts.assert_equal('assistant', turn.session[-1].role)
    asserts.assert_equal(42.0, turn.session[-1].time)


# ===================================================================================
#  scripted turns : infer(scripted_answer = ...) (the answer is injected, never generated)
# ===================================================================================

def test_scripted_turn_appends_both_scripted_messages(llm, asserts):
    """ A scripted turn is `infer` minus the prompt rendering and the generation : both
        messages are appended at the injected `now`, tagged `scripted`, and the runtime is never
        called """
    conv = Conversation(id = 'c')
    now  = 1_700_000_000.0

    out = llm.infer(
        'question', scripted_answer = 'scripted answer', now = now, conv = conv, save = False,
        _add_prompts = False
    )

    asserts.assert_equal('scripted answer', out['predicted'])
    asserts.assert_equal([], llm.model.calls)

    user, assistant = conv.active_session.messages
    asserts.assert_equal(('user', 'question', now), (user.role, user.text, user.time))
    asserts.assert_equal(
        ('assistant', 'scripted answer', now), (assistant.role, assistant.text, assistant.time)
    )
    assert user.metadata['scripted'] is True and assistant.metadata['scripted'] is True
    # no prompt : neither hash nor input token count — how a replay tells it from a generated turn
    assert assistant.metadata['prompt_hash'] is None
    assert assistant.metadata['n_input_tokens'] is None


def test_the_images_of_a_message_are_bounded_by_their_prompt_cost(llm):
    """ `max_image_tokens` / `max_message_image_tokens` : recorded on the image items of the message (the bound shared
        by its images) ; without them, the items are left as they are """
    conv = Conversation(id = 'c')
    llm.infer(
        'regarde', image = ['a.jpg', 'b.jpg'], max_image_tokens = 1024, max_message_image_tokens = 1536,
        scripted_answer = 'ok', now = 1., conv = conv, save = False, _add_prompts = False
    )
    llm.infer('et ça', image = ['c.jpg'], scripted_answer = 'ok', now = 2., conv = conv, save = False, _add_prompts = False)
    first, _, second, _ = conv.active_session.messages
    assert [(item['image'], item['max_tokens']) for item in first.content if item['type'] == 'image'] == [
        ('a.jpg', 768), ('b.jpg', 768)
    ]
    assert [item for item in second.content if item['type'] == 'image'] == [{'image' : 'c.jpg', 'type' : 'image'}]


def test_scripted_and_generated_turns_share_the_session(llm, asserts):
    """ A scripted turn is regular history : the next generated turn lands in the same session,
        and only the scripted messages are tagged """
    conv = Conversation(id = 'c')

    llm.infer(
        'question', scripted_answer = 'scripted answer', now = 1000., conv = conv, save = False,
        _add_prompts = False
    )
    llm.infer(text = 'hi', now = 1001., conv = conv, save = False, _add_prompts = False)

    messages = conv.active_session.messages
    asserts.assert_equal(['question', 'scripted answer', 'hi', 'ok'], [m.text for m in messages])
    asserts.assert_equal(
        [True, True, False, False], [m.metadata.get('scripted', False) for m in messages]
    )


def test_scripted_turn_ignores_the_generation_configuration(llm, asserts):
    """ The generation / reasoning arguments are neither validated nor persisted : the log of a
        scripted turn does not depend on the `gen_params` it was replayed with """
    conv = Conversation(id = 'c')

    out = llm.infer(
        'question', scripted_answer = 'scripted answer', now = 1000., conv = conv, save = False,
        reasoning = True, thinking_budget = 8, max_new_tokens = 16, stop_words = ['x'],
        possible_answers = ['a', 'b'], _add_prompts = False
    )

    asserts.assert_equal('scripted answer', out['predicted'])
    asserts.assert_equal([], llm.model.calls)
    for message in conv.active_session.messages:
        for key in ('enable_thinking', 'preserve_reasoning', 'max_new_tokens', 'thinking_budget', 'reasoning'):
            assert key not in message.metadata, '`{}` persisted in a scripted message'.format(key)


def test_scripted_turn_rejects_a_non_string_answer(llm):
    conv = Conversation(id = 'c')
    with pytest.raises(ValueError):
        llm.infer('question', scripted_answer = 42, conv = conv, save = False, _add_prompts = False)

    # rejected before the session resolution : nothing was opened
    assert conv.active_session is None


def test_scripted_turn_requires_a_text(llm):
    """ `text = None` is the multimodal-cache side-channel : it cannot carry a scripted turn """
    conv = Conversation(id = 'c')
    with pytest.raises(ValueError):
        llm.infer(None, scripted_answer = 'answer', conv = conv, save = False, _add_prompts = False)

    assert conv.active_session is None


# ===================================================================================
#  _add_query : the per-turn step, shared by the generated and the scripted turns
# ===================================================================================

class _Spy(Memory):
    """ Records the events it receives and its selector calls, with the session size """
    name = 'spy'

    def __init__(self):
        super().__init__(None, None)
        self.seen = []

    def on_event(self, name, data = None):
        if name == 'message_heard':
            self.seen.append((name, data.text))
        else:
            session = data if name.startswith('session') else data.session
            self.seen.append((name, len(session)))
        super().on_event(name, data)

    def get_selectors(self, turn):
        self.seen.append(('selectors', len(turn.session)))
        return super().get_selectors(turn)

def _spy():
    spy = _Spy()
    return spy, MemoryList([spy])

@pytest.mark.parametrize('scripted_answer', [None, 'scripted answer'])
def test_memory_events_of_a_turn(llm, scripted_answer):
    """ Same events, same order for both kinds of turn : `session_open` (a new session), then
        `turn_begin` and the selectors (a generated turn only) before the user message is
        appended, then `turn_end` once the answer is in the session """
    spy, memories = _spy()
    llm.infer(
        'question', scripted_answer = scripted_answer, now = 1., conv = Conversation(id = 'c'),
        save = False, memory = memories, _add_prompts = False
    )

    expected = [('session_open', 0), ('turn_begin', 0)]
    if scripted_answer is None: expected.append(('selectors', 0))
    assert spy.seen == expected + [('turn_end', 2)]

def test_session_open_only_for_a_new_session(llm):
    spy, memories = _spy()
    conv = Conversation(id = 'c')
    for now in (1., 2.):
        llm.infer('question', now = now, conv = conv, save = False, memory = memories, _add_prompts = False)

    assert [name for name, _ in spy.seen].count('session_open') == 1

def test_an_aborted_turn_never_reaches_turn_end(llm, monkeypatch):
    spy, memories = _spy()
    monkeypatch.setattr(type(llm), '_generate', lambda self, turn: turn.controller.abort())

    output = llm.infer('question', now = 1., conv = Conversation(id = 'c'), save = False, memory = memories, _add_prompts = False)

    assert output['aborted'] is True
    assert [name for name, _ in spy.seen] == ['session_open', 'turn_begin', 'selectors']

def test_a_raising_turn_is_rolled_back(llm, monkeypatch, tmp_path):
    """ A turn raising before its commit (a runtime error, an interrupted kernel) leaves no orphan user
        message : the next turn persists its own exchange only """
    def fail(self, turn): raise KeyboardInterrupt()

    agent = str(tmp_path / 'agent')
    monkeypatch.setattr(type(llm), '_generate', fail)
    with pytest.raises(KeyboardInterrupt):
        llm.infer('lost question', now = 1_800_000_000.0, conv_id = 'c', directory = agent, _add_prompts = False)
    monkeypatch.undo()

    output = llm.infer('question', now = 1_800_000_010.0, conv_id = 'c', directory = agent, _add_prompts = False)
    assert [(m.role, m.text) for m in output['session'].messages] == [
        ('user', 'question'), ('assistant', output['predicted'])
    ]

    conv = llm.conv_manager.get_conv(conv_id = 'c', directory = agent)
    with open(os.path.join(conv.get_session_dir(conv.last_session), 'messages.jsonl'), encoding = 'utf-8') as f:
        assert len([line for line in f if line.strip()]) == 2

@pytest.mark.parametrize('end', ['completed', 'aborted', 'raising'])
def test_every_turn_ends_its_memory_turn(llm, monkeypatch, end):
    """ Whatever its end, the turn is closed for its memories (`end_turn`) : their results are applied again
        between two turns """
    spy, memories = _spy()
    if end == 'aborted':
        monkeypatch.setattr(type(llm), '_generate', lambda self, turn: turn.controller.abort())
    elif end == 'raising':
        def fail(self, turn): raise RuntimeError('Runtime failure (test)')
        monkeypatch.setattr(type(llm), '_generate', fail)

    def infer():
        return llm.infer('question', now = 1., conv = Conversation(id = 'c'), save = False, memory = memories, _add_prompts = False)

    if end == 'raising':
        with pytest.raises(RuntimeError): infer()
    else:
        infer()
    assert ('turn_begin', 0) in spy.seen and not memories.in_turn

def test_the_memories_are_returned_live(llm):
    output = llm.infer(
        'question', now = 1., conv = Conversation(id = 'c'), save = False, memory = _NO_GATE,
        return_output = True, _add_prompts = False
    )
    assert isinstance(output['memories'], MemoryList) and len(output['memories']) == 1


def test_add_query_appends_the_user_message_to_the_selected_context(llm):
    """ The context is selected before the message is appended to the session, then the message
        is appended to the selection ; the rendering is left to the per-pass `_prepare_prompt` """
    turn = llm._resolve_session(now = 1., conv = Conversation(id = 'c'), save = False)

    llm._add_query(turn, 'question')

    assert turn.query is not None and turn.message.role == 'user'
    assert turn.session[-1] is turn.message
    assert turn.context['messages'][-1] is turn.message
    assert 'scripted' not in turn.message.metadata
    assert turn.prompt is None and turn.tokens is None


def test_add_query_skips_the_context_selection_of_a_scripted_turn(llm, monkeypatch):
    import models.nlu.base_llm as base_llm

    def _fail(* args, ** kwargs):
        raise AssertionError('`get_context` called for a scripted turn')
    monkeypatch.setattr(base_llm, 'get_context', _fail)

    turn = llm._resolve_session(now = 1., conv = Conversation(id = 'c'), save = False)
    turn.scripted = True
    llm._add_query(turn, 'question')

    assert turn.context is None
    assert turn.session[-1] is turn.message and turn.message.metadata['scripted'] is True


# ===================================================================================
#  Abort protocol : the steps poll the request, `_finalize_turn` is the single exit
# ===================================================================================

def test_generate_is_a_noop_on_an_aborted_turn(llm):
    turn = llm._resolve_session(now = 1.0, conv = Conversation(id = 'c'), save = False)
    turn.controller.abort()

    llm._generate(turn)

    assert llm.model.calls == [], 'An aborted turn must not reach the runtime'
    assert turn.answer is None


def test_finalize_turn_returns_the_aborted_output(llm, asserts):
    turn = llm._resolve_session(now = 1.0, conv = Conversation(id = 'c'), save = False)
    turn.answer = 'ok'
    turn.controller.abort()

    asserts.assert_equal({'predicted' : None, 'aborted' : True}, llm._finalize_turn(turn))
    assert not any(m.role == 'assistant' for m in turn.session.messages)


# ===================================================================================
#  Session close : explicit close, and its notification to the memory layer
# ===================================================================================

def test_close_session(llm):
    conv    = Conversation(id = 'c')
    session = llm._resolve_session(now = 1.0, conv = conv).session

    assert llm.close_session(5.0, conv = conv) is session
    assert (session.is_closed, session.end, session.reason) == (True, 5.0, EXPLICIT)
    assert llm.close_session(conv = conv) is None               # nothing active anymore
    assert llm.close_session(conv = conv, return_output = True) == {'session' : None, 'memories' : None}


def test_close_session_is_notified_to_the_live_memories(llm):
    conv   = Conversation(id = 'c')
    llm.infer('question', now = 1.0, conv = conv, save = False, memory = _NO_GATE, _add_prompts = False)
    turn   = llm._resolve_session(now = 2.0, conv = conv, memory = _NO_GATE)
    memory = turn.memories['session_memory']
    assert memory.segment_id is not None

    output = llm.close_session(conv = conv, reason = 'command', return_output = True)
    assert output['session'] is turn.session and output['memories'].session is turn.session
    assert output['memories'].surface()['session'] == str(turn.session.id)
    # `session_close` : the open segment is closed with the session reason
    assert memory.segment_id is None and memory.boundaries[-1].reason == 'command'
    assert (None, 'c', turn.session.id) not in llm.memory_manager


def test_session_close_after_a_restart_reaches_the_memory(make_llm, tmp_path):
    # regression : the first turn after a restart closes the expired session while the memory
    # layer was never built in this process -> the close must still reach its memory (on disk)
    agent = str(tmp_path / 'agent')
    now   = 1_800_000_000.0

    llm = make_llm()
    llm.infer(text = 'hi', now = now, conv_id = 'c', directory = agent, memory = _NO_GATE, _add_prompts = False)
    session_id = llm.conv_manager.get_conv(conv_id = 'c', directory = agent).last_session

    restarted = make_llm()
    assert restarted._memory_manager is None
    turn = restarted._resolve_session(now = now + 2 * restarted.session_inactivity, conv_id = 'c', directory = agent)
    assert turn.session.id != session_id

    # the memory manager was built to close the session : its open segment is closed
    assert restarted._memory_manager is not None
    records = load_data(os.path.join(
        turn.conv.get_session_dir(session_id), 'memory', 'session_memory', 'boundaries', 'data.jsonl'
    ), default = [])
    assert [(r['kind'], r['reason']) for r in records] == [('session', INACTIVITY)]


def test_session_close_without_memory_never_builds_the_memory_manager(llm, tmp_path):
    agent = str(tmp_path / 'agent')
    now   = 1_800_000_000.0

    llm.infer(text = 'hi', now = now, conv_id = 'c', directory = agent, _add_prompts = False)
    turn = llm._resolve_session(now = now + 2 * llm.session_inactivity, conv_id = 'c', directory = agent)

    assert turn.session.start == now + 2 * llm.session_inactivity       # the old one was closed
    assert llm._memory_manager is None


# ===================================================================================
#  observe : a message heard without answer
# ===================================================================================

def _room(llm, memories = None, now = 1.):
    """ A room whose session is open : one turn of `anna` """
    conv = Conversation(id = 'room', kind = 'group')
    llm.infer('hi', now = now, conv = conv, user = 'anna', save = False, memory = memories, _add_prompts = False)
    return conv

def test_observe_records_a_heard_message_in_the_open_session(llm):
    spy, memories = _spy()
    conv    = _room(llm, memories)
    session = conv.active_session
    spy.seen.clear()

    result = llm.observe('aside', now = 5., conv = conv, user = 'pazu', memory = memories, save = False)

    message = session.messages[-1]
    assert result == {
        'heard' : True, 'reason' : None, 'conv_id' : 'room', 'session_id' : session.id, 'message_id' : str(message.id)
    }
    assert (message.role, message.text, message.user, message.heard, message.time) == ('user', 'aside', 'pazu', True, 5.)
    # not a turn : no turn event, and no activity of the session
    assert spy.seen == [('message_heard', 'aside')]
    assert session.last_time == 1. and 'pazu' in conv.participants and 'pazu' in session.participants

def test_observe_keeps_the_metadata_of_the_caller(llm):
    conv = _room(llm)
    llm.observe('aside', now = 5., conv = conv, user = 'pazu', save = False, metadata = {'exchange_id' : 'x1', 'heard' : False})
    message = conv.active_session.messages[-1]
    assert message.metadata['exchange_id'] == 'x1' and message.heard

def test_observe_never_opens_a_session(llm):
    conv = Conversation(id = 'room', kind = 'group')
    result = llm.observe('aside', now = 5., conv = conv, user = 'pazu', save = False)
    assert (result['heard'], result['reason']) == (False, 'no_session')
    assert conv.active_session is None and conv.session_ids == []

def test_observe_after_the_inactivity_of_the_agent(llm):
    conv  = _room(llm)
    gap   = llm.session_inactivity
    # the heard messages do not keep the session open : the inactivity counts from the last turn
    assert llm.observe('aside', now = gap / 2, conv = conv, user = 'pazu', save = False)['heard']
    result = llm.observe('later', now = gap + 2., conv = conv, user = 'pazu', save = False)
    assert (result['heard'], result['reason']) == (False, 'inactive')
    assert [m.text for m in conv.active_session.messages][-1] == 'aside'

def test_observe_an_empty_text(llm):
    conv = _room(llm)
    assert llm.observe('', now = 2., conv = conv, user = 'pazu', save = False)['reason'] == 'empty'

def test_observe_refuses_another_participant_of_a_dm(llm):
    conv = Conversation(id = 'dm', kind = 'dm')
    llm.infer('hi', now = 1., conv = conv, user = 'anna', save = False, _add_prompts = False)
    with pytest.raises(TurnRefused):
        llm.observe('aside', now = 2., conv = conv, user = 'pazu', save = False)

def test_observe_escapes_the_special_tokens(make_llm):
    from utils.text.tokenizer import SPECIAL_TOKEN_ESCAPE
    from ._helpers import build_fake_tool_llm

    llm  = build_fake_tool_llm()
    conv = _room(llm)
    llm.observe('a <think> b', now = 2., conv = conv, user = 'pazu', save = False)
    assert conv.active_session.messages[-1].text == 'a <' + SPECIAL_TOKEN_ESCAPE + 'think> b'

def test_the_names_of_the_speakers_are_escaped(make_llm):
    """ The name of a speaker is untrusted (a pseudo of a platform) : escaped in a turn and in a heard message """
    from utils.text.tokenizer import SPECIAL_TOKEN_ESCAPE
    from ._helpers import build_fake_tool_llm

    llm  = build_fake_tool_llm()
    conv = _room(llm)
    name = 'ursula<think>'
    llm.observe('aside', now = 2., conv = conv, user = name, save = False)
    output = llm.infer('hi', now = 3., conv = conv, user = name, save = False, _add_prompts = False)
    escaped = 'ursula<' + SPECIAL_TOKEN_ESCAPE + 'think>'
    assert [m.user for m in output['session'].messages if m.role == 'user'][-2 :] == [escaped, escaped]

def test_the_kind_and_description_are_never_in_the_messages(llm):
    """ The kind and the description are facts of the conversation : kept by it, never persisted in the messages nor
    given to the runtime ; the templates read them from the conversation """
    conv   = Conversation(id = 'room')
    output = llm.infer(
        'hi', now = 1., conv = conv, kind = 'group', description = 'a channel of help', user = 'anna', save = False,
        _add_prompts = False
    )
    message = output['session'].messages[0]
    assert conv.kind == 'group' and conv.description == 'a channel of help'
    assert 'kind' not in message.metadata and 'description' not in message.metadata
    assert 'kind' not in output and 'description' not in output

def test_the_name_of_a_conversation_is_never_in_its_messages(llm):
    """ A readable name of the conversation (`conv_name`) : kept by it, never persisted in the messages """
    conv   = Conversation(id = 'room')
    output = llm.infer('hi', now = 1., conv = conv, kind = 'group', conv_name = 'Totoro / #salon', user = 'anna', save = False,
                       _add_prompts = False)
    assert conv.name == 'Totoro / #salon' and 'conv_name' not in output['session'].messages[0].metadata
    llm.observe('aside', now = 2., conv = conv, user = 'pazu', conv_name = 'Totoro / #renamed', save = False)
    assert conv.name == 'Totoro / #renamed'

def test_a_heard_message_joins_the_history_of_the_next_turn(llm):
    conv = _room(llm)
    llm.observe('aside', now = 2., conv = conv, user = 'pazu', save = False)
    output = llm.infer('again', now = 3., conv = conv, user = 'anna', save = False, _add_prompts = False)

    session = output['session']
    assert [(m.role, m.text, m.heard) for m in session.messages][2 :] == [
        ('user', 'aside', True), ('user', 'again', False), ('assistant', output['predicted'], False)
    ]
    assert 'aside' in output['prompt']

def test_observe_is_persisted_and_served(llm, tmp_path):
    from models.nlu.base_llm import OBSERVE

    agent = str(tmp_path / 'agent')
    llm.infer('hi', now = 1., conv_id = 'room', directory = agent, kind = 'group', user = 'anna', _add_prompts = False)
    result = llm.handle_request(
        action = OBSERVE, text = 'aside', now = 2., conv_id = 'room', directory = agent, user = 'pazu', kind = 'group'
    )
    assert result['heard']

    records = load_data(os.path.join(agent, 'conversations', 'room', result['session_id'], 'messages.jsonl'))
    assert [(r['content'], r.get('heard', False)) for r in records][-1] == ('aside', True)
    assert 'heard' not in records[0]


# ===================================================================================
#  text = None : the multimodal-caching side-channel (single external entry point)
# ===================================================================================

def test_a_turn_requires_its_text(llm):
    with pytest.raises(ValueError):
        llm.infer(text = None, save = False, _add_prompts = False)


# ===================================================================================
#  Served model (`stream`) : `infer` requests and conversation actions
# ===================================================================================

def _serve(llm, requests):
    """ The results of `requests` served like in a model sub-process : `stream` over a queue """
    inputs = queue.Queue()
    for request in requests: inputs.put(request)
    inputs.put(None)        # `STOP`
    return llm.stream(inputs, return_results = True)

def test_a_served_model_closes_a_session_on_request(llm, tmp_path):
    """ The requests of a model sub-process : a turn, then the close a notebook calls at the end """
    agent = str(tmp_path / 'agent')
    now   = 1_800_000_000.0
    _, closed, nothing = _serve(llm, [
        {'text' : 'hi', 'now' : now, 'conv_id' : 'c', 'directory' : agent, '_add_prompts' : False},
        {'action' : CLOSE_SESSION, 'conv_id' : 'c', 'directory' : agent},
        {'action' : CLOSE_SESSION, 'conv_id' : 'c', 'directory' : agent}
    ])

    conv = llm.conv_manager.get_conv(conv_id = 'c', directory = agent)
    assert conv.active_session is None
    assert closed == {
        'conv_id' : 'c', 'session_id' : conv.last_session, 'start' : now, 'end' : now, 'reason' : EXPLICIT
    }
    assert nothing is None      # no active session anymore

def test_a_served_model_only_exits_with_its_engine_when_asked(llm):
    """ The hook of the runtime is the one of a process dedicated to the model """
    from models.nlu import base_llm

    _serve(llm, [])
    assert llm.model.on_engine_failure is None

    inputs = queue.Queue()
    inputs.put(None)
    llm.stream(inputs, exit_on_engine_failure = True, return_results = True)
    assert llm.model.on_engine_failure is base_llm._exit_on_engine_failure

def test_the_exit_of_a_dead_engine_leaves_the_requests_the_time_to_answer(monkeypatch):
    from models.nlu import base_llm

    timers, exits = [], []
    class Timer:
        def __init__(self, delay, fn): timers.append((delay, fn))
        def start(self): pass
    monkeypatch.setattr(base_llm.threading, 'Timer', Timer)
    monkeypatch.setattr(base_llm.logging, 'shutdown', lambda: None)
    monkeypatch.setattr(base_llm.os, '_exit', exits.append)

    base_llm._exit_on_engine_failure(None, RuntimeError('The engine `model` is dead'))
    (delay, exit_process), = timers
    assert delay == base_llm.ENGINE_FAILURE_EXIT_DELAY and exits == []

    exit_process()
    assert exits == [base_llm.ENGINE_FAILURE_EXIT_CODE] and exits[0] != 0

def test_a_served_model_survives_a_failing_request(llm, tmp_path):
    """ An error is the answer of its request : the next requests are still served """
    agent = str(tmp_path / 'agent')
    failed, answered = _serve(llm, [
        {'action' : 'unknown'},
        {'text' : 'hi', 'now' : 1.0, 'conv_id' : 'c', 'directory' : agent, '_add_prompts' : False}
    ])
    assert isinstance(failed, ValueError)
    assert answered is not None and not isinstance(answered, Exception)


# ===================================================================================
#  the measure of the history, and the cut of a truncated answer
# ===================================================================================

def test_count_message_measures_the_rendered_message(llm):
    from models.nlu.base_llm import _MESSAGE_OVERHEAD, _TOOL_ITEM_OVERHEAD
    from models.nlu.conversations import Message

    count = lambda text: len(llm.tokenizer.tokenize(text))
    message = Message(role = 'assistant', content = [
        {'type' : 'tool_call', 'mode' : 'native', 'name' : 'read', 'text' : 'read user'},
        {'type' : 'tool_result', 'mode' : 'native', 'name' : 'read', 'text' : 'a long card'},
        {'type' : 'text', 'text' : 'the answer'}
    ])
    plain = llm.count_message(message)
    assert plain == _MESSAGE_OVERHEAD + count('the answer')
    assert llm.count_message(message, preserve_tool_calls = True) == plain + count('read user') + count('a long card') + 2 * _TOOL_ITEM_OVERHEAD
    # a text-only model renders no image : nothing counted for it
    image = Message(role = 'user', content = [{'type' : 'text', 'text' : 'look'}, {'type' : 'image', 'image' : 'x.png'}])
    assert llm.count_message(image) == _MESSAGE_OVERHEAD + count('look')
    assert llm.count_message({'role' : 'user', 'content' : 'look'}) == _MESSAGE_OVERHEAD + count('look')

@pytest.mark.parametrize('text, expected', [
    ('First sentence. Second one is cu', 'First sentence.'),
    ('Is it? « Yes ! » and the', 'Is it? « Yes ! »'),
    ('A list :\n- one\n- two\n- thr', 'A list :\n- one\n- two'),
    ('No end at all', 'No end at all'),
    ('Version 3.5 is out', 'Version 3.5 is out'),
    ('Complete.', 'Complete.'),
    ('', '')
])
def test_trim_to_sentence(text, expected):
    from models.nlu.parsers import trim_to_sentence
    assert trim_to_sentence(text) == expected


# ===================================================================================
#  repetition_guard : a `RepetitionGuard` built at each pass from the earlier answers
# ===================================================================================

_GUARD = {'multiplier' : 0.8, 'allowed' : 2, 'opening_multiplier' : 1.}

def _guarded_turns(llm, ** kwargs):
    """ Two turns of one conversation : the runtime kwargs of each, and the output of the second """
    llm.model.supports_repetition_guard = True
    llm.model.reply_text = 'the same answer again and again'
    conv = Conversation(id = 'c')
    llm.infer(text = 'hi', conv = conv, save = False, _add_prompts = False, ** kwargs)
    first = llm.model.calls[-1]
    out = llm.infer(text = 'hi again', conv = conv, save = False, _add_prompts = False, ** kwargs)
    return first, llm.model.calls[-1], out


def test_generation_config_repetition_guard_requires_capability(llm):
    with pytest.raises(NotImplementedError):
        llm._get_generation_config(max_new_tokens = 1, repetition_guard = _GUARD)
    llm.model.supports_repetition_guard = True
    assert 'repetition_guard' not in llm._get_generation_config(max_new_tokens = 1, repetition_guard = _GUARD)


def test_infer_builds_a_repetition_guard_from_the_earlier_answers(llm):
    from models.nlu.processors import RepetitionGuard

    first, second, _ = _guarded_turns(llm, repetition_guard = _GUARD, temperature = 0.7)
    assert 'logits_processors' not in first, 'No earlier answer : no guard'

    guard = second['logits_processors']
    assert isinstance(guard, RepetitionGuard)
    expected = llm.tokenizer.encode(llm.model.reply_text, add_sos = False, add_eos = False, return_type = 'list')
    assert list(guard.source) == [int(i) for i in expected]
    assert guard.openings == [tuple(int(i) for i in expected[: guard.opening_tokens])]
    assert (guard.multiplier, guard.allowed, guard.opening_multiplier, guard.temperature) == (0.8, 2, 1., 0.7)
    assert set(guard.ends) <= guard.protected


@pytest.mark.parametrize('config, kwargs, starts', [
    ({}, {}, True), ({}, {'num_beams' : 2}, False), ({'word_boundaries' : False}, {}, False),
    ({'word_boundaries' : True}, {'num_beams' : 2}, True)
])
def test_the_repetition_guard_penalizes_word_starts_without_beam_search(llm, config, kwargs, starts):
    _, second, _ = _guarded_turns(llm, repetition_guard = {** _GUARD, ** config}, ** kwargs)
    assert (second['logits_processors']._starts is not None) == starts


def test_infer_persists_the_repetition_guard(llm):
    _, _, out = _guarded_turns(llm, repetition_guard = _GUARD)
    query = [m for m in out['session'].messages if m.role == 'user'][-1]
    assert query.metadata['repetition_guard'] == _GUARD


def test_infer_records_what_the_repetition_guard_did(llm):
    _, second, out = _guarded_turns(llm, repetition_guard = _GUARD)
    first, answer = [m for m in out['session'].messages if m.role == 'assistant']
    assert 'guard' not in first.metadata, 'No earlier answer : no guard'

    record = answer.metadata['guard']
    assert record == second['logits_processors'].measure(second['logits_processors'].source)
    assert record['steps'] == answer.metadata['n_output_tokens'] and record['penalized'] > 0


def test_a_failing_measure_of_the_guard_keeps_the_answer(llm, monkeypatch):
    from models.nlu.processors import RepetitionGuard

    def fail(self, tokens): raise RuntimeError('no measure')
    monkeypatch.setattr(RepetitionGuard, 'measure', fail)

    _, _, out = _guarded_turns(llm, repetition_guard = _GUARD)
    answer = [m for m in out['session'].messages if m.role == 'assistant'][-1]
    assert answer.content == llm.model.reply_text and 'guard' not in answer.metadata


def test_infer_without_repetition_guard(llm):
    _, second, out = _guarded_turns(llm)
    assert 'logits_processors' not in second
    assert all('guard' not in m.metadata for m in out['session'].messages)
    assert 'repetition_guard' not in [m for m in out['session'].messages if m.role == 'user'][-1].metadata

def test_the_audience_is_kept_by_the_conversation_never_in_its_messages(llm):
    """ The audience (the people who may read the conversation) : declared by a turn or a heard message, kept by the
    conversation (`None` : unchanged), never persisted in the messages """
    conv   = Conversation(id = 'room')
    output = llm.infer(
        'hi', now = 1., conv = conv, kind = 'group', audience = ['anna', 'pazu'], user = 'anna', save = False,
        _add_prompts = False
    )
    assert conv.audience == ['anna', 'pazu'] and 'audience' not in output['session'].messages[0].metadata
    llm.observe('aside', now = 2., conv = conv, user = 'pazu', audience = ['anna', 'pazu', 'sophie'], save = False)
    assert conv.audience == ['anna', 'pazu', 'sophie']
    llm.infer('again', now = 3., conv = conv, user = 'anna', save = False, _add_prompts = False)
    assert conv.audience == ['anna', 'pazu', 'sophie']
