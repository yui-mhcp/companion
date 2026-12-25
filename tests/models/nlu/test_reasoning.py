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

""" Tests of the reasoning support, from the content model to `BaseLLM.infer`.

Keras-free. The reasoning delimiters must be **single tokens** (like `<think>` / `</think>` for
Qwen3.x) : the char tokenizer of the fake models gets them as `additional_tokens` (see
`tests/models/nlu/_helpers.build_fake_reasoning_llm`), so a fake reply such as
`'thoughts</think>answer'` is generated exactly like a real reasoning turn.

Covered :
  - the content helpers (`Message.text` excludes the reasoning, `Message.reasoning`)
  - `PromptFormatter.flatten_message_content` (`reasoning_content`, `preserve_reasoning`)
  - `OutputParser` / `StreamParser` (split on ids, initial state from the prompt, truncation,
    incremental == full parse)
  - `Turn.add_content` / `answer_content` / `pred` / the answer metadata
  - `BaseLLM` : the reasoning modes, their validation, the generation config (answer-only stop
    words, thinking budget), the history rendering and the streaming relay

The real Qwen3.8 template / tokenizer and the TRT-LLM budget processor are not available in
this environment : they are checked separately (see the notebook `test_qwen3_8.ipynb`).
"""

import numpy as np
import pytest

from utils.text import default_english_tokenizer
from models.nlu.turn import Turn
from models.nlu.parsers import OutputParser
from models.nlu.context.builder import filter_multimodal_content
from models.nlu.conversations import Message, Session, Conversation
from models.nlu.prompts.prompt_formatter import flatten_message_content
from models.nlu.request_controller import END_OF_STREAM, END_OF_REQUEST

from ._helpers import REASONING_TOKENS, build_fake_reasoning_llm


REASONING   = {'type' : 'reasoning', 'text' : 'secret thoughts'}
ANSWER      = {'type' : 'text', 'text' : 'the answer'}


@pytest.fixture
def tokenizer():
    return default_english_tokenizer(additional_tokens = list(REASONING_TOKENS))


@pytest.fixture
def parser(tokenizer):
    return OutputParser(tokenizer, reasoning_tokens = REASONING_TOKENS)


@pytest.fixture
def rllm(make_llm):
    # `make_llm` pulls the isolation fixtures (saving dir, registry, fake runtime)
    return build_fake_reasoning_llm()


def _ids(tokenizer, text):
    return tokenizer.encode(text, add_sos_and_eos = False, return_type = 'list')


# ===================================================================================
#  Content model
# ===================================================================================

def test_message_text_excludes_the_reasoning(asserts):
    msg = Message('assistant', [REASONING, ANSWER])
    asserts.assert_equal('the answer', msg.text)
    asserts.assert_equal('the answer', msg['text'])
    asserts.assert_equal('secret thoughts', msg.reasoning)


def test_message_without_reasoning(asserts):
    asserts.assert_equal(None, Message('assistant', 'hi').reasoning)
    asserts.assert_equal(None, Message('assistant', [ANSWER]).reasoning)


def test_message_reasoning_survives_the_round_trip(asserts):
    msg  = Message('assistant', [REASONING, ANSWER])
    copy = Message.from_dict(msg.to_json())
    asserts.assert_equal(msg.content, copy.content)
    asserts.assert_equal('secret thoughts', copy.reasoning)


def test_filter_multimodal_content_keeps_the_reasoning(asserts):
    # a `reasoning` item used to raise a `KeyError` (`keep_last_n_reasoning`)
    messages = [Message('user', 'hi'), Message('assistant', [REASONING, ANSWER])]
    filtered = filter_multimodal_content(messages, keep_last_n_image = 1)
    asserts.assert_equal([REASONING, ANSWER], filtered[1]['content'])


# ===================================================================================
#  PromptFormatter.flatten_message_content
# ===================================================================================

def _history():
    return [
        {'role' : 'user', 'content' : 'q1'},
        {'role' : 'assistant', 'content' : [REASONING, ANSWER]},
        {'role' : 'user', 'content' : 'q2'}
    ]


def test_flatten_drops_the_previous_reasoning_by_default(asserts):
    messages = flatten_message_content(_history())
    asserts.assert_equal('the answer', messages[1]['content'])
    assert 'reasoning_content' not in messages[1]


def test_flatten_preserve_reasoning(asserts):
    messages = flatten_message_content(_history(), preserve_reasoning = True)
    asserts.assert_equal('the answer', messages[1]['content'])
    asserts.assert_equal('secret thoughts', messages[1]['reasoning_content'])


def test_flatten_keeps_the_reasoning_of_the_current_turn(asserts):
    # after the last user message (e.g. a tool-calling loop) : always rendered
    messages = flatten_message_content(_history()[:2])
    asserts.assert_equal('secret thoughts', messages[1]['reasoning_content'])


def test_flatten_does_not_mutate_the_message_dicts(asserts):
    # the list is updated in place (like `normalize_message_content`), the dicts are copied
    history  = _history()
    original = history[1]
    flatten_message_content(history, preserve_reasoning = True)
    asserts.assert_equal([REASONING, ANSWER], original['content'])
    assert 'reasoning_content' not in original


def test_flatten_keeps_multimodal_items_and_drops_non_assistant_reasoning(asserts):
    image    = {'type' : 'image', 'image' : 'x.jpg'}
    messages = flatten_message_content([
        {'role' : 'user', 'content' : [REASONING, image, ANSWER]}
    ])
    asserts.assert_equal([image, ANSWER], messages[0]['content'])
    assert 'reasoning_content' not in messages[0]


def test_flatten_leaves_plain_messages_untouched(asserts):
    messages = [{'role' : 'user', 'content' : 'hi'}, {'role' : 'assistant', 'content' : [ANSWER]}]
    asserts.assert_equal(messages, flatten_message_content(list(messages)))


# ===================================================================================
#  OutputParser / StreamParser
# ===================================================================================

def test_parser_starts_in_reasoning(parser, tokenizer):
    assert parser.starts_in_reasoning(_ids(tokenizer, '<user>hi<assistant><think>'))
    assert not parser.starts_in_reasoning(_ids(tokenizer, '<user>hi<assistant><think></think>'))
    assert not parser.starts_in_reasoning(_ids(tokenizer, '<user>hi<assistant>'))
    assert not parser.starts_in_reasoning(None)


def test_parser_splits_reasoning_and_answer(parser, tokenizer, asserts):
    # (the fake char tokenizer lowercases and collapses the whitespaces : no `\n` here)
    parsed = parser.parse(_ids(tokenizer, ' some thoughts </think> the answer'), in_reasoning = True)
    asserts.assert_equal(
        [{'type' : 'reasoning', 'text' : 'some thoughts'}, {'type' : 'text', 'text' : 'the answer'}],
        parsed.items
    )
    asserts.assert_equal('the answer', parsed.text)
    asserts.assert_equal('some thoughts', parsed.reasoning)
    asserts.assert_equal(len(_ids(tokenizer, ' some thoughts ')), parsed.n_reasoning_tokens)
    assert not parsed.truncated


def test_parser_initial_state_from_the_prompt(parser, tokenizer, asserts):
    ids = _ids(tokenizer, 'thoughts</think>answer')
    asserts.assert_equal('answer', parser.parse(ids, prompt_ids = _ids(tokenizer, '<think>')).text)
    # the block is closed in the prompt : the whole output is the answer
    closed = parser.parse(_ids(tokenizer, 'answer'), prompt_ids = _ids(tokenizer, '<think></think>'))
    asserts.assert_equal([{'type' : 'text', 'text' : 'answer'}], closed.items)
    asserts.assert_equal(None, closed.n_reasoning_tokens)


def test_parser_block_opened_by_the_model(parser, tokenizer, asserts):
    parsed = parser.parse(_ids(tokenizer, '<think>hmm</think>answer'), in_reasoning = False)
    asserts.assert_equal(['reasoning', 'text'], [item['type'] for item in parsed.items])


def test_parser_truncated_reasoning(parser, tokenizer, asserts):
    parsed = parser.parse(_ids(tokenizer, 'still thinking'), in_reasoning = True)
    assert parsed.truncated
    asserts.assert_equal('', parsed.text)
    asserts.assert_equal('still thinking', parsed.reasoning)


def test_parser_accepts_runtime_output_shapes(parser, tokenizer, asserts):
    ids = _ids(tokenizer, 'a</think>b')
    for out in ([[ids]], [ids], np.array([ids]), [np.array(ids)], [list(np.array(ids))]):
        asserts.assert_equal('b', parser.parse(out, in_reasoning = True).text)


def test_inactive_parser(tokenizer, asserts):
    parser = OutputParser(tokenizer)
    assert not parser.is_active and parser.reasoning_token_ids is None
    asserts.assert_equal('x</think>y', parser.parse(_ids(tokenizer, 'x</think>y')).text)


def test_parser_rejects_multi_token_delimiters():
    with pytest.raises(ValueError):
        OutputParser(default_english_tokenizer(), reasoning_tokens = REASONING_TOKENS)


def test_stream_parser_matches_the_full_parse(parser, tokenizer, asserts):
    ids    = _ids(tokenizer, ' thoughts </think> the answer <think>more</think> end')
    full   = parser.parse(ids, in_reasoning = True)
    stream = parser.stream(in_reasoning = True)

    deltas = {'reasoning' : '', 'text' : ''}
    for i in range(1, len(ids) + 1):
        reasoning, text, reasoning_delta, text_delta = stream.update([[ids[: i]]])
        deltas['reasoning'] += reasoning_delta
        deltas['text']      += text_delta

    asserts.assert_equal('the answer \nend', full.text)
    asserts.assert_equal(full.text, text)
    asserts.assert_equal(text, deltas['text'])
    asserts.assert_equal(reasoning, deltas['reasoning'])
    asserts.assert_equal(full.reasoning, reasoning)


def test_stream_parser_no_answer_while_reasoning(parser, tokenizer, asserts):
    stream = parser.stream(in_reasoning = True)
    asserts.assert_equal(('abc', '', 'abc', ''), stream.update(_ids(tokenizer, 'abc')))


# ===================================================================================
#  Turn
# ===================================================================================

def _turn():
    conv = Conversation()
    return Turn(conv = conv, session = Session(id = 's', conv_id = conv.id), controller = None, now = 0.)


def test_turn_add_content_merges_consecutive_texts(asserts):
    turn = _turn()
    turn.add_content('Hel')
    turn.add_content([{'type' : 'text', 'text' : 'lo'}])
    asserts.assert_equal([{'type' : 'text', 'text' : 'Hello'}], turn.answer)
    # a text-only answer is stored as a plain string (the log is unchanged)
    asserts.assert_equal('Hello', turn.answer_content())
    asserts.assert_equal('Hello', turn.pred)


def test_turn_add_content_with_reasoning(asserts):
    turn = _turn()
    turn.add_content([REASONING, ANSWER])
    asserts.assert_equal([REASONING, ANSWER], turn.answer_content())
    asserts.assert_equal('the answer', turn.pred)
    asserts.assert_equal('secret thoughts', turn.reasoning)


def test_turn_pred_setter_and_empty_answer(asserts):
    turn = _turn()
    asserts.assert_equal(None, turn.pred)
    turn.answer = 'scripted'
    asserts.assert_equal('scripted', turn.answer)
    turn.add_content(' more')
    asserts.assert_equal('scripted more', turn.answer_content())


def test_turn_answer_metadata_reasoning(asserts):
    turn = _turn()
    assert 'n_reasoning_tokens' not in turn.answer_metadata()

    turn.n_reasoning_tokens, turn.reasoning_truncated = 12, True
    metadata = turn.answer_metadata()
    asserts.assert_equal(12, metadata['n_reasoning_tokens'])
    asserts.assert_equal(True, metadata['reasoning_truncated'])


# ===================================================================================
#  BaseLLM
# ===================================================================================

def _infer(model, text = 'hi', ** kwargs):
    kwargs.setdefault('conv', Conversation(id = 'c'))
    return model.infer(text = text, now = 1000., save = False, _add_prompts = False, ** kwargs)


def test_infer_reasoning_turn(rllm, asserts):
    rllm.model.reply_text = ' i should greet. </think> hello!'
    out = _infer(rllm, reasoning = 'low')

    asserts.assert_equal('hello!', out['predicted'])
    asserts.assert_equal('i should greet.', out['reasoning'])
    assert out['prompt'].endswith('<assistant><think>[low]'), out['prompt']

    assistant = out['session'].messages[-1]
    asserts.assert_equal(
        [{'type' : 'reasoning', 'text' : 'i should greet.'}, {'type' : 'text', 'text' : 'hello!'}],
        assistant.content
    )
    asserts.assert_equal('hello!', assistant.text)
    asserts.assert_equal(
        len(rllm.tokenizer.encode(' i should greet. ', add_sos_and_eos = False, return_type = 'list')),
        assistant.metadata['n_reasoning_tokens']
    )
    # the template kwargs are persisted (replay), in the user message metadata
    asserts.assert_equal('low', out['session'].messages[0].metadata['reasoning_effort'])


def test_infer_without_reasoning_is_unchanged(rllm, asserts):
    rllm.model.reply_text = 'hello!'
    out = _infer(rllm)

    assert out['prompt'].endswith('<think></think>'), out['prompt']
    asserts.assert_equal('hello!', out['predicted'])
    asserts.assert_equal(None, out['reasoning'])
    # a text-only answer stays a plain string in the log
    asserts.assert_equal('hello!', out['session'].messages[-1].content)
    assert 'n_reasoning_tokens' not in out['session'].messages[-1].metadata


def test_infer_truncated_reasoning(rllm, asserts):
    """ The generation stops inside the reasoning block : the turn has no answer, it is rolled back """
    rllm.model.reply_text = 'still thinking'
    conv = Conversation(id = 'c')
    out  = _infer(rllm, conv = conv, reasoning = True)

    asserts.assert_equal(None, out['predicted'])
    assert out['aborted'] and out['error'] == 'no_answer'
    # the session the turn opened is discarded with it
    assert conv.active_session is None or not conv.active_session.messages


@pytest.mark.parametrize('preserve', [False, True])
def test_infer_previous_reasoning_in_the_prompt(rllm, preserve):
    conv = Conversation(id = 'c')
    rllm.model.reply_text = 'secret</think>hello!'
    _infer(rllm, conv = conv, reasoning = True)

    rllm.model.reply_text = 'fine.'
    out = _infer(rllm, 'how are you?', conv = conv, preserve_reasoning = preserve)

    assert ('<assistant><think>secret</think>hello!' in out['prompt']) is preserve, out['prompt']
    if not preserve:
        # rendered exactly like a turn generated without reasoning
        assert '<assistant><think></think>hello!' in out['prompt'], out['prompt']


def test_infer_reasoning_validation(rllm, llm):
    with pytest.raises(ValueError):
        _infer(rllm, reasoning = 'extreme')
    with pytest.raises(ValueError):
        _infer(rllm, reasoning = 1)
    with pytest.raises(ValueError):
        _infer(rllm, reasoning = True, possible_answers = ['yes', 'no'])
    with pytest.raises(ValueError):
        _infer(rllm, reasoning = True, thinking_budget = -1)
    with pytest.raises(NotImplementedError):
        _infer(llm, reasoning = True)


def test_infer_answer_start_is_ignored_with_reasoning(rllm, asserts):
    rllm.model.reply_text = 'thoughts</think>answer'
    out = _infer(rllm, reasoning = True, answer_start = 'FORCED ')
    assert 'FORCED' not in out['prompt']
    asserts.assert_equal('answer', out['predicted'])


def test_infer_thinking_budget(rllm, asserts):
    rllm.model.reply_text = 'thoughts</think>answer'
    _infer(rllm, reasoning = True, thinking_budget = 32, max_new_tokens = 100)

    call = rllm.model.calls[-1]
    asserts.assert_equal(32, call['thinking_budget'])
    asserts.assert_equal(rllm.output_parser.reasoning_token_ids, call['reasoning_token_ids'])
    # `max_new_tokens` stays the budget of the answer
    asserts.assert_equal(133, call['max_new_tokens'])


def test_infer_thinking_budget_ignored_without_reasoning(rllm, asserts):
    rllm.model.reply_text = 'answer'
    _infer(rllm, thinking_budget = 32, max_new_tokens = 100)

    call = rllm.model.calls[-1]
    assert 'thinking_budget' not in call
    asserts.assert_equal(100, call['max_new_tokens'])


def test_generation_config_thinking_budget_requires_capability(rllm):
    rllm.model.supports_thinking_budget = False
    with pytest.raises(NotImplementedError):
        rllm._get_generation_config(thinking_budget = 8, max_new_tokens = 1)


def test_stop_words_apply_to_the_answer_only(rllm):
    """ A pass starting inside the reasoning block stops on the stop words of its answer only """
    from types import SimpleNamespace

    turn = SimpleNamespace(
        pass_max_new_tokens = None, runtime_kwargs = {}, repetition_guard = None, in_reasoning = True, tools = [],
        stop_words = ['STOP']
    )
    cond = rllm._get_pass_config(turn)['stop_condition']
    assert not cond('I will not STOP thinking')
    assert not cond('I will not STOP thinking</think>go on')
    assert cond('thinking</think>now STOP')
    # a pass starting out of the reasoning block : the whole text is checked
    turn.in_reasoning = False
    assert rllm._get_pass_config(turn)['stop_condition']('I will not STOP thinking')


@pytest.mark.parametrize('stream_reasoning', [False, True])
def test_infer_streaming(rllm, asserts, stream_reasoning):
    rllm.model.reply_text = 'abc</think>hello'
    steps = []
    out = _infer(
        rllm, reasoning = True, stream_mode = 'delta', stream_callback = steps.append,
        stream_reasoning = stream_reasoning
    )
    items = [s for s in steps if s is not END_OF_STREAM and s is not END_OF_REQUEST]

    if stream_reasoning:
        asserts.assert_equal('abc', ''.join(item['reasoning'] for item in items))
        asserts.assert_equal('hello', ''.join(item['text'] for item in items))
    else:
        # the answer only : nothing is streamed while the model reasons
        assert all(isinstance(item, str) for item in items)
        asserts.assert_equal('hello', ''.join(items))
        asserts.assert_equal(len('hello'), len(items))
    asserts.assert_equal('hello', out['predicted'])


def test_infer_streaming_text_mode_is_cumulated(rllm, asserts):
    rllm.model.reply_text = 'abc</think>hi'
    steps = []
    _infer(rllm, reasoning = True, stream_mode = 'text', stream_callback = steps.append)
    items = [s for s in steps if isinstance(s, str)]
    asserts.assert_equal(['h', 'hi'], items)
