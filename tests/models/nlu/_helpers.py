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

""" Keras-free test doubles for :class:`models.nlu.base_llm.BaseLLM`.

The point, exactly as for the :mod:`models.core` suite (see ``tests/models/core/_helpers.py``),
is to exercise the **orchestration** of ``BaseLLM`` — session resolution, generation-config
building, the injectable-clock contract — **without loading keras nor running a real engine**.

Two doubles make that possible :

  - :class:`FakeLLMRuntime` : a minimal concrete generation ``Runtime``. Unlike the core
    ``FakeRuntime`` (whose ``__call__`` raises), this one is *callable* : it returns a canned,
    tokenizer-encoded answer so a full ``infer`` round-trip can be driven. Its generation
    capabilities (``supports_streaming`` / ``supports_guided_decoding`` /
    ``supports_stop_condition``) are **per-instance** attributes (default ``True``) so a test can
    toggle one off and assert the capability gating of ``_get_generation_config``.

  - :func:`build_fake_llm` : instantiates ``BaseLLM`` through the inference-only code path
    (``runtime != 'keras'`` -> ``build_runtime('fake_llm', ...)``), with a keras-free char
    tokenizer carrying a tiny chat template (the same tokenizer family the ``prompts`` suite
    renders with). ``save = False`` keeps the whole construction off-disk, and a unique ``name``
    avoids the ``ModelInstances`` singleton cache colliding between tests.

The ``'fake_llm'`` runtime key is registered / cleared by the package ``conftest`` fixtures.
"""

import uuid
import string

from utils.text import Tokenizer, default_english_tokenizer
from runtimes import Runtime

from models.nlu import BaseLLM


# a minimal Jinja chat template : enough for `PromptFormatter.get_prompt` to render the selected
# messages into a prompt string (its exact content is irrelevant — the fake runtime ignores the
# input tokens and returns a canned answer). `role` / `content` are the message dict entries.
CHAT_TEMPLATE   = "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}{% endfor %}"

# a Qwen3.x-like reasoning template : the past reasoning is rendered from `reasoning_content`,
# and the generation prompt opens the block (`<think>`) or renders it empty (`<think></think>`)
REASONING_TOKENS    = ('<think>', '</think>')
REASONING_TEMPLATE  = (
    "{% for m in messages %}<{{ m['role'] }}>"
    "{% if m['role'] == 'assistant' %}<think>{{ m['reasoning_content'] or '' }}</think>{% endif %}"
    "{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}<assistant><think>"
    "{% if reasoning_effort %}[{{ reasoning_effort }}]{% endif %}"
    "{% if enable_thinking is defined and not enable_thinking %}</think>{% endif %}{% endif %}"
)


# a template rendering the native tools (`tools`, `tool_calls`, `tool` messages) in a compact
# Qwen-like format : enough to assert what reaches the template and the shape of the prompt
TOOL_TOKENS     = ('<tool_call>', '</tool_call>')
TOOL_RESPONSE   = '<tool_response>'
TOOLS_TEMPLATE  = (
    "{% if tools %}<tools>{% for t in tools %}{{ t | tojson }}{% endfor %}</tools>{% endif %}"
    "{% for m in messages %}<{{ m['role'] }}>"
    "{% if m['role'] == 'assistant' and m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}"
    "{{ m['content'] }}"
    "{% for c in m.tool_calls or [] %}<tool_call>{{ c.function.name }}{{ c.function.arguments | tojson }}</tool_call>{% endfor %}"
    "</{{ m['role'] }}>{% endfor %}"
    "{% if add_generation_prompt %}<assistant>"
    "{% if enable_thinking %}<think>{% endif %}{% endif %}"
)


class FakeToolLLM(BaseLLM):
    """ A `BaseLLM` with a native tool-call format and a reasoning mode (see `build_fake_tool_llm`) """
    reasoning_tokens    = ('<think>', '</think>')
    tool_call_tokens    = TOOL_TOKENS
    tool_response_token = TOOL_RESPONSE


class FakeReasoningLLM(BaseLLM):
    """ A `BaseLLM` with a reasoning mode (see `build_fake_reasoning_llm`) """
    reasoning_tokens    = REASONING_TOKENS

    def get_reasoning_kwargs(self, reasoning):
        kwargs = super().get_reasoning_kwargs(reasoning)
        if isinstance(reasoning, str): kwargs['reasoning_effort'] = reasoning
        return kwargs


class FakeLLMRuntime(Runtime):
    """ Minimal callable generation `Runtime` double (see module docstring).

        `__call__` encodes `reply_text` with the tokenizer forwarded by `BaseLLM._generate`
        and returns it shaped as `[batch][beam][ids]` (a plain list for a non-streaming call,
        a `_FakeStream` when `streaming = True`), mirroring the real runtimes' contract so the
        `RequestController.consume` / `decode_output` pipeline treats it like a genuine output.
        A `list` of replies is consumed one per call (the passes of a tool-calling turn), the
        last one being repeated. The stop conditions are **not** applied (a reply may overshoot).
    """

    supports_training   = False

    def __init__(self,
                 path   = None,
                 *,
                 engine = None,
                 reply_text = 'ok',
                 supports_streaming = True,
                 supports_guided_decoding   = True,
                 supports_stop_condition    = True,
                 supports_thinking_budget   = True,
                 supports_banned_tokens     = True,
                 max_input_length   = None,
                 max_output_length  = None,
                 max_seq_len    = None,
                 ** kwargs
                ):
        # NB: bypass `Runtime.__init__` (which would call `load_engine`) on purpose.
        self.path   = path
        self.engine = engine if engine is not None else object()

        self.reply_text = reply_text
        # per-instance capability flags : a test flips one off to hit the gating branch
        self.supports_streaming         = supports_streaming
        self.supports_guided_decoding   = supports_guided_decoding
        self.supports_stop_condition    = supports_stop_condition
        self.supports_thinking_budget   = supports_thinking_budget
        self.supports_banned_tokens     = supports_banned_tokens

        self.max_input_length   = max_input_length
        self.max_output_length  = max_output_length
        self.max_seq_len    = max_seq_len

        # records what `_generate` forwarded, so a test may assert on the merged runtime kwargs
        self.calls  = []

    def __call__(self, inputs, *, tokenizer = None, streaming = False, ** kwargs):
        self.calls.append({'streaming' : streaming, 'inputs' : inputs, ** kwargs})

        reply = self.reply_text
        if isinstance(reply, (list, tuple)):
            reply = reply[min(len(self.calls), len(reply)) - 1]
        ids = tokenizer.encode(
            reply, add_sos_and_eos = False, return_type = 'np'
        ).tolist()

        if streaming:
            return _FakeStream(ids)
        return [[ids]]                          # [batch][beam][ids]

    @staticmethod
    def load_engine(path, ** kwargs):
        raise AssertionError('FakeLLMRuntime.load_engine must never be called')


class _FakeStream:
    """ Minimal `InferenceStream` : yields the **cumulated** ids one token at a time, exposing the
        `abort()` / `is_aborted()` / `tokens` surface `RequestController.consume` relies on. """
    def __init__(self, ids):
        self.ids    = ids
        self.tokens = None
        self._aborted   = False

    def __iter__(self):
        for i in range(1, len(self.ids) + 1):
            self.tokens = [[self.ids[: i]]]     # [batch][beam][ids]
            yield self.tokens
            if self._aborted: break

    def abort(self):        self._aborted = True
    def is_aborted(self):   return self._aborted


def build_fake_llm(*, lang = 'en', template = CHAT_TEMPLATE, name = None, cls = BaseLLM,
                   tokenizer = None, ** kwargs):
    """ Instantiate a keras-free `BaseLLM` (or `cls`) backed by a `FakeLLMRuntime`.

        A unique `name` (unless given) sidesteps the `ModelInstances` singleton cache ; `save`
        defaults to `False` so nothing is ever written. Extra `kwargs` reach `BaseLLM.__init__`.
    """
    if name is None: name = 'fake-llm-{}'.format(uuid.uuid4())
    if tokenizer is None: tokenizer = default_english_tokenizer(template = template)
    return cls(
        lang    = lang,
        tokenizer   = tokenizer,
        runtime = 'fake_llm',
        name    = name,
        save    = False,
        ** kwargs
    )


def build_fake_reasoning_llm(** kwargs):
    """ A `FakeReasoningLLM` : the reasoning delimiters are single tokens of its tokenizer, so a
        `reply_text` such as `'thoughts</think>answer'` is generated as a real reasoning turn """
    return build_fake_llm(
        cls = FakeReasoningLLM,
        tokenizer   = default_english_tokenizer(
            template = REASONING_TEMPLATE, additional_tokens = list(REASONING_TOKENS)
        ),
        ** kwargs
    )


def lossless_tokenizer(template = TOOLS_TEMPLATE, additional_tokens = ()):
    """ A char tokenizer without cleaner (exact round-trip of code / tags), the delimiters of the
        reasoning and of the native tool calls being single tokens """
    symbols = ['\x00'] + [c for c in string.printable if c not in '\x0b\x0c\r']
    return Tokenizer(
        symbols, level = 'char', cleaners = [], template = template,
        additional_tokens = ['<think>', '</think>', * TOOL_TOKENS, TOOL_RESPONSE, * additional_tokens]
    )


def build_fake_tool_llm(** kwargs):
    """ A `FakeToolLLM` with a `lossless_tokenizer` (native tools supported by its template) """
    kwargs.setdefault('tokenizer', lossless_tokenizer())
    return build_fake_llm(cls = FakeToolLLM, ** kwargs)
