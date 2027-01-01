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

import os
import time
import logging
import warnings
import threading
import contextlib

from functools import partial

from loggers import Timer, timer
from utils import FunctionCallback, QueueCallback, is_dataframe, pad_batch

from ..core import BaseModel, TextModelMixin
from .turn import Turn
from .tools import Toolkit, normalize_tools
from .tools.skills import SkillLibrary
from .tools.inner import (
    Closing, InnerTool, DeliveryRefused, Notice, StateUpdate, Suspension, InnerContext, InnerDecision, apply_state,
    agent_tools, tool_families
)
from .tools.views import Display, View
from .tools.tool_calls import (
    NATIVE, PYTHON, TOOL_MODES, PYTHON_MARKERS, LAST_ROUND_NOTICE, LAST_ROUND_NOTICE_CLOSING, execute_round,
    add_call_note, extract_round, python_stop_condition, round_results
)
from .memory import ConversationBusy, HandoverFailed, MemoryManager, has_memory
from .context import get_context
from .multimodal import bound_images
from .parsers import (
    OutputParser, answer_only, any_condition, flatten_ids, stop_words_condition, token_id, trim_to_sentence
)
from .processors import RepetitionGuard, guard_tokens
from .repetition import paragraphs
from .request_controller import RequestController
from .prompts import PromptFormatter, add_template_wrapper, get_translation
from .conversations import (
    AGENT_ACTOR, ConversationManager, ConversationSuspended, EDITS_INVALID, EXPLICIT, HEARD, INACTIVITY, NOT_SUSPENDED,
    OPEN, PROPOSED, REVIEW_FAILED, REVIEW_STALE, INNER_CLOSED, TurnRefused, VISIBLE, content_text, pop_content
)
from .conversations.inner import APPROVE_CLOSE, DELIVERED, DELIVERY_FAILED, INTERRUPT, REFUSE_CLOSE
from .conversations.message import REASONING, TOOL_CALL, TOOL_RESULT, TOOL_TYPES
from .memory.summary_memory import session_summaries
from .memory.utils import turn_of
from utils.translation import Translation, get_translation
from runtimes import ContextLengthError

logger = logging.getLogger(__name__)

# live objects of the `infer` output : never persisted, nor returned when `return_output = False`
_LIVE_KEYS  = ('conv', 'session', 'memories')
# the occupants a turn may close before it is admitted (`BaseLLM._admit`)
_MAX_ADMISSIONS = 3

# the fewest new tokens a pass after a round is generated with : below, the loop stops (`budget_stopped`)
_MIN_PASS_TOKENS    = 256

# The measure of a message of the history (`count_message`) : the tokens of the chat template around a
# message (`<|im_start|>role\n ... <|im_end|>\n`) and around a tool call / result. Estimates : the rendered
# prompt is measured exactly before each pass (`_fit_prompt`)
_MESSAGE_OVERHEAD   = 5
_TOOL_ITEM_OVERHEAD = 12
# A pass that does not fit in the model selects its context again (`_fit_prompt`) : the budget is lowered by
# the excess plus this margin, at most `_MAX_REBUILDS` times per pass
_REBUILD_MARGIN     = 128
_MAX_REBUILDS       = 3

# the `error` of the output of a turn rolled back because it produced no answer (see `infer`)
CONTEXT_OVERFLOW    = 'context_overflow'
NO_ANSWER           = 'no_answer'

# the model-agnostic effort levels of `infer(reasoning = ...)` (see `get_reasoning_kwargs`)
REASONING_EFFORTS   = ('low', 'medium', 'high')

# the actions a served model runs besides `infer` (see `BaseLLM.handle_request`) : each one is the method of its name,
# called with the kwargs of the request it reads
CLOSE_SESSION   = 'close_session'
HAND_OVER       = 'hand_over'
OBSERVE         = 'observe'
OCCUPANT        = 'occupant'
CLAIM           = 'claim'
INNER_EVENT     = 'inner_event'
INNER_CONVERSATIONS = 'inner_conversations'

# the event of a turn (`Turn.notify`) whose admission handed the agent over from other conversations :
# `{HANDOVER : {'closed' : [{conv_id, session_id, end}], 'handed' : [conv_id]}}`
HANDOVER        = 'handover'
RETRACT         = 'retract'
SHARE           = 'share'
# the events of a turn about the inner conversations (`Turn.notify`) : an inner conversation opened by the turn
# (`{INNER_KEY : {conv_id, inner_id, inner_conv_id, status, tool, call_id}}`), the events of its inner conversation the
# agent decided (`{INNER_EVENTS_KEY : [...]}`), the conversation resuming after its inner conversation (`{RESUMED :
# {conv_id, inner_id, status, call_id}}`)
INNER_KEY       = 'inner'
INNER_EVENTS_KEY    = 'inner_events'
# the key of the output of a turn whose calls changed the state of its inner conversation (`True`, see `_apply_state`)
INNER_CHANGED_KEY   = 'inner_changed'
# what the clients show of the inner conversation of a turn, changed by its calls before its commit (`Turn.notify` :
# `{INNER_DISPLAY_KEY : {conv_id, inner_id, display}}`, see `InnerTool.display`) — what an aborted turn told is not kept
INNER_DISPLAY_KEY   = 'inner_display'
# the view a call of the turn shows (`Turn.notify` : `{DISPLAY_KEY : {call_id, tool, display}}`, see `tools/views.py`), told
# as soon as its round is executed, and the same records in the metadata of the answer (`displays`)
DISPLAY_KEY     = 'display'
# the metadata of a heard message of an inner conversation telling a notice of its tool (its key, see
# `InnerTool.notices`)
INNER_NOTICE    = 'inner_notice'
# the block of the last message telling the agent of an inner conversation what its tool shows of it now
# (`InnerTool.agent_view`)
AGENT_VIEW      = 'agent_view'
RESUMED         = 'resumed'
# the activity of a resumption while the inner conversation is closed (`Turn.notify` : `{action : CLOSING, target :
# inner_id}`)
CLOSING         = 'closing'

# the end of the result of a call whose view is shown to the people (`BaseLLM._show_displays`)
_DISPLAYED      = Translation(fr = "(Affiché à l'écran.)", en = '(Shown on screen.)')

_ACTION_KWARGS  = {
    CLOSE_SESSION   : ('now', 'conv_id', 'directory', 'save'),
    HAND_OVER       : ('now', 'conv_id', 'directory', 'save'),
    OBSERVE         : (
        'text', 'now', 'conv_id', 'inner_id', 'directory', 'save', 'memory', 'inactivity', 'user', 'user_id', 'kind',
        'conv_name', 'audience', 'metadata', 'tools', 'skills', 'lang'
    ),
    OCCUPANT        : ('conv_id', 'directory', 'save', 'memory'),
    CLAIM           : ('now', 'conv_id', 'directory', 'save', 'memory', 'kind', 'conv_name', 'audience'),
    RETRACT         : ('key', 'directory', 'reason', 'now'),
    SHARE           : ('layer', 'conv_id', 'card', 'line', 'key', 'directory', 'agent', 'reason', 'now'),
    INNER_EVENT     : (
        'event', 'conv_id', 'inner_id', 'by', 'by_name', 'reason', 'now', 'directory', 'save', 'memory', 'lang', 'tools',
        'skills', 'edits', 'reviewed'
    ),
    INNER_CONVERSATIONS : ('conv_id', 'directory', 'save', 'tools', 'skills', 'inner_id', 'review', 'lang')
}

# the event of the agent told to its live memories after a change of its shared layers (`MemoryManager.notify_agent`)
LAYERS_CHANGED  = 'layers_changed'

# why a message was not heard (`BaseLLM.observe`) : no open session in its conversation, a session over by
# inactivity, an empty text
NO_SESSION  = 'no_session'
INACTIVE    = 'inactive'
EMPTY       = 'empty'

# The exit of a served model whose engine died (`stream(exit_on_engine_failure = True)`) : its code
# (`EX_SOFTWARE`, a crash for the owner of the process), and how long the process outlives the
# engine — the time for the requests it was serving to answer their callers with the failure
ENGINE_FAILURE_EXIT_CODE    = 70
ENGINE_FAILURE_EXIT_DELAY   = 2.

class BaseLLM(TextModelMixin, BaseModel):
    """
        Base class for (possibly multimodal) text-generation LLMs, playing the role of the **agent** :
        `directory` is where an agent is stored (its configuration, its conversations, its memories),
        independently of the model itself — `agent_dir` (`{model_name}/agent`) is only the default of a
        persisted turn without `directory`. The conversational structure is agent (`directory`) ->
        `Conversation` (a permanent place, e.g. a channel) -> `Session` (a continuous interaction,
        resolved at each turn, closed by inactivity or explicitly) -> `Message`.

        `infer` runs a **turn**, each step taking the `Turn` (see `turn.py`) and filling its own fields :
            1) session resolution (`_resolve_session`) : the conversation, the session, the memories
               and the `RequestController` of the request
            2) query addition (`_add_query`, once per turn) : the query formatted, the context
               selected (with the selectors of the memories), the user message added to the session
            3) prompt preparation (`_prepare_prompt`, `_fit_prompt`, `_prepare_multimodal`) : the chat
               template rendered and tokenized, the context selected again when it does not fit
            4) generation (`_generate`) : `compiled_infer` on the runtime, the steps relayed to the
               consumers when streaming (see `request_controller.py`), the output parsed into the
               content items of the answer
            5) finalization (`_finalize_turn`) : the answer added to the session and persisted, the
               inference callbacks
        Steps 3-4 are the **passes** of the turn (`_run_passes`) : one without tools, one more after
        each round of tool calls (`_run_tools`). Apart from the query (the input of the turn) and the
        `BaseModel.infer` plumbing of `_finalize_turn`, the steps take the `Turn` only : the
        configuration lives on it, on its controller (streaming) or in `turn.runtime_kwargs`
        (generation). Every step polls `turn.aborted` and stops early, `_finalize_turn` returning
        `turn.aborted_result()` : the single abort protocol of the pipeline.

        The **memory layer** (`models.nlu.memory`, `infer(memory = ...)`) receives events, and
        contributes selectors, tools and content items :
            session_close   the sessions closed by the resolution (or by `close_session`),
                            whatever the memory configuration of the turn (`MemoryManager`)
            session_open    the session is opened by the resolution of this turn
            turn_begin      the turn starts (before the context selection)
            get_selectors   the memories' contribution to the context selection
            turn_end        the turn is completed and persisted (never for an aborted turn)
            message_heard   a message heard without being addressed to the agent (`observe`) : out of any
                            turn, it joins the exchange of the next one
        The memories are never rolled back : before the commit of a turn, the events only apply facts
        of the turns already finished.

        **Reasoning** (models declaring `reasoning_tokens`) : the single assistant message of a turn
        holds `reasoning` / `text` items (split by the `OutputParser`), `Message.text` being the answer
        only. The previous reasoning is not rendered again unless `preserve_reasoning`.

        **Tool-calling loop** (`infer(tools = ...)`) : the given tools and those of the memories form a
        root `Toolkit` (`Turn.toolkit`), whose hooks drive the loop — the names bound in the programs
        (`bindings`, asked before each round), the output of a round and the end of the turn after it
        (`finalize`), the forced start of the passes after a round (`lead`), the `Interpreter` profile,
        the template of the `python_tools` section (`format`) and whether a python block cut by the
        generation budget is executed (`continue_truncated`). A pass stops at the end of its calls
        (`_get_pass_config`), executed then appended to the answer (`tool_call` / `tool_result` items,
        hidden from `Message.text`), and the next pass continues the answer. Once the rounds are spent,
        a last pass is generated with the **same** prompt (KV cache reuse) without executed call.

        The main runtime is **TensorRT-LLM** (streaming, guided decoding, stop conditions, thinking
        budget, logits processors) ; the keras runtime supports basic generation only (see the
        `Runtime` capabilities).
    """
    _directories    = {
        ** BaseModel._directories,
        'agent_dir'     : '{root}/{self.name}/agent'
    }

    _default_pretrained_model   = None

    # default inactivity gap (seconds) closing a session, overridden by the agent configuration
    # (`{directory}/config.json`), the conversation's, then `infer(inactivity = ...)`
    session_inactivity  = 1800.

    # the (single-token) delimiters of the reasoning block, `None` = no reasoning mode (see
    # `OutputParser`). Overridden by the reasoning models (e.g. `Qwen3_5`)
    reasoning_tokens    = None
    # the delimiters of a **native** tool call (`<tool_call>` / `</tool_call>` blocks, Qwen3.x /
    # Hermes format), `None` = no native tool calling ; the opening of a tool response, which a
    # native pass must never generate (a hallucinated result)
    tool_call_tokens    = None
    tool_response_token = None

    _default_loss   = 'TextLoss'
    _default_metrics    = 'TextAccuracy'

    input_signature     = TextModelMixin.text_signature
    output_signature    = TextModelMixin.text_signature
    decode_output   = TextModelMixin.decode_text

    def __init__(self,
                 lang,
                 *,

                 input_format   = None,
                 max_input_length   = None,
                 kv_cache_enable_block_reuse    = True,

                 ** kwargs
                ):
        pretrained = kwargs.pop('pretrained', self._default_pretrained_model)
        if 'tokenizer' not in kwargs and pretrained:
            kwargs['tokenizer'] = pretrained

        self._init_text(lang = lang, ** kwargs)

        self.input_format   = input_format
        self._max_input_length  = max_input_length

        if isinstance(pretrained, str): kwargs.setdefault('pretrained_name', pretrained)
        # only `build` (keras runtime) consumes it : the other runtimes receive every kwarg, and
        # would only drop (and warn about) it
        if kwargs.get('runtime', 'keras') == 'keras': kwargs['pretrained'] = pretrained
        super().__init__(kv_cache_enable_block_reuse = kv_cache_enable_block_reuse, ** kwargs)

        self.kv_cache_enable_block_reuse    = kv_cache_enable_block_reuse

        if hasattr(self.model, 'set_tokens'): self.model.set_tokens(** self.model_tokens)
        # the runtime's own tokenization (e.g. the stop strings of `trt_llm_api`) then uses the
        # tokenizer encoding the prompts, instead of loading the checkpoint's `transformers` one
        if hasattr(self.model, 'set_tokenizer'): self.model.set_tokenizer(self.tokenizer)

        self.conv_manager   = ConversationManager(inactivity = self.session_inactivity)
        self.prompt_formatter   = PromptFormatter(
            self.tokenizer,
            audio_token = getattr(self, 'audio_token', None),
            image_token = getattr(self, 'image_token', None),
            video_token = getattr(self, 'video_token', None)
        )
        # built on first use (`memory_manager`) : a model that never enables the memory layer
        # has no manager (nor worker threads)
        self._memory_manager    = None
        # `{agent directory : RLock}` : the admission of a turn atomic with the resolution of its session, and the
        # explicit closes, for the agents whose memories require it (`_agent_lock`)
        self._agent_locks       = {}
        self._agent_locks_guard = threading.Lock()
        # `(breaks, protected)` of the tokenizer for the repetition guard (computed at its first use)
        self._guard_tokens      = None
        self._output_parser     = None
        # `count_message` of the committed messages (they never change), by id and rendering
        self._message_lengths   = {}

    @property
    def memory_manager(self):
        """ The `MemoryManager` (registry of the per-session memories), created lazily """
        if self._memory_manager is None:
            self._memory_manager = MemoryManager(model = self)
        return self._memory_manager

    def stream(self, inputs, *, exit_on_engine_failure = False, ** kwargs):
        """
            Serves the requests of `inputs` (e.g. the input queue of a model sub-process) : each
            one is an `infer` call, or a conversation action (see `handle_request`). A failing
            request is answered with its error, and the next ones are still served
            (`stop_on_error = False`) : one bad request must not take the served model down

            A dead engine (`EngineFailure`) is not a bad request : every next one would fail the
            same way, in a process that still looks alive. With `exit_on_engine_failure` (a
            process dedicated to the model, see `models.nlu.stream`) the process exits instead,
            shortly after the failure : its owner sees a crashed model, and loads it again
        """
        kwargs.setdefault('stop_on_error', False)
        if exit_on_engine_failure and hasattr(self.model, 'on_engine_failure'):
            self.model.on_engine_failure = _exit_on_engine_failure
        return super().stream(inputs, fn = self.handle_request, ** kwargs)

    def handle_request(self, * args, action = None, ** kwargs):
        """
            A request of a served model (`stream`) : `infer(* args, ** kwargs)` without `action`,
            otherwise the conversation action `action` :
                - `close_session`   : `close_session` of the conversation (`conv_id`, `directory`,
                  `save`, `now`) : the very close a notebook calls at the end of a chat. Returns
                  `{conv_id, session_id, start, end, reason}`, or `None` when no session was active
                - `hand_over`       : `hand_over` of the conversation (same kwargs) : its session closed,
                  the agent handed over. Returns `{conv_id, session_id, end, surface}` (see `hand_over`)
                - `observe`         : `observe` of the `text` (same kwargs, plus `memory`, `inactivity`,
                  `user`, `user_id`, `kind`, `metadata`, `lang`) : a message heard without answer. Returns its `dict`
                  (see `observe`)
                - `occupant`        : the conversation holding the agent instead of the conversation `conv_id` (same
                  kwargs, plus `memory`). Returns its id, `None` when none (see `occupant`)
                - `claim`           : `claim` of the agent for the conversation `conv_id` (same kwargs, plus `memory`,
                  `kind`, `conv_name`, `audience`). Returns its `dict` (see `claim`)
                - `retract`         : `retract` of the line `key` of a shared layer of the agent `directory` (an
                  admin's action, `reason`). Returns its `dict` (see `retract`)
                - `share`           : `share` of a line into the shared layer `layer` of the agent `directory` (an
                  admin's action : the line `line` of the card `card` of the conversation `conv_id`, or the line `key`
                  of another layer, `reason`, `agent`). Returns its `dict` (see `share`)
                - `inner_event`     : `inner_event` of the inner conversation `inner_id` of the conversation `conv_id`
                  (`event`, `by`, `by_name`, `reason`, `now`, `memory`, `lang`). Returns its `dict` (see `inner_event`)
                - `inner_conversations` : the inner conversations of the conversation `conv_id` (see
                  `inner_conversations`)

            The kwargs of an action are the ones of an `infer` request (the configuration of the
            served model is merged into every request) : the action only reads its own
        """
        if action is None:
            return self.infer(* args, ** kwargs)
        elif action not in _ACTION_KWARGS:
            raise ValueError('Unknown request action : {!r}'.format(action))

        result = getattr(self, action)(** {key : kwargs.get(key, None) for key in _ACTION_KWARGS[action]})
        if action == CLOSE_SESSION and result is not None:
            result = {
                'conv_id'   : result.conv_id,
                'session_id'    : result.id,
                'start'     : result.start,
                'end'       : result.end,
                'reason'    : result.reason
            }
        return result

    def build(self, *, model = None, pretrained = None, ** kwargs):
        if model is not None: return super().build(model = model)

        if pretrained is not None:
            from architectures.transformers import get_pretrained_transformer

            super().build(
                model = get_pretrained_transformer(pretrained, ** kwargs)
            )
        else:
            super().build(** kwargs)

    @property
    def max_input_length(self):
        return self._max_input_length or getattr(self.model, 'max_input_length', None)

    @property
    def max_seq_len(self):
        """ The bound of the runtime on *prompt + generation* of a request (`None` : none known) """
        return getattr(self.model, 'max_seq_len', None)

    @property
    def max_output_length(self):
        return getattr(self.model, 'max_output_length', None)

    @property
    def default_metrics_config(self):
        return {
            'pad_value' : self.blank_token_idx,
            'eos_value' : self.eos_token_idx,
            'decode_fn' : partial(self.decode_text, remove_tokens = True)
        }

    def __str__(self):
        des = super().__str__()
        des += self._str_text()
        if self.input_format:
            des += "- Input format : {}\n".format(self.input_format)

        des += "- Max input length : {}\n".format(self.max_input_length)

        return des

    def prepare_input(self, data = None, ** kwargs):
        if is_dataframe(data): data = data.to_dict('records')
        if isinstance(data, list):
            return [self.prepare_input(d, ** kwargs) for d in data]

        input_format = kwargs.pop('format', self.input_format)

        if data is None:            data = kwargs
        elif isinstance(data, str): data = {** kwargs, 'text' : data}
        elif kwargs:    data = {** kwargs, ** data}

        return self.prepare_text(data, format = input_format, ** kwargs)

    @timer
    @add_template_wrapper('default')
    def infer(self,
              text  = None,
              *,

              scripted_answer   = None,

              now   = None,
              save  = None,
              conv  = None,
              conv_id   = None,
              session_id    = None,
              new_session   = False,
              session_metadata  = None,
              directory = None,
              inactivity    = None,
              timezone  = None,
              memory    = None,
              kind      = None,
              description   = None,
              conv_name = None,
              audience  = None,
              inner_id  = None,
              resume    = None,
              roles     = None,
              host_inner = True,
              host_display  = False,

              documents = None,
              max_input_length  = None,

              tools = None,
              skills    = None,
              tool_mode = None,
              max_tool_rounds   = 2,
              last_round_notice = False,
              preserve_tool_calls   = False,

              stop_words  = None,
              max_new_tokens  = 2048,
              min_new_tokens  = 2,
              possible_answers  = None,
              repetition_guard  = None,

              add_answer_start    = True,

              reasoning = False,
              thinking_budget   = None,
              preserve_reasoning    = False,

              request_id    = None,
              stream_mode   = 'text',
              stream_reasoning  = False,
              request_manager   = None,
              stream_callback   = None,
              wait_finalization = False,

              callbacks = None,
              predicted = None,
              overwrite = False,
              return_output = True,

              ** kwargs
             ):
        """
            Generates the LLM answer for the given `text` query.

            Arguments :
                - text  : the input query
                - scripted_answer   : the pre-written assistant answer (`str`) of a **scripted**
                  turn : it is injected instead of generated (see the note below). The
                  generation, reasoning and streaming arguments are then ignored

                - documents : the documents of the turn (RAG : parsed by the `paragraphs` selector)
                - max_input_length  : maximum number of input tokens. A negative value is a
                  margin subtracted from the model's own limit (its `max_input_length`, and
                  its `max_seq_len` minus the generation budget)
                - max_image_tokens / max_message_image_tokens (in `kwargs`) : the prompt cost of
                  an image of the message at most, and of all its images (shared equally) : the
                  model reduces them to it (`bound_images`, recorded on their items ; `None` :
                  their own size, within the bounds of the model)

                - tools : the tools the model may call (`Tool`s, `Toolkit`s or callables, see
                  `models.nlu.tools`), on top of those of the memories : enables the
                  tool-calling loop (see the class docstring), driven by the hooks of the tools.
                  A tool taking a `model` parameter receives this model
                - skills    : the skills of the agent (the option of a `SkillLibrary`, see `models.nlu.tools.skills` :
                  where they live, how they run ; `None` : none) : the offer of the turn (`Turn.skills`), presented by
                  its memories (the skills face of the `cards` memory : deferred tools), else declared tools — and the
                  library of the tools requiring it (`Tool.requires`, e.g. the workshop writing the skills)
                - tool_mode : `'native'` (the chat template's format) or `'python'` (code
                  blocks run by the AST `Interpreter`) ; default : `native` when the model and
                  its template support it, else `python`
                - max_tool_rounds   : the maximal number of rounds of calls executed in the turn
                  (a round = the calls of a generation pass), followed by a last pass without
                  executed call
                - last_round_notice : the results of the last round end with a notice that no tool can be called
                  anymore and that nothing is to be made up (`True` : `tool_calls.LAST_ROUND_NOTICE`, a text or a
                  `Translation` : its own) — never for a toolkit owning its protocol
                - preserve_tool_calls   : whether the tool calls / results of the **previous**
                  turns are re-rendered in the prompt (default : only their answers, see
                  `PromptFormatter.flatten_message_content`)

                - stop_words    : word(s) that stop the generation once generated
                - max_new_tokens    : maximum number of tokens to generate
                - min_new_tokens    : minimum number of tokens to generate : the end of the
                  message is forbidden before (`None` / `1` : none). The default `2` forbids an
                  empty answer (an end of message as the first token), which a chat model
                  otherwise imitates in the next turns ; capped by `max_new_tokens` (a 1-token
                  classification keeps its single token)
                - possible_answers  : restricts the generation to the given answers
                  (guided decoding)
                - repetition_guard  : the parameters of a `RepetitionGuard` (`dict`, `None` : off),
                  a DRY penalty on the runs and the paragraph openings of the earlier answers the
                  prompt shows (`Turn.repetition_sources`), built at each pass (requires a runtime
                  supporting it). Persisted in the user message

                - add_answer_start  : whether to prepend `answer_start` (the forced start of
                  generation) to the output text

                - reasoning : the reasoning mode of the turn, for the models supporting it (see
                  `reasoning_tokens`) : `False` (default, the model answers directly), `True` (the
                  model's default effort) or an effort level (`'low'` / `'medium'` / `'high'`),
                  translated into the chat-template kwargs by `get_reasoning_kwargs`. The
                  reasoning is stored in the assistant message (a `reasoning` content item,
                  excluded from `Message.text` hence from the memories) and returned as
                  `output['reasoning']`, `output['predicted']` being the answer only.
                  Incompatible with `possible_answers` ; `answer_start` is ignored (it would be
                  forced *inside* the reasoning block)
                - thinking_budget   : maximum number of reasoning tokens (requires `reasoning`
                  and a runtime supporting it) : the end of the block is forced once reached.
                  `max_new_tokens` then remains the budget of the **answer** (the runtime
                  receives `max_new_tokens + thinking_budget + 1`) ; without budget,
                  `max_new_tokens` bounds reasoning + answer
                - preserve_reasoning    : whether the reasoning of the previous turns is
                  re-rendered in the prompt (default : only the answers, see
                  `PromptFormatter.flatten_message_content`)

                - stream_mode   : what is forwarded to `stream_callback` / `request_manager` at
                  each generation step — `'raw'` (token ids), `'text'` (the **cumulated** text
                  so far, the default) or `'delta'` (only the new text). See `STREAM_MODES` :
                  `'text'` is drop-safe (a consumer may keep only the latest item), `'delta'`
                  is **not** (every item must be consumed)
                - stream_reasoning  : whether the streamed items carry the reasoning. By default
                  (`False`), the `'text'` / `'delta'` items are the **answer** only (nothing is
                  streamed while the model reasons) ; `True` streams `{'reasoning' : ...,
                  'text' : ...}` dicts instead (cumulated in `'text'` mode). Ignored in `'raw'`
                  mode
                - request_id / request_manager  : per-request control (abort / finalization) ;
                  see the `RequestController` docstring for the manager protocol
                - stream_callback   : `callable` (or object with a `put` method) called at each
                  generation step
                - wait_finalization : whether `finalize` waits for the `request_manager`

                - directory : the **agent** directory (`None` = in-memory agent, or `agent_dir`
                  when `save`)
                - conv / conv_id    : the `Conversation` (the permanent place, e.g. a channel),
                  given as is (`conv = Conversation()` : a throw-away, in-memory conversation)
                  or resolved by id (`'cli'` by default) within the agent
                - kind  : the kind of the conversation, `dm` or `group` (see `Conversation.kind`) : fixed by its first
                  declaration, a contradiction refuses the turn — and so does a second participant (`user_id`, else
                  `user`) in a `dm` (`TurnRefused`, the request ended). A fact of the conversation : never persisted in
                  the messages
                - description   : what the conversation is (e.g. the purpose of a room, see
                  `Conversation.description`) : kept by the conversation (`None` : unchanged), rendered by the templates as `conv_description`
                - conv_name : a readable name of the conversation (e.g. the name of a room on its platform, see
                  `Conversation.name`) : kept by the conversation (`None` : unchanged), rendered in a prompt by its
                  `handle` only (how the memories of another conversation name it)
                - audience  : the stable ids of the people who may read the whole history of the conversation (e.g. the
                  members of a room, see `Conversation.audience`) : kept by the conversation (`None` : unchanged), what
                  the memories reading other conversations check (`conversations.audience`)
                - save  : whether a conversation resolved by `conv_id` is persisted (default :
                  `conv_id is not None`). An explicit `conv` is persisted iff it has a `directory`

                - inner_id  : the id of an inner conversation within the conversation (an `InnerConversation`, see the
                  note on the inner conversations below) : the turn is a turn of this inner conversation, `conv` /
                  `conv_id` naming its parent (whose `kind`, `description`, `conv_name` and `audience` are declared)
                - resume    : the **resumption** of a conversation suspended on an inner conversation : `True`, or
                  `{'result' : ...}` (the structured outcome of the inner conversation, given by the caller instead of
                  the result of its tool : its delivery, else its `outcome`) — the turn has no `text`
                - roles     : the ids of the roles of the people of an inner conversation the turn may open (`{role :
                  [ids]}`, e.g. `{'admin' : [...]}`), resolved with the policy of the tool opening it
                - host_inner : whether the caller hosts the inner conversations of this turn (e.g. a platform showing
                  them) : `False`, no tool opening an inner conversation (`InnerTool`) is offered. A tool is not offered
                  either where it could not open its inner conversation (`InnerTool.refusal`, e.g. a person of its
                  policy who does not read the conversation)
                - host_display  : whether the caller shows the views of the calls of this turn (`Tool.show`, the function
                  `display` of a skill) beside the conversation : each one is told to it at once (`Turn.notify`,
                  `DISPLAY_KEY`), recorded in the metadata of the answer (`displays`), and the result of its call tells
                  the model that it is on screen. `False` : no view, nothing told
                - session_id / new_session / inactivity : the session resolution (see
                  `Conversation.resolve_session`) : by default, the active session is resumed
                  unless it expired (`inactivity` seconds without activity, default : the
                  conversation's, the agent's, then `session_inactivity`) ; `new_session = True`
                  closes it and opens a new one ; a `session_id` designating a closed session
                  opens a new session that continues it
                - timezone  : the time zone of the turn (an IANA name, e.g. `'Europe/Brussels'`) :
                  the **calendar** every date of the prompt and of the memories is read / written
                  in (default : the conversation's, the agent's — `{directory}/config.json` — then
                  the machine's local time). It is never a source of time : `now` stays the single
                  clock of the turn
                - session_metadata  : `Session.metadata` of the session this turn **opens**
                  (ignored when the active session is resumed) : the id of an external benchmark
                  session being replayed (`source_session_id`), a scenario session id, ...

                  The agent `directory` holds its `config.json` (e.g. `inactivity`), its conversations
                  (see `conversations.storage`) and their memories (see `memory.utils.storage`), and
                  the cached features of the multimodal models (`multimodal/`)

                - memory    : the memories of the turn (see `models.nlu.memory`) : `None`
                  (default, off — the baseline pipeline, prompt byte-identical), `True` (on,
                  default configuration), a configuration `dict` (the enabled memories, e.g.
                  `{'session_memory' : {...}}` or `{'working_memory' : {...}, 'segments' :
                  {...}}`, plus `memory_workers`) or an already built `MemoryList`. Resolved by
                  `memory_manager` per session

                - callbacks / predicted / overwrite / return_output  : see `BaseModel.infer`
                  (`overwrite` is irrelevant : a generation is never de-duplicated)

                - now   : the clock of the turn (a timestamp, default : the wall-clock, read once) :
                  it stamps both messages and every time-derived value of the prompt
                  (`date_string`, `strftime_now`, ...), making the turn replayable

                - kwargs    : forwarded to the prompt preparation and the runtime
            Return :
                - output    : `dict` with the `predicted` text + general information, filtered
                  by `filter_returned_output` when `return_output = False`. A turn with tools
                  adds `tool_mode` and `tool_rounds` (a json-able record per executed round :
                  its calls / code, outputs and errors, see `ToolRound.to_record`), and
                  `budget_stopped` : the loop stopped before a pass whose prompt exceeded the input
                  budget of the model (`max_input_length`, or `max_seq_len` without room for
                  the generation) — the turn keeps what its previous passes produced, its
                  executed rounds included

            Note : the prompt of every pass fits in the model — its length as the runtime counts it
            (the images expanded) within `max_seq_len` minus the generation budget. The context of
            the turn is selected within `max_input_length` (lowered to what the model leaves once
            the fixed part of the prompt is rendered, see `_context_budget`), and selected again
            with a lower budget when a pass does not fit (e.g. after the results of a tool round,
            see `_fit_prompt`). A turn that still produces **no answer** (its passes exceeding the
            model, or its generation stopped in its reasoning block) is rolled back like an aborted
            one, its output carrying the `error` (`context_overflow` / `no_answer`) — except a turn
            driven by a toolkit owning its protocol (its result is its rounds, e.g. the card writer)

            Note : an answer cut by its generation budget is cut back to its last complete sentence
            (in the session and in the streamed text), and marked `truncated` : a history ending in
            the middle of a sentence is imitated by the next answers

            Note : an **aborted** request returns `{'predicted' : None, 'aborted' : True}`, so
            that `output['predicted']` is always valid ; the session and the conversation are
            rolled back to their state at the beginning of the turn (see `RequestController`) —
            except a session closed by the resolution, which stays closed. The memories never
            saw the turn (no `turn_end`), and keep what they applied of the previous turns. A
            turn **raising** before its commit (a runtime error, an interrupted kernel) is rolled
            back the same way, then the exception is re-raised.

            Note : the **inner conversations**. A call of an `InnerTool` ends the turn (the round of the call, without
            result nor final pass) : once the turn is committed, the inner conversation is created (or opened again :
            the inner conversation its tool finds for the call, `find_inner`) with the policy of the tool, described and
            named by it, and the conversation is **suspended** on it — its turns are
            refused (`ConversationSuspended`), its session is never closed by inactivity, no other conversation is
            admitted in its place, and its memories do not receive the `turn_end` of the turn yet (the exchange is not
            over). The inner conversation is `open` (a first session with copies of the last messages of the
            conversation), unless its opening waits for an approval (`proposed`, see `inner_event`). The output has
            `inner`, and the consumer receives the event `{'inner' : {...}}`.
            The turns of the inner conversation (`inner_id = ...`) are those of a conversation of its own (its memories
            configured by the level `kinds.inner`), never admitted (the parent holds the agent), refused to whoever may
            not speak in it ; the agent may propose to end it (`finish`, an error once proposed) or abandon it
            (`abandon`), each ending its turn on the call, recorded when the turn is committed (output
            `inner_events`). An inner conversation without name is named by its tool as soon as it can
            (`InnerTool.inner_name`, asked at each turn, heard message, event and close of the inner conversation). Its
            delivery, once approved, is made by its tool (`deliver`) : a failure keeps it open (`delivery_failed`).
            The **resumption** (`infer(resume = ...)`, without `text`) closes the inner conversation (`interrupted` when
            it is still active, its result the `outcome` of its tool unless delivered) and its session (its final
            summary awaited), then continues the suspended exchange : the answers of the exchange are rendered as the
            answer in progress, followed by the outcome of the inner conversation (a `tool_result` paired with the call,
            formatted by the `output` of the tool found among `tools`, with its last summaries) — visible to the
            memories (`VISIBLE`), never part of the answer —, then the agent answers. The summaries of the inner
            conversation are relayed to the memories of the conversation (`summary`), then they receive the `turn_end`
            of the whole exchange. The output has `resumed`

            Note : a `scripted_answer` makes the turn **scripted** — the user `text` and the
            assistant answer are both given (a prerecorded exchange, e.g. the history of an
            external memory benchmark replayed before the probe question is generated). The
            context selection, the prompt rendering and the generation are skipped, while the
            session resolution, the user message addition (`_add_query`), the memory events and
            the finalization stay those of a generated turn : the memories see it exactly like a
            live one (`turn_begin`, then `turn_end` : segment registration, classification of the
            scripted answer), and the log is the one a live turn would have produced, both
            messages being tagged `scripted`. The output is the same `dict`
            (`predicted` = `scripted_answer`, `prompt` / `input_tokens` = `None`, `latency` = 0)
        """
        # validated before the session resolution : a rejected turn opens nothing
        if resume is not None and resume is not False:
            if text is not None or scripted_answer is not None or inner_id is not None:
                raise ValueError('A resumption has no `text`, no `scripted_answer` and no `inner conversation`')
            if new_session or session_id is not None:
                raise ValueError('A resumption continues the suspended session : no `new_session` nor `session_id`')
            if resume is not True and not isinstance(resume, dict):
                raise ValueError('`resume` is `True` or `{\'result\' : ...}`, got {!r}'.format(resume))
            resume = {} if resume is True else dict(resume)
        else:
            resume = None
            if text is None:
                raise ValueError('A turn requires its user `text`')

        scripted = scripted_answer is not None
        if scripted:
            if not isinstance(scripted_answer, str):
                raise ValueError('The `scripted_answer` must be a string, got {}'.format(type(scripted_answer)))
        else:
            self._validate_tools(
                tools, tool_mode = tool_mode, max_tool_rounds = max_tool_rounds, possible_answers = possible_answers
            )
            reasoning = self._validate_reasoning(
                reasoning, thinking_budget = thinking_budget, possible_answers = possible_answers
            )
            if not reasoning: thinking_budget = None
            # the chat-template kwargs (`enable_thinking`, `reasoning_effort`, ...) : regular prompt kwargs, persisted
            # in the message metadata like any other (a turn is replayable)
            kwargs.update(self.get_reasoning_kwargs(reasoning))
            if preserve_reasoning: kwargs['preserve_reasoning'] = True
            if preserve_tool_calls: kwargs['preserve_tool_calls'] = True
            if reasoning and kwargs.get('answer_start', None):
                # the forced start would be rendered right after the opening of the reasoning block
                logger.warning('`answer_start` is ignored when `reasoning` is enabled')
                kwargs.pop('answer_start')

        # the single clock of the turn : the wall-clock read once (unless injected)
        if now is None: now = time.time()

        turn = self._resolve_session(
            now = now,
            controller  = RequestController(
                tokenizer   = self.tokenizer,
                stream_mode = stream_mode,
                stream_reasoning    = stream_reasoning,
                callback    = stream_callback,
                request_id  = request_id,
                request_manager = request_manager,
                wait_finalization   = wait_finalization
            ),
            save = save,
            conv = conv,
            conv_id = conv_id,
            session_id  = session_id,
            new_session = new_session,
            session_metadata    = session_metadata,
            directory = directory,
            inactivity  = inactivity,
            timezone    = timezone,
            memory  = memory,
            kind    = kind,
            description = description,
            conv_name   = conv_name,
            audience    = audience,
            inner_id    = inner_id,
            resume      = resume,
            families    = tool_families(normalize_tools(tools)) if tools else None,
            tools       = tools,
            skills      = skills,
            ** kwargs
        )
        turn.roles  = roles
        turn.host_inner = bool(host_inner)
        turn.host_display   = bool(host_display)
        if turn.host_display and turn.skills is not None: turn.skills.show_displays(self._turn_lang(turn))

        # the configuration of the turn, constant across its passes. A scripted turn renders no prompt and generates
        # nothing : no entry of the reasoning / generation configuration lands in its metadata
        turn.scripted   = scripted
        turn.documents  = documents
        turn.add_answer_start   = add_answer_start
        if not scripted:
            turn.reasoning_mode = reasoning
            if stop_words: turn.stop_words = [stop_words] if isinstance(stop_words, str) else list(stop_words)
            if repetition_guard: turn.repetition_guard = dict(repetition_guard)

        turn.memories.begin_turn()
        try:
            # the sessions closed by the resolution have already been notified (`_resolve_session`)
            with Timer('memory turn_begin'):
                if turn.is_new_session: self._announce_session(turn.memories, turn.session)
                turn.memories.emit('turn_begin', turn)

            if not scripted:
                with Timer('generation config'):
                    # after `turn_begin` : the memories contribute their tools
                    self._resolve_tools(
                        turn, tools, tool_mode = tool_mode, max_tool_rounds = max_tool_rounds,
                        last_round_notice = last_round_notice
                    )
                    # the generation kwargs of the runtime : out of `turn.kwargs` (which flows to the prompt and the
                    # output `dict`), persisted in the user message (`_add_query`)
                    turn.runtime_kwargs = self._get_generation_config(
                        streaming   = turn.controller.streaming,
                        max_new_tokens  = max_new_tokens,
                        min_new_tokens  = min_new_tokens,
                        possible_answers    = possible_answers,
                        stop_words  = stop_words,
                        thinking_budget = thinking_budget,
                        repetition_guard    = repetition_guard
                    )
            # within what the model leaves to the generation budget of a pass (`turn.generation_tokens`)
            turn.max_input_length = self._resolve_max_input_length(
                max_input_length, generation_tokens = turn.generation_tokens
            )

            if resume is not None:
                self._add_resume(turn, resume, tools)
            else:
                self._add_query(turn, text)

            if scripted:
                turn.answer = scripted_answer
            else:
                self._run_passes(turn)
                error = self._answer_error(turn)
                if error is not None: return self._rollback(turn, error)
        except BaseException:
            # a turn failing before its commit (an error of the runtime, an interrupted kernel) is
            # rolled back like an aborted one : its user message would otherwise stay in the
            # session, and be persisted with the next turn (an orphan query, without answer)
            turn.controller.end_stream()
            turn.controller.abort()
            raise
        else:
            # returns the aborted output if the request was aborted at any step
            return self._finalize_turn(
                turn, callbacks = callbacks, predicted = predicted, return_output = return_output
            )
        finally:
            # whatever its end : the background results finished during the turn are applied now,
            # and the jobs they launch go on until the next turn (see `MemoryList`)
            turn.memories.end_turn()

    def _run_passes(self, turn):
        """
            Generates the answer of a turn : a single pass without tools, one more after each round of calls
            (`_run_tools`). A pass whose prompt does not fit in the model, even with its context selected again
            (`_fit_prompt`), ends the turn with what its previous passes produced (their rounds kept), rather than
            failing in the runtime. A prompt the runtime rejects (`ContextLengthError`) is measured again, once
            (`_shrink_after_rejection`). The answer cut by its budget is then cut back to its last sentence
            (`_trim_truncated`), and the stream of the passes ended
        """
        rejected = False
        while True:
            self._prepare_prompt(turn)
            if not self._fit_prompt(turn): break
            self._prepare_multimodal(turn)

            try:
                self._generate(turn)
            except ContextLengthError as e:
                if rejected or not self._shrink_after_rejection(turn, e): raise
                rejected = True
                continue

            # `False` : no call to execute (final answer), or aborted request
            if not self._run_tools(turn): break

        self._trim_truncated(turn)
        turn.controller.end_stream()

    @timer(name = 'session resolution')
    def _resolve_session(self,
                         *,

                         now,
                         controller = None,
                         save   = None,
                         conv   = None,
                         conv_id    = None,
                         session_id = None,
                         new_session    = False,
                         session_metadata   = None,
                         directory  = None,
                         inactivity = None,
                         timezone   = None,
                         memory = None,
                         kind   = None,
                         description    = None,
                         conv_name  = None,
                         audience   = None,
                         inner_id   = None,
                         resume     = None,
                         families   = None,
                         tools      = None,
                         skills     = None,

                         ** kwargs
                        ):
        """
            Opens the `Turn` of the request driven by `controller` (default : without stream) : resolves the
            `Conversation` (within the agent `directory`), the `Session` of the turn (see
            `Conversation.resolve_session`) and the memories (`turn.memories`, empty when off). `kwargs` is the
            free-form configuration of the turn (`turn.kwargs`), forwarded to `ConversationManager.get_conv` (the
            initial fields of a new conversation).

            The conversation refuses a turn contradicting its `kind`, or of a second participant in a `dm`
            (`TurnRefused`), then the memories admit it before its session is resolved — both atomic for the agent
            when a memory requires it (`_admission_lock`). A failure ends the request (a consumer waiting for it is
            released).

            A turn of an `inner_id` is resolved in the inner conversation (`_get_inner` : active, its speaker allowed),
            never admitted : its parent holds the agent. The `families` of cards of the tools of the turn
            (`tool_families`) are declared to the agent before its memories are resolved
            (`MemoryManager.declare_families`). A conversation suspended on an inner conversation refuses its turns
            (`ConversationSuspended`), except its resumption (`resume`), which closes the inner conversation first
            (`_close_inner`, with the tool of the inner conversation among `tools`) — a fact, kept whatever the outcome
            of the turn. The `skills` of the request are offered to the turn (`Turn.skills`, a `SkillOffer` of the
            library of the agent).

            The turn state is attached to the controller (`attach_state`) : the conversation (snapshotted
            **before** the resolution, so that a session opened by an aborted turn is discarded with it) and the
            session. The sessions *closed* by the resolution are persisted and notified to the memories right away
            (`session_close`) : they stay closed whatever the outcome of the turn. The memories are not attached :
            they are never mutated by the turn before its commit (`turn_end`).
        """
        if controller is None: controller = RequestController(tokenizer = self.tokenizer)

        user, participant = self._speaker(kwargs.get('user', None), kwargs.get('user_id', None))
        if user is not None: kwargs['user'] = user
        try:
            conv = self._get_conv(
                conv = conv, conv_id = conv_id, directory = directory, save = save, kind = kind, description = description,
                conv_name = conv_name, audience = audience, participant = participant if inner_id is None else None,
                ** kwargs
            )
            if inner_id is not None:
                conv = self._get_inner(conv, inner_id, participant)
            elif resume is None and conv.is_suspended:
                raise ConversationSuspended(conv.suspended['inner_id'])
            elif resume is not None and not conv.is_suspended:
                raise TurnRefused(NOT_SUSPENDED, 'the conversation {} is not suspended'.format(conv.id))
            if families and _with_memory(memory): self.memory_manager.declare_families(conv.directory, families)

            closed_occupants, handed = [], []
            with self._admission_lock(conv, memory):
                if _with_memory(memory) and not conv.is_inner:
                    closed_occupants, handed = self._admit(conv, memory, now = now, participant = participant)

                conv_state  = conv.get_state()
                # after the snapshot : an aborted turn does not record its participant
                conv.add_participant(participant)
                known_ids   = set(conv.session_ids)
                session, closed = self.conv_manager.resolve_session(
                    conv, now,
                    session_id  = session_id,
                    new_session = new_session,
                    inactivity  = inactivity,
                    metadata    = session_metadata
                )
            if resume is not None and session.id != conv.suspended['session']:
                raise RuntimeError('The session {} of the suspended exchange of {} is not active'.format(
                    conv.suspended['session'], conv.id
                ))
        except BaseException:
            controller.abort()
            controller.close()
            raise
        # out of the lock : the close of the sessions closed by the resolution
        self._notify_session_close(conv, closed)
        resources = self._resources(skills, conv)

        inner = None
        if resume is not None:
            try:
                # the close of the inner conversation waits for its memories (its final summary, its cards) : told to
                # the consumer
                controller.notify({'action' : CLOSING, 'target' : conv.suspended['inner_id']})
                inner = self._close_inner(conv, now, tools = tools, resources = resources)
            except BaseException:
                controller.abort()
                controller.close()
                raise

        controller.attach_state(conv, conv_state)
        controller.attach_state(session)

        turn = Turn(
            conv    = conv,
            session = session,
            now     = now,
            tz      = self.conv_manager.get_timezone(conv, timezone),
            controller  = controller,
            mm_dir      = _get_mm_dir(conv.directory),
            is_new_session  = session.id not in known_ids or session.metadata.get('announced', True) is False,
            kwargs      = kwargs
        )
        if inner is not None: turn.resume = {'inner' : inner, 'suspended' : dict(conv.suspended)}
        turn.resources = resources
        library = resources.get('skills', None)
        if library is not None: turn.skills = library.offer(conv, now = now, tz = turn.tz)

        # the baseline path keeps the empty default list : it never builds the memory manager
        if _with_memory(memory):
            turn.memories = self.memory_manager.resolve(memory, conv, session)
        # what the agent of an inner conversation hears before the message of the turn (its tool's notices)
        if conv.is_inner and resume is None:
            ctx     = self._inner_ctx(conv, resources, lang = self._turn_lang(turn), now = now)
            notices = self._add_notices(session, self._inner_tool(conv, tools, resources), ctx)
            if notices:
                self.conv_manager.save(conv, session)
                if _with_memory(memory) and self._hear(turn.memories, session, notices): turn.is_new_session = False
        # the consumer learns which conversations lost the agent to this one (e.g. a bot locking a room again)
        if handed: turn.notify({HANDOVER : {'closed' : closed_occupants, 'handed' : [str(conv_id) for conv_id in handed]}})

        return turn

    def _get_conv(self, *, conv = None, conv_id = None, directory = None, save = None, kind = None, description = None,
                  conv_name = None, audience = None, participant = None, ** kwargs):
        """ The `Conversation` of a request : `conv`, else the conversation `conv_id` of the agent `directory` (see
            `_resolve_directory`), loaded or created — its `kind` declared, its `description`, its name (`conv_name`) and
            its `audience` kept (see `ConversationManager.get_conv`), `kwargs` : the initial configuration of a new one.
            A `participant` it refuses raises (`Conversation.check_participant`) """
        if conv is not None:
            conv.declare(kind = kind, description = description, name = conv_name, audience = audience)
        else:
            conv = self.conv_manager.get_conv(
                conv_id     = conv_id,
                directory   = self._resolve_directory(conv_id = conv_id, directory = directory, save = save),
                kind        = kind,
                description = description,
                conv_name   = conv_name,
                audience    = audience,
                ** kwargs
            )
        conv.check_participant(participant)
        return conv

    def _speaker(self, user = None, user_id = None):
        """ `(user, participant)` of a message : the name of its speaker escaped (untrusted, e.g. a pseudo on a
            platform, see `escape_text`), and its stable id (`user_id`, else `user`) """
        if isinstance(user, str): user = self.escape_text(user)
        return user, user_id or user

    def _admit(self, conv, memory, *, now, participant = None, force = False):
        """
            The admission of the turn by the memories (`MemoryManager.admit`, see `memory/admission.py`) : a refusal
            raises ; an occupant (another conversation holding a resource of the agent) still active at `now` raises
            `ConversationBusy` (a bot may queue the turn) ; otherwise its session is closed when it is open (at its last
            activity, as its next turn would), then it is **handed over** (`MemoryManager.handover`, else its memories
            free it : `MemoryManager.vacate`) and the turn is asked again — an occupant still holding the resource after
            its handover, or whose close or handover raised (logged), raises `HandoverFailed` (tried again at the next
            turn). With `force`, an active occupant is closed and handed over as well (`claim`).
            Returns `(closed, handed)` : the closed sessions of the occupants handed over (`[{conv_id, session_id,
            end}]`), and the ids of every occupant handed over — with or without an active session —, in order
        """
        occupant, handed, closed = None, [], []
        for _ in range(_MAX_ADMISSIONS):
            occupant = self.memory_manager.admit(conv, memory, now = now, participant = participant)
            if occupant is None: return closed, handed
            if occupant.conv_id in handed: raise HandoverFailed(occupant)

            other  = self.conv_manager.get_conv(conv_id = occupant.conv_id, directory = occupant.directory)
            # a conversation suspended on an inner conversation holds the agent until its resumption, whatever its
            # activity
            if other.is_suspended: raise ConversationBusy(occupant, until = None)
            active = other.active_session
            if active is not None and not force:
                inactivity = self.conv_manager.get_inactivity(other)
                if inactivity is None or now - active.last_time <= inactivity:
                    raise ConversationBusy(occupant, until = active.last_time + inactivity if inactivity is not None else None)
            # an error of the close or of the handover keeps the agent held (fail-closed) : the turn waits
            try:
                if active is not None:
                    logger.info('The conversation {} is closed for {}'.format(other.id, conv.id))
                    session = self.close_session(conv = other, reason = EXPLICIT if force else INACTIVITY)
                    if session is not None:
                        closed.append({'conv_id' : str(other.id), 'session_id' : session.id, 'end' : session.end})

                logger.info('The conversation {} hands the agent over to {}'.format(other.id, conv.id))
                if self.memory_manager.handover(other) is None: self.memory_manager.vacate(other, memory)
            except Exception as e:
                logger.error('The handover of the conversation {} failed'.format(other.id), exc_info = True)
                raise HandoverFailed(occupant) from e
            handed.append(occupant.conv_id)
        raise ConversationBusy(occupant)

    def _admission_lock(self, conv, memory):
        """ The lock of the agent of `conv` when a memory of `memory` requires its admissions to be atomic
            (`MemoryManager.serial`), else a null context """
        if _with_memory(memory) and self.memory_manager.serial(conv, memory): return self._agent_lock(conv.directory)
        return contextlib.nullcontext()

    def _agent_lock(self, directory):
        """ The lock of the agent `directory` (a reentrant lock per directory, a null context in memory) : held by the
            admission of a turn and the resolution of its session when a memory requires it (`Memory.serial_admission`),
            and by an explicit close """
        if not directory: return contextlib.nullcontext()
        key = os.path.abspath(directory)
        with self._agent_locks_guard:
            if key not in self._agent_locks: self._agent_locks[key] = threading.RLock()
            return self._agent_locks[key]

    def _resolve_directory(self, *, conv_id = None, directory = None, save = None):
        """
            The agent directory of a conversation resolved by id : `None` (in-memory agent)
            unless `save` (default : `conv_id is not None`), `agent_dir` when `save` without
            `directory`
        """
        if save is None: save = conv_id is not None
        if not save: return None
        return directory or self.agent_dir

    def _notify_session_close(self, conv, sessions):
        """
            Notifies the closed `sessions` to their memories (`session_close`) : always when the
            memory manager is alive, and otherwise (e.g. the first turn after a restart) only for a
            session that has memory data on disk — the baseline path never builds the manager.
            Returns the closed `MemoryList`s
        """
        closed = []
        for session in sessions:
            if self._memory_manager is None and not has_memory(conv, session): continue
            memories = self.memory_manager.close_session(conv, session)
            if memories is not None: closed.append(memories)
        return closed

    @timer(name = 'query addition')
    def _add_query(self, turn, text):
        """
            Adds the `text` query to the turn — the **per-turn** step, run once whatever the
            number of passes — filling `turn.query` / `turn.context` / `turn.message` :
                1) query formatting (`PromptFormatter.prepare_query`, its special tokens escaped :
                   `escape_text`) and the content items of the memories (`get_content` : the attachments they render
                   leave the `attachments` of the message)
                2) context selection (`context.get_context`, with the memories' selectors, asked
                   once : `turn.memory_selectors`), within the budget the model leaves to the
                   context (`_context_budget`), skipped for a scripted turn
                3) addition of the user message to the session (and to the selected context)

            The order is the contract shared by the generated and the scripted turns : the
            context is selected before the message is appended (the selectors read the session,
            the new message is then appended to their selection explicitly). A **scripted** turn
            (`turn.scripted`) has no prompt : the context selection is skipped, and
            `turn.context` stays `None` — `Turn.answer_metadata` then records no `context` digest
        """
        kwargs  = turn.kwargs
        # the text of the user is untrusted : the special tokens it writes are escaped (the formats are not)
        turn.query  = self.prompt_formatter.prepare_query(self.escape_text(text), ** kwargs)

        # the items the memories add to the message (e.g. the mention of an attached document) : an attachment one
        # of them renders (its `file`) is not listed again among the `attachments` of the message
        content_items = turn.memories.get_content(turn)
        claimed = {item['file'] for item in content_items if item.get('file', None)}
        if claimed and kwargs.get('attachments', None):
            attachments = kwargs['attachments']
            if isinstance(attachments, str): attachments = [attachments]
            kwargs['attachments'] = [path for path in attachments if path not in claimed]

        # `metadata` is passed explicitly : it disables the automatic routing of the unknown kwargs (see
        # `Session._append`). The values of the turn are applied *last* : a caller-provided `time` / `role` is
        # overridden rather than colliding
        message_kwargs = turn.message_kwargs()
        message_kwargs.update({'text' : turn.query, 'role' : 'user', 'time' : turn.now})
        # the items the memories add to the message, by their type
        for item in content_items:
            items = message_kwargs.get(item['type'], None)
            items = [] if items is None else ([items] if not isinstance(items, (list, tuple)) else list(items))
            message_kwargs[item['type']] = items + [item]
        # the images of the message bounded by their prompt cost (`max_image_tokens` each, `max_message_image_tokens`
        # shared) : recorded on their items, the message costs the same at every turn
        if message_kwargs.get('image', None) is not None:
            message_kwargs['image'] = bound_images(
                message_kwargs['image'], kwargs.get('max_image_tokens', None), kwargs.get('max_message_image_tokens', None)
            )

        if not turn.scripted:
            # the memories contribute to the context selection only (e.g. a `working_memory`
            # selector with its items) : the entries stay out of `turn.kwargs`, so they reach
            # neither the persisted metadata nor the output `dict`
            turn.memory_selectors = turn.memories.get_selectors(turn)
            # the message of the turn, as it will be rendered : the fixed part of the prompt
            message = {'role' : 'user', 'content' : pop_content(dict(message_kwargs))}
            self._select_context(turn, self._context_budget(turn, message))

        turn.message = turn.session.add_message(metadata = turn.query_metadata(), ** message_kwargs)
        if turn.context is not None:
            turn.context.setdefault('messages', []).append(turn.message)

    def escape_text(self, text):
        """ An untrusted `text` (a message of a user, the result of a tool) with its special tokens escaped (see
            `Tokenizer.escape_special_tokens`) : it reads the same, but never encodes as them """
        escape = getattr(self.tokenizer, 'escape_special_tokens', None)
        return escape(text) if escape is not None and isinstance(text, str) else text

    def _select_context(self, turn, max_length):
        """
            Selects the context of the turn (`turn.context`, without the message of the turn) within
            `max_length` tokens (`turn.context_budget`, `turn.context_length` : what was selected).
            The memories' selectors are those of the turn (`turn.memory_selectors`), never asked
            again. Selected again (`_fit_prompt`), the message of the turn — already in its session
            — is left out of the history, then appended like the first time (so is it for a resumption, its
            message being the one of the suspended exchange, whose answers are left out as well : `exclude_ids`)
        """
        rebuild = turn.message is not None
        exclude = ({str(turn.message.id)} if rebuild else set()) | {str(i) for i in turn.exclude_ids}
        context, length = get_context(
            turn.conv,
            turn.session,
            turn.query,
            tokenizer   = self.tokenizer,
            directory   = turn.conv_dir,
            documents   = turn.documents,
            max_length  = max_length,
            measure     = partial(
                self.count_message,
                preserve_tool_calls = bool(turn.kwargs.get('preserve_tool_calls', False)),
                preserve_reasoning  = bool(turn.kwargs.get('preserve_reasoning', False))
            ),
            exclude     = exclude or None,
            return_length   = True,
            ** {** turn.kwargs, ** (turn.memory_selectors or {})}
        )

        if rebuild:
            # a lazy (conversation-wide) history is not filtered by `exclude`
            messages = [msg for msg in context.get('messages', None) or [] if str(_message_id(msg)) not in exclude]
            context['messages'] = messages + [turn.message]

        turn.context, turn.context_budget, turn.context_length = context, max_length, length
        return context

    def _context_budget(self, turn, message):
        """
            The budget of the context selection of the turn : its `max_input_length`, lowered to
            what the model leaves to the context — the input limit of a pass (see `_input_limit`)
            minus the **fixed** part of the prompt (rendered with the user `message` of the turn
            only : system prompt, tools, the images of the message, ...)
        """
        budget = turn.max_input_length
        limit  = self._input_limit(turn.generation_tokens)
        if not limit: return budget

        _, tokens, multimodal_data = self._render_prompt(turn, {'messages' : [message]})
        fixed = self._prompt_length(tokens, multimodal_data)
        room  = max(0, limit - fixed)
        if budget is None or room < budget:
            if logger.isEnabledFor(logging.INFO):
                logger.info('[LLM] Context budget : {} tokens (input limit {} - fixed part {})'.format(room, limit, fixed))
            budget = room
        return budget

    @timer(name = 'prompt preparation')
    def _prepare_prompt(self, turn):
        """
            Prepares the prompt of the pass (its query and context being selected, see
            `_add_query`) — the **per-pass** step — filling `turn.prompt` / `turn.tokens` /
            `turn.multimodal_data` and `turn.n_prompt_tokens` (its length as the runtime counts it,
            see `_prompt_length`) : chat-template rendering (`PromptFormatter.get_prompt`) +
            tokenization. The multimodal inputs are prepared once the pass fits
            (`_prepare_multimodal`)

            The tools of the turn are rendered according to its `tool_mode`, and the passes
            after the first one continue the answer in progress (`partial_answer`, without the
            `answer_start`, already part of it). `turn.in_reasoning` records whether the prompt
            leaves a reasoning block open (the stop condition of the pass depends on it)

            Nothing is done for an aborted request (`turn.aborted`)
        """
        if turn.aborted: return

        prompt, tokens, multimodal_data = self._render_prompt(turn, turn.context)

        turn.prompt, turn.tokens, turn.multimodal_data = prompt, tokens, multimodal_data
        turn.n_prompt_tokens = self._prompt_length(tokens, multimodal_data) + turn.prompt_correction
        turn.in_reasoning = self.output_parser.starts_in_reasoning(turn.tokens)

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug('Input prompt :\n{}'.format(prompt))

    def _render_prompt(self, turn, context):
        """ The prompt of the current pass of the turn with the `context` : `(prompt, tokens, multimodal_data)`. The
            templates know whether the conversation is a room (`is_group` : e.g. the name of the author of each user
            message, as in an inner conversation : `is_inner`) and what it is (`conv_description`, `None` : not
            described). The tools of the turn are rendered but the deferred ones (`Tool.deferred`). In an inner
            conversation, what its tool shows of it now (`turn.agent_view`) is the block `agent_view` (last of the last
            message when the configuration orders the blocks without it) """
        config = {
            'is_group' : turn.conv.is_group or turn.conv.is_inner, 'is_inner' : turn.conv.is_inner,
            'conv_description' : turn.conv.description
        }
        if turn.agent_view:
            # what the tool of the inner conversation shows of it now : a block of the last message, unless the
            # configuration places it
            config[AGENT_VIEW] = turn.agent_view
            order  = turn.kwargs.get('last_message_order', None)
            placed = AGENT_VIEW in (order or ()) or AGENT_VIEW in (turn.kwargs.get('prompt_order', None) or ())
            if order is not None and not placed: config['last_message_order'] = tuple(order) + (AGENT_VIEW, )
        if turn.tools:
            # a deferred tool is callable without being declared : it is never rendered (the prefix of the prompt does
            # not depend on it)
            config.update({
                'tools' : [tool for tool in turn.tools if not tool.deferred], 'tool_mode' : turn.tool_mode,
                'tool_profile' : turn.tool_profile
            })
            # a toolkit owning its protocol renders its own `python_tools` section
            tools_format = turn.toolkit.get_tools_format()
            if tools_format is not None and turn.tool_mode == PYTHON:
                config['python_tools_format'] = get_translation(tools_format, self._turn_lang(turn))
        if turn.n_passes or turn.answer_prefix:
            # the answer in progress (after the answers of a suspended exchange), continued after the lead of this pass
            # (the `lead` of the toolkit)
            partial = list(turn.answer_prefix or []) + turn.answer_items()
            if turn.n_passes and turn.pass_lead: partial = partial + [{'type' : 'text', 'text' : turn.pass_lead}]
            config.update({'partial_answer' : partial, 'answer_start' : None})

        prompt, multimodal_data = self.prompt_formatter.get_prompt(
            now = turn.now, timezone = turn.tz, ** {** turn.kwargs, ** (context or {}), ** config}
        )
        with Timer('tokenization'):
            tokens = self.tokenizer.encode(prompt, add_eos = False, return_type = 'np')
        return prompt, tokens, multimodal_data

    def _prompt_length(self, tokens, multimodal_data = None):
        """ The length of a prompt as the runtime counts it : its `tokens`, each multimodal placeholder
            expanded to the prompt cost of its item (`multimodal_tokens`) """
        length = len(tokens)
        for kind, items in (multimodal_data or {}).items():
            if not getattr(self, '{}_token'.format(kind), None): continue
            if not isinstance(items, (list, tuple)): items = [items]
            length += sum(self.multimodal_tokens(kind, item) - 1 for item in items)
        return length

    def _prepare_multimodal(self, turn):
        """ The multimodal inputs of the pass (`turn.runtime_kwargs`), from the items of its prompt """
        if turn.aborted: return

        # the items of a previous pass never outlive it (a context selected again may drop them)
        turn.runtime_kwargs.pop('multi_modal_data', None)
        if not turn.multimodal_data: return

        if not hasattr(self, 'prepare_multimodal_data'):
            raise NotImplementedError('{} is not multimodal'.format(self.name))

        with Timer('multimodal data'):
            turn.tokens, multimodal_inputs = self.prepare_multimodal_data(
                turn.tokens, directory = turn.mm_dir, ** turn.multimodal_data
            )
        turn.runtime_kwargs.update(multimodal_inputs)

    def count_message(self, message, *, preserve_tool_calls = False, preserve_reasoning = False):
        """
            The number of tokens of a message of the history (a `Message` or a message `dict`) as
            it is rendered in the prompt : its text, its tool calls / results (`preserve_tool_calls`),
            its reasoning (`preserve_reasoning`), its supported multimodal items at their prompt cost
            (`multimodal_tokens`, e.g. ~768 tokens for an image of Qwen3.x), and the chat template
            around them (estimated). The measure of the history selection (`_select_context`) and of
            the windows of the memories
        """
        is_message = not isinstance(message, dict)
        key = (str(message.id), preserve_tool_calls, preserve_reasoning) if is_message else None
        if key is not None and key in self._message_lengths: return self._message_lengths[key]

        content = message.content if is_message else message.get('content', message.get('text', ''))
        count   = lambda text: len(self.tokenizer.tokenize(text)) if text else 0

        length = _MESSAGE_OVERHEAD
        if isinstance(content, str):
            length += count(content)
        else:
            supported = self.prompt_formatter.supported_types
            for item in content or []:
                if isinstance(item, str):
                    length += count(item)
                    continue

                kind = item.get('type', 'text')
                if kind in TOOL_TYPES:
                    if preserve_tool_calls: length += count(item.get('text', None) or '') + _TOOL_ITEM_OVERHEAD
                elif kind == REASONING:
                    if preserve_reasoning: length += count(item.get('text', None) or '')
                elif kind == 'text' or kind not in supported:
                    # an unsupported item is rendered by its text, if any (e.g. an attached `document`)
                    length += count(item.get('text', None) or '')
                else:
                    length += self.multimodal_tokens(kind, item)

        if key is not None:
            if len(self._message_lengths) >= 8192: self._message_lengths.clear()
            self._message_lengths[key] = length
        return length

    @timer(name = 'generation')
    def _generate(self, turn):
        """
            Generates a pass on the runtime, relaying its steps to the consumers when streaming
            (see `RequestController.consume`), then parses its output into content items
            (`output_parser` : reasoning / answer, the parser starting inside a reasoning block
            when the prompt leaves one open) appended to `turn.answer`, the lead of the pass
            (`Turn.pass_lead`) starting its text.

            The runtime receives `turn.kwargs`, then `turn.runtime_kwargs` and the entries of the
            pass (`_get_pass_config`) merged **over** them : the explicit `infer` arguments win over
            a same-named caller kwarg. With tools, the streamed text is cut at the opening of a
            call, and the calls of the pass are extracted from its text (`extract_round`) : the
            `pending_round` executed by `_run_tools`.

            `turn.latency` (the measured inference time, apart from the clock of the turn), the
            token counts and the record of the repetition guard (`_record_guard`) are accumulated over
            the passes
        """
        if turn.aborted: return

        parser  = self.output_parser
        stream_parser = None
        if parser.is_active and turn.controller.streaming:
            stream_parser = parser.stream(prompt_ids = turn.tokens)

        _t0 = time.time()
        # the runtime call and the consumption of its stream (the whole generation when streaming)
        with Timer('runtime inference'):
            config  = {** turn.kwargs, ** turn.runtime_kwargs, ** self._get_pass_config(turn)}
            stream  = self.compiled_infer(turn.tokens[None], tokenizer = self.tokenizer, ** config)
            out = turn.controller.consume(stream, parser = stream_parser, ** self._get_stream_config(turn))
        turn.latency += time.time() - _t0

        if turn.aborted: return

        if parser.is_active:
            with Timer('output parsing'):
                parsed  = parser.parse(out, prompt_ids = turn.tokens)
            items   = parsed.items
            if parsed.n_reasoning_tokens is not None:
                turn.n_reasoning_tokens = (turn.n_reasoning_tokens or 0) + parsed.n_reasoning_tokens
            if parsed.truncated:
                turn.reasoning_truncated = True
                logger.warning(
                    'The generation stopped inside the reasoning block ({} tokens) : the answer '
                    'is empty. Increase `max_new_tokens` or set a `thinking_budget`'.format(
                        parsed.n_reasoning_tokens
                ))
        else:
            pred = self.decode_output(out)[0]
            if isinstance(pred, list):
                if len(pred) > 1:
                    warnings.warn('Multiple outputs have been generated, which is not supported yet. Only the 1st one will be returned')
                pred = pred[0]
            items = [pred]

        # the forced start of this pass (`answer_start`, then the `lead` of the toolkit) is part of its text
        lead = turn.pass_lead
        if turn.add_answer_start and lead:
            items = [lead] + list(items)

        if turn.tools:
            call_token  = self.tool_call_tokens[0] if self.tool_call_tokens else None
            has_calls   = turn.tool_mode == NATIVE and any(
                call_token in (item if isinstance(item, str) else item.get('text', None) or '') for item in items
                if isinstance(item, str) or item.get('type', 'text') == 'text'
            )
            items, turn.pending_round = extract_round(
                items,
                mode    = turn.tool_mode,
                index   = len(turn.tool_rounds),
                exhausted   = turn.tools_exhausted,
                allowed     = turn.closing_tools,
                continue_truncated  = bool(turn.toolkit.get_continue_truncated()),
                tools   = turn.tools_by_name,
                call_token  = call_token,
                response_token  = self.tool_response_token
            )
            turn.calls_dropped = has_calls and turn.pending_round is None

        turn.add_content(items)
        if turn.answer is None: turn.answer = ''
        turn.n_passes += 1

        n_tokens = _count_tokens(out)
        if n_tokens is not None:
            turn.n_output_tokens = (turn.n_output_tokens or 0) + n_tokens
        self._record_guard(turn, config.get('logits_processors', None), out)

        # why the pass ended : cut by its generation budget, unless it ends with calls to execute
        turn.finish_reason = _finish_reason(stream)
        if turn.finish_reason is not None:
            truncated = turn.finish_reason == 'length'
        else:
            budget    = config.get('max_new_tokens', None)
            truncated = bool(budget and n_tokens is not None and n_tokens >= budget)
        turn.truncated = truncated and turn.pending_round is None

    @timer(name = 'turn finalization')
    def _finalize_turn(self, turn, *, callbacks = None, predicted = None, return_output = True):
        """
            Closes the turn : appends the answer to the session, persists it, applies the
            inference callbacks and resolves the value to return (see
            `BaseModel._finalize_predictions`).

            Returns the aborted output if the request has been aborted by any previous step or
            while finalizing : the session has then been rolled back by the controller, so it
            is not persisted. This entry check is the single exit point of an aborted turn (the
            steps only stop early), as `RequestController.finalize` does not poll the request
            itself.

            The session is persisted **before** the callbacks : a raising callback must not
            lose a turn that was otherwise complete.

            The memories receive `turn_end` once the turn is committed, the answer is in the
            session and the session is persisted (their data never references an unpersisted
            message) ; their data is persisted right after (their own storage)

            The inner conversations (see `infer`) : the answer of a resumption starts with the outcome of the inner
            conversation, the conversation is no longer suspended and the summaries of the inner conversation are
            relayed to its memories before `turn_end` ; the events of a turn of an inner conversation are recorded ; a
            turn ending on the call of a tool opening an inner conversation opens it, suspends the conversation, and its
            memories wait for the resumption (no `turn_end`). The consumer of the request learns these facts
            (`Turn.notify` : `inner`, `inner_events`, `resumed`) before its end (`RequestController.end_request`)
        """
        if turn.aborted or not turn.controller.finalize(end = False):
            return turn.aborted_result()

        try:
            opened, resumed, events, changed = self._commit_turn(turn)
        finally:
            turn.controller.end_request()

        result = {
            'predicted' : turn.pred,
            'reasoning' : turn.reasoning,

            'conv'  : turn.conv,
            'session'   : turn.session,
            'memories'  : turn.memories,
            'query' : turn.query,
            'format'    : turn.kwargs.get('format', None),
            'prompt'    : turn.prompt,
            'input_tokens'  : turn.tokens,
            'latency'   : turn.latency,
            # the token counts of the answer metadata (the last pass's prompt, every pass's output)
            'n_input_tokens'    : turn.n_input_tokens,
            'n_prompt_tokens'   : turn.n_prompt_tokens,
            'n_output_tokens'   : turn.n_output_tokens,
            'truncated'     : turn.truncated,
            ** turn.kwargs
        }
        if turn.tools:
            result.update({
                'tool_mode'     : turn.tool_mode,
                'tool_rounds'   : [tool_round.to_record() for tool_round in turn.tool_rounds],
                'budget_stopped'    : turn.budget_stopped
            })
        if opened is not None:  result[INNER_KEY] = opened
        if resumed is not None: result[RESUMED] = resumed
        if events:              result[INNER_EVENTS_KEY] = events
        if changed:             result[INNER_CHANGED_KEY] = True

        # `save = False` : persistence is handled by `conv_manager` above, not by file-saving
        # callbacks (no `JSONSaver` / `predicted` mapping for LLMs)
        return self._finalize_predictions(
            result,
            callbacks   = callbacks,
            predicted   = predicted,
            return_output   = return_output,
            save    = False
        )

    def _commit_turn(self, turn):
        """ The commit of a finalized turn (see `_finalize_turn`) : its answer persisted, its inner conversations
            opened, resumed or changed, its memories told. The consumer learns these facts (`Turn.notify`) once they are
            persisted only : it may read them from the disk at once (e.g. the status of a closed inner conversation).
            Returns `(opened, resumed, events, changed)` (the records of its inner conversations, whether the state of
            its own changed) """
        opened, resumed, events, changed = None, None, [], False
        # the inner conversation a call opens is known before the answer is persisted (its metadata names it)
        if turn.suspension is not None and turn.suspension.inner_id is None:
            turn.suspension.inner_id = self._inner_of_call(turn.conv, turn.suspension)
        with Timer('persistence'):
            # `content` : the whole assistant turn (reasoning included, see `Turn.answer_content`)
            content = turn.answer_content()
            # the answer of a resumption starts with the outcome of the inner conversation
            if turn.is_resume: content = [turn.resume['item']] + turn.answer_items()
            answer = turn.session.add_message(
                content = content, role = 'assistant', time = turn.now, metadata = turn.answer_metadata()
            )

            if turn.is_resume:  resumed = self._commit_resume(turn)
            if turn.effects:
                changed = self._apply_state(turn)
                events  = self._apply_decisions(turn)
            if turn.suspension is not None: opened = self._open_inner(turn, answer)
            if turn.conv.is_inner: self._name_inner(self._turn_ctx(turn), turn.inner_tool, save = False)

            self.conv_manager.save(turn.conv, turn.session)
        if resumed is not None: turn.notify({RESUMED : resumed})
        if events:              turn.notify({INNER_EVENTS_KEY : events})
        if opened is not None:  turn.notify({INNER_KEY : opened})

        with Timer('memory turn_end'):
            if resumed is not None:
                for record in turn.resume['relay']: turn.memories.emit('summary', record)
            # an exchange suspended on an inner conversation is not over : its memories receive its `turn_end` at the
            # resumption
            if opened is None: turn.memories.emit('turn_end', turn)
            turn.memories.save()
        return opened, resumed, events, changed

    ##############################
    #     Inner conversations    #
    ##############################

    def _get_inner(self, parent, inner_id, participant = None):
        """ The inner conversation `inner_id` of the conversation `parent`, for a turn or a heard message of
            `participant` : active (`TurnRefused`, `inner_closed` otherwise — so is an inner conversation opened by a
            tool whose parent is not suspended on it), `participant` allowed to speak in it (`speaker`) """
        inner = self.conv_manager.get_inner(parent, inner_id)
        opened_by_tool = (inner.opener or {}).get('kind', None) == 'tool'
        if not inner.is_active or (opened_by_tool and (parent.suspended or {}).get('inner_id', None) != inner.inner_id):
            raise TurnRefused(INNER_CLOSED, 'the inner conversation {} is `{}`'.format(inner.id, inner.status))
        inner.check_participant(participant)
        return inner

    def _announce_session(self, memories, session):
        """ The memories receive the opening of `session` (`session_open`) : at the first turn of a session, or of a
            session opened out of any turn (`metadata.announced = False`, the session of an inner conversation) """
        memories.emit('session_open', session)
        session.metadata.pop('announced', None)

    def _close_inner(self, parent, now, tools = None, resources = None):
        """
            The inner conversation the conversation `parent` is suspended on, closed for its resumption : `interrupted`
            when it is still active or proposed (its tool told : `on_interrupt`), named by its tool when it can be
            (among `tools`, holding the `resources` of the request), its result the `outcome` of its tool unless it was
            delivered, its tool told (`on_close`), its active session closed (its memories close it : the final summary,
            its cards), saved. Returns the inner conversation
        """
        inner = self.conv_manager.get_inner(parent, parent.suspended['inner_id'])
        tool  = self._inner_tool(inner, tools, resources)
        ctx   = self._inner_ctx(inner, resources, now = now)
        with self._agent_lock(parent.directory):
            if not inner.is_closed:
                logger.info('The inner conversation {} is interrupted by the resumption of {}'.format(inner.id, parent.id))
                record = inner.record(INTERRUPT, now = now)
                _event(tool, INTERRUPT, ctx, record = record)
            self._name_inner(ctx, tool)
            if inner.status != DELIVERED and tool is not None: inner.result = _hook(tool, 'outcome', ctx)
            _event(tool, 'close', ctx)
            if inner.active_session is not None:
                self.close_session(now, conv = inner)
            self.conv_manager.save(inner)
        return inner

    def _inner_summaries(self, inner, call_id):
        """ The summary records of the sessions of the inner conversation `inner` anchored on the call `call_id`, in
            order """
        records = []
        for session_id in inner.session_ids:
            session = inner.get_session(session_id)
            if session is None or session.metadata.get('anchor', None) != call_id: continue
            records.extend(session_summaries(inner, session_id))
        return records

    @timer(name = 'resumption')
    def _add_resume(self, turn, resume, tools = None):
        """
            Prepares a resumption (the counterpart of `_add_query`) : the outcome of the inner conversation — a
            `tool_result` paired with the call (`output` of the tool found among `tools`, else of an `InnerTool`),
            visible to the memories (`VISIBLE`) —, the exchange it continues (`turn.message`, its answers as
            `answer_prefix`, left out of the history), and the context selected for it. The summaries of the inner
            conversation to relay are recorded in `turn.resume['relay']`, with their provenance
        """
        suspended, inner = turn.resume['suspended'], turn.resume['inner']
        message = turn.session.get_message(suspended['message'])
        if message is None:
            raise RuntimeError('The message {} of the suspended exchange is not in the session {}'.format(
                suspended['message'], turn.session.id
            ))
        answers = [msg for msg in turn_of(turn.session, message)[1 :] if msg.role == 'assistant']

        records  = self._inner_summaries(inner, suspended['call_id'])
        count    = inner.policy.get('summaries', None)
        shown    = records[- count :] if count else []
        lang     = self._turn_lang(turn)
        status   = inner.status
        tool     = self._inner_tool(inner, tools, turn.resources) or InnerTool()
        result   = resume['result'] if 'result' in resume else inner.result
        # the decision that closed the inner conversation (its last event) : its reason, given back with the outcome
        last     = inner.events[-1] if inner.is_closed and inner.events else {}
        closing  = Closing(
            status = status, result = result, reason = last.get('reason', None),
            summaries = [record.get('text', '') for record in shown], duration = _opening_duration(inner)
        )
        ctx      = self._inner_ctx(inner, turn.resources, lang = lang, now = turn.now)
        try:
            output = tool.output(ctx, closing)
        except Exception as e:
            logger.error('[LLM] The output of the inner conversation {} failed : {}'.format(inner.id, repr(e)))
            output = InnerTool().output(ctx, closing)

        call = next((
            item for msg in answers for item in (msg.content if isinstance(msg.content, list) else [])
            if isinstance(item, dict) and item.get('type', None) == TOOL_CALL
            and item.get('id', None) == suspended['call_id']
        ), None)
        item = {
            'type' : TOOL_RESULT, 'mode' : (call or {}).get('mode', NATIVE), 'id' : suspended['call_id'],
            'name' : suspended['tool'] or '', 'text' : self.escape_text(output), VISIBLE : True
        }

        prefix = []
        for msg in answers:
            content = msg.content
            prefix.extend([{'type' : 'text', 'text' : content}] if isinstance(content, str) else list(content or []))

        turn.resume.update({
            'item' : item, 'answers' : answers, 'result' : result, 'status' : status,
            'summaries' : shown, 'relay' : [_relayed_summary(record, inner) for record in records]
        })
        turn.message, turn.query = message, message.text
        turn.answer_prefix  = prefix + [item]
        turn.exclude_ids    = {str(msg.id) for msg in answers}
        # the forced start of a pass would be rendered after the outcome of the inner conversation
        turn.kwargs.pop('answer_start', None)

        turn.memory_selectors = turn.memories.get_selectors(turn)
        fixed = {'role' : 'user', 'content' : message.content}
        self._select_context(turn, self._context_budget(turn, fixed))

    def _open_inner(self, turn, answer):
        """
            Opens the inner conversation of the call ending the turn (`turn.suspension`, its `answer` committed) : the
            inner conversation its tool found for the call (see `_inner_of_call`), else a new one (`{tool}-{n}`), opened
            (again) with its policy resolved (`turn.roles`, the author of the turn, the audience of the conversation),
            described and named by its tool, the conversation suspended on it, its first session opened when its opening
            needs no approval, then its tool told (`on_open`, the tool holding the resources of the request). The inner
            conversation is saved before the conversation (a suspension never names a missing inner conversation).
            Returns the record notified to the consumer once the conversation is saved (`{'inner' : record}`)
        """
        suspension, parent = turn.suspension, turn.conv
        tool     = suspension.source.provided(** turn.resources) if suspension.source is not None else None
        caller   = turn.message.user_id if turn.message.user_id is not None else turn.message.user
        policy   = suspension.policy.resolve(turn.roles, caller = caller, audience = parent.known_audience)
        inner_id = suspension.inner_id

        inner   = self.conv_manager.find_inner(parent, inner_id)
        if inner is None: inner = self.conv_manager.create_inner(parent, inner_id)
        opener  = {
            'kind' : 'tool', 'tool' : suspension.tool, 'call_id' : suspension.call_id,
            'message_id' : str(turn.message.id), 'caller' : str(caller) if caller is not None else None,
            'arguments' : {
                k : v for k, v in suspension.arguments.items() if isinstance(v, (str, int, float, bool, type(None)))
            }
        }
        status  = inner.reopen(opener = opener, policy = policy, audience = parent.known_audience, now = turn.now)
        ctx     = self._inner_ctx(inner, turn.resources, lang = self._turn_lang(turn), now = turn.now)
        if tool is not None:
            inner.describe(_hook(tool, 'describe', ctx))
            self._name_inner(ctx, tool, save = False)
        parent.suspend(
            inner_id = inner_id, call_id = suspension.call_id, tool = suspension.tool, session = turn.session.id,
            message = turn.message.id, answer = answer.id, since = turn.now
        )
        if status == OPEN:
            self.conv_manager.open_inner_session(
                parent, inner, turn.now, anchor = suspension.call_id, copies = policy.get('copies', None)
            )
        else:
            self.conv_manager.save(inner)
        if tool is not None:
            state = dict(inner.state or {})
            _event(tool, 'open', ctx)
            # what the opening wrote in the state of the inner conversation
            if inner.state != state: self.conv_manager.save(inner)

        record = {
            'conv_id' : str(parent.id), 'inner_id' : inner_id, 'inner_conv_id' : inner.id, 'status' : status,
            'tool' : suspension.tool, 'call_id' : suspension.call_id, 'name' : inner.name
        }
        logger.info('[LLM] The conversation {} is suspended on its inner conversation {} ({})'.format(
            parent.id, inner_id, status
        ))
        return record

    def _inner_of_call(self, parent, suspension):
        """ The inner conversation (its id) the call of `suspension` opens : the one its tool finds among the inner
            conversations of `parent` (`InnerTool.find_inner`), else a new one (`_new_inner_id`) """
        tool = suspension.source
        if tool is not None:
            inner_convs = [self.conv_manager.get_inner(parent, name) for name in self.conv_manager.inner_ids(parent)]
            try:
                found = tool.find_inner(inner_convs, dict(suspension.arguments))
            except Exception as e:
                logger.error('[LLM] {} could not find an inner conversation : {}'.format(suspension.tool, repr(e)))
                found = None
            if found is not None: return found.inner_id
        return self._new_inner_id(parent, suspension.tool)

    def _new_inner_id(self, parent, tool):
        """ `{tool}-{n}` : the first name of this form no inner conversation of `parent` has """
        names = set(self.conv_manager.inner_ids(parent))
        n = 1
        while '{}-{}'.format(tool, n) in names: n += 1
        return '{}-{}'.format(tool, n)

    def _inner_tool(self, inner, tools, resources = None):
        """ The tool (an `InnerTool` among `tools`) that opened the inner conversation `inner` (`None` : not given),
            holding the `resources` of the request it requires (`Tool.provided`, see `_resources`) """
        name = (inner.opener or {}).get('tool', None) if inner is not None else None
        if name is None or not tools: return None
        tool = next((
            leaf for item in normalize_tools(tools) for leaf in item.leaves()
            if isinstance(leaf, InnerTool) and leaf.name == name
        ), None)
        return tool.provided(** (resources or {})) if tool is not None else None

    def _resources(self, skills, conv):
        """ The resources of a request for the agent of `conv` (`{name : resource}`, `None` left out) : what the model
            gives the tools besides their arguments, each tool taking those it requires (`Tool.requires`) — `skills`, the
            `SkillLibrary` of the option `skills` """
        resources = {'skills' : SkillLibrary.open(skills, agent_dir = getattr(conv, 'directory', None))}
        return {name : value for name, value in resources.items() if value is not None}

    def _inner_ctx(self, inner, resources = None, *, lang = None, now = None, turn = None):
        """ The `InnerContext` of the hooks of the tool of the inner conversation `inner` : its texts in `lang`
            (default : the language of the model), the `resources` of the request, the `turn` they are asked in
            (`None` : out of a turn), its dates read in the time zone of the inner conversation """
        return InnerContext(
            inner, lang = lang or self.lang, now = now, resources = dict(resources or {}), turn = turn,
            timezone = self._inner_timezone(inner)
        )

    def _inner_timezone(self, inner):
        """ The time zone of the inner conversation `inner` (`ConversationManager.get_timezone`, `None` : the local time,
            or an invalid zone : logged) """
        try:
            return self.conv_manager.get_timezone(inner)
        except Exception as e:
            logger.error('[LLM] The time zone of the inner conversation {} is invalid : {}'.format(inner.id, repr(e)))
            return None

    def _turn_ctx(self, turn):
        """ The `InnerContext` of the inner conversation of `turn` (made once per turn, its state changes in the turn
            shared by its hooks) """
        if turn.inner_ctx is None:
            turn.inner_ctx = self._inner_ctx(
                turn.conv, turn.resources, lang = self._turn_lang(turn), now = turn.now, turn = turn
            )
        return turn.inner_ctx

    def _show_displays(self, turn, tool_round, *, lang = 'en'):
        """ Tells the caller the views the calls of `tool_round` show (`Display`s, `{DISPLAY_KEY : …}`), before the commit,
            kept for the metadata of the answer (`turn.displays`), and the model that they are on screen (at the end of the
            result of their call) — nothing when the caller does not show them (`turn.host_display`) """
        if not turn.host_display: return
        displays = [effect for effect in tool_round.effects if isinstance(effect, Display)]
        for effect in displays:
            record = effect.to_record()
            turn.displays.append(record)
            turn.notify({DISPLAY_KEY : record})
        for call_id in dict.fromkeys(effect.call_id for effect in displays):
            add_call_note(tool_round, call_id, _DISPLAYED, lang = lang)

    def _notify_display(self, turn):
        """ Tells the consumer of `turn` what the clients show of its inner conversation, as its calls changed it
            (`{INNER_DISPLAY_KEY : …}`), before the commit """
        if not turn.conv.is_inner or turn.inner_tool is None: return
        display = _display(turn.inner_tool, self._turn_ctx(turn))
        if display is None: return
        turn.notify({INNER_DISPLAY_KEY : {
            'conv_id' : turn.conv.parent, 'inner_id' : turn.conv.inner_id, 'display' : display
        }})

    def _name_inner(self, ctx, tool, *, save = True):
        """ Names the inner conversation of `ctx` by its `tool` when it has no name yet (`InnerTool.inner_name`) : a
            name is kept once given. Returns whether it was named (then saved, unless `save = False`) """
        inner = ctx.inner
        if inner.name or tool is None: return False
        if not inner.set_name(_hook(tool, 'inner_name', ctx)): return False
        logger.info('[LLM] The inner conversation {} is named {!r}'.format(inner.id, inner.name))
        if save: self.conv_manager.save(inner)
        return True

    def _deliver(self, ctx, tool):
        """ The delivery of the inner conversation of `ctx` by its `tool` (`InnerTool.deliver`) : `(result, failure)`,
            the reason of a failed delivery in `failure` (`None` : delivered), each change of its state saved at once.
            An inner conversation opened by a tool that is not given (e.g. removed from the configuration) is never
            delivered : its delivery fails """
        if tool is None:
            opener = ctx.inner.opener or {}
            if opener.get('kind', None) != 'tool': return None, None
            logger.error('[LLM] The tool {!r} of the inner conversation {} is unknown : nothing is delivered'.format(
                opener.get('tool', None), ctx.inner.id
            ))
            return None, 'the tool {!r} of the inner conversation is unknown'.format(opener.get('tool', None))
        # what the delivery writes in the state is saved at once : a publication is never lost to a crash
        state, saver = ctx.state, ctx.state.save
        state.save = lambda: self.conv_manager.save(ctx.inner)
        try:
            return tool.deliver(ctx), None
        except DeliveryRefused as e:
            return None, str(e.reason or '') or 'delivery refused'
        except Exception as e:
            logger.error('[LLM] The delivery of the inner conversation {} failed : {}'.format(ctx.inner.id, repr(e)))
            return None, '{} : {}'.format(type(e).__name__, e)
        finally:
            state.save = saver

    def _apply_state(self, turn):
        """ Writes in the inner conversation of the turn the changes of its state its calls asked (`StateUpdate`s of
            `turn.effects`) : dropped out of an inner conversation (logged). Returns whether it changed """
        updates = [effect for effect in turn.effects if isinstance(effect, StateUpdate)]
        if not updates: return False
        if not turn.conv.is_inner:
            logger.warning('[LLM] The state changes of a turn out of an inner conversation are dropped')
            return False
        for update in updates: apply_state(turn.conv, update.values)
        logger.info('[LLM] The state of the inner conversation {} changes : {}'.format(
            turn.conv.id, sorted({key for update in updates for key in update.values})
        ))
        return True

    def _apply_decisions(self, turn):
        """ Records the events of its inner conversation the agent decided in the turn (`InnerDecision`s of
            `turn.effects`), each told to the tool of the inner conversation (`on_{event}`) : an event out of an inner
            conversation, or invalid in its status, is dropped (logged). Returns the recorded events (notified to the
            consumer once the inner conversation is saved : `{'inner_events' : [...]}`) """
        recorded = []
        for effect in turn.effects:
            if not isinstance(effect, InnerDecision): continue
            event = effect.event
            if not turn.conv.is_inner:
                logger.warning('[LLM] The inner conversation event {!r} of a turn out of an inner conversation is dropped'.format(event))
                continue
            ctx = self._turn_ctx(turn)
            try:
                # a proposal without approver of the delivery delivers it : made by the tool of the inner conversation
                result, failure = None, None
                if turn.conv.check_event(event, AGENT_ACTOR) == DELIVERED:
                    result, failure = self._deliver(ctx, turn.inner_tool)
                if failure is not None:
                    record = turn.conv.record(DELIVERY_FAILED, now = turn.now, reason = failure)
                else:
                    record = turn.conv.record(event, by = AGENT_ACTOR, now = turn.now, reason = effect.reason)
                    if turn.conv.status == DELIVERED: turn.conv.result = result
            except TurnRefused as e:
                logger.warning('[LLM] The inner conversation event {!r} is dropped : {}'.format(event, e))
                continue
            _event(turn.inner_tool, record['event'], ctx, record = record)
            recorded.append({** record, 'conv_id' : turn.conv.parent, 'inner_id' : turn.conv.inner_id})
        return recorded

    def _commit_resume(self, turn):
        """ The conversation of a committed resumption is no longer suspended, its inner conversation keeps its outcome.
            Returns `{conv_id, inner_id, name, status, call_id}` """
        inner     = turn.resume['inner']
        suspended = turn.conv.resume()
        inner.result = turn.resume['result']
        self.conv_manager.save(inner)
        logger.info('[LLM] The conversation {} resumes after its inner conversation {} ({})'.format(
            turn.conv.id, inner.inner_id, inner.status
        ))
        return {
            'conv_id' : str(turn.conv.id), 'inner_id' : inner.inner_id, 'name' : inner.name, 'status' : inner.status,
            'call_id' : suspended['call_id']
        }

    def inner_event(self,
                     event,
                     *,

                     conv   = None,
                     conv_id    = None,
                     inner_id = None,
                     by     = None,
                     by_name    = None,
                     reason = None,
                     now    = None,
                     directory  = None,
                     save   = None,
                     memory = None,
                     lang   = None,
                     tools  = None,
                     skills = None,
                     edits  = None,
                     reviewed   = None
                    ):
        """
            An event of the inner conversation `inner_id` of a conversation (`conv` / `conv_id` / `directory` / `save`
            resolve the parent like `infer` does), decided by `by` (a stable id, `None` : the caller itself) : see
            `InnerConversation.record` (e.g. `approve_open`, `approve_close`, `refuse_close`, `interrupt`). An approval
            from someone who is not an approver of the policy, or an event invalid in the status of the inner
            conversation, raises (`TurnRefused`). An opening approved opens the first session of the inner conversation
            (copies of the last messages of the parent). The tool of the inner conversation (among `tools`, holding the
            resources of the request) is told the event once recorded (`on_{event}`). An approved delivery is made by
            the tool of the inner conversation (`InnerTool.deliver`) first, out of the lock of the agent : its result
            kept by the inner conversation, or its failure recorded instead of the approval (`delivery_failed`, the
            inner conversation open again, the reason told to the agent). The agent learns the
            event in the inner conversation : a heard message (`inner_event` in its metadata, its text naming `by_name`,
            else `by`, in `lang`), given to the memories of the inner conversation (`memory`, the configuration of its
            turns). An inner conversation closed by the event waits for the resumption of its parent (`infer(resume =
            ...)`). An inner conversation without name is named by its tool when it can be.
            An approver deciding the delivery (`approve_close` / `refuse_close`) may name the version of its review they
            read (`reviewed`, see `InnerTool.review` : refused `review_stale` when it changed since) and give
            their `edits` (`{key : text}`, written by the tool before the delivery : `InnerTool.apply_edits`, then
            its `edit`, refused `edits_invalid`) : the event journals their differences, and the agent is told what they
            edited. An approval of the delivery whose review its tool fails to make is refused (`review_failed`). Returns
            `{conv_id, inner_id, name, status, event, message_id}`
        """
        if now is None: now = time.time()
        parent = self._get_conv(conv = conv, conv_id = conv_id, directory = directory, save = save)

        inner  = self.conv_manager.get_inner(parent, inner_id)
        resources = self._resources(skills, parent)
        tool   = self._inner_tool(inner, tools, resources)
        ctx    = self._inner_ctx(inner, resources, lang = lang, now = now)
        result, failure = None, None
        # raises when the event is refused (who decides it, its status) : nothing is edited nor delivered
        target = inner.check_event(event, by)
        diffs  = self._edit_delivery(ctx, tool, event, edits, reviewed)
        if target == DELIVERED:
            self._name_inner(ctx, tool, save = False)
            result, failure = self._deliver(ctx, tool)

        with self._agent_lock(parent.directory):
            # the inner conversation as saved, with what its edits and its delivery wrote in its state
            state  = dict(inner.state or {})
            inner  = self.conv_manager.get_inner(parent, inner_id)
            inner.state = state
            ctx    = self._inner_ctx(inner, resources, lang = lang, now = now)
            if failure is not None:
                logger.info('[LLM] The delivery of the inner conversation {} failed : {}'.format(inner.id, failure))
                record = inner.record(DELIVERY_FAILED, now = now, reason = failure, edits = diffs, edited_by = by)
            else:
                record = inner.record(event, by = by, now = now, reason = reason, edits = diffs)
                if inner.status == DELIVERED: inner.result = result
            _event(tool, record['event'], ctx, record = record)
            self._name_inner(ctx, tool, save = False)
            if record['from'] == PROPOSED and inner.status == OPEN:
                self.conv_manager.open_inner_session(
                    parent, inner, now, anchor = (inner.opener or {}).get('call_id', None),
                    copies = inner.policy.get('copies', None)
                )
            message = self._record_inner_event(
                inner, record, by_name, now = now, memory = memory, lang = lang, editor_name = by_name
            )
            self.conv_manager.save(inner, * ([inner.active_session] if inner.active_session is not None else []))

        return {
            'conv_id' : str(parent.id), 'inner_id' : inner.inner_id, 'name' : inner.name, 'status' : inner.status,
            'event' : record, 'message_id' : str(message.id) if message is not None else None
        }

    def _edit_delivery(self, ctx, tool, event, edits, reviewed):
        """ The edits of an approver to the delivery of the inner conversation of `ctx` before their decision `event`
            (see `inner_event`) : the review of an approval made first (a review its `tool` fails to make refuses the
            approval : nothing is approved without it), the version they reviewed checked, then their `edits` written by
            the `tool`. Returns their differences (`{key : difference}`, `{}` : nothing edited) — raises `TurnRefused`
            (`review_failed`, `edits_invalid`, `review_stale`) """
        inner  = ctx.inner
        review = _review(tool, ctx) if tool is not None and (event == APPROVE_CLOSE or reviewed is not None) else None
        if not edits and reviewed is None: return {}
        if event not in (APPROVE_CLOSE, REFUSE_CLOSE):
            raise TurnRefused(EDITS_INVALID, 'the delivery of {} is edited by `{}` / `{}` only, got `{}`'.format(
                inner.id, APPROVE_CLOSE, REFUSE_CLOSE, event
            ))
        if tool is None: raise TurnRefused(EDITS_INVALID, 'the tool of the inner conversation {} is unknown'.format(inner.id))
        if reviewed is not None:
            if review is None or review.get('version', None) != reviewed:
                raise TurnRefused(REVIEW_STALE, 'the delivery of {} changed since it was reviewed'.format(inner.id))
        diffs = tool.apply_edits(ctx, edits) if edits else {}
        if diffs: logger.info('[LLM] The delivery of the inner conversation {} is edited : {}'.format(inner.id, sorted(diffs)))
        return diffs

    def _record_inner_event(self, inner, record, by_name = None, *, now, memory = None, lang = None,
                             editor_name = None):
        """ The heard message telling the agent an event of its inner conversation, with its reason (`None` : no active
            session, or an event of the agent itself), given to the memories of the inner conversation (`message_heard`,
            after `session_open` for a session not announced yet) — preceded by what an approver edited of its delivery
            (named `editor_name`, else by their id), never their differences """
        session = inner.active_session
        if session is None or record['by'] == AGENT_ACTOR or record['event'] not in _INNER_EVENT_TEXTS: return None

        name = by_name or record['by']
        text = get_translation(_INNER_EVENT_TEXTS[record['event']], lang or self.lang)
        if '{by}' in text and not name:
            text = get_translation(_INNER_EVENT_UNNAMED, lang or self.lang).format(status = record['status'])
        else:
            text = text.format(by = self.escape_text(name) if name else '')
        if record.get('edits', None):
            editor = editor_name or record.get('edited_by', None)
            keys   = ', '.join('`{}`'.format(self.escape_text(key)) for key in record['edits'])
            edited = get_translation(_INNER_EVENT_EDITS if editor else _INNER_EVENT_EDITS_UNNAMED, lang or self.lang)
            text   = edited.format(by = self.escape_text(editor) if editor else '', keys = keys) + '\n' + text
        reason = ' '.join(str(record.get('reason', None) or '').split())
        if reason:
            text = get_translation(_INNER_EVENT_REASON, lang or self.lang).format(
                text = text, reason = self.escape_text(reason)
            )

        message = session.add_message(
            text = text, role = 'user', time = now, metadata = {HEARD : True, 'inner_event' : record['event']}
        )
        if _with_memory(memory):
            memories = self.memory_manager.resolve(memory, inner, session)
            if session.metadata.get('announced', True) is False: self._announce_session(memories, session)
            memories.emit('message_heard', message)
            memories.save()
        return message

    def _add_notices(self, session, tool, ctx):
        """ The notices of the `tool` of the inner conversation of `ctx` (`InnerTool.notices`, `Notice`s) its agent has
            not heard since the opening (its active `session`), added to it as heard messages (`inner_notice` : their
            key) — never saved here. Returns the messages added """
        if tool is None or session is None: return []
        notices = _hook(tool, 'notices', ctx, default = [])
        heard   = {(message.metadata or {}).get(INNER_NOTICE, None) for message in session.messages}
        added   = []
        for notice in notices or ():
            if not isinstance(notice, Notice):
                logger.error('[LLM] A notice of the inner conversation {} is not a `Notice` : {!r}'.format(ctx.inner.id, notice))
                continue
            if notice.key in heard or not notice.text: continue
            heard.add(notice.key)
            added.append(session.add_message(
                text = notice.text, role = 'user', time = ctx.now, metadata = {HEARD : True, INNER_NOTICE : notice.key}
            ))
            logger.info('[LLM] The inner conversation {} hears the notice {!r}'.format(ctx.inner.id, notice.key))
        return added

    def _hear(self, memories, session, messages):
        """ The memories of `session` receive the heard `messages` (`message_heard`, after `session_open` for a session
            not announced yet), then are saved. Returns whether the session was announced here """
        if not messages: return False
        announced = session.metadata.get('announced', True) is False
        if announced: self._announce_session(memories, session)
        for message in messages: memories.emit('message_heard', message)
        memories.save()
        return announced

    def inner_conversations(self, *, conv = None, conv_id = None, directory = None, save = None, tools = None, skills = None,
                inner_id = None, review = False, lang = None):
        """
            The inner conversations of a conversation (read only) : `{conv_id, suspended, inner_conversations : [{inner_id, name,
            status, opener, members, agents, policy, events, result, description, session_id, state, workspace,
            resources, display, reviewable, review}]}` — what a caller needs to resume its work after a restart
            (`inner_id` : that inner conversation only). With the tool of an inner conversation among `tools` (holding the
            resources of the request) : the folder its agents work in (`workspace`), what they are given besides
            (`resources`, `InnerTool.agent_resources`), and while it is active what the clients show of it (`display`,
            `InnerTool.display` : `{title, summary, blocks}`, `None` : nothing), whether its delivery has something to
            review (`reviewable`), the review itself with `review = True` (`InnerTool.review`, its texts in `lang` :
            `None` otherwise). A review its tool fails to make is listed with its failure (`error`, without version) :
            its approval is refused (see `inner_event`)
        """
        parent  = self._get_conv(conv = conv, conv_id = conv_id, directory = directory, save = save)
        resources = self._resources(skills, parent)
        inner_convs = []
        for name in self.conv_manager.inner_ids(parent):
            if inner_id is not None and name != inner_id: continue
            inner = self.conv_manager.get_inner(parent, name)
            tool  = self._inner_tool(inner, tools, resources)
            ctx   = self._inner_ctx(inner, resources, lang = lang)
            details, display = None, None
            if inner.is_active:
                if review: details = _listed_review(tool, ctx)
                display = _display(tool, ctx)
            inner_convs.append({
                'inner_id' : inner.inner_id, 'inner_conv_id' : inner.id, 'name' : inner.name, 'status' : inner.status,
                'opener' : inner.opener, 'members' : list(inner.members), 'agents' : list(inner.agents),
                'policy' : dict(inner.policy), 'events' : list(inner.events), 'result' : inner.result,
                'description' : inner.description,
                'session_id' : inner.active_session.id if inner.active_session is not None else None,
                'state' : dict(inner.state or {}),
                'workspace' : _hook(tool, 'workspace', ctx),
                'resources' : _hook(tool, 'agent_resources', ctx),
                'display' : display,
                # a tool failing to tell it is reviewable : its review shows the failure, and an approval is refused
                'reviewable' : details is not None if review else (
                    bool(_hook(tool, 'reviewable', ctx, default = True)) if inner.is_active and tool is not None else False
                ),
                'review' : details
            })
        return {'conv_id' : str(parent.id), 'suspended' : parent.suspended, 'inner_conversations' : inner_convs}

    def close_session(self,
                      now   = None,
                      *,

                      conv  = None,
                      conv_id   = None,
                      directory = None,
                      save  = None,
                      reason    = EXPLICIT,
                      return_output = False
                     ):
        """
            Explicit close of the active session of a conversation (command, "new conversation"
            button, end of an evaluation session), at injectable time `now` (`None` = its last
            activity) : the session is closed and persisted, then its memories apply their
            pending jobs and receive `session_close` (see `MemoryManager.close_session`).

            `conv` / `conv_id` / `directory` / `save` resolve the conversation like `infer` does. A conversation
            suspended on an inner conversation refuses it (`ConversationSuspended`) : its inner conversation first.
            Returns the closed `Session` (`None` if no session was active), or with
            `return_output` a `dict` : `session` and `memories` (the closed `MemoryList`, `None`
            without memory — its `surface` is the state at the close, e.g. after the final fold)
        """
        conv = self._get_conv(conv = conv, conv_id = conv_id, directory = directory, save = save)
        if conv.is_suspended: raise ConversationSuspended(conv.suspended['inner_id'])

        with self._agent_lock(conv.directory):
            session = self.conv_manager.close_session(conv, now, reason = reason)
            closed  = self._notify_session_close(conv, [session]) if session is not None else []
        if not return_output: return session
        return {'session' : session, 'memories' : closed[0] if closed else None}

    def hand_over(self, now = None, *, conv = None, conv_id = None, directory = None, save = None):
        """
            Explicit handover of a conversation (a command) : its active session closed (see `close_session`), then its
            memories hand the agent over (`MemoryManager.handover` : e.g. the gate of the cards, then the agent freed) —
            what the admission of another conversation would do, done ahead. `conv` / `conv_id` / `directory` / `save`
            resolve the conversation like `infer` does.
            Returns `{conv_id, session_id, end, surface}` : the session closed now (`None` : none was active) and the
            `surface` of the memories after the handover (`None` : no memory data)
        """
        conv = self._get_conv(conv = conv, conv_id = conv_id, directory = directory, save = save)

        with self._agent_lock(conv.directory):
            session  = self.close_session(now, conv = conv)
            memories = self.memory_manager.handover(conv)
        return {
            'conv_id'   : str(conv.id),
            'session_id'    : session.id if session is not None else None,
            'end'       : session.end if session is not None else None,
            'surface'   : memories.surface() if memories is not None else None
        }

    def occupant(self, *, conv = None, conv_id = None, directory = None, save = None, memory = None):
        """
            The id of the conversation holding the agent instead of a conversation (`MemoryManager.occupant`), `None` when
            the agent is free or held by it — read only, nothing changes. `conv` / `conv_id` / `directory` / `save`
            resolve the conversation like `infer` does, `memory` is the configuration of its turns
        """
        if not _with_memory(memory): return None
        conv = self._get_conv(conv = conv, conv_id = conv_id, directory = directory, save = save)
        occupant = self.memory_manager.occupant(conv, memory)
        return occupant.conv_id if occupant is not None else None

    def claim(self, now = None, *, conv = None, conv_id = None, directory = None, save = None, memory = None, kind = None,
              conv_name = None, audience = None):
        """
            Claims the agent for a conversation now (an admin's choice, e.g. a room opened to its guests) : the
            admission of a turn of the conversation (`_admit`) without its turn, an occupant handed over even while it
            is active — its session closed now, then its handover (e.g. the gate of the cards). A refusal of a memory
            raises like a turn's. `conv` / `conv_id` / `directory` / `save` resolve the conversation like `infer` does
            (`kind`, `conv_name`, `audience` declared), `memory` is the configuration of its turns.
            Returns `{conv_id, closed, handed}` : the sessions of the occupants closed for it (`[{conv_id, session_id,
            end}]`), and the ids of the occupants handed over (with or without an active session)
        """
        if now is None: now = time.time()
        conv = self._get_conv(
            conv = conv, conv_id = conv_id, directory = directory, save = save, kind = kind, conv_name = conv_name,
            audience = audience
        )
        closed, handed = [], []
        if _with_memory(memory):
            with self._admission_lock(conv, memory):
                closed, handed = self._admit(conv, memory, now = now, force = True)
        return {'conv_id' : str(conv.id), 'closed' : closed, 'handed' : [str(conv_id) for conv_id in handed]}

    def retract(self, key, *, directory = None, reason = None, now = None):
        """
            An admin's retract of the line `key` (`{layer}:{id}`) of a shared layer of the cards of the agent `directory`
            (default : `agent_dir`) : the line back, intact, in the conversation it was published from, decided private
            there (never proposed again, see `memory.cards.admin.retract_line`). Run by the process holding the
            stores (a served model : the action `retract`), under the lock of the agent.
            The live conversations of the agent get the event `layers_changed` (their frozen sections rendered again).
            Returns `{key, conv, card, line}`, `None` when the line is not in its layer — a line of a seed or of an admin
            raises a `ValueError` (edited by `edit_layer`)
        """
        from .memory.cards.admin import retract_line

        directory = directory or self.agent_dir
        if not directory: raise ValueError('`retract` needs the directory of an agent')
        with self._agent_lock(directory):
            result = retract_line(directory, key, reason = reason, t = now)
            # the live conversations render their frozen sections again : the line leaves their prompts at their next turn
            if result is not None: self.memory_manager.notify_agent(directory, LAYERS_CHANGED, result)
        return result

    def share(self, layer, *, conv_id = None, card = None, line = None, key = None, directory = None, agent = None,
              reason = None, now = None):
        """
            An admin's share of a line into the shared layer `layer` of the cards of the agent `directory` (default :
            `agent_dir`) : the line `line` of the card `card` of the conversation `conv_id`, or the line `key`
            (`{layer}:{id}`) of another layer — decided by the admin in the log of the gate of its conversation, then
            moved (see `memory.cards.admin.share_line` ; `agent` : the name of the agent, the roots of the layers
            being under its identity card). Run by the process holding the stores (a served model : the action `share`),
            under the lock of the agent. The live conversations of the agent get the event `layers_changed` (their
            frozen sections rendered again). Returns `{conv, card, line, layer, key, previous}`, `None` when the line is
            not where it is said to be — a refused share raises a `ShareRefused` (a `ValueError`)
        """
        from .memory.cards.admin import share_line

        directory = directory or self.agent_dir
        if not directory: raise ValueError('`share` needs the directory of an agent')
        with self._agent_lock(directory):
            result = share_line(
                directory, layer, conv = conv_id, card = card, line = line, key = key, agent = agent, reason = reason, t = now
            )
            if result is not None: self.memory_manager.notify_agent(directory, LAYERS_CHANGED, result)
        return result

    def observe(self,
                text,
                *,

                now     = None,
                conv    = None,
                conv_id = None,
                inner_id = None,
                directory   = None,
                save    = None,
                memory  = None,
                inactivity  = None,

                user    = None,
                user_id = None,
                kind    = None,
                conv_name   = None,
                audience    = None,
                metadata    = None,
                tools   = None,
                skills  = None,
                lang    = None,

                ** _
               ):
        """
            Records `text`, a message **heard** by the agent without being addressed to it : a message of a room the
            agent is active in (or of the inner conversation `inner_id` of the conversation, from someone allowed to speak
            in it), which the caller decided it does not answer (e.g. the decision of speech of a bot). It is
            not a turn : nothing is generated, no turn event is emitted, and the message (`Message.heard`) joins the
            exchange of the next turn (see `memory.utils.turns`).

            The agent only hears the conversation it is active in : the message is recorded in the **open** session of
            the conversation, never in a new one, and not once that session is over by inactivity — a heard message is
            not an activity (`Session.last_time`) : the agent listening does not keep its session open, nor the agent
            occupied. A refused participant (`Conversation.check_participant`) or kind raises like a turn
            (`TurnRefused`), and a conversation suspended on an inner conversation refuses it
            (`ConversationSuspended`) : nothing is recorded between the call opening the inner conversation and the
            resumption.

            The text and the name of its author are escaped like those of a turn (`escape_text`), the message
            persisted (with the caller's `metadata`, e.g. the id of its exchange on a platform), then the memories of
            the session receive `message_heard` (`memory`, the configuration of the turns : `None` = no memory). The
            caller serializes the requests of a conversation, as for `infer` : a message heard during a turn of its
            conversation is recorded after it.

            A message heard in an inner conversation without name names it when its tool can (among `tools`, holding the
            resources of the request, see `InnerTool.inner_name`) : e.g. what an agent of the inner conversation just
            made. The notices of the tool its agent has not heard yet come before it (`InnerTool.notices`, in
            `lang`).

            Return : `{heard, reason, conv_id, session_id, message_id, name}` — `heard = False` with a `reason` when
            nothing is recorded (`no_session`, `inactive`, `empty`) ; `name` : the name of the inner conversation
            (`None` : none)
        """
        if now is None: now = time.time()
        user, participant = self._speaker(user, user_id)
        conv = self._get_conv(
            conv = conv, conv_id = conv_id, directory = directory, save = save, kind = kind, conv_name = conv_name,
            audience = audience, participant = participant if inner_id is None else None
        )
        if inner_id is not None:
            conv = self._get_inner(conv, inner_id, participant)
        elif conv.is_suspended:
            # nothing comes between the call opening an inner conversation and its resumption : the caller keeps it for
            # later
            raise ConversationSuspended(conv.suspended['inner_id'])

        result  = {'heard' : False, 'reason' : None, 'conv_id' : str(conv.id), 'session_id' : None, 'message_id' : None}
        message, notices = None, []
        # under the lock of the agent when a memory requires it : an admission of another conversation never closes the
        # session while the message is recorded
        with self._admission_lock(conv, memory):
            session = conv.active_session
            if session is not None: result['session_id'] = session.id

            gap = self.conv_manager.get_inactivity(conv, inactivity) if session is not None else None
            if not text:                result['reason'] = EMPTY
            elif session is None:       result['reason'] = NO_SESSION
            elif gap is not None and now - session.last_time > gap: result['reason'] = INACTIVE
            else:
                conv.add_participant(participant)
                tool, ctx = None, None
                if conv.is_inner:
                    resources = self._resources(skills, conv)
                    tool = self._inner_tool(conv, tools, resources)
                    ctx  = self._inner_ctx(conv, resources, lang = lang, now = now)
                    # what the agent of an inner conversation hears before the message (its tool's notices)
                    notices = self._add_notices(session, tool, ctx)
                message = session.add_message(
                    text = self.escape_text(text), role = 'user', time = now, user = user, user_id = user_id,
                    metadata = {** (metadata or {}), HEARD : True}
                )
                if conv.is_inner: self._name_inner(ctx, tool, save = False)
                self.conv_manager.save(conv, session)

        if conv.is_inner: result['name'] = conv.name
        if message is None: return result

        if _with_memory(memory):
            self._hear(self.memory_manager.resolve(memory, conv, session), session, notices + [message])
        result.update({'heard' : True, 'message_id' : str(message.id)})
        return result

    def _resolve_max_input_length(self, max_input_length, *, generation_tokens = None):
        """
            Resolves the effective input token budget (negative value = margin below the model's
            limit). The limit of the model is its `max_input_length`, and its `max_seq_len` minus
            `generation_tokens` (the generation budget of a pass) when both are known : with chunked
            prefill, the prompt is only bound by `max_seq_len`, which the generation shares
        """
        limit = self._input_limit(generation_tokens)
        if max_input_length is None:
            max_input_length = float('inf')
        if limit:
            if max_input_length > 0:
                max_input_length = min(max_input_length, limit)
            else:
                max_input_length = limit + max_input_length
        return max_input_length

    def _input_limit(self, generation_tokens = None):
        """ The prompt bound of the model leaving `generation_tokens` free within `max_seq_len` (`None` : none) """
        limits = [self.max_input_length]
        if self.max_seq_len and generation_tokens:
            limits.append(max(0, self.max_seq_len - generation_tokens))
        limits = [limit for limit in limits if limit]
        return min(limits) if limits else None

    def _get_generation_config(self,
                               *,

                               streaming    = False,
                               max_new_tokens   = None,
                               min_new_tokens   = None,
                               possible_answers = None,
                               stop_words   = None,
                               thinking_budget  = None,
                               repetition_guard = None
                              ):
        """
            The generation kwargs of the runtime for a turn (`turn.runtime_kwargs` : generation budget, guided
            decoding, thinking budget), validating the capabilities of the runtime (see `Runtime`) — those of
            `stop_words` and `repetition_guard` too, applied per pass (`_get_pass_config`).

            `min_new_tokens` only reaches the runtime above 1 (the runtimes' own default), capped by the generation
            budget. A `thinking_budget` is forwarded with the ids of the reasoning delimiters, and extends
            `max_new_tokens` (+ 1 for the forced end delimiter), which remains the budget of the answer
        """
        config = {'streaming' : streaming, 'max_new_tokens' : max_new_tokens}
        if streaming and not self.model.supports_streaming:
            raise NotImplementedError(
                '`stream_callback` / `request_manager` require a runtime supporting streaming '
                '(e.g. `TensorRT-LLM`), got `{}`'.format(self.runtime)
            )

        if possible_answers:
            if not self.model.supports_guided_decoding:
                raise NotImplementedError(
                    '`possible_answers` requires a runtime supporting guided decoding '
                    '(e.g. `TensorRT-LLM`), got `{}`'.format(self.runtime)
                )

            config['allowed_tokens'] = pad_batch(
                self.encode_text(
                    possible_answers, add_sos_and_eos = False, return_type = 'np'
                ),
                pad_value = self.blank_token_idx,
                dtype = 'int32'
            )

        if stop_words and not self.model.supports_stop_condition:
            raise NotImplementedError(
                '`stop_words` requires a runtime supporting stop conditions (e.g. `TensorRT-LLM`), got `{}`'.format(
                    self.runtime
            ))

        if repetition_guard and not getattr(self.model, 'supports_repetition_guard', False):
            raise NotImplementedError(
                '`repetition_guard` requires a runtime supporting logits processors (e.g. `trt_llm_api`), '
                'got `{}`'.format(self.runtime)
            )

        if thinking_budget is not None:
            if not getattr(self.model, 'supports_thinking_budget', False):
                raise NotImplementedError(
                    '`thinking_budget` requires a runtime supporting it (e.g. `trt_llm_api`), '
                    'got `{}`'.format(self.runtime)
                )

            config.update({
                'thinking_budget'   : int(thinking_budget),
                'reasoning_token_ids'   : self.output_parser.reasoning_token_ids
            })
            if max_new_tokens is not None:
                config['max_new_tokens'] = max_new_tokens + int(thinking_budget) + 1

        if min_new_tokens is not None and min_new_tokens > 1:
            limit = config['max_new_tokens']
            if limit is not None: min_new_tokens = min(min_new_tokens, limit)
            if min_new_tokens > 1: config['min_new_tokens'] = min_new_tokens

        return config

    ##############################
    #     Tool-calling loop      #
    ##############################

    @property
    def supports_native_tools(self):
        """ Whether the model has a native tool-call format, rendered by its chat template """
        return bool(self.tool_call_tokens) and 'tools' in (self.tokenizer.template or '')

    @property
    def default_tool_mode(self):
        return NATIVE if self.supports_native_tools else PYTHON

    def _validate_tools(self, tools, *, tool_mode = None, max_tool_rounds = None, possible_answers = None):
        """ Validates the tool configuration of a turn, **before** its session resolution """
        if tool_mode is not None and tool_mode not in TOOL_MODES:
            raise ValueError('Unknown `tool_mode` : {!r} (expected one of {})'.format(tool_mode, TOOL_MODES))
        if isinstance(max_tool_rounds, bool) or not isinstance(max_tool_rounds, int) or max_tool_rounds < 0:
            raise ValueError('`max_tool_rounds` must be a positive int, got {!r}'.format(max_tool_rounds))
        if tools:
            if possible_answers:
                raise ValueError('`possible_answers` is incompatible with `tools`')
            self._check_tool_mode(tool_mode or self.default_tool_mode)

    def _check_tool_mode(self, tool_mode):
        if tool_mode == NATIVE and not self.supports_native_tools:
            raise NotImplementedError(
                '{} has no native tool-call format (`tool_call_tokens` + a chat template rendering '
                '`tools`) : use `tool_mode = "python"`'.format(self.__class__.__name__)
            )
        elif tool_mode == PYTHON and not self.model.supports_stop_condition:
            raise NotImplementedError(
                'The python tool mode requires a runtime supporting stop conditions (e.g. '
                '`TensorRT-LLM`), got `{}`'.format(self.runtime)
            )

    def _offered_tools(self, turn, tools):
        """ `tools` without the tools opening an inner conversation the turn may not open : none when the caller hosts
            no inner conversation (`turn.host_inner`), in an inner conversation (an inner conversation has no inner
            conversation), in a resumption (the outcome of an inner conversation is answered, never followed by another
            one in the same breath), nor where its policy could not be met (`InnerTool.refusal`, e.g. a person of the
            policy who does not read the conversation) — a tool (or a toolkit) holding such a leaf is not offered """
        caller  = turn.kwargs.get('user_id', None) or turn.kwargs.get('user', None)
        offered = []
        for tool in tools:
            refusals = [
                'host_inner' if not turn.host_inner else 'resume' if turn.resume is not None
                else leaf.refusal(turn.conv, roles = turn.roles, caller = caller)
                for leaf in tool.leaves() if isinstance(leaf, InnerTool)
            ]
            refusal = next((code for code in refusals if code is not None), None)
            if refusal is not None:
                logger.debug('[LLM] The tool {} is not offered in {} : {}'.format(tool.name, turn.conv.id, refusal))
                continue
            offered.append(tool)
        return offered

    def _resolve_tools(self, turn, tools, *, tool_mode = None, max_tool_rounds = 2, last_round_notice = False):
        """
            Resolves the tools of the `turn` : the given `tools`, those of its memories and its skills, gathered
            into the root `Toolkit` (`turn.toolkit`, whose hooks drive the loop), its callable tools
            bound to this model (`Tool.bind(model = self)`), and their mode. A turn without any tool
            keeps the single-pass pipeline unchanged.

            In an inner conversation opened by a tool, the turn keeps the tool of the inner conversation
            (`turn.inner_tool`, among the given `tools`, holding the resources of the request : its name, its hooks, its
            delivery) and its context (`turn.inner_ctx`, see `_turn_ctx`). The agent has the tools of the inner
            conversation : those its tool gives (`InnerTool.tools`), `finish` (an error once the delivery is proposed,
            or while the tool says it is not ready) and `abandon`, unless given ; and what its tool shows of it now
            (`InnerTool.agent_view`) is the block `agent_view` of the last message (`turn.agent_view`).
            A tool opening an inner conversation is offered only where it could open it (see `_offered_tools`). A
            deferred tool or a skill whose name is taken by another tool (declared, or before it) is left out
        """
        turn.given_tools = normalize_tools(tools)
        if turn.conv.is_inner: turn.inner_tool = self._inner_tool(turn.conv, turn.given_tools, turn.resources)
        tools = self._offered_tools(turn, turn.given_tools)
        if turn.conv.is_inner and (turn.conv.opener or {}).get('kind', None) == 'tool':
            ctx   = self._turn_ctx(turn)
            names = {leaf.name for tool in tools for leaf in tool.leaves()}
            own   = list(_hook(turn.inner_tool, 'tools', ctx, default = []) or [])
            for tool in own + agent_tools(ctx, turn.inner_tool):
                if tool.name in names: continue
                names.add(tool.name)
                tools = tools + [tool]
            turn.agent_view = _hook(turn.inner_tool, 'agent_view', ctx) or None
        # the skills of the turn after the tools of the memories : presented by one of them (deferred), else declared
        skills = turn.skills.tools() if turn.skills is not None else []
        tools = _without_shadowed(tools + list(turn.memories.get_tools(turn)), skills)
        if not tools: return

        toolkit = Toolkit(tools, name = 'tools')
        leaves  = [tool.bind(model = self) for tool in toolkit.leaves()]

        if tool_mode is None: tool_mode = self.default_tool_mode
        self._check_tool_mode(tool_mode)

        turn.toolkit    = toolkit
        turn.tools      = leaves
        turn.tool_mode  = tool_mode
        turn.max_tool_rounds    = max_tool_rounds
        turn.last_round_notice  = (LAST_ROUND_NOTICE if last_round_notice is True else last_round_notice) or None

        if turn.kwargs.get('answer_start', None) and not turn.add_answer_start:
            # the forced start is part of the text the calls are parsed from, and of the
            # continued answer : it cannot be left out of it
            logger.warning('`add_answer_start = False` is ignored when tools are enabled')
            turn.add_answer_start = True

    def _get_pass_config(self, turn):
        """
            The per-pass runtime kwargs of a turn, merged over `turn.runtime_kwargs` :
                - `stop_condition`  : the `stop_words` of the turn, plus the end of the calls —
                  a closed ```python block in the python mode, the (hallucinated) opening of a
                  tool response in the native mode ; restricted to the answer when this pass
                  starts inside a reasoning block (`turn.in_reasoning` : a stop word within the
                  reasoning would end the generation before the answer starts)
                - `banned_tokens`   : the opening of a native call, once the tool rounds are
                  spent (when the runtime supports it)
                - `max_new_tokens`  : the room left within `max_seq_len`, when the prompt of the
                  pass leaves less than the generation budget (`turn.pass_max_new_tokens`, see
                  `_exceeds_input_budget`) — `min_new_tokens` capped by it
                - `logits_processors`   : the `RepetitionGuard` of the pass (`_repetition_guard`)
            The prompt of the last pass is unchanged (the tools stay rendered) : the KV cache of
            the previous passes is reused
        """
        config, conditions = {}, []
        if turn.pass_max_new_tokens:
            config['max_new_tokens'] = turn.pass_max_new_tokens
            if turn.runtime_kwargs.get('min_new_tokens', 0) > turn.pass_max_new_tokens:
                config['min_new_tokens'] = turn.pass_max_new_tokens
        guard = self._repetition_guard(turn)
        if guard is not None: config['logits_processors'] = guard

        if turn.stop_words: conditions.append(stop_words_condition(turn.stop_words))
        if turn.tools:
            exhausted = turn.tools_exhausted
            if turn.tool_mode == PYTHON:
                if not exhausted: conditions.append(python_stop_condition(turn.pass_lead or ''))
            else:
                if self.tool_response_token and self.model.supports_stop_condition:
                    conditions.append(stop_words_condition(self.tool_response_token))
                # the tools ending the turn stay callable once the rounds are spent
                if exhausted and not turn.closing_tools and getattr(self.model, 'supports_banned_tokens', False):
                    config['banned_tokens'] = [token_id(self.tokenizer, self.tool_call_tokens[0])]

        condition = any_condition(conditions)
        if condition is not None:
            if turn.in_reasoning and self.reasoning_tokens:
                condition = answer_only(condition, self.reasoning_tokens[1])
            config['stop_condition'] = condition
        return config

    def _get_stream_config(self, turn):
        """ The `RequestController.consume` kwargs of a pass : the stream is ended by `infer` once the answer is
            final (`RequestController.end_stream`), and the passes of a tool-calling turn form a single stream """
        if not turn.tools: return {'end_stream' : False}

        lead = None
        if turn.tool_mode == NATIVE:
            markers = (self.tool_call_tokens[0], )
        elif turn.tools_exhausted:
            # the last pass : a code block is part of the answer (never executed)
            markers = ()
        else:
            markers = PYTHON_MARKERS
            lead    = turn.pass_lead

        return {
            'prefix'    : content_text(turn.answer) if turn.answer else '',
            'markers'   : markers,
            'lead'      : lead or '',
            'end_stream'    : False
        }

    def _exceeds_input_budget(self, turn):
        """
            Whether the prompt of the pass (`turn.tokens`) exceeds the input budget of the model :
            its `max_input_length` (e.g. the engine's tokens per forward), or its `max_seq_len`
            (prompt + generation) without room for `_MIN_PASS_TOKENS` generated tokens — the turn is
            then marked `budget_stopped`. A prompt leaving less room than the generation budget of
            the pass shortens it (`turn.pass_max_new_tokens`)
        """
        turn.pass_max_new_tokens = None
        if turn.tokens is None: return False

        n_tokens    = turn.n_prompt_tokens if turn.n_prompt_tokens is not None else len(turn.tokens)
        limit       = self.max_input_length
        if limit and n_tokens > limit:
            return self._budget_stop(turn, limit)

        seq_len = self.max_seq_len
        budget  = turn.generation_tokens
        if seq_len and budget and n_tokens + budget > seq_len:
            room = seq_len - n_tokens
            if room < _MIN_PASS_TOKENS: return self._budget_stop(turn, seq_len - _MIN_PASS_TOKENS)
            logger.info('[LLM] Pass #{} : {} new tokens at most (prompt of {} tokens, `max_seq_len` {})'.format(
                turn.n_passes, room, n_tokens, seq_len
            ))
            turn.pass_max_new_tokens = room
        return False

    def _budget_stop(self, turn, limit):
        turn.budget_stopped = True
        logger.warning('[LLM] The prompt of pass #{} ({} tokens) exceeds the input budget ({}) : the turn ends after {} tool round(s)'.format(
            turn.n_passes, turn.n_prompt_tokens or len(turn.tokens), limit, len(turn.tool_rounds)
        ))
        return True

    @timer(name = 'prompt fitting')
    def _fit_prompt(self, turn):
        """
            Whether the pass can be generated : its prompt (`turn.n_prompt_tokens`) must fit in the
            model **with** the generation budget of the turn — within `max_seq_len` minus
            `max_new_tokens`, and within the `max_input_length` of the model. A prompt that does
            not fit selects the context of the turn again, with a budget lowered by the excess
            (`_lower_budget`, at most `_MAX_REBUILDS` times, while it shrinks) : the history keeps
            its own selection rules (whole messages, their tool items and images included). A
            prompt still too long goes through `_exceeds_input_budget` (a shortened generation,
            else the end of the turn : `budget_stopped`)
        """
        if turn.aborted: return False

        limit = self._input_limit(turn.generation_tokens)
        for _ in range(_MAX_REBUILDS):
            if not limit or turn.n_prompt_tokens <= limit: break

            excess = turn.n_prompt_tokens - limit
            budget = self._lower_budget(turn, excess)
            if budget is None: break

            previous = turn.n_prompt_tokens
            self._select_context(turn, budget)
            turn.context_rebuilds += 1
            self._prepare_prompt(turn)
            logger.info('[LLM] Pass #{} : prompt of {} tokens over the limit ({}) : context selected again within {} tokens -> {} tokens'.format(
                turn.n_passes, previous, limit, budget, turn.n_prompt_tokens
            ))
            if turn.n_prompt_tokens >= previous: break

        return not self._exceeds_input_budget(turn)

    def _lower_budget(self, turn, excess):
        """ The context budget removing `excess` tokens (plus `_REBUILD_MARGIN`) from what is selected,
            `None` when the context of the turn cannot be selected again (scripted, or nothing left) """
        if turn.memory_selectors is None or turn.context is None or turn.message is None: return None

        current = turn.context_length if turn.context_length is not None else turn.context_budget
        if turn.context_budget is not None and current is not None: current = min(current, turn.context_budget)
        if not current: return None
        return max(0, int(current - excess - _REBUILD_MARGIN))

    def _shrink_after_rejection(self, turn, error):
        """
            A prompt rejected by the runtime (`ContextLengthError`) although it fitted by the
            estimate (`_prompt_length`) : the difference the runtime reports corrects the next
            measures (`turn.prompt_correction`), and the context is selected again within it.
            Returns whether the pass may be tried again
        """
        estimate = turn.n_prompt_tokens or 0
        if error.n_tokens is not None and error.n_tokens > estimate:
            turn.prompt_correction += error.n_tokens - estimate
        else:
            turn.prompt_correction += _REBUILD_MARGIN

        logger.warning('[LLM] The runtime rejected the prompt of pass #{} ({} tokens, {} estimated) : estimate corrected by {}'.format(
            turn.n_passes, error.n_tokens, estimate, turn.prompt_correction
        ))
        # the pass is prepared again (`infer`) : `_fit_prompt` selects the context within the corrected length,
        # else shortens the generation or ends the turn
        return not turn.aborted

    @timer(name = 'tool round')
    def _run_tools(self, turn):
        """
            Executes the `pending_round` of the last pass (`tool_calls.execute_round`, with the
            variables of the previous rounds), records it in `turn.tool_rounds`, lets the toolkit
            `finalize` it (its output, the end of the turn) and appends its results to the answer
            (`tool_calls.round_results`, their special tokens escaped). Returns whether a new pass
            is needed (`False` : no call, a round ending the turn, or an aborted request). Never
            raises because of a tool : its errors are its results.

            The effects of the calls are kept for the commit (`turn.effects`), what the clients show of the inner
            conversation told at once when they change its state (`_notify_display`) ; a call opening an inner conversation (a
            `Suspension`) ends the turn (`turn.suspension`, the round `stop`) : the results of the other calls of the
            round are appended, the outcome of the inner conversation will follow them at the resumption. An event of
            the inner conversation ending the turn (`InnerDecision.stop` : `finish`, `abandon`) ends it too, the results
            of its round appended (no pass follows them) — unless the agent said nothing yet in the turn and the event
            asks for its last words (`InnerDecision.prompt`, the result of its call) : one last pass follows, without
            any call (`turn.epilogue`)

            The views of the calls are told at once where the caller shows them (`_show_displays`).

            The turn always ends on an answer once its rounds are spent : the same last pass follows a pass whose calls
            were all dropped (`turn.calls_dropped`) while the turn has no text, and a call ending the turn that was
            refused (e.g. `finish` while the delivery is not ready : the agent answers its error)
        """
        tool_round, turn.pending_round = turn.pending_round, None
        if turn.aborted: return False
        if tool_round is None:
            if not turn.calls_dropped or turn.epilogue or (turn.pred or '').strip(): return False
            turn.epilogue = True
            return True

        lang = self._turn_lang(turn)
        turn.tool_variables = execute_round(
            tool_round, turn.toolkit, turn.tools, variables = turn.tool_variables, lang = lang
        )

        if logger.isEnabledFor(logging.INFO):
            logger.info('[LLM] Tool round #{} ({}) : {} error(s)'.format(
                tool_round.index, tool_round.mode, len(tool_round.errors)
            ))

        turn.tool_rounds.append(tool_round)
        turn.toolkit.finalize(tool_round)

        suspensions = [effect for effect in tool_round.effects if isinstance(effect, Suspension)]
        turn.effects.extend(effect for effect in tool_round.effects if not isinstance(effect, (Suspension, Display)))
        self._show_displays(turn, tool_round, lang = lang)
        if any(isinstance(effect, StateUpdate) for effect in tool_round.effects): self._notify_display(turn)
        if suspensions:
            turn.suspension, tool_round.stop = suspensions[0], True
            if tool_round.mode == NATIVE:
                turn.add_content(round_results(
                    tool_round, lang = lang, escape = self.escape_text, exclude = {turn.suspension.call_id}
                ))
            return False
        # an event of the inner conversation ending the turn : its result is the last item of the answer, unless it asks
        # the agent for its last words (a turn without any text yet) : one last pass without calls follows it
        events = [effect for effect in tool_round.effects if isinstance(effect, InnerDecision) and effect.stop]
        if events:
            tool_round.stop = True
            prompt = events[0].prompt if not (turn.pred or '').strip() else None
            notice = _set_call_output(tool_round, events[0].call_id, prompt) if prompt else None
            turn.add_content(round_results(tool_round, lang = lang, escape = self.escape_text, notice = notice))
            if not prompt: return False
            turn.epilogue = True
            return not turn.aborted
        # the calls are the answer : the turn ends with this round (no output, no final pass)
        if tool_round.stop: return False

        # a call made once the rounds are spent (a tool ending the turn) which did not end it : it was refused
        if len(turn.tool_rounds) > turn.max_tool_rounds: turn.epilogue = True

        notice = turn.last_round_notice if turn.tools_exhausted and not turn.owns_protocol else None
        if notice is LAST_ROUND_NOTICE and turn.closing_tools:
            tools  = ', '.join('`{}`'.format(name) for name in turn.closing_tools)
            notice = LAST_ROUND_NOTICE_CLOSING.format(tools = tools)
        turn.add_content(round_results(tool_round, lang = lang, escape = self.escape_text, notice = notice))
        return not turn.aborted

    def _trim_truncated(self, turn):
        """
            An answer cut by its generation budget (`turn.truncated`) is cut back to its last complete
            sentence (`trim_to_sentence` : unchanged without any), in the turn and in the streamed text
            (`RequestController.correct`). Not for a toolkit owning its protocol (its result is its rounds)
        """
        if not turn.truncated or turn.aborted or turn.owns_protocol: return
        if not turn.edit_last_text(trim_to_sentence): return

        logger.info('[LLM] The answer was cut by its generation budget : cut back to its last complete sentence')
        turn.controller.correct(turn.pred or '')

    def _answer_error(self, turn):
        """
            Why the turn cannot be committed (`None` : it can) : it produced no answer because its
            passes exceeded the model (`context_overflow`) or its generation stopped in its reasoning
            block (`no_answer`). A turn ending on a round (`ToolRound.stop`), or driven by a toolkit
            owning its protocol, has its rounds as its result
        """
        if turn.aborted or (turn.pred or '').strip(): return None
        if not (turn.budget_stopped or turn.reasoning_truncated): return None
        if turn.owns_protocol or any(getattr(r, 'stop', False) for r in turn.tool_rounds): return None
        return CONTEXT_OVERFLOW if turn.budget_stopped else NO_ANSWER

    def _rollback(self, turn, error):
        """ Rolls the turn back like an aborted one (nothing is persisted, the memories never see it) : its output
            is the aborted one, with its `error` """
        logger.warning('[LLM] The turn produced no answer ({}) : it is rolled back'.format(error))
        turn.controller.abort()
        return {** turn.aborted_result(), 'error' : error}

    def _repetition_guard(self, turn):
        """
            The `RepetitionGuard` of the current pass of `turn` (`None` : none) : its sources are the earlier answers
            its prompt shows (`Turn.repetition_sources`), tokenized, its ends those of the runtime, its temperature
            that of the turn. Its `word_boundaries`, when not given, hold without beam search (`num_beams` of 1). None
            without `turn.repetition_guard`, without earlier answer, or for a pass starting inside a reasoning block (the
            reasoning is not an answer)
        """
        if not turn.repetition_guard or turn.in_reasoning: return None
        texts = [text for _, text in turn.repetition_sources() if text]
        if not texts: return None

        if self._guard_tokens is None: self._guard_tokens = guard_tokens(self.tokenizer)
        breaks, protected, words = self._guard_tokens
        config = dict(turn.repetition_guard)
        if config.get('word_boundaries', None) is None:
            config['word_boundaries'] = (turn.kwargs.get('num_beams', None) or 1) == 1
        guard = RepetitionGuard.from_texts(
            texts,
            encode  = lambda text: [int(i) for i in self.tokenizer.encode(
                text, add_sos = False, add_eos = False, return_type = 'list'
            )],
            paragraphs  = paragraphs,
            breaks      = breaks,
            protected   = protected,
            words       = words,
            ends        = getattr(self.model, 'end_ids', None) or [self.eos_token_idx],
            temperature = turn.kwargs.get('temperature', None),
            ** config
        )
        return guard if guard.active else None

    def _record_guard(self, turn, guard, out):
        """ Records what the `guard` of a pass did on its output `out` (`RepetitionGuard.measure`, a few ms on CPU), for
            the answer metadata : never raises (a missing record must not break a complete generation) """
        if not isinstance(guard, RepetitionGuard): return
        try:
            turn.add_guard_record(guard.measure(flatten_ids(out)))
        except Exception as e:
            logger.warning('[LLM] The repetition guard of the pass could not be measured : {}'.format(e))

    def _turn_lang(self, turn):
        """ The language of the texts of `turn` (its `lang`, else the model's) """
        return turn.kwargs.get('lang', None) or self.lang

    @property
    def supports_reasoning(self):
        """ Whether the model has a reasoning mode (i.e. declares its `reasoning_tokens`) """
        return bool(self.reasoning_tokens)

    @property
    def output_parser(self):
        """ The `OutputParser` splitting the generated ids into reasoning / answer (lazy) """
        if self._output_parser is None:
            self._output_parser = OutputParser(
                self.tokenizer, reasoning_tokens = self.reasoning_tokens
            )
        return self._output_parser

    def get_reasoning_kwargs(self, reasoning):
        """
            The chat-template kwargs of a (validated, see `_validate_reasoning`) `reasoning`
            mode. The default only sets `enable_thinking` (the de-facto HF switch, ignored by
            the templates that do not use it) ; a model with effort levels overrides it (see
            `Qwen3_5`)
        """
        return {'enable_thinking' : bool(reasoning)}

    def _validate_reasoning(self, reasoning, *, thinking_budget = None, possible_answers = None):
        """ Validates the `reasoning` mode of a turn (and its compatibility), returning it """
        if reasoning is None: reasoning = False
        if isinstance(reasoning, str):
            if reasoning not in REASONING_EFFORTS:
                raise ValueError('Unknown `reasoning` effort : {!r} (expected a bool or one of {})'.format(
                    reasoning, REASONING_EFFORTS
                ))
        elif not isinstance(reasoning, bool):
            raise ValueError('`reasoning` must be a bool or one of {}, got {!r}'.format(
                REASONING_EFFORTS, reasoning
            ))

        if not reasoning:
            if thinking_budget is not None:
                logger.warning('`thinking_budget` is ignored : `reasoning` is disabled')
            return False

        if not self.supports_reasoning:
            raise NotImplementedError('{} has no reasoning mode'.format(self.__class__.__name__))
        if possible_answers:
            raise ValueError(
                '`possible_answers` is incompatible with `reasoning` : the guided decoding would '
                'forbid the reasoning block'
            )
        if thinking_budget is not None and (
                isinstance(thinking_budget, bool) or not isinstance(thinking_budget, int) or thinking_budget < 0):
            raise ValueError('`thinking_budget` must be a positive int, got {!r}'.format(thinking_budget))

        return reasoning

    def get_inference_callbacks(self, *, post_processing = None, ** kwargs):
        predicted, callbacks = {}, []

        if post_processing is not None:
            if not isinstance(post_processing, list): post_processing = [post_processing]
            for fn in post_processing:
                if callable(fn):
                    callbacks.append(FunctionCallback(fn))
                elif hasattr(fn, 'put'):
                    callbacks.append(QueueCallback(fn))

        return predicted, callbacks

    def filter_prediction_output(self, output):
        return {k : v for k, v in output.items() if k not in _LIVE_KEYS + ('prompt', 'input_tokens')}

    def filter_returned_output(self, output):
        """
            Value returned by `infer` when `return_output = False` (the default for `stream`).
            Only the live objects (`Conversation`, `Session`, `MemoryList`) are dropped :
            unlike the persisted `infos`, the prompt and its tokens are kept, as consumers rely
            on them (e.g. the bots' debug logging)
        """
        return {k : v for k, v in output.items() if k not in _LIVE_KEYS}

    answer  = add_template_wrapper('answer', fn = infer)

    ask_expert  = add_template_wrapper('expert',      fn = answer)
    translate   = add_template_wrapper('translate',   fn = answer)
    reformulate = add_template_wrapper('reformulate', fn = answer)
    describe    = add_template_wrapper('describe',    fn = answer)
    summarize   = add_template_wrapper('summarize',   fn = answer)
    extract_entities    = add_template_wrapper('extract_entities', fn = answer)

    def get_config(self):
        return {
            ** super().get_config(),
            ** self.get_config_text(),
            'input_format'  : self.input_format,
            'max_input_length'  : self._max_input_length
        }

# the heard message telling the agent an event of its inner conversation (see `BaseLLM.inner_event`)
_INNER_EVENT_TEXTS = {
    'approve_open'  : Translation(fr = '[{by} a ouvert le fil.]', en = '[{by} opened the thread.]'),
    'refuse_open'   : Translation(fr = '[{by} a refusé d\'ouvrir le fil.]', en = '[{by} refused to open the thread.]'),
    'finish'        : Translation(fr = '[{by} propose de terminer le fil.]', en = '[{by} proposes to end the thread.]'),
    'approve_close' : Translation(
        fr = '[{by} a validé le résultat du fil.]', en = '[{by} approved the result of the thread.]'
    ),
    'refuse_close'  : Translation(
        fr = '[{by} a refusé le résultat du fil. Le fil reste ouvert.]',
        en = '[{by} refused the result of the thread. The thread stays open.]'
    ),
    'abandon'       : Translation(fr = '[{by} a abandonné le fil.]', en = '[{by} abandoned the thread.]'),
    'interrupt'     : Translation(fr = '[{by} a interrompu le fil.]', en = '[{by} interrupted the thread.]'),
    'delivery_failed'   : Translation(
        fr = '[La livraison a échoué : le fil reste ouvert.]', en = '[The delivery failed: the thread stays open.]'
    )
}
_INNER_EVENT_UNNAMED   = Translation(fr = '[Le fil est maintenant : {status}.]', en = '[The thread is now: {status}.]')
# what an approver edited of the delivery of an inner conversation before their decision (see `BaseLLM.inner_event`)
_INNER_EVENT_EDITS     = Translation(fr = '[{by} a modifié {keys}.]', en = '[{by} edited {keys}.]')
_INNER_EVENT_EDITS_UNNAMED = Translation(fr = '[{keys} a été modifié.]', en = '[{keys} was edited.]')
# the error of a review its tool fails to make, shown to the approvers (`inner_conversations`)
_REVIEW_FAILED  = Translation(
    fr = 'La revue de la livraison n\'a pas pu être préparée. Elle ne peut pas être approuvée pour l\'instant.',
    en = 'The review of the delivery could not be prepared. It cannot be approved for now.'
)

# the reason given with an event of an inner conversation (a refusal, an abandon, …), after its text
_INNER_EVENT_REASON    = Translation(fr = '{text}\nSa raison : {reason}', en = '{text}\nTheir reason: {reason}')

def _hook(tool, hook, ctx, * args, default = None, ** kwargs):
    """ The hook `hook` of the `tool` of the inner conversation of `ctx` (an `InnerContext`) : `default` when there is no
        tool, or when it fails (logged) — the single error policy of the read face of a tool """
    if tool is None: return default
    try:
        return getattr(tool, hook)(ctx, * args, ** kwargs)
    except Exception as e:
        logger.error('[LLM] The hook `{}` of the inner conversation {} failed : {}'.format(hook, ctx.inner.id, repr(e)))
        return default

def _display(tool, ctx):
    """ What the clients show of the inner conversation of `ctx` (`InnerTool.display`, `None` : nothing) """
    view = _hook(tool, 'display', ctx)
    return view.to_dict() if isinstance(view, View) else None

def _review(tool, ctx):
    """ The review of the delivery of the inner conversation of `ctx` by its `tool` (`InnerTool.review`) : a failure is
        a `TurnRefused` (`review_failed`) — a guard of the approval, never skipped """
    try:
        return tool.review(ctx)
    except Exception as e:
        logger.error('[LLM] The review of the inner conversation {} failed : {}'.format(ctx.inner.id, repr(e)))
        raise TurnRefused(REVIEW_FAILED, 'the review of the delivery of {} failed : {!r}'.format(ctx.inner.id, e))

def _listed_review(tool, ctx):
    """ The review listed by `inner_conversations` (`None` : no tool, or nothing to review) : a review that fails is
        listed with its failure (`error`, in the language of `ctx`), without version """
    if tool is None: return None
    try:
        return _review(tool, ctx)
    except TurnRefused:
        error = get_translation(_REVIEW_FAILED, ctx.lang)
        return {'preview' : None, 'editable' : [], 'version' : None, 'error' : error}

def _event(tool, name, ctx, ** data):
    """ Tells the `tool` of the inner conversation of `ctx` its event `name` (`InnerTool.on_event`, a failure logged)
        """
    if tool is None: return
    try:
        tool.on_event(name, ctx, ** data)
    except Exception as e:
        logger.error('[LLM] The event `{}` of the inner conversation {} failed in its tool : {}'.format(name, ctx.inner.id, repr(e)))

def _without_shadowed(tools, optional = ()):
    """ `tools` then the `optional` ones (e.g. the skills of the turn, deferred or declared), without the deferred and the
        optional tools whose name is taken by another tool or by one of them before (e.g. a skill named like a tool of
        the agent) : a turn never fails on them """
    optional = list(optional)
    def shadowable(tool):
        return not isinstance(tool, Toolkit) and (tool.deferred or any(tool is other for other in optional))

    declared = {leaf.name for tool in tools + optional for leaf in tool.leaves() if not shadowable(leaf)}
    kept, seen = [], set()
    for tool in tools + optional:
        if shadowable(tool):
            if tool.name in declared or tool.name in seen:
                logger.warning('[LLM] The tool {} is shadowed by another tool : not offered'.format(tool.name))
                continue
            seen.add(tool.name)
        kept.append(tool)
    return kept

def _relayed_summary(record, inner):
    """ A summary record of the inner conversation `inner` as its parent receives it (`summary` event) : its id prefixed
        by the inner conversation, its provenance (`inner_id`, `inner_session`) """
    return {
        ** record, 'id' : '{}/{}'.format(inner.inner_id, record['id']), 'inner_id' : inner.inner_id,
        'inner_session' : record.get('session', None)
    }

def _message_id(message):
    """ The id of a message of a selected context (a `Message` or its `dict`) """
    return message.get('id', None) if isinstance(message, dict) else getattr(message, 'id', None)

def _set_call_output(tool_round, call_id, text):
    """ Sets `text` as the output of the call `call_id` of a native `tool_round` (`None`) — else `text`, the notice to
        append to the results of the round (a python round, or a call not found) """
    if tool_round.mode == NATIVE:
        for call in tool_round.calls:
            if call.id == call_id:
                call.output = text
                return None
    return text

def _with_memory(memory):
    """ Whether the `memory` argument of a request enables the memory layer """
    return memory is not None and memory is not False

def _opening_duration(inner):
    """ The seconds between the last opening of the closed inner conversation `inner` and its close (its journal : the
        last `open` event, then the event closing it), `None` : unknown """
    events  = list(inner.events or ())
    opened  = next((event for event in reversed(events) if event.get('event', None) == 'open'), None)
    closing = events[-1] if inner.is_closed and events else None
    if opened is None or closing is None or opened.get('time', None) is None or closing.get('time', None) is None:
        return None
    return max(0., float(closing['time']) - float(opened['time']))

def _finish_reason(stream):
    """ Why the (first) request of a runtime output ended (`None` when the runtime does not tell) """
    reasons = getattr(stream, 'finish_reasons', None)
    try:
        return reasons[0][0] if reasons and reasons[0] else None
    except Exception:
        return None

def _get_mm_dir(directory):
    """ The agent-level multimodal features cache (`None` for an in-memory agent) """
    return os.path.join(directory, 'multimodal') if directory else None

def _count_tokens(out):
    """ Best-effort number of generated tokens of a runtime output (see `parsers.flatten_ids`), for the answer
        metadata : never raises (a missing counter must not break an otherwise complete generation) """
    try:
        return len(flatten_ids(out))
    except Exception:
        return None

def _exit_on_engine_failure(runtime, failure):
    """
        Exits the process (`Runtime.on_engine_failure` of a served model, see `BaseLLM.stream`),
        after `ENGINE_FAILURE_EXIT_DELAY` : the worker of the engine, and the memory it holds, go
        with the process. `os._exit` : a regular exit would wait for the inner conversations blocked on the
        dead engine
    """
    logger.critical('{} : the process exits in {} s'.format(failure, ENGINE_FAILURE_EXIT_DELAY))

    def _exit():
        logging.shutdown()
        os._exit(ENGINE_FAILURE_EXIT_CODE)

    timer = threading.Timer(ENGINE_FAILURE_EXIT_DELAY, _exit)
    timer.daemon = True
    timer.start()
