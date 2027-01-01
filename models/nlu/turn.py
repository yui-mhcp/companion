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

from typing import Any, Dict
from dataclasses import dataclass, field

from utils import hash_text

from .memory import MemoryList
from .repetition import repeats
from .request_controller import RequestController
from .tools.tool_calls import tools_index
from .conversations import CONTENT_KEYS, HEARD, Message, Session, Conversation, content_text, content_reasoning

# `Message` fields that are **not** caller-provided : `metadata` is passed explicitly by
# `_add_query` (a leftover one would be a duplicate keyword), `content` would silently
# shadow the `CONTENT_KEYS` (`Session.add_message` prefers it, dropping the query), and
# the identifiers / copy marker are assigned by the `Session` itself. `heard` marks a message
# recorded by `BaseLLM.observe` only : the message of a turn is never heard
_RESERVED_KEYS  = frozenset({'metadata', 'content', 'id', 'conv_id', 'session_id', 'copied_from', HEARD})

# `kwargs` entries `Session.add_message` consumes structurally : the `Message` fields
# themselves (`user` / `user_id` included), and the multimodal content keys it folds into
# `Message.content`
_MESSAGE_KEYS   = (
    frozenset(Message.__dataclass_fields__) | frozenset(CONTENT_KEYS)
) - _RESERVED_KEYS

# Keys that are never free-form metadata : either `add_message` consumes them structurally, or
# they are reserved names whose value would be meaningless in the log (a `metadata` entry
# *inside* `metadata`, a `content` duplicating the message text, ...)
_NON_METADATA_KEYS  = _MESSAGE_KEYS | _RESERVED_KEYS

# Values that can be persisted as-is in the message log. Anything else (callables, queues,
# arrays, model instances, ...) is dropped rather than stringified : `utils.to_json` never
# raises, it falls back to `str(value)`, so an unfiltered log rots silently
_STORABLE_TYPES = (str, int, float, bool)


@dataclass
class Turn:
    """
        Mutable state of a single generation turn, from the resolved `Conversation` / `Session`
        down to the produced answer. Each step of `BaseLLM.infer` takes the `Turn` and fills its own fields,
        which is what keeps the step signatures to a single argument (and makes a multi-pass
        pipeline — tool calling, self-correction, retry on invalid structured output — expressible
        at all : the passes share one `Turn` instead of re-threading a dozen values).

        A step argument is only justified when it is the **input of the turn** (`text`, taken by
        `BaseLLM._add_query`, the per-turn step run once), or when it belongs to another layer's
        contract (`callbacks` / `predicted` / `return_output`, the `BaseModel.infer` plumbing) :
        everything else is turn state, and lives here, on the controller or in `runtime_kwargs`.

        `kwargs` and `runtime_kwargs` are deliberately **two** bags, by *destination* :
            - `kwargs`  : the caller's free-form configuration. It flows to the prompt
              preparation, the persisted metadata (see `filter_metadata`), the output `dict`
              **and** the runtime ;
            - `runtime_kwargs`  : what the pipeline itself derives for the runtime
              (`_get_generation_config`, then the multimodal inputs). It never reaches the
              prompt nor the output `dict`.
        `_generate` merges them as `{** kwargs, ** runtime_kwargs}` : the derived entries win, so
        the explicit `infer` arguments (`max_new_tokens`, ...) prevail over a same-named `kwargs`
        entry.

        **Tool-calling loop** (`infer(tools = ...)`) : the turn is generated in several
        **passes** (`n_passes`), each one ending either with tool calls — recorded as the
        `pending_round`, executed by `BaseLLM._run_tools` into a `ToolRound` (`tool_rounds`),
        their calls / results being `content` items of the answer — or with the final answer.
        The tools are turn state (`toolkit`, `tools`, `tool_mode`), never `kwargs` : `tools`
        is a variable of the chat templates, and would reach the output `dict` and the runtime.
        The hooks of the loop (bindings, output and end of a round, lead of the next pass) are
        those of the root `toolkit` (see `models.nlu.tools.Toolkit`).

        **Inner conversations** : a round whose call opens an inner conversation (a `Suspension`, see `tools.inner`)
        ends the turn (`suspension`), the inner conversation being opened when the turn is committed ; the events of its
        inner conversation the agent decides in a turn of an inner conversation (`effects`) are recorded at the commit
        as well. A **resumption** (`resume`) is the turn that continues the exchange suspended on an inner
        conversation : it has no user message of its own (`message` is the one of the suspended exchange), its answer continues the
        answers of that exchange (`answer_prefix`, rendered but never persisted again, those messages being left out of
        the history : `exclude_ids`), starting with the outcome of the inner conversation.
    """

    # --- session (filled by `BaseLLM._resolve_session`) ---
    # the permanent place of the interaction (what its caller declared) and the resolved
    # session of the turn (the messages)
    conv        : Conversation
    session     : Session
    controller  : RequestController
    now         : float
    # the time zone of the turn (an IANA name, `None` = the machine's) : the calendar of its dates,
    # never a source of time (see `ConversationManager.get_timezone`)
    tz          : str   = None

    # the roles of the people of the inner conversations the turn may open (`{role : [ids]}`, e.g. the admins), given by
    # its caller
    roles   : Dict[str, Any] = field(default = None, repr = False)
    # whether the caller hosts the inner conversations of the turn (`infer(host_inner = ...)`) : `False`, no tool opening
    # one is offered
    host_inner  : bool  = field(default = True, repr = False)
    # whether the caller shows the views of the calls of the turn (`infer(host_display = ...)`), and those shown so far
    # (`[{call_id, tool, display}]`, see `tools/views.py`)
    host_display    : bool  = field(default = False, repr = False)
    displays    : list  = field(default_factory = list, repr = False)

    # the multimodal features cache, at the agent level (`{directory}/multimodal`, `None` =
    # in-memory) : an image sent again in a later session is not re-encoded
    mm_dir      : str = None

    # --- configuration (set by `BaseLLM.infer`, constant across the passes of the turn) ---
    # the RAG documents of the turn (parsed by the `paragraphs` selector). A `Turn` field rather
    # than a `kwargs` entry : the `kwargs` are recorded in the metadata of the message
    documents   : Any = field(default = None, repr = False)
    # **resolved** input token budget (see `BaseLLM._resolve_max_input_length`)
    max_input_length    : float = field(default = None, repr = False)
    add_answer_start    : bool  = field(default = True, repr = False)
    # a **scripted** turn (`BaseLLM.infer(scripted_answer = ...)`) : the answer is injected,
    # not generated. The context selection is skipped, the prompt fields stay empty, and both
    # messages are tagged in the log (`query_metadata` / `answer_metadata`) so that a replay /
    # an evaluation scorer can tell them apart from the generated ones
    scripted    : bool  = field(default = False, repr = False)

    kwargs          : Dict[str, Any] = field(default_factory = dict, repr = False)
    runtime_kwargs  : Dict[str, Any] = field(default_factory = dict, repr = False)

    # whether the session was opened by the resolution of this turn (`session_open` event)
    is_new_session  : bool  = field(default = False, repr = False)
    # The memories of the turn (resolved by `BaseLLM._resolve_session` from the
    # `infer(memory = ...)` argument) : an **empty** list when the memory layer is off, so the
    # pipeline never branches on it. A `Turn` field like `session` : it is turn-scoped state,
    # never a free-form kwarg (it would otherwise flow to the prompt, the metadata and the output
    # `dict`)
    memories    : MemoryList = field(default_factory = MemoryList, repr = False)

    # --- query (filled by `BaseLLM._add_query`, once per turn) ---
    query   : str = field(default = None, repr = False)
    # the selectors the memories contribute (`MemoryList.get_selectors`) : asked **once** per turn (the
    # memories record what they retrieve), and reused by every selection of the turn
    memory_selectors    : Dict[str, Any] = field(default = None, repr = False)
    # the selected context (`None` for a scripted turn), selected within `context_budget` tokens (the
    # `max_input_length` of the turn, lowered to what the model leaves to the context, see
    # `BaseLLM._context_budget`) : `context_length` of them used. Selected again with a lower budget when a
    # pass does not fit in the model (`context_rebuilds`, see `BaseLLM._fit_prompt`)
    context : Dict[str, Any] = field(default = None, repr = False)
    context_budget  : float = field(default = None, repr = False)
    context_length  : int   = field(default = None, repr = False)
    context_rebuilds    : int   = field(default = 0, repr = False)
    # the user `Message` of this turn, as appended to the session
    message : Any = field(default = None, repr = False)

    # --- prompt (filled by `BaseLLM._prepare_prompt`, at each pass) ---
    prompt  : str = field(default = None, repr = False)
    tokens  : Any = field(default = None, repr = False)
    # the multimodal items of the prompt (`{type : [items]}`, in prompt order), prepared for the runtime once
    # the pass fits (`BaseLLM._prepare_multimodal`)
    multimodal_data : Dict[str, Any] = field(default = None, repr = False)
    # the length of the prompt **as the runtime counts it** : `tokens` with the multimodal placeholders
    # expanded (an image is ~768 tokens for Qwen3.x, 1 in `tokens`), plus `prompt_correction`, the error of
    # this estimate reported by a rejection of the runtime (see `BaseLLM._shrink_after_rejection`)
    n_prompt_tokens     : int   = field(default = None, repr = False)
    prompt_correction   : int   = field(default = 0, repr = False)

    # the reasoning mode of the turn (`infer(reasoning = ...)` : `False`, `True`, or an effort)
    reasoning_mode  : Any = field(default = False, repr = False)
    # whether the prompt of the current pass leaves a reasoning block open (`OutputParser.starts_in_reasoning`)
    in_reasoning    : bool  = field(default = False, repr = False)
    # the `stop_words` of the turn (a list, `None` = none) : the stop condition of each pass of a
    # tool-calling turn is rebuilt from them (see `BaseLLM._get_pass_config`)
    stop_words  : Any = field(default = None, repr = False)
    # the parameters of the `RepetitionGuard` of the turn (`None` = none) : a guard is built at each
    # pass from the context it selected (see `BaseLLM._repetition_guard`)
    repetition_guard    : Any   = field(default = None, repr = False)

    # --- tools (filled by `BaseLLM._resolve_tools`, turn-scoped) ---
    # the root `Toolkit` of the turn (the given tools and those of the memories : its hooks drive
    # the loop), its callable tools bound to the model (`[]` = no tool-calling loop), their format
    # (`native` / `python`) and the number of rounds with execution
    toolkit     : Any   = field(default = None, repr = False)
    tools       : list  = field(default_factory = list, repr = False)
    tool_mode   : str   = field(default = None, repr = False)
    max_tool_rounds : int   = field(default = 0, repr = False)
    # the text appended to the results of the last round (`None` : none, see `BaseLLM.infer(last_round_notice)`)
    last_round_notice   : Any   = field(default = None, repr = False)

    # --- tool-calling loop (filled by `BaseLLM._generate` / `_run_tools`) ---
    # the number of generation passes done
    n_passes    : int   = field(default = 0, repr = False)
    # the calls of the last pass, waiting for their execution (`ToolRound`, `None` = none)
    pending_round   : Any   = field(default = None, repr = False)
    # the executed rounds (`ToolRound`), and the variables of the python programs (kept from a
    # round to the next)
    tool_rounds     : list  = field(default_factory = list, repr = False)
    tool_variables  : dict  = field(default_factory = dict, repr = False)
    # the loop stopped before a pass whose prompt exceeded the input budget of the model
    budget_stopped  : bool  = field(default = False, repr = False)
    # one last pass, without any call, ends the turn : the round that ended it asked the agent for its last words
    # (`InnerDecision.prompt`), or the pass following the last round gave no answer (its calls dropped, or refused)
    epilogue    : bool  = field(default = False, repr = False)
    # the last pass made calls once the rounds were spent : dropped, never executed
    calls_dropped   : bool  = field(default = False, repr = False)
    # the generation budget of the current pass when its prompt leaves less room within the
    # `max_seq_len` of the model (`None` : the turn's `max_new_tokens`)
    pass_max_new_tokens : int   = field(default = None, repr = False)

    # --- inner conversations (filled by `BaseLLM._run_tools` / `_add_resume`) ---
    # the `Suspension` ending the turn (`None` : none), the other effects of its calls (e.g. the `InnerDecision`s of
    # the inner conversation of the turn), applied when the turn is committed
    suspension  : Any   = field(default = None, repr = False)
    effects     : list  = field(default_factory = list, repr = False)
    # the tools given to the turn (before the tools a turn may not offer are left out), and in an inner conversation
    # opened by a tool, that tool (an `InnerTool`, `None` : not given)
    given_tools : list  = field(default_factory = list, repr = False)
    inner_tool  : Any   = field(default = None, repr = False)
    # in an inner conversation : the context of the hooks of its tool (an `InnerContext`, made once per turn : the
    # changes of its state shared by them), and what its tool shows of it now (`InnerTool.agent_view`, the block
    # `agent_view`)
    inner_ctx   : Any   = field(default = None, repr = False)
    agent_view  : str   = field(default = None, repr = False)
    # the resources of the request (`{name : resource}`, e.g. `skills`), given to the tools requiring them
    resources   : Dict[str, Any] = field(default_factory = dict, repr = False)
    # the skills of the turn (a `SkillOffer` of the `skills` of the request, `None` : none)
    skills      : Any   = field(default = None, repr = False)
    # a resumption : `{inner, suspended, item, answers, result, summaries}` (`None` : a turn of a user message)
    resume      : Dict[str, Any] = field(default = None, repr = False)
    # the content items rendered before the answer of the turn (never persisted by it), and the ids of the messages
    # left out of its history
    answer_prefix   : list  = field(default = None, repr = False)
    exclude_ids     : set   = field(default_factory = set, repr = False)

    # --- generation (filled by `BaseLLM._generate`) ---
    # the `content` of the assistant message the turn produces : a `str`, or the list of its
    # items (`{'type' : 'reasoning' | 'text' | ..., 'text' : ...}`) accumulated by each pass
    # through `add_content`. It is the **only** state of the answer : `pred` / `reasoning` are
    # derived from it, and `BaseLLM._finalize_turn` appends it as is (see `answer_content`)
    answer  : Any   = field(default = None, repr = False)
    latency : float = 0.
    n_output_tokens : int = field(default = None, repr = False)
    # number of reasoning tokens (`None` without reasoning block), cumulated over the passes
    n_reasoning_tokens  : int   = field(default = None, repr = False)
    # whether the generation stopped inside a reasoning block (no answer after it)
    reasoning_truncated : bool  = field(default = False, repr = False)
    # why the last pass ended (`length`, `stop`, ... : `None` when the runtime does not tell), and whether it
    # was cut by its generation budget (its text is then cut back to its last complete sentence)
    finish_reason   : str   = field(default = None, repr = False)
    truncated       : bool  = field(default = False, repr = False)
    # what the repetition guard did over the passes (`add_guard_record`, `None` : no guard)
    guard_record    : Dict[str, Any] = field(default = None, repr = False)

    # --- persistence policy (see `filter_metadata`) ---
    # Suffixes of the prompt-building kwargs (`*_format` / `*_selector` : the convention of
    # `PromptFormatter.get_prompt` and `context.get_context`)
    metadata_exclude_suffixes   = ('_format', '_selector', '_prompt', '_template', '_condition')
    # Prompt sections and plumbing. The templates are **code** (versioned in
    # `models/nlu/prompts/templates`) : re-storing them in every message adds ~5 KB per turn
    # without adding any reproducibility. Generation parameters (`num_beams`, `temperature`,
    # ...) are deliberately **kept** : they are small and genuinely needed to replay a turn
    metadata_exclude_keys   = frozenset({
        'system', 'history_prefix', 'prompt_order', 'last_message_order', 'personnality', 'answer_start',
        'format', 'prefix', 'suffix',
        'max_workers', 'stream_mode', 'stream_reasoning',
        # `runtime_kwargs` plumbing : `streaming` describes *how* the output was consumed, not
        # how the answer was generated (`allowed_tokens`, an array, is not storable), and the
        # reasoning delimiters are a property of the model
        'streaming', 'reasoning_token_ids',
        # how long a tool may wait (e.g. shorter in voice) : the profile of the interface, not of the answer
        'documents_max_wait',
    })

    @property
    def pred(self):
        """ The visible answer (the `text` of `answer`, reasoning excluded), `None` if none """
        return content_text(self.answer, visible = False) if self.answer is not None else None

    @property
    def is_resume(self):
        return self.resume is not None

    @property
    def reasoning(self):
        """ The reasoning of the answer (`None` if it has none) """
        return content_reasoning(self.answer)

    @property
    def generation_tokens(self):
        """ The generation budget of a pass (`max_new_tokens`, extended by the thinking budget), kept free within the
            `max_seq_len` of the model (`None` : a scripted turn) """
        return self.runtime_kwargs.get('max_new_tokens', None)

    @property
    def n_input_tokens(self):
        """ The number of tokens of the prompt of the last pass (its multimodal placeholders not expanded) """
        return len(self.tokens) if self.tokens is not None else None

    @property
    def owns_protocol(self):
        """ Whether the toolkit of the turn owns the protocol of its loop (its result is its rounds, see
            `Toolkit.owns_protocol`) """
        return self.toolkit is not None and self.toolkit.owns_protocol()

    def answer_items(self):
        """ A copy of `answer` as a list of items (`[]` : none) """
        if not self.answer: return []
        if isinstance(self.answer, str): return [{'type' : 'text', 'text' : self.answer}]
        return list(self.answer)

    def add_content(self, items):
        """
            Appends `items` (a `str`, an item `dict` or a list of them) to `answer`. Two
            consecutive `text` items are merged (a generation split across passes stays one
            text), any other item is appended as is
        """
        if items is None: return
        if isinstance(items, (str, dict)): items = [items]

        answer = self.answer_items()
        for item in items:
            if isinstance(item, str): item = {'type' : 'text', 'text' : item}
            if not item.get('text', None) and item.get('type', 'text') == 'text': continue

            if answer and item.get('type', 'text') == 'text' and answer[-1].get('type', 'text') == 'text':
                answer[-1] = {** answer[-1], 'text' : answer[-1]['text'] + item['text']}
            else:
                answer.append(dict(item))

        self.answer = answer

    def edit_last_text(self, edit):
        """ Replaces the last `text` of the answer by `edit(text)` : whether it changed """
        items = self.answer_items()
        index = max((i for i, item in enumerate(items) if item.get('type', 'text') == 'text'), default = None)
        if index is None: return False

        text = items[index].get('text', '') or ''
        new  = edit(text)
        if new == text: return False

        if isinstance(self.answer, str):
            self.answer = new
        else:
            items[index] = {** items[index], 'text' : new}
            self.answer = items
        return True

    def answer_content(self):
        """
            The `content` of the assistant message : a plain `str` when the answer is text only
            (the log of a turn without reasoning is unchanged), else the list of its items
        """
        answer = self.answer
        if answer is None or isinstance(answer, str): return answer or ''
        if all(item.get('type', 'text') == 'text' for item in answer):
            return ''.join(item['text'] for item in answer)
        return answer

    @property
    def tools_by_name(self):
        """ `{name : Tool}` of the tools of the turn, their aliases included """
        return tools_index(self.tools)

    @property
    def closing_tools(self):
        """ The names of the tools of the turn ending it (`Tool.ends_turn`) : callable in the last pass too (never in
            the `epilogue`) """
        if self.epilogue: return ()
        return tuple(sorted({tool.name for tool in self.tools_by_name.values() if getattr(tool, 'ends_turn', False)}))

    @property
    def tools_exhausted(self):
        """ Whether the tool rounds are spent (or the turn is in its `epilogue`) : the next pass is generated without
            executing any call """
        return self.epilogue or len(self.tool_rounds) >= self.max_tool_rounds

    @property
    def pass_lead(self):
        """ The forced start of the current pass : the `answer_start` of the first one (none for a resumption), then
            the `lead` of the toolkit for the passes following a round """
        if not self.n_passes: return None if self.is_resume else self.kwargs.get('answer_start', None)
        return self.toolkit.get_lead() if self.toolkit is not None else None

    @property
    def tool_profile(self):
        """ The `Interpreter` profile of the python mode (`None` otherwise) """
        if self.toolkit is None or self.tool_mode != 'python': return None
        return self.toolkit.get_profile()

    @property
    def aborted(self):
        return self.controller.is_aborted()

    @property
    def conv_dir(self):
        return self.conv.conv_dir

    def notify(self, event):
        """ Tells the consumer of the request what the turn is doing (e.g. a tool reading a document : `{action,
            target, done, total}`), out of the stream of its text — see `RequestController.notify`. Whether it was
            relayed """
        return self.controller.notify(event)

    def aborted_result(self):
        """
            Uniform output of an aborted request : `predicted` is always a valid key, and the
            consumers waiting for `END_OF_REQUEST` are unblocked (see `RequestController.close`)
        """
        self.controller.close()
        return {'predicted' : None, 'aborted' : True}

    def message_kwargs(self):
        """
            The `kwargs` entries `Session.add_message` consumes structurally (message
            fields + multimodal content), as opposed to the free-form ones routed to `metadata`.

            Both must be split explicitly : passing `metadata` to `add_message` disables its
            automatic routing, so any leftover non-field key would reach `Message(** kwargs)`
            and raise a `TypeError`
        """
        return {k : v for k, v in self.kwargs.items() if k in _MESSAGE_KEYS}

    def is_metadata_key(self, key):
        """
            Whether `key` is worth persisting in the message log.

            The safety net is the *unknown* key : it is **kept** (so a new application-level key
            is not silently lost), only the explicitly excluded names / suffixes are dropped
        """
        return (
            key not in self.metadata_exclude_keys
            and not key.endswith(self.metadata_exclude_suffixes)
        )

    def filter_metadata(self, ** extra):
        """
            The subset of `kwargs` **and** `runtime_kwargs` worth persisting in the message log,
            plus `extra`.

            `runtime_kwargs` is scanned as well so that the generation parameters the pipeline
            derives itself (`max_new_tokens`) are persisted like the caller-provided ones
            (`temperature`, `num_beams`, ...) : they are small and genuinely needed to replay a
            turn. `_is_storable` is what makes this safe — a closure or the `allowed_tokens` /
            multimodal arrays are not plain data, and are dropped whatever their name
        """
        metadata = {
            k : v for k, v in self.kwargs.items()
            if k not in _NON_METADATA_KEYS and self.is_metadata_key(k) and _is_storable(v)
        }
        metadata.update({
            k : v for k, v in self.runtime_kwargs.items()
            if self.is_metadata_key(k) and _is_storable(v)
        })
        metadata.update(extra)
        return metadata

    def query_metadata(self):
        """
            Metadata of the user message (counterpart of `answer_metadata`) : the persisted
            configuration (`filter_metadata`), plus the `scripted` tag of a scripted turn, the
            parameters of its repetition guard and the tools offered to the model (their names and
            format, the deferred ones and the versions of the versioned ones : what a replay offers again)
        """
        extra = {'scripted' : True} if self.scripted else {}
        if self.repetition_guard: extra['repetition_guard'] = dict(self.repetition_guard)
        if self.tools:
            extra.update({
                'tools' : [tool.name for tool in self.tools],
                'tool_mode' : self.tool_mode,
                'max_tool_rounds'   : self.max_tool_rounds
            })
            if self.last_round_notice: extra['last_round_notice'] = True
            if self.host_display: extra['host_display'] = True
            deferred = [tool.name for tool in self.tools if tool.deferred]
            versions = {tool.name : tool.version for tool in self.tools if tool.version is not None}
            if deferred: extra['deferred_tools'] = deferred
            if versions: extra['tool_versions'] = versions
        return self.filter_metadata(** extra)

    def answer_metadata(self):
        """
            Metadata of the assistant message.

            The rendered `prompt` is deliberately **not** stored : it embeds the whole selected
            history plus the RAG paragraphs, so writing it in every assistant message made the
            log grow quadratically with the conversation length. What is kept instead is
                - `prompt_hash` : lets a replay be *verified* (a mismatch means a template moved
                  or the retrieval is no longer reproducible) without storing the prompt ;
                - `context`     : what the selectors retained, i.e. the only part of the prompt
                  that is **not** derivable from the message log + the versioned templates ;
                - `repeats`     : how much of the answer repeats an earlier answer shown by the prompt
                  (`repetition.repeats`), absent when it repeats nothing ;
                - `guard`       : what the repetition guard did (`RepetitionGuard.measure`, see `add_guard_record`),
                  absent without guard ;
                - `displays`    : the views its calls showed (`[{call_id, tool, display}]`), absent without any.
            The prompt itself stays available in-memory in the `infer` output (`filter_returned_output`
            keeps it, and the bots use it for their debug logging)
        """
        metadata = {
            'latency'   : self.latency,
            'prompt_hash'   : hash_text(self.prompt),
            'n_input_tokens'    : self.n_input_tokens,
            'n_output_tokens'   : self.n_output_tokens
        }
        if self.n_prompt_tokens is not None and self.n_prompt_tokens != metadata['n_input_tokens']:
            metadata['n_prompt_tokens'] = self.n_prompt_tokens
        if self.scripted: metadata['scripted'] = True
        if self.finish_reason is not None: metadata['finish_reason'] = self.finish_reason
        if self.truncated: metadata['truncated'] = True
        if self.context_rebuilds:
            metadata.update({'context_rebuilds' : self.context_rebuilds, 'context_budget' : self.context_budget})
        if self.n_reasoning_tokens is not None:
            metadata['n_reasoning_tokens'] = self.n_reasoning_tokens
        if self.reasoning_truncated: metadata['reasoning_truncated'] = True
        if self.tools:
            metadata.update({'n_passes' : self.n_passes, 'n_tool_rounds' : len(self.tool_rounds)})
            if self.budget_stopped: metadata['budget_stopped'] = True
            if self.displays: metadata['displays'] = list(self.displays)
        if self.is_resume:
            metadata['resumes'] = [str(message.id) for message in self.resume['answers']]
            metadata['inner_id'] = self.resume['inner'].inner_id
            metadata['call_id'] = self.resume['suspended']['call_id']
        if self.suspension is not None:
            metadata['suspended'] = self.suspension.to_record()
        context = self.context_digest()
        if context: metadata['context'] = context
        repeated = repeats(self.pred, self.repetition_sources()) if self.pred else None
        if repeated: metadata['repeats'] = repeated
        if self.guard_record: metadata['guard'] = dict(self.guard_record)
        # nothing of the memory layer : the memories persist their own data (decisions,
        # segments), never in the messages
        return metadata

    def add_guard_record(self, record):
        """ Adds the `record` of a pass (`RepetitionGuard.measure`) : its counts are summed over the passes, its `max` is
            the highest one, its `tail` and its `end` are those of the last pass (the end of the answer) """
        previous = self.guard_record
        if previous:
            record = {
                ** record,
                ** {key : previous[key] + record[key] for key in ('steps', 'penalized', 'left')},
                'max' : max(previous['max'], record['max'])
            }
        self.guard_record = dict(record)

    def repetition_sources(self):
        """ `[(id, text)]` : the earlier answers of the agent its prompt showed — the assistant messages of the history
            (`context['messages']`), the pinned answers of the working memory (`context['working_memory']`, each one
            once) and the answers of the recalled turns (`context['episodic']`, see `repetition.py`) """
        context = self.context or {}
        sources, seen = [], set()
        for key in ('messages', 'working_memory'):
            for item in context.get(key, None) or ():
                if isinstance(item, Message):
                    if item.role != 'assistant': continue
                    source = (item.id, item.content)
                elif isinstance(item, dict) and item.get('role', None) == 'assistant':
                    source = (item.get('id', None), item.get('content', None))
                else:
                    continue
                # a pinned answer still in the history : once
                if source[0] is not None:
                    if str(source[0]) in seen: continue
                    seen.add(str(source[0]))
                sources.append((str(source[0]), content_text(source[1], visible = False)))
        for item in context.get('episodic', None) or ():
            if isinstance(item, dict) and item.get('answer_text', None):
                sources.append((str(item.get('id', None)), item['answer_text']))
        return sources

    def context_digest(self):
        """ Compact record of the items each selector retained (ids for messages, source +
            content hash for documents), see `answer_metadata` """
        if not self.context: return None

        digest = {}
        for key, items in self.context.items():
            if not items or not isinstance(items, (list, tuple)): continue
            digest[key] = [_item_digest(item) for item in items]

        return digest or None


def _item_digest(item):
    """ Identifies a selected context item without storing its content """
    if isinstance(item, Message):   return str(item.id)
    if not isinstance(item, dict):  return hash_text(str(item))
    # a `Message` serialized by `filter_multimodal_content` (`to_json`), or a summary of the
    # `summaries` memory (its id, the covered ids being in its own log)
    if 'id' in item and ('role' in item or 'messages' in item):
        return str(item['id'])

    digest = {}
    for key in ('filename', 'url', 'page', 'title'):
        if item.get(key, None) is not None: digest[key] = item[key]

    text = item.get('text', None)
    if text: digest['hash'] = hash_text(text if isinstance(text, str) else str(text))

    return digest or hash_text(str(item))


def _is_storable(value):
    """ Whether `value` is plain data, i.e. persistable without going through `str(value)` """
    if value is None or isinstance(value, _STORABLE_TYPES):
        return True
    elif isinstance(value, (list, tuple, set)):
        return all(_is_storable(v) for v in value)
    elif isinstance(value, dict):
        return all(isinstance(k, str) and _is_storable(v) for k, v in value.items())
    return False
