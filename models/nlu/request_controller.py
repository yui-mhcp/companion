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

import time
import inspect
import logging

from loggers import timer
from utils import time_to_string
from .parsers import text_delta

logger = logging.getLogger(__name__)

# /!\ These sentinel values are part of the public streaming contract : they are forwarded to
# `stream_callback` / `request_manager`, and **external consumers** (e.g. `bots.features`)
# redefine them locally. Do NOT change them without adapting the consumers first.
END_OF_STREAM   = None
END_OF_REQUEST  = inspect._empty

# What is forwarded to the consumers at each generation step (see `RequestController.consume`) :
#   - 'raw'     : the runtime token ids, undecoded
#   - 'text'    : the **cumulated** text decoded so far. Idempotent and therefore *drop-safe* :
#                 a consumer may skip intermediate items and keep only the latest one
#                 (`bots.features.llm_feature` does exactly that for the Discord edit rate-limit)
#   - 'delta'   : only the text decoded by this step. **Not** drop-safe : every item must be
#                 consumed, or text is lost
STREAM_MODES    = ('raw', 'text', 'delta')

class RequestController:
    """
        Per-request lifecycle controller : abort / finalization / `request_manager` interaction,
        rollback of the turn state (`Session`, `Conversation`, see `attach_state`) when
        the request is aborted, and relay of the runtime generation output to the consumers
        (see `consume`).

        One instance **must** be created per `infer` call (its state is request-specific).

        Everything describing *how* the request is relayed — the consumers (`callback` /
        `request_manager`), the `stream_mode` and the `tokenizer` decoding the steps — is fixed
        at construction : it is per-request, never per-step, and the configuration is therefore
        validated when the request opens rather than once the generation is already running.

        The `request_manager` protocol (all methods optional unless stated) :
            - `build()` : initializes the manager (called once, at controller creation)
            - `__call__(item, request_id = None) -> bool` : called at each streaming step
              (see `consume`) ; returning `False` aborts the request
            - `is_aborted(request_id) -> bool`  : polled between the pipeline steps
            - `wait_finalize(request_id) -> bool`   : **required** when `wait_finalization = True` ;
              waits until the request is finalized, returning `False` aborts it
            - `finalize(request_id)`    : called at most once, when the request completed
            - `pop(request_id)` : called when the request is aborted, or failed (an exception of
              the turn) : a manager whose consumer may still wait for the request ends it there
            - `notify(event, request_id = None)`    : relays an **event** of the turn (`notify`), out of the
              stream of its text

        An event (`notify`) is a json-able `dict` telling the consumer what the turn is doing (e.g. a tool
        reading a document) : it reaches the `request_manager` only — never the `callback`, whose items are the
        steps of the generation —, and nothing once the request is closed or aborted.
    """
    def __init__(self,
                 *,

                 tokenizer  = None,
                 stream_mode    = 'text',
                 stream_reasoning   = False,

                 callback   = None,
                 request_id = None,
                 request_manager    = None,
                 wait_finalization  = False
                ):
        if wait_finalization and not hasattr(request_manager, 'wait_finalize'):
            raise ValueError('`wait_finalization` requires a valid `request_manager`')

        if callback is not None and not callable(callback):
            assert hasattr(callback, 'put'), '`callback` should be callable or have a `put` method'
            callback = callback.put

        self.tokenizer  = tokenizer
        self.stream_mode    = stream_mode
        self.stream_reasoning   = stream_reasoning

        self.callback   = callback
        self.request_id = request_id
        self.request_manager    = request_manager
        self.wait_finalization  = wait_finalization

        if stream_mode not in STREAM_MODES:
            raise ValueError('Unknown `stream_mode` : {} (expected one of {})'.format(
                stream_mode, STREAM_MODES
            ))
        elif self.streaming and stream_mode != 'raw' and tokenizer is None:
            raise ValueError('`tokenizer` is required when `stream_mode = {!r}`'.format(stream_mode))

        # the stateful participants rolled back on abort (see `attach_state`)
        self._states    = []

        if hasattr(self.request_manager, 'build'):
            self.request_manager.build()

        self._closed    = False
        self._aborted   = False
        # finalized : the turn is being committed (its events still relayed until the end of the request, see `notify`)
        self._finalized = False
        self._ended     = False
        self._active_stream = None
        # a generation stream was relayed without its `END_OF_STREAM` (see `end_stream`)
        self._stream_pending    = False
        # what the passes of the turn have relayed so far (see `_make_step_decoder`)
        self._relayed   = {'text' : '', 'reasoning' : ''}

    # Whether the generation should run in streaming mode (i.e., someone consumes the steps)
    @property
    def streaming(self):
        return self.request_manager is not None or self.callback is not None

    def attach(self, stream, /):
        """ Registers the stream-like object to abort alongside the request """
        self._active_stream = stream
        if self._aborted and not stream.is_aborted():
            stream.abort()

    def attach_state(self, participant, /, state = None):
        """
            Registers a stateful participant of the turn (object exposing `get_state` /
            `set_state` : the `Session`, the `Conversation`) : its state
            is snapshotted now — or `state`, a snapshot taken earlier by the caller — and
            restored on abort. What a turn mutates before being aborted must never outlive it,
            otherwise the in-memory state and the (rolled back) log would diverge
        """
        if participant is None: return
        if state is None: state = participant.get_state()
        self._states.append((participant, state))

    def abort(self):
        if self._aborted: return

        for participant, state in self._states:
            participant.set_state(state)

        if self.request_id is not None:
            logger.info('Request {} is aborted !'.format(self.request_id))

        self._aborted = True
        # only stream-like objects are abortable (non-streaming runtime outputs are plain data)
        if self._active_stream is not None and hasattr(self._active_stream, 'abort'):
            if not self._active_stream.is_aborted():
                self._active_stream.abort()

        if self.request_manager is not None and self.request_id is not None:
            self.request_manager.pop(self.request_id)

    def is_aborted(self):
        if self._aborted:
            return True
        elif hasattr(self.request_manager, 'is_aborted') and self.request_manager.is_aborted(self.request_id):
            self.abort()
            return True
        else:
            return False

    def update(self, item, /):
        """ Forwards a streaming step to the `request_manager` / `callback`. Returns `False` if the request was aborted """
        if self.request_manager is not None:
            if self.request_manager(item, request_id = self.request_id) is False:
                self.abort()
                return False

        if self.callback is not None:
            self.callback(item)

        return True

    def notify(self, event, /):
        """ Relays the `event` of the turn to the `request_manager` (see the class docstring) : whether it was — never
            once aborted, nor once closed without being finalized (the events of the commit of a finalized turn, e.g. a
            inner conversation it opens, are relayed : the request ends with its result) """
        if self._aborted or self._ended or (self._closed and not self._finalized): return False
        if not hasattr(self.request_manager, 'notify'): return False
        return self.request_manager.notify(event, request_id = self.request_id) is not False

    def consume(self, output, /, parser = None, *, prefix = '', markers = (), lead = '', end_stream = True):
        """
            Uniformizes the two runtime output flavors :
                - plain outputs (keras / non-streaming TRT-LLM) are returned as-is
                - stream-like outputs (TRT-LLM `InferenceStream`) are iterated : each step is
                  decoded according to `self.stream_mode` and forwarded to the consumers
                  (`request_manager` / `callback`), and the final **cumulated** tokens are returned

            `parser` is the `StreamParser` of the request (a reasoning model, see
            `BaseLLM._generate`) : given only here, its initial state depending on the prompt.
            The `'text'` / `'delta'` items then carry the **answer** only (nothing is emitted
            while the model reasons), or `{'reasoning', 'text'}` dicts when `stream_reasoning`

            Note : the runtime streaming steps hold the *cumulated* `output_ids`, which is what
            makes both the `'text'` (cumulated) and `'delta'` (incremental) modes derivable from
            the same `Tokenizer.decode_stream` state (see `STREAM_MODES`)

            The **passes** of a multi-pass turn (tool-calling loop) are relayed as a single
            stream :
                - `prefix`  : the answer text of the previous passes, which the text of this
                  pass extends (the `'text'` items stay the cumulated answer)
                - `markers` : the openings of a tool call (`<tool_call>`, ```python) : the
                  text is cut at the first one (a call is never said), a partial marker at the
                  end being held back until it is resolved, as the trailing whitespace (it may
                  precede a call). `lead` is the forced start of the pass (`answer_start`, not
                  generated) : a marker it opens cuts everything
                - `end_stream`  : whether `END_OF_STREAM` is sent at the end of this stream, or
                  later by `end_stream()` (after the last pass)
        """
        if not hasattr(output, 'abort'):    # plain (non-streaming) output
            return output

        self.attach(output)
        self._stream_pending = True
        try:
            self._relay(output, _make_step_decoder(
                self.tokenizer, self.stream_mode, parser = parser, stream_reasoning = self.stream_reasoning,
                prefix = prefix, markers = markers, lead = lead, relayed = self._relayed
            ))
        finally:
            # sent whatever the outcome (abort included) : consumers (e.g. `Queue`-based
            # callbacks) rely on the sentinel to unblock
            if end_stream: self.end_stream()

        return output.tokens

    def correct(self, text, /):
        """
            Replaces the answer relayed so far by `text` (e.g. an answer cut back to its last complete
            sentence), before the end of the stream : a `'text'` item (the cumulated answer, drop-safe : the
            consumers keep the latest one). Nothing in `'raw'` / `'delta'` mode (an emitted delta cannot be
            taken back), nor once the stream is ended. Returns whether it was relayed
        """
        if not self.streaming or not self._stream_pending or self.stream_mode != 'text': return False
        if self._closed or self._aborted: return False

        self._relayed['text'] = text
        item = {'reasoning' : self._relayed['reasoning'], 'text' : text} if self.stream_reasoning else text
        return self.update(item)

    def end_stream(self):
        """ Sends the `END_OF_STREAM` of the relayed stream(s), once (no-op if none is pending) """
        if not self._stream_pending: return
        self._stream_pending = False
        self.update(END_OF_STREAM)

    @timer
    def _relay(self, stream, decode):
        if self.is_aborted():
            if not stream.is_aborted(): stream.abort()
            return

        t0 = time.time()
        last_tokens = None
        for i, tokens in enumerate(stream):
            if self.is_aborted():
                if not stream.is_aborted(): stream.abort()
                break

            last_tokens = tokens

            item, emit = decode(tokens)
            if emit and not self.update(item):
                if logger.isEnabledFor(logging.INFO):
                    logger.info('[LLM] Inference interrupted after {}'.format(
                        time_to_string(time.time() - t0)
                    ))
                return

            if i == 0 and logger.isEnabledFor(logging.INFO):
                logger.info('[LLM] Time-to-first token : {}'.format(
                    time_to_string(time.time() - t0)
                ))

        if last_tokens is not None and logger.isEnabledFor(logging.INFO):
            t1 = time.time()
            n  = sum(sum(len(beam) for beam in beams) for beams in last_tokens)
            logger.info('[LLM] {} tokens generated in {} ({:.3f} tokens/sec)'.format(
                n, time_to_string(t1 - t0), n / (t1 - t0)
            ))

    def close(self):
        """
            Terminal notification of the `callback` (at most once), whatever the outcome of the
            request. Called by `finalize`, and by `infer` on every abort path, so that a consumer
            waiting for `END_OF_REQUEST` is always unblocked
        """
        if self._closed: return

        # a multi-pass turn aborted between two passes : the consumers still get the end of the
        # stream before the end of the request
        self.end_stream()

        self._closed = True
        if self.callback is not None:
            self.callback(END_OF_REQUEST)

    def finalize(self, *, end = True):
        """ Finalizes the request (at most once). Returns `False` if it was aborted meanwhile. Its end is told to the
            `request_manager` at once, or by `end_request` when `end = False` (the events of the commit of the turn are
            relayed before it) """
        self.close()

        if self.request_manager is not None:
            if self.wait_finalization and not self.request_manager.wait_finalize(self.request_id):
                self.abort()
                return False

        self._finalized = True
        if end: self.end_request()
        return True

    def end_request(self):
        """ Tells the `request_manager` the finalized request is over (at most once) : no event is relayed after it """
        if not self._finalized or self._ended: return
        self._ended = True
        if hasattr(self.request_manager, 'finalize'): self.request_manager.finalize(self.request_id)
        if self.request_id is not None:
            logger.info('Request {} is finished !'.format(self.request_id))


def _make_step_decoder(tokenizer,
                       stream_mode,
                       *,

                       parser   = None,
                       stream_reasoning = False,

                       prefix   = '',
                       markers  = (),
                       lead     = '',
                       relayed  = None
                      ):
    """
        Returns `callable(tokens) -> (item, emit)`, the per-step transformation applied before
        forwarding a generation step to the consumers (the tokens as they are in `'raw'` mode).

        The text of a step is decoded by a single `Tokenizer.decode_stream` state (only the newly
        generated tokens are decoded at each step : the state is local to this closure, hence per
        request — it must never be shared), or split into reasoning / answer by the `parser`
        (`StreamParser`, per request as well) : the items are then the answer only — nothing is
        emitted until it starts —, or `{'reasoning' : ..., 'text' : ...}` dicts when `stream_reasoning`.

        A pass of a tool-calling turn (a `prefix`, the answer of the previous passes, or `markers`,
        the openings of a tool call) is cut at the first marker (see `cut_at_markers`, `lead` being
        the forced start of the pass), its trailing whitespace held back (it may precede a call),
        then appended to the `prefix` (joined like `Message.text`).

        An item is only emitted when it changed : the `'text'` items are the cumulated answer of the
        **turn**, the `'delta'` ones what this step added to what was relayed (`relayed`, shared by
        the passes of the turn : the last text relayed, updated in place). The reasoning
        (`stream_reasoning`) is the one of this pass
    """
    if stream_mode == 'raw':
        return lambda tokens: (tokens, True)

    tool_pass   = bool(prefix or markers)
    state       = None
    previous    = relayed if relayed is not None else {'text' : '', 'reasoning' : ''}
    previous['reasoning'] = ''
    def step(tokens):
        nonlocal state

        if parser is not None:
            reasoning, text, _, _ = parser.update(tokens)
        else:
            text, _, state = tokenizer.decode_stream(tokens, state, skip_padding = True)
            reasoning = ''

        full = text
        if tool_pass:
            if markers: text = cut_at_markers(lead + text, markers)[len(lead) :]
            full = join_text(prefix, text.rstrip())
            if not text.strip() and previous['text']:
                # nothing new (yet) in this pass : what was relayed stays the answer
                full = previous['text']

        changed = full != previous['text'] or reasoning != previous['reasoning']
        delta           = text_delta(previous['text'], full) if full != previous['text'] else ''
        reasoning_delta = text_delta(previous['reasoning'], reasoning) if reasoning != previous['reasoning'] else ''
        previous.update(text = full, reasoning = reasoning)

        if stream_mode == 'delta':
            if stream_reasoning:
                return {'reasoning' : reasoning_delta, 'text' : delta}, bool(reasoning_delta or delta)
            return delta, bool(delta)

        if stream_reasoning:
            return {'reasoning' : reasoning, 'text' : full}, changed
        return full, changed and bool(full)

    return step

def cut_at_markers(text, markers):
    """
        `text` up to the first of the `markers` ; without any, a **partial** marker at its end
        (e.g. a trailing "``" of a "```python" to come) is held back
    """
    cut = len(text)
    for marker in markers:
        index = text.find(marker)
        if index != -1: cut = min(cut, index)
    if cut < len(text): return text[: cut]

    for marker in markers:
        for size in range(min(len(marker) - 1, len(text)), 0, -1):
            if text.endswith(marker[: size]):
                cut = min(cut, len(text) - size)
                break
    return text[: cut]

def join_text(prefix, text):
    """ The answer text of the previous passes followed by the one of a pass (as `Message.text` joins its items) """
    if not prefix: return text
    if not text: return prefix
    return prefix + '\n' + text
