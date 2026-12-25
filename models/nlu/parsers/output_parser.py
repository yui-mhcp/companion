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

import logging
import numpy as np

from ..conversations.message import REASONING, content_text, content_reasoning

logger = logging.getLogger(__name__)

TEXT    = 'text'

class OutputParser:
    """
        Splits a generated sequence into the `content` items of the assistant message (see
        `Message`) : the **reasoning** block(s) and the visible answer.

        The split is performed on the **token ids** rather than on the decoded text : the
        delimiters of the supported models are single tokens (`<think>` / `</think>` for
        Qwen3.x), so the result is independent of how the decoding handles them, and each part
        is decoded on its own.

        The generation may start **inside** a reasoning block : the Qwen3.x chat templates open
        it in the generation prompt (`<|im_start|>assistant\\n<think>\\n`). The initial state is
        therefore derived from the prompt itself (`starts_in_reasoning`) rather than from the
        `reasoning` flag of the request, which keeps the parser correct whatever the template
        does (a forced start, a disabled block `<think>\\n\\n</think>`, a model opening its own
        block, ...).

        A parser without delimiters (`reasoning_tokens = None`, the default of `BaseLLM`) is
        **inactive** : the whole output is the answer.

        Extension point : the parsing is a state machine over single-token delimiters (`split`),
        each block producing items of its own `type` : another block (e.g. `<tool_call>` /
        `</tool_call>`) is one more `(start, end, type)` delimiter pair.
    """
    def __init__(self, tokenizer, *, reasoning_tokens = None):
        self.tokenizer  = tokenizer
        self.reasoning_tokens   = reasoning_tokens

        self.reasoning_start_id = self.reasoning_end_id = None
        if reasoning_tokens:
            start, end = reasoning_tokens
            self.reasoning_start_id = token_id(tokenizer, start)
            self.reasoning_end_id   = token_id(tokenizer, end)

    @property
    def is_active(self):
        return self.reasoning_start_id is not None

    @property
    def reasoning_token_ids(self):
        """ `(start_id, end_id)` of the reasoning block (`None` if inactive) """
        if not self.is_active: return None
        return (self.reasoning_start_id, self.reasoning_end_id)

    def starts_in_reasoning(self, prompt_ids):
        """ Whether the prompt leaves a reasoning block **open** (last start after last end) """
        if not self.is_active or prompt_ids is None: return False

        ids   = np.asarray(prompt_ids).reshape(-1)
        start = np.flatnonzero(ids == self.reasoning_start_id)
        if len(start) == 0: return False
        end   = np.flatnonzero(ids == self.reasoning_end_id)
        return len(end) == 0 or start[-1] > end[-1]

    def split(self, ids, *, in_reasoning = False):
        """
            Splits `ids` into consecutive `[type, ids]` segments (the delimiters are dropped).
            Return :
                - segments  : `list` of `[type, list_of_ids]`, in generation order
                - open      : whether the sequence ends inside a reasoning block (truncated)
        """
        segments = []
        current  = [REASONING if in_reasoning else TEXT, []]
        for token in ids:
            token = int(token)
            if not in_reasoning and token == self.reasoning_start_id:
                in_reasoning = True
            elif in_reasoning and token == self.reasoning_end_id:
                in_reasoning = False
            else:
                current[1].append(token)
                continue

            if current[1]: segments.append(current)
            current = [REASONING if in_reasoning else TEXT, []]

        if current[1]: segments.append(current)
        return segments, in_reasoning

    def parse(self, ids, *, prompt_ids = None, in_reasoning = None):
        """
            Parses the generated `ids` (a flat sequence) into a `ParsedOutput`. The initial
            state is `in_reasoning` if given, else derived from `prompt_ids`
        """
        ids = flatten_ids(ids)
        if not self.is_active:
            text = self.tokenizer.decode(ids)
            return ParsedOutput([{'type' : TEXT, 'text' : text}] if text else [])

        if in_reasoning is None: in_reasoning = self.starts_in_reasoning(prompt_ids)
        segments, truncated = self.split(ids, in_reasoning = in_reasoning)

        items, n_reasoning, after_reasoning = [], 0, False
        for kind, seg_ids in segments:
            text = self.tokenizer.decode(seg_ids)
            if kind == REASONING:
                n_reasoning += len(seg_ids)
                after_reasoning = True
                text = text.strip()
            elif after_reasoning:
                # the templates separate the block from the answer (`</think>\n\n`)
                text = text.lstrip()

            if text: items.append({'type' : kind, 'text' : text})

        return ParsedOutput(
            items,
            n_reasoning_tokens  = n_reasoning if (in_reasoning or n_reasoning) else None,
            truncated   = truncated
        )

    def stream(self, *, prompt_ids = None, in_reasoning = None):
        """ Incremental counterpart of `parse`, for the streaming relay (see `StreamParser`) """
        if in_reasoning is None: in_reasoning = self.starts_in_reasoning(prompt_ids)
        return StreamParser(self, in_reasoning = in_reasoning)

class ParsedOutput:
    """
        Result of `OutputParser.parse` :
            - items : the `content` items (`{'type' : 'reasoning' | 'text', 'text' : ...}`)
            - n_reasoning_tokens    : number of reasoning tokens (`None` if no reasoning block)
            - truncated : whether the generation stopped inside a reasoning block
    """
    def __init__(self, items, *, n_reasoning_tokens = None, truncated = False):
        self.items  = items
        self.n_reasoning_tokens = n_reasoning_tokens
        self.truncated  = truncated

    @property
    def text(self):
        return content_text(self.items)

    @property
    def reasoning(self):
        return content_reasoning(self.items)

    def __repr__(self):
        return 'ParsedOutput(items = {}, n_reasoning_tokens = {}, truncated = {})'.format(
            self.items, self.n_reasoning_tokens, self.truncated
        )

class StreamParser:
    """
        Incremental `OutputParser.parse` over the **cumulated** ids yielded by the runtime
        streams : only the new ids are split, and each segment is decoded through its own
        `Tokenizer.decode_stream` state (a multi-byte character never straddles two segments,
        a delimiter being a whole token).

        `update(ids)` returns `(reasoning, text, reasoning_delta, text_delta)` : the cumulated
        reasoning / answer texts (with the same stripping as `parse`) and what this step added
        to each. The state is **per request**, like the `decode_stream` one.

        Falls back to a full re-parse when `ids` does not extend the previous ones (beam search
        may reorder the beams, see `Tokenizer.decode_stream`).
    """
    def __init__(self, parser, *, in_reasoning = False):
        self.parser = parser
        self.initial_state  = in_reasoning
        self._reset()

    def _reset(self):
        self._ids   = []
        self._in_reasoning  = self.initial_state
        self._segments  = []
        self._reasoning = ''
        self._text  = ''

    def update(self, ids):
        ids = flatten_ids(ids)
        if len(ids) < len(self._ids) or ids[: len(self._ids)] != self._ids:
            self._reset()

        parser  = self.parser
        # skipped like `Tokenizer.decode` (used by `parse`) does : the padding token, which is
        # also the end token of the chat models (`<|im_end|>` for Qwen3.x)
        blank   = getattr(parser.tokenizer, 'blank_token_idx', None)
        # a new segment is opened by the first *content* token after a delimiter
        closed  = not self._segments or self._segments[-1].closed
        for token in ids[len(self._ids) :]:
            if token == blank: continue

            if (token == parser.reasoning_start_id and not self._in_reasoning) or (
                    token == parser.reasoning_end_id and self._in_reasoning):
                self._in_reasoning = not self._in_reasoning
                if self._segments: self._segments[-1].closed = True
                closed = True
                continue

            if closed:
                self._segments.append(_Segment(REASONING if self._in_reasoning else TEXT))
                closed = False
            self._segments[-1].ids.append(token)
        self._ids = ids

        for segment in self._segments:
            segment.decode(parser.tokenizer)

        # exactly the items of `parse`, joined like `content_text` / `content_reasoning`
        reasoning, text, after_reasoning = [], [], False
        for segment in self._segments:
            if segment.kind == REASONING:
                after_reasoning = True
                part = segment.text.strip()
                if part: reasoning.append(part)
            else:
                part = segment.text.lstrip() if after_reasoning else segment.text
                if part: text.append(part)

        reasoning, text = '\n\n'.join(reasoning), '\n'.join(text)
        # the stripping only affects the head / tail of a part : when the new cumulated text
        # does not extend the previous one (a stripped trailing whitespace became content),
        # the delta is the part that differs (see `text_delta`)
        reasoning_delta = text_delta(self._reasoning, reasoning)
        answer_delta    = text_delta(self._text, text)

        self._reasoning, self._text = reasoning, text
        return reasoning, text, reasoning_delta, answer_delta

    @property
    def in_reasoning(self):
        return self._in_reasoning

class _Segment:
    """ A delimited part of the stream, decoded incrementally (its own `decode_stream` state) """
    __slots__ = ('kind', 'ids', 'text', 'closed', '_state', '_n_decoded')

    def __init__(self, kind):
        self.kind   = kind
        self.ids    = []
        self.text   = ''
        self.closed = False

        self._state = None
        self._n_decoded = 0

    def decode(self, tokenizer):
        if len(self.ids) == self._n_decoded: return
        self.text, _, self._state = tokenizer.decode_stream(self.ids, self._state, skip_padding = True)
        self._n_decoded = len(self.ids)

def text_delta(previous, current):
    if current.startswith(previous): return current[len(previous) :]
    # the (stripped) previous tail was whitespace : the common prefix is the previous text
    # minus it, the delta starts right after it
    common = previous.rstrip()
    return current[len(common) :] if current.startswith(common) else current

def token_id(tokenizer, token):
    """ The id of the **single-token** `token` (raises otherwise) """
    idx = tokenizer[token]
    if isinstance(idx, (list, tuple)): idx = idx[0] if len(idx) == 1 else None
    if idx is None or int(idx) < 0:
        raise ValueError('`{}` must be a single token of the tokenizer'.format(token))
    return int(idx)

def flatten_ids(ids):
    """ The first sequence of a runtime output (`[batch][beam][ids]`, `[batch][ids]`, `[ids]`) """
    if hasattr(ids, 'shape'):
        ids = np.asarray(ids)
        while ids.ndim > 1: ids = ids[0]
        return [int(t) for t in ids]

    # numpy scalars have a `shape` too (`()`) : only an array with dimensions is a sequence
    while isinstance(ids, (list, tuple)) and ids and (
            isinstance(ids[0], (list, tuple)) or getattr(ids[0], 'ndim', 0) > 0):
        ids = ids[0]
    if getattr(ids, 'ndim', 0) > 0: return flatten_ids(ids)
    return [int(t) for t in ids]
