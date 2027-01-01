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

"""
    `RepetitionGuard` : a **DRY** penalty (« Don't Repeat Yourself ») restricted to the **earlier answers** the prompt
    shows. A chat model tends to copy one of its previous answers, whole paragraphs at a time, from the start of a
    paragraph : the guard makes the model leave such a copy while it is still short, without touching the rest of the
    prompt (the message of the user, the memory blocks, the documents stay quotable).

    The sources are token ids (each earlier answer, and the opening of each of its paragraphs). Two penalties, each off
    with a multiplier of `0`, subtracted from the logits of the candidate tokens :
        - run       : a candidate extending a run of `L >= allowed` tokens found in a source gets
                      `multiplier * base ** (L - allowed)` (a run may cross paragraphs, never two answers)
        - openings  : within the first `opening_tokens` tokens of a paragraph (the start of the answer, or after a
                      token holding a blank line : `breaks`), a candidate continuing the opening of a paragraph of a
                      source for `m >= opening_allowed` tokens (itself included) gets
                      `opening_multiplier * opening_base ** (m - opening_allowed)`
    A penalty is capped by `cap`. The `protected` ids (the end of the message, the special tokens) are never penalized.

    **Word starts** (`word_boundaries`, given the `words` flags of `guard_tokens`) : a candidate is penalized only where
    it starts a word, i.e. its first character is a letter and it follows a space (its own, or the end of the previous
    token, the start of a paragraph included). Inside a word, the copied token holds nearly all the mass and its
    alternatives are fragments : the penalty would break the word (and the answer, ended right after). The run goes on
    counting, the penalty falls on the start of the next word. A string without space (a URL, a code) and the digits (a
    number, a phone number) are never penalized once started : copied, they stay exact. Whether a candidate starts a
    word is read in its source (after the token it follows there) : the same under a stale history.

    `eos_neutral` : the penalties never change the probability of ending the message. The mass taken from the penalized
    tokens would otherwise flow to the end of the message as well (never penalized), which then wins over a
    continuation that only left a copy : the answer would stop in the middle of a sentence. At a penalized step, the
    logits of the `ends` are shifted by the change of the mass of the other tokens, at the `temperature` of the request
    (`T * log(after / before)`) : their probability stays the one they had without penalty. At `temperature <= 0`
    (greedy), by the change of the best other logit : their rank stays the same.

    **A stale history** : a runtime overlapping the scheduling of a step with the previous one (the TensorRT-LLM
    overlap scheduler) calls the processor before the token sampled at the previous step reaches `token_ids`. The
    tokens unseen at a call are those the earlier calls sampled (one per call) beyond the history, at most `stale` (`0`
    on a runtime without overlap) ; the penalties assume they continued the match — a run ending at `source[j]`
    penalizes `source[j + 1 + unseen]` as a run of `L + unseen`, an opening matched for `p` tokens penalizes
    `opening[p + unseen]` — the only case where the next token extends a repetition (a broken match leaves the runs
    shorter than `allowed`). When an unseen token left the match, that penalty still applies for one step : it falls on
    the token that would resume the copy after a one-token change.

    The state follows the tokens of the request (`token_ids[0]` : the prompt, then the generated tokens) : the first call
    sees the prompt only (the start of the answer is the start of a paragraph), each next call feeds the new tokens. A
    guard serves one request (one pass of a turn).

    **What it did** (`measure`) : the runtime may call a copy of the guard in another process, whose state never comes
    back. The penalties only depend on the tokens : `measure(tokens)` replays them on the generated ones, without any
    logits. It tells where the penalties fell and whether the answer left the copy, not whether the model would have
    copied without them.
"""

import re
import copy
import collections

import numpy as np

# a special token (`<|im_end|>`, `<tool_call>`, ...) : never penalized
_SPECIAL_RE = re.compile(r'<[^<>\s]+>')

# the flags of a token (`word_flags`) : a candidate starts a word when its first character is a letter, after a space
# (its own, or the end of the previous token)
LETTER, LEAD, TRAIL = 1, 2, 4

# the number of steps before the end of a pass whose penalties are its `tail` (`RepetitionGuard.measure`)
_TAIL_STEPS = 3

GuardTokens = collections.namedtuple('GuardTokens', ['breaks', 'protected', 'words'])

class RepetitionGuard:
    """
        Arguments :
            - sources   : the token ids of each earlier answer
            - openings  : the token ids of the paragraphs of the earlier answers (their first `opening_tokens` kept)
            - breaks    : the ids of the tokens ending a paragraph (their text holds a blank line)
            - protected : the ids never penalized (the special tokens, the `ends`)
            - words     : the `word_flags` of each id (`GuardTokens.words`, `None` : every token starts a word)
            - word_boundaries   : whether a candidate is penalized only where it starts a word (with `words`)
            - ends      : the ids ending the message (`eos_neutral`)
            - temperature   : the temperature of the request (`eos_neutral`)
            - the parameters of the penalties : see the module docstring
    """
    def __init__(self,
                 sources    = (),
                 *,

                 openings   = (),
                 breaks     = (),
                 protected  = (),
                 words      = None,
                 word_boundaries    = True,
                 ends       = (),
                 temperature    = 1.,

                 multiplier = 0.,
                 base       = 1.75,
                 allowed    = 4,

                 opening_multiplier = 0.,
                 opening_base       = 2.,
                 opening_allowed    = 2,
                 opening_tokens     = 24,

                 cap    = 30.,
                 stale  = 1,
                 eos_neutral    = False
                ):
        # the sources, concatenated with a separator never generated : a run never crosses two answers
        source = []
        for ids in sources:
            if not len(ids): continue
            if source: source.append(-1)
            source.extend(int(i) for i in ids)
        self.source     = np.asarray(source, dtype = 'int64')
        self.openings   = [tuple(int(i) for i in ids[: opening_tokens]) for ids in openings if len(ids)]
        self.breaks     = frozenset(int(i) for i in breaks)
        # whether each token of the sources starts a word (`None` : all), the flags of the vocabulary are not kept
        self._starts    = None
        self._opening_starts    = None
        if words is not None and word_boundaries:
            words = np.asarray(words)
            self._starts = _word_starts(self.source, words)
            self._opening_starts = [tuple(bool(b) for b in _word_starts(o, words)) for o in self.openings]
        self.ends       = tuple(sorted({int(i) for i in ends if i is not None and int(i) >= 0}))
        self.protected  = frozenset(int(i) for i in protected) | frozenset(self.ends)
        self.temperature    = temperature if temperature is not None else 1.

        self.multiplier = multiplier
        self.base       = base
        self.allowed    = allowed
        self.opening_multiplier = opening_multiplier
        self.opening_base       = opening_base
        self.opening_allowed    = opening_allowed
        self.opening_tokens     = opening_tokens
        self.cap    = cap
        self.stale  = stale
        self.eos_neutral    = eos_neutral

        self._seen  = None      # the number of tokens of the request already fed
        self._first = None      # the length of the prompt (the first call)
        self._calls = 0
        self._run   = np.zeros(len(self.source), dtype = 'int64')
        self._paragraph = []    # the tokens of the current paragraph

    @property
    def active(self):
        """ Whether the guard may penalize anything (a penalty enabled, something to repeat) """
        return bool((self.multiplier and len(self.source)) or (self.opening_multiplier and self.openings))

    def __repr__(self):
        return '<RepetitionGuard sources={} openings={} run={} openings={} words={}>'.format(
            len(self.source), len(self.openings), bool(self.multiplier), bool(self.opening_multiplier),
            self._starts is not None
        )

    def __call__(self, req_id, logits, token_ids, stream_ptr = None, client_id = None):
        row = token_ids[0]
        if self._seen is None:
            self._seen = self._first = len(row)
        else:
            for token in row[self._seen :]: self._feed(int(token))
            self._seen = len(row)

        unseen    = max(0, min(self.stale, self._calls - (len(row) - self._first)))
        self._calls += 1

        penalties = self.penalties(unseen)
        if penalties: self._apply(logits, penalties)

    def penalties(self, unseen = 0):
        """ `{token : penalty}` for the next token, `unseen` tokens after the history (the protected ones left out) """
        penalties, k = {}, unseen
        if self.multiplier and len(self.source) > 1 + k:
            # the runs of the visible history, extended by the unseen tokens (within the same answer)
            for j in np.nonzero(self._run[: len(self.source) - 1 - k] + k >= self.allowed)[0]:
                if k and not self._run[j]: continue
                if k and (self.source[j + 1 : j + 1 + k] < 0).any(): continue
                if self._starts is not None and not self._starts[j + 1 + k]: continue
                token = int(self.source[j + 1 + k])
                if token < 0 or token in self.protected: continue
                value = min(self.cap, self.multiplier * self.base ** (int(self._run[j]) + k - self.allowed))
                if value > penalties.get(token, 0.): penalties[token] = value

        p = len(self._paragraph)
        m = p + k + 1               # the length of the opening matched with the candidate
        if self.opening_multiplier and p + k < self.opening_tokens and m >= self.opening_allowed:
            prefix = tuple(self._paragraph)
            value  = min(self.cap, self.opening_multiplier * self.opening_base ** (m - self.opening_allowed))
            for o, opening in enumerate(self.openings):
                if len(opening) <= p + k or opening[: p] != prefix: continue
                if self._opening_starts is not None and not self._opening_starts[o][p + k]: continue
                token = opening[p + k]
                if token in self.protected: continue
                if value > penalties.get(token, 0.): penalties[token] = value
        return penalties

    def measure(self, tokens):
        """
            The penalties met by the generated `tokens` of a pass (the final `ends` left out), replayed on a fresh state
            (the one of the guard is unchanged), the history `stale` tokens late as in the runtime :
                - steps     : the number of tokens
                - penalized : those generated while a token was penalized
                - left      : among them, those that are not a penalized token (the answer left that copy)
                - max       : the highest penalty of a step
                - tail      : the same over the last `_TAIL_STEPS` steps
                - end       : the highest penalty once the last token is generated (the step where the message ended)
        """
        tokens = [int(token) for token in tokens]
        while tokens and tokens[-1] in self.ends: tokens.pop()

        guard = copy.copy(self)
        guard._run, guard._paragraph = np.zeros(len(self.source), dtype = 'int64'), []

        values, left = [], 0
        for i in range(len(tokens) + 1):
            unseen = min(self.stale, i)
            if i > unseen: guard._feed(tokens[i - unseen - 1])
            penalties = guard.penalties(unseen)
            values.append(max(penalties.values(), default = 0.))
            if penalties and i < len(tokens) and tokens[i] not in penalties: left += 1

        end = values.pop()
        return {
            'steps'     : len(tokens),
            'penalized' : sum(1 for value in values if value > 0),
            'left'      : left,
            'max'       : round(float(max(values, default = 0.)), 2),
            'tail'      : round(float(max(values[- _TAIL_STEPS :], default = 0.)), 2),
            'end'       : round(float(end), 2)
        }

    def _apply(self, logits, penalties):
        """ Subtracts `penalties` from `logits` (in place), the `ends` kept at their probability (`eos_neutral`) """
        import torch

        ids    = torch.tensor(list(penalties.keys()), dtype = torch.long, device = logits.device)
        values = torch.tensor(list(penalties.values()), dtype = logits.dtype, device = logits.device)
        if not (self.eos_neutral and self.ends):
            logits[..., ids] -= values
            return

        ends   = torch.tensor(self.ends, dtype = torch.long, device = logits.device)
        others = torch.ones(logits.shape[-1], dtype = torch.bool, device = logits.device)
        others[ends] = False
        if self.temperature > 0:
            mass = lambda: self.temperature * torch.logsumexp(logits[..., others].float() / self.temperature, dim = -1)
        else:
            mass = lambda: logits[..., others].float().max(dim = -1).values

        before = mass()
        logits[..., ids] -= values
        logits[..., ends] += (mass() - before).unsqueeze(-1).to(logits.dtype)

    def _feed(self, token):
        """ A generated token : the runs ending on it, the current paragraph """
        if len(self.source):
            match = self.source == token
            run   = np.zeros_like(self._run)
            run[0]  = 1 if match[0] else 0
            run[1 :] = np.where(match[1 :], self._run[: -1] + 1, 0)
            self._run = run
        if token in self.breaks: self._paragraph = []
        else: self._paragraph.append(token)

    @classmethod
    def from_texts(cls, texts, *, encode, paragraphs, ** kwargs):
        """
            The guard of the earlier answers `texts` : `encode(text)` gives the token ids of a text, `paragraphs(text)`
            its paragraphs (their openings) ; `kwargs` : the other arguments of the guard
        """
        texts = [text for text in texts if text]
        return cls(
            [encode(text) for text in texts],
            openings = [encode(paragraph.strip()) for text in texts for paragraph in paragraphs(text) if paragraph.strip()],
            ** kwargs
        )

def _word_starts(ids, words):
    """ Whether each token of `ids` starts a word (a letter after a space), given the previous one : the first one and
        the one after a separator (`-1`) follow a space """
    ids   = np.asarray(ids, dtype = 'int64')
    if not len(ids): return np.zeros(0, dtype = bool)
    flags = np.zeros(len(ids), dtype = 'uint8')
    known = (ids >= 0) & (ids < len(words))
    flags[known] = words[ids[known]]
    after_space = np.concatenate([[True], ((flags[: -1] & TRAIL) > 0) | (ids[: -1] < 0)])
    return ((flags & LETTER) > 0) & (((flags & LEAD) > 0) | after_space)

def word_flags(text):
    """ The flags of a token of text `text` : `LETTER` (its first character after the spaces is a letter), `LEAD` (it
        starts with a space), `TRAIL` (it ends with a space) """
    flags = 0
    head  = text.lstrip()
    if head and head[0].isalpha(): flags |= LETTER
    if text[: 1].isspace(): flags |= LEAD
    if text[-1 :].isspace(): flags |= TRAIL
    return flags

def guard_tokens(tokenizer):
    """
        The `GuardTokens` of `tokenizer` :
            - breaks    : the ids whose text holds a blank line (the end of a paragraph)
            - protected : the special ids (a single `<...>` token : the end of the message, the tool calls, the
                          reasoning delimiters)
            - words     : the `word_flags` of each id (`np.uint8`, indexed by id : the start of a word)
    """
    breaks, protected = set(), set()
    words = np.zeros(tokenizer.vocab_size, dtype = 'uint8')
    for i in range(tokenizer.vocab_size):
        try:
            text = tokenizer.decode_ids(i)
        except Exception:
            continue
        if not text: continue
        if '\n\n' in text: breaks.add(i)
        if _SPECIAL_RE.fullmatch(text): protected.add(i)
        words[i] = word_flags(text)
    return GuardTokens(frozenset(breaks), frozenset(protected), words)
