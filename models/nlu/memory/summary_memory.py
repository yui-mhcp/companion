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
    `SummaryMemory` : the compressed history of a session — "what have we said since the
    beginning of this session ?".

    It **owns the history** of the prompt : it provides the `messages` selector (the raw window,
    append-only between two folds) and the `summaries` selector (the summaries of the folded
    part, rendered as a section of the system prompt, see `summaries_format`). A `messages_selector`
    of the caller is ignored (with a warning). Session-scoped : a new session starts without
    summaries of its own.

    **Coverage invariant** : every message of the session is either in the raw window or covered
    by a summary — never a gap, whatever the summaries that failed or are still pending.

    Fold (on overflow, with hysteresis) : at `turn_end`, when the raw window holds more than
    `max_messages + slack` turns (or more than `max_window_length` tokens), its oldest turns are
    summarized, by a background job (`Summarizer`), then the summaries replace them. The cut :
        - preferably the **most recent recorded segment boundary** (`segment_close`, emitted by
          the `segments` / `session_memory` memory) leaving between `max_messages - slack` and
          `max_messages` raw turns ;
        - otherwise a fixed cut leaving `max_messages` raw turns.
    The prompt thus only changes at a fold (one cache invalidation every ~`slack` turns, not one
    per turn). A summary covers at most `max_block` turns : a larger fold is split into several
    chained summaries, preferably on the recorded boundaries. While a fold is pending its turns
    stay raw ; a failed fold (see `Summarizer`) leaves them raw, and is retried at the next turn.
    `max_messages = None` : no fold during the session (the whole session stays raw), only the
    final one.

    Final fold : at `session_close`, the remaining raw window is summarized (`cut = 'session'`) :
    a closed session is entirely covered by summaries (the units of the episodic memory). The
    close is sequential (see `MemoryManager`) : the job is awaited before the next session opens.

    Resumed session (`Session.continues`, persisted conversation only) : at `session_open`, the
    summaries of the original session (the storage of this same memory in that session) are
    **copied** into this memory's own log, their message ids translated to the copies
    (`copied_from`) — the session stays self-contained, nothing is summarized again. The copies
    that no summary covers stay raw.

    Previous session (`previous_summaries`, persisted conversation only) : a new session (not a
    resumed one) also **shows** the last `previous_summaries` summaries of the most recent previous
    session holding some — the end of the last conversation, where a greeting alone gives nothing
    to retrieve. Display only : read from that session's storage of this memory, neither copied nor
    covering anything (`carried`, out of `summaries()` / `ids()`), never the context of a fold. They
    share the `max_summaries` window with the summaries of the session (the oldest first) : they
    leave it as the session folds, the prompt still only changing at a fold. They keep their `id`,
    so that the `episodic` memory never retrieves them again (`dedup`).

    Other conversations (`elsewhere`, persisted conversation only) : a new session (not a resumed one) also **shows**
    what happened since its conversation's previous session in the other conversations it may read (the rule of
    `conversations.audience` : every person of its audience may read them) — the last `per_conversation` summaries of
    the last session of each, ended since the previous session of this conversation (within `max_age` days) and before
    this session started (a list rebuilt during the session shows the same ones), the `max_conversations` most recent
    ones. Display only, like the summaries of the previous session : read from the storage of this memory in those
    sessions, each with its source (its kind, its handle, its description, the names of the speakers of the session not
    in the audience of this conversation, at most `max_names`). They join the summaries shown at the
    opening on extra slots, between those of the previous session and those of the session, and leave the prompt when
    the first summary of the previous session leaves the `max_summaries` window (without such a summary : when the
    window is full of the summaries of the session) — the window is then the usual one.

    The conversation of an inner conversation (`parent_summaries`, persisted inner conversation only) : the session of
    an inner conversation (an `InnerConversation`) also **shows** the last `parent_summaries` summaries of the session
    of its parent it was opened from (`Session.metadata.parent_session`), ended before it started — what happened in
    that conversation before the copies of its last messages. Display only, like the summaries of the other
    conversations : on extra slots (after them), leaving the prompt under the same rule. Never in a resumed session.

    Heard messages (`Message.heard`) : in the raw window like any message, they join the exchange of the next turn
    (`group_turns`) — the window counts the exchanges, a fold never separates an answer from the heard messages before
    it. A heard message may overflow the window too (`message_heard`) ; heard messages still waiting for a turn and
    longer than `max_window_length` on their own are folded message by message.

    Events : consumes `session_open`, `turn_end`, `message_heard`, `segment_close` and `session_close` ; emits one
    `summary` per produced summary (its record ; never for a copied one).

    Storage (`{session_dir}/memory/summaries/`) :
        summaries/data.jsonl    the summaries, in order : `id` (`summary:{first covered message}`),
                                `messages` (the covered ids), `text`, `t_start` / `t_end`, `cut`
                                (`segment` | `fixed` | `session` | `copied`), `truncated`,
                                `session`, `model`, `prompt_version`, `copied_from`
        cuts/data.jsonl         the recorded segment boundaries (`after` = the last user message
                                before the cut) : without them, a restart would change the next folds
    `load` only reads them and the session messages (no LLM) : a replay produces no new summary.
"""

import os
import logging

from functools import partial

from .base_memory import Memory
from ..conversations.audience import audience_of, closed_sessions, readable_sources, speaker_names
from .utils import (
    Summarizer, TokenCounter, SEGMENT, get_memory_log, get_memory_path, group_turns, last_user_metadata, turn_agent,
    waits_for_turn
)

logger = logging.getLogger(__name__)

# `cut` of a summary record : what ends its block
CUT_SEGMENT = 'segment'
CUT_FIXED   = 'fixed'
CUT_SESSION = 'session'
CUT_COPIED  = 'copied'

_SUMMARIES  = 'summaries'
_CUTS       = 'cuts'

# the defaults of `elsewhere` (the summaries of the other conversations shown at the opening of a session)
ELSEWHERE   = {'per_conversation' : 2, 'max_conversations' : 2, 'max_age' : 14, 'max_names' : 5}

_DAY        = 86400.

class SummaryMemory(Memory):
    """
        Arguments :
            - max_messages  : number of raw turns (user messages) kept after a fold (`None` = no
              fold during the session)
            - slack     : hysteresis : a fold happens when the window exceeds
              `max_messages + slack` turns (`0 <= slack < max_messages`)
            - max_summaries : number of summaries rendered in the prompt (the most recent ones,
              `None` = all) ; the older ones stay in the log (retrievable by the episodic memory)
            - max_block : maximum number of turns covered by one summary
            - previous_summaries    : number of summaries of the previous session shown at the
              opening of a new one (`0` = none)
            - elsewhere : the summaries of the other conversations shown at the opening of a new session (see the
              module docstring) : a `dict` overriding `ELSEWHERE` (`per_conversation`, `max_conversations`, `max_age`
              in days — `None` : no limit —, `max_names`), `True` : the defaults, `None` / `False` : none
            - parent_summaries  : in an inner conversation, the number of summaries of the session of its parent it was
              opened from shown by its sessions (`0` = none, see the module docstring)
            - max_window_length : token budget of the raw window (`None` = unbounded : the turns
              are never measured), measured as the window is rendered in the prompt (its tool items
              when the turns preserve them, its images : `BaseLLM.count_message`), else with the
              model's tokenizer (estimated without model, see `TokenCounter`)
            - summarizer    : the `Summarizer` kwargs, or `False` to never summarize (the
              window then grows unbounded : for tests / ablations)
            - kwargs    : see `Memory` (`directory`)
    """
    name    = 'summaries'

    def __init__(self,
                 conv,
                 session,
                 *,
                 max_messages   = 6,
                 slack  = 3,
                 max_summaries  = 4,
                 max_block  = 8,
                 previous_summaries = 0,
                 elsewhere  = None,
                 parent_summaries   = 0,
                 max_window_length  = None,
                 summarizer = None,
                 ** kwargs
                ):
        super().__init__(conv, session, ** kwargs)
        if max_messages is not None and max_messages < 1:
            raise ValueError('`max_messages` must be >= 1 (or `None`), got {}'.format(max_messages))
        if slack < 0 or (max_messages is not None and slack >= max_messages):
            raise ValueError('`slack` must be in [0, max_messages), got {}'.format(slack))
        if max_block < 1:
            raise ValueError('`max_block` must be >= 1, got {}'.format(max_block))
        if max_summaries is not None and max_summaries < 0:
            raise ValueError('`max_summaries` must be >= 0 (or `None`), got {}'.format(max_summaries))
        if previous_summaries < 0:
            raise ValueError('`previous_summaries` must be >= 0, got {}'.format(previous_summaries))
        if parent_summaries < 0:
            raise ValueError('`parent_summaries` must be >= 0, got {}'.format(parent_summaries))

        self.max_messages   = max_messages
        self.slack          = slack
        self.max_summaries  = max_summaries
        self.max_block      = max_block
        self.previous_summaries = previous_summaries
        self.elsewhere  = _elsewhere_options(elsewhere)
        self.parent_summaries   = parent_summaries
        self.max_window_length  = max_window_length
        self.summarizer     = None if summarizer is False else Summarizer(** (summarizer or {}))

        self.summary_log    = self.open_log(_SUMMARIES)
        self.cut_log        = self.open_log(_CUTS)

        self._summaries = []        # the records, in order
        self._carried   = []        # the shown summaries of the previous session (display only)
        self._elsewhere = []        # the shown summaries of the other conversations (display only)
        self._parent    = []        # the shown summaries of the parent of an inner conversation (display only)
        self._covered   = set()     # ids of the messages covered by a summary
        self._cuts      = []        # `Boundary.after` of the recorded segment boundaries
        self._pending   = set()     # ids of the messages being summarized
        self._lang      = None      # the language of the last turn (prompt of the summaries)
        self._agent     = None      # the name of the agent given to the last turn (idem)
        self._counter   = None      # the `TokenCounter` of `max_window_length` (created on first use)
        self._preserve_tool_calls   = False # whether the last turn rendered the tool items of the history
        self._warned    = False

    @property
    def anchor(self):
        """ Id of the first message of the raw window (`None` when empty) """
        window = self.window()
        return str(window[0].id) if window else None

    @property
    def pending(self):
        return bool(self._pending)

    def __repr__(self):
        return '<SummaryMemory summaries={} raw={} pending={}>'.format(
            len(self._summaries), len(self.window()), len(self._pending)
        )

    def summaries(self):
        """ The summary records, oldest first (copies) """
        return [dict(record) for record in self._summaries]

    def ids(self):
        return [record['id'] for record in self._summaries]

    def window(self):
        """ The raw window : the messages of the session not covered by a summary, in order """
        return [msg for msg in self.session.messages if str(msg.id) not in self._covered]

    def carried(self):
        """ The summaries of the previous session shown by this one, oldest first (copies,
            flagged `carried`) """
        return [dict(record, carried = True) for record in self._carried]

    def elsewhere_summaries(self):
        """ The summaries of the other conversations read at the opening of this session, oldest first (copies,
            flagged `elsewhere`, with their `source`) """
        return [dict(record, elsewhere = True, source = dict(record['source'])) for record in self._elsewhere]

    def parent_items(self):
        """ The summaries of the parent of an inner conversation read at the opening of its session, oldest first
            (copies, flagged `parent`) """
        return [dict(record, parent = True) for record in self._parent]

    def shown(self):
        """ The summaries rendered in the prompt : the `max_summaries` most recent, those of the
            previous session first (copies) — and, while the first of them is in this window (without them : while
            the window is not full of the summaries of the session), the summaries of the other conversations, then
            those of the parent of an inner conversation, right after them """
        carried = self.carried()
        items   = carried + [dict(record) for record in self._summaries]
        if self.max_summaries is not None:
            items = items[max(0, len(items) - self.max_summaries) :] if self.max_summaries else []

        extra = self.elsewhere_summaries() + self.parent_items()
        if not extra or self.max_summaries == 0: return items
        if carried:
            if not items or not items[0].get('carried', False) or items[0]['id'] != carried[0]['id']: return items
        elif self.max_summaries is not None and len(self._summaries) >= self.max_summaries:
            return items
        n_carried = sum(1 for item in items if item.get('carried', False))
        return items[: n_carried] + extra + items[n_carried :]

    ##############################
    #           Events           #
    ##############################

    def on_session_open(self, session):
        super().on_session_open(session)
        if session.continues: self._copy_summaries(session.continues)
        self._carried   = self._previous_summaries()
        self._elsewhere = self._elsewhere_summaries()
        self._parent    = self._parent_summaries()

    def on_turn_end(self, turn):
        super().on_turn_end(turn)
        lang = turn.kwargs.get('lang', None)
        if lang: self._lang = lang
        self._agent = turn_agent(turn)
        preserve = bool(turn.kwargs.get('preserve_tool_calls', False))
        if preserve != self._preserve_tool_calls:
            # the window is measured as the turns render it : a counter per rendering
            self._preserve_tool_calls, self._counter = preserve, None
        self._maybe_fold()

    def on_message_heard(self, message):
        """ A heard message grows the raw window : it may overflow it (the fold goes on between the turns) """
        super().on_message_heard(message)
        self._maybe_fold()

    def on_segment_close(self, boundary):
        """ Records a segment boundary of the session (a preferred cut of the next folds) """
        if boundary.kind != SEGMENT or str(boundary.after) in self._cuts: return

        self.cut_log.append([{
            'id'    : boundary.record_id,
            'after' : str(boundary.after),
            'segment'   : boundary.segment,
            'time'  : boundary.time
        }])
        self._cuts.append(str(boundary.after))

    def on_session_close(self, session):
        """ Final fold : the remaining raw window is summarized (the close waits for it) """
        super().on_session_close(session)
        if self.summarizer is None: return

        turns = group_turns(self._foldable())
        if turns: self._submit(self._blocks(turns, self._cut_positions(turns), final = True))

    ##############################
    #            Fold            #
    ##############################

    def _foldable(self):
        """ The raw window minus the messages being summarized """
        return [msg for msg in self.window() if str(msg.id) not in self._pending]

    def _maybe_fold(self):
        """ Submits a fold when the raw window overflows (one pending fold at a time) """
        if self.summarizer is None or self.max_messages is None or self._pending: return

        turns   = group_turns(self.window())
        lengths = self._turn_lengths(turns)
        if lengths and lengths[-1] > self.max_window_length and len(turns[-1]) > 1 and waits_for_turn(turns[-1]):
            # heard messages longer than the window on their own, still waiting for a turn : folded message by message
            turns   = turns[:-1] + [[msg] for msg in turns[-1]]
            lengths = self._turn_lengths(turns)
        over    = len(turns) > self.max_messages + self.slack
        if not over and lengths is not None and len(turns) > 1:
            over = sum(lengths) > self.max_window_length
        if not over: return

        cuts = self._cut_positions(turns)
        k    = self._fold_size(len(turns), cuts, lengths)
        if k > 0: self._submit(self._blocks(turns[:k], cuts))

    def _fold_size(self, n, cuts, lengths = None):
        """ Number of (oldest) turns to fold among `n` : the most recent recorded cut in the
            allowed range, else a fixed cut, then the token budget (`lengths` : the tokens of each
            turn, `None` without budget) — at least one turn stays raw """
        lo = max(1, n - self.max_messages)
        hi = n - (self.max_messages - self.slack)

        candidates = [k for k in cuts if lo <= k <= hi]
        k = max(candidates) if candidates else lo
        if lengths is not None:
            remaining = sum(lengths[k :])
            while k < n - 1 and remaining > self.max_window_length:
                remaining -= lengths[k]
                k += 1
        return k

    def _turn_lengths(self, turns):
        """ The number of tokens of each turn (`None` without `max_window_length` : never measured) """
        if self.max_window_length is None: return None

        if self._counter is None:
            measure = getattr(self.model, 'count_message', None)
            if measure is not None: measure = partial(measure, preserve_tool_calls = self._preserve_tool_calls)
            self._counter = TokenCounter(getattr(self.model, 'tokenizer', None), measure = measure)
        return [sum(self._counter.count(msg) for msg in turn) for turn in turns]

    def _cut_positions(self, turns):
        """ The recorded cuts, as numbers of turns of `turns` before them """
        # a cut is recorded after the message of a turn : the heard messages before it are in its exchange
        index = {str(msg.id) : i for i, turn in enumerate(turns) for msg in turn if msg.role == 'user'}
        return sorted(index[after] + 1 for after in self._cuts if after in index)

    def _blocks(self, turns, cuts, *, final = False):
        """ `turns` split into blocks of at most `max_block` turns, preferably on the `cuts` :
            `[(messages, cut kind), ...]` """
        cuts = set(cuts)

        blocks, start, n = [], 0, len(turns)
        while start < n:
            end = min(start + self.max_block, n)
            if end < n:
                inner = [c for c in cuts if start < c <= end]
                if inner: end = max(inner)

            if end == n and final:  kind = CUT_SESSION
            elif end in cuts:       kind = CUT_SEGMENT
            else:                   kind = CUT_FIXED

            blocks.append(([msg for turn in turns[start : end] for msg in turn], kind))
            start = end
        return blocks

    def _submit(self, blocks):
        """ Submits the chained summaries of `blocks` (their messages stay raw until applied) """
        self._pending.update(str(msg.id) for messages, _ in blocks for msg in messages)

        previous = self._summaries[-1]['text'] if self._summaries else None
        job = self.summarizer.job(
            [messages for messages, _ in blocks], model = self.model, previous = previous, lang = self._lang,
            agent = self._agent
        )
        self.submit(job, partial(self._apply, blocks))

    def _apply(self, blocks, summaries):
        """ Records the summaries of a fold (the blocks without summary stay raw : `summaries` is
            `None` when the job failed) and emits them """
        for messages, _ in blocks:
            self._pending.difference_update(str(msg.id) for msg in messages)

        records = []
        for (messages, kind), summary in zip(blocks, summaries or []):
            record = self._make_record(messages, summary, kind)
            if self._add(record): records.append(record)

        if len(records) < len(blocks):
            logger.warning('[summaries] {} block(s) of session {} not summarized : kept raw'.format(
                len(blocks) - len(records), self.session.id
            ))
        for record in records: self.emit('summary', dict(record))

    def _make_record(self, messages, summary, kind):
        return {
            'id'        : 'summary:{}'.format(messages[0].id),
            'messages'  : [str(msg.id) for msg in messages],
            'text'      : summary.text,
            't_start'   : messages[0].time,
            't_end'     : messages[-1].time,
            'cut'       : kind,
            'truncated' : bool(summary.truncated),
            'session'   : str(self.session.id),
            'model'     : summary.model,
            'prompt_version'    : summary.prompt_version,
            'copied_from'   : None
        }

    def _add(self, record):
        """ Records a summary (idempotent : `False` if already recorded) """
        if record['id'] in self.summary_log: return False

        self.summary_log.append([record])
        self._summaries.append(dict(record))
        self._covered.update(str(i) for i in record['messages'])
        return True

    def _copy_summaries(self, original_id):
        """ Copies the summaries of the resumed session `original_id`, translated to the copies """
        # the storage of this same memory in the original session
        path     = get_memory_path(self.conv, self.name, original_id)
        original = self.conv.get_session(original_id) if path else None
        if original is None: return

        log = get_memory_log(os.path.join(path, _SUMMARIES))
        if not len(log): return

        # original message id -> id of its copy (a copy points to the root original)
        key_of = {str(msg.copied_from or msg.id) : str(msg.id) for msg in original.messages}
        to_copy = {}
        for msg in self.session.messages:
            if msg.copied_from is None: continue
            source = key_of.get(str(msg.copied_from), None)
            if source is not None: to_copy[source] = str(msg.id)

        for record in log:
            ids = [to_copy.get(str(i), None) for i in record.get('messages', [])]
            # the copies stay a prefix of the coverage : stop at the first incomplete summary
            if not ids or any(i is None for i in ids): break

            self._add({
                ** record,
                'id'        : 'summary:{}'.format(ids[0]),
                'messages'  : ids,
                'cut'       : CUT_COPIED,
                'session'   : str(self.session.id),
                'copied_from'   : record.get('copied_from', None) or record['id']
            })

    def _previous_summaries(self):
        """ The last `previous_summaries` summaries of the most recent session before this one
            holding some (none for a resumed session : its copies already carry its past) """
        if not self.previous_summaries or self.session.continues: return []

        session_ids = self.conv.session_ids
        current     = str(self.session.id)
        if current not in session_ids: return []

        for session_id in reversed(session_ids[: session_ids.index(current)]):
            path = get_memory_path(self.conv, self.name, session_id)
            if not path or not os.path.isdir(os.path.join(path, _SUMMARIES)): continue

            records = list(get_memory_log(os.path.join(path, _SUMMARIES)))
            if records: return records[-self.previous_summaries :]
        return []

    def _elsewhere_summaries(self):
        """ The summaries of the other conversations shown at the opening of this session (see the module docstring),
            oldest first : `[record + {source}]` (none for a resumed session, nor without `elsewhere`) """
        if self.elsewhere is None or self.session.continues or not self.conv.directory: return []

        options = self.elsewhere
        since   = self._previous_end()
        if options['max_age'] is not None and self.session.start is not None:
            oldest = self.session.start - options['max_age'] * _DAY
            since  = oldest if since is None else max(since, oldest)

        readers, found = audience_of(self.conv), []
        for source in readable_sources(self.conv):
            for info in closed_sessions(source, since = since, until = self.session.start):
                path    = get_memory_path(source, self.name, info['id'])
                records = list(get_memory_log(os.path.join(path, _SUMMARIES))) if path and os.path.isdir(path) else []
                if not records: continue
                names, more = speaker_names(source, [info['id']], exclude = readers or (), max_names = options['max_names'])
                found.append((info['end'], source, names, more, records[-options['per_conversation'] :]))
                break

        found = sorted(found, key = lambda item: -item[0])[: options['max_conversations']]
        items = []
        for _, source, names, more, records in found:
            label = {
                'conv' : str(source.id), 'kind' : source.kind, 'handle' : source.handle, 'description' : source.description,
                'names' : names, 'more' : more
            }
            items.extend(dict(record, source = label) for record in records)
        return sorted(items, key = lambda record: (record.get('t_end', None) or 0., record['id']))

    def _parent_summaries(self):
        """ The last `parent_summaries` summaries of the session of the parent an inner conversation was opened from,
            ended before its session started (none out of an inner conversation, for a resumed session, nor without
            `parent_summaries`) """
        if not self.parent_summaries or self.session.continues or not getattr(self.conv, 'is_inner', False): return []
        session_id = (self.session.metadata or {}).get('parent_session', None)
        if session_id is None or not self.conv.directory: return []

        from ..conversations import Conversation

        parent  = Conversation.load(self.conv.directory, self.conv.parent)
        path    = get_memory_path(parent, self.name, session_id) if parent is not None else None
        if not path or not os.path.isdir(os.path.join(path, _SUMMARIES)): return []
        start   = self.session.start
        records = [
            record for record in get_memory_log(os.path.join(path, _SUMMARIES))
            if start is None or (record.get('t_end', None) or 0.) <= start
        ]
        return records[- self.parent_summaries :]

    def _previous_end(self):
        """ The end of the most recent closed session of the conversation before this one (`None` : none) """
        for info in closed_sessions(self.conv):
            if info['id'] != str(self.session.id): return info['end']
        return None

    ##############################
    #          Read face         #
    ##############################

    def get_selectors(self, turn):
        """ The history : the raw window (`messages`, always provided — the default selector
            would truncate it) and the summaries (`summaries`, when there are some) """
        selectors = super().get_selectors(turn)
        if not self._warned and (getattr(turn, 'kwargs', None) or {}).get('messages_selector', None) is not None:
            logger.warning(
                'The `messages_selector` of the turn is ignored : the `summaries` memory provides '
                'the history of session {}'.format(self.session.id)
            )
            self._warned = True

        selectors['messages'] = {'name' : 'last_messages', 'items' : self.window(), 'max_messages' : None}

        shown = self.shown()
        if shown: selectors['summaries'] = {'name' : 'last', 'items' : shown, 'max_items' : len(shown)}
        return selectors

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        """ Rebuilds the summaries and the recorded cuts from the logs (no LLM) """
        super().load()
        self._summaries = list(self.summary_log)
        self._covered   = set(str(i) for record in self._summaries for i in record['messages'])
        self._cuts      = [str(record['after']) for record in self.cut_log]
        self._pending   = set()
        self._carried   = self._previous_summaries()
        self._elsewhere = self._elsewhere_summaries()
        self._parent    = self._parent_summaries()
        # the language / agent of the last turns (the final fold after a restart is in the session's)
        self._lang      = last_user_metadata(self.session, 'lang')
        self._agent     = last_user_metadata(self.session, 'agent')

    def surface(self):
        """ The summaries (`summaries` : their ids ; `summary_messages` : the ids each one covers,
            the ones out of the prompt included — what a coverage scorer checks the prompt
            against), the shown summaries of the previous session (`summary_carried`, their ids),
            the raw window anchor and whether a fold is pending """
        return {
            ** super().surface(),
            'summaries' : self.ids(),
            'summary_carried'   : [record['id'] for record in self._carried],
            'summary_elsewhere' : [{'id' : record['id'], 'conv' : record['source']['conv']} for record in self._elsewhere],
            'summary_parent'    : [record['id'] for record in self._parent],
            'summary_messages'  : {record['id'] : list(record['messages']) for record in self._summaries},
            'summary_anchor'    : self.anchor,
            'summary_pending'   : self.pending
        }

    def get_config(self):
        return {
            ** super().get_config(),
            'max_messages'  : self.max_messages,
            'slack'         : self.slack,
            'max_summaries' : self.max_summaries,
            'max_block'     : self.max_block,
            'previous_summaries'    : self.previous_summaries,
            'elsewhere'     : dict(self.elsewhere) if self.elsewhere is not None else None,
            'parent_summaries'  : self.parent_summaries,
            'max_window_length' : self.max_window_length,
            'summarizer'    : False if self.summarizer is None else self.summarizer.get_config()
        }

def session_summaries(conv, session_id, name = SummaryMemory.name):
    """ The summary records of the session `session_id` of `conv` (read from the disk, in order : `[]` without any) —
        e.g. the summaries of an inner conversation, given back to its parent """
    path = get_memory_path(conv, name, session_id)
    if not path or not os.path.isdir(os.path.join(path, _SUMMARIES)): return []
    return list(get_memory_log(os.path.join(path, _SUMMARIES)))

def _elsewhere_options(elsewhere):
    """ The options of `elsewhere` (see `SummaryMemory`) : `None` for none """
    if elsewhere is None or elsewhere is False: return None
    if elsewhere is True: elsewhere = {}
    if not isinstance(elsewhere, dict):
        raise ValueError('`elsewhere` must be a `dict`, a `bool` or `None`, got {!r}'.format(elsewhere))
    unknown = set(elsewhere) - set(ELSEWHERE)
    if unknown: raise ValueError('Unknown options of `elsewhere` : {} (expected among {})'.format(sorted(unknown), list(ELSEWHERE)))

    options = {** ELSEWHERE, ** elsewhere}
    for key in ('per_conversation', 'max_conversations', 'max_names'):
        if not isinstance(options[key], int) or options[key] < 1:
            raise ValueError('`elsewhere.{}` must be an integer >= 1, got {!r}'.format(key, options[key]))
    if options['max_age'] is not None and not options['max_age'] > 0:
        raise ValueError('`elsewhere.max_age` must be > 0 (days) or `None`, got {!r}'.format(options['max_age']))
    return options
