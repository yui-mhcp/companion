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
    `EpisodicMemory` : the recall of the past exchanges of a conversation — "what, in the past,
    concerns this turn ?".

    Scope `conversation` : **one instance per conversation**, shared by the lists of its
    successive sessions (see `MemoryManager`), stored in `{conv_dir}/memory/episodic/`. It
    indexes two kinds of **units** :
        - the **raw turns** (a user message and the answer following it), at `turn_end` — always
          available, without LLM : they keep the exact details (an identifier, a figure) ;
        - the **summaries** received through the `summary` event (emitted by the `summaries`
          memory, if enabled) : their content is **copied** into this memory's own log (a memory
          never reads the storage of another one) — a summary produced while this memory is
          disabled is lost for it.
    The copies of a resumed session are never indexed (they are not turns, no `turn_end`), the
    scripted turns are (they receive `turn_end`), an aborted turn emits nothing.

    Write : the embedding runs in a background job (`submit`) on a snapshot of the texts ; the
    callback (applied by the `MemoryList`) appends the units to the logs and to the index. Off the hot
    path : a turn not indexed yet is still in the raw context anyway.

    Read (`get_selectors`, hot path) : the last `query_turns` user messages and the query are
    embedded (one vector, shared with the other retrieval memories of the turn, see
    `MemoryList.embed_query`), the `k` nearest units of the index are the candidates of the `rag`
    selector without embedder (`context/selectors/rag_selectors.py`, the retrieval being done
    here), which drops what the prompt already shows (`dedup` against `selected`) and keeps the
    best ones (`threshold`, relative threshold `alpha`, `max_items`, token budget), in
    chronological order. Rendered as the "memories" block (`episodic_format`) of the last message, or
    as a section of the system prompt when `episodic` is in the `prompt_order`. A message shorter than
    `min_query_words` searches nothing.

    Summaries : a summary is written in the third person over several topics, a query is a line of
    dialogue — its score is structurally lower than the one of the raw turns, so in a single pool
    the relative threshold `alpha` drops it. With `summary_items`, each kind is searched on its
    own and the summaries get a **quota** (`quotas` of the `rag` selector) : the best ones,
    `alpha` relative to the best summary, first in the budget ; `max_items` then counts the turns.

    The parent of an inner conversation (`parent_summaries`) : the episodic memory of an inner conversation (an
    `InnerConversation`) also recalls the **summaries** of its parent, never its turns — copied from the log of this
    memory in the parent (its source of truth, read only) into its own log at the opening of each session and at `load`,
    flagged `parent`, then indexed like the others. The summaries the parent received from this very inner conversation
    are left out (the inner conversation has them).

    Opening of a session (its first `opening_turns` turns) : the query is a greeting, which would
    retrieve the past greetings (and their answers, repeated as is) — only the summaries are
    searched. The end of the previous session is shown by the `summaries` memory
    (`previous_summaries`), the de-duplication drops it here.

    Storage (`{conv_dir}/memory/episodic/`) :
        turns/data.jsonl        the indexed turns : `id` (the user message id), `messages` (its
                                ids, answer included), `text` (the embedded text), `user` /
                                `user_text` / `answer_text`, `session`, `t_start` / `t_end`
        summaries/data.jsonl    the copies of the received summaries (the `summary` record)
        sessions/data.jsonl     the **watermark** : one record per closed session whose turns are
                                all in the `turns` log (the catch-up skips them)
        index/                  the vectors (`VectorDatabase`, entries `{id, kind, model, hash}`)
    The logs are the truth, saved at every turn ; the index is **derived**, saved only at a
    session close (`NumpyIndex.save` rewrites the whole array) : a unit whose vector is missing
    (crash, eviction) or was computed by another embedder / from another text is simply embedded
    again.

    Reconstruction (`load`) reads the logs and the index, **without** calling the embedder : the
    units to (re-)embed and the turns missing from the log (episodic memory enabled on an existing
    conversation, a job lost in a crash, a session without this memory) — searched in the
    sessions without watermark only — form a backlog, submitted at the first event.

    Embedder : referenced by its name (`get_pretrained`, a singleton per name) and resolved out
    of the jobs (see `utils/embedding.py`).

    Observability (`surface`) : whether the turn skipped the search (`episodic_skipped`), the
    candidates of the last search (`episodic_candidates`,
    `{id, kind, score}` — plus `messages`, the covered ids, for a summary — before the
    de-duplication and the selection), the retained ones being in
    the context digest of the answer — what calibrates `alpha` / `threshold` offline.
"""

import os
import logging

from functools import partial

from .base_memory import Memory
from .utils import (
    CONVERSATION_SCOPE, SCORE_DECIMALS, embed_texts, embedder_key, get_memory_log, get_memory_path, is_short_query,
    is_turn_message, message_text, open_vector_index, query_text, resolve_embedder, text_hash, turn_messages, turn_of
)

logger = logging.getLogger(__name__)

# `kind` of a unit
TURN    = 'turn'
SUMMARY = 'summary'

_TURNS      = 'turns'
_SUMMARIES  = 'summaries'
_SESSIONS   = 'sessions'
_INDEX      = 'index'

# number of texts per job of the backlog (its results are applied progressively)
_BACKLOG_BATCH  = 64

class EpisodicMemory(Memory):
    """
        Arguments :
            - embedder  : the text encoder — a model name (resolved by `get_pretrained` at first
              use) or an object with an `embed(texts, ** kwargs) -> (n, dim)` method
            - query_turns   : number of previous user messages embedded with the query
            - k         : number of candidates retrieved from the index
            - alpha     : relative threshold of the selection (a unit is kept if its score is at
              least `alpha` times the best one)
            - max_items : maximum number of injected units
            - max_length    : token budget of the block (`float` = ratio of the turn budget)
            - threshold : absolute threshold (`None` = none : at least one unit is injected)
            - summary_items : quota of summaries, selected apart from the turns (`None` = a single
              pool of both kinds, `max_items` for all)
            - opening_turns : number of turns opening a session during which no raw turn is
              retrieved, only summaries (`None` / `0` = none)
            - min_query_words   : no search for a message of fewer words (its own words, the window
              excluded ; `None` : always)
            - tool_outputs  : whether a turn is indexed with the outputs of the tools given back to the
              memories (e.g. the outcome of an inner conversation, whose summaries are indexed apart)
            - parent_summaries  : in an inner conversation, whether the summaries of its parent are recalled too (see
              the module docstring)
            - kwargs    : see `Memory` (`directory`)
    """
    name    = 'episodic'
    scope   = CONVERSATION_SCOPE

    def __init__(self,
                 conv,
                 session,
                 *,
                 embedder,
                 query_turns    = 1,
                 k  = 20,
                 alpha  = 0.85,
                 max_items  = 5,
                 max_length = 0.15,
                 threshold  = None,
                 summary_items  = None,
                 opening_turns  = None,
                 min_query_words    = None,
                 tool_outputs   = False,
                 parent_summaries   = False,
                 ** kwargs
                ):
        super().__init__(conv, session, ** kwargs)
        if query_turns < 0: raise ValueError('`query_turns` must be >= 0, got {}'.format(query_turns))
        if k < 1:           raise ValueError('`k` must be >= 1, got {}'.format(k))
        if not 0 < alpha <= 1:  raise ValueError('`alpha` must be in (0, 1], got {}'.format(alpha))
        if summary_items is not None and summary_items < 0:
            raise ValueError('`summary_items` must be >= 0 (or `None`), got {}'.format(summary_items))

        self.query_turns    = query_turns
        self.k          = k
        self.alpha      = alpha
        self.max_items  = max_items
        self.max_length = max_length
        self.threshold  = threshold
        self.summary_items  = summary_items
        self.opening_turns  = opening_turns
        self.min_query_words    = min_query_words
        self.tool_outputs   = tool_outputs
        self.parent_summaries   = bool(parent_summaries)

        self._embedder  = embedder
        # the name keying the index entries (a vector computed by another model is re-computed)
        self.embedding_model    = embedder_key(embedder)

        self.turn_log       = self.open_log(_TURNS)
        self.summary_log    = self.open_log(_SUMMARIES)
        self.session_log    = self.open_log(_SESSIONS)
        self.index      = open_vector_index(self.get_path(_INDEX), 'id', label = self.name)

        self._units     = {}        # {id : record} : the logged units (both kinds)
        self._pending   = set()     # ids of the units being embedded
        self._backlog   = []        # units to (re-)embed, submitted at the next event
        self._indexed_sessions  = set()
        self._index_updated = False
        self._save_index    = False
        # the candidates of the last search (`surface`), whether the turn skipped it (a short message)
        # and whether it opens its session (summaries only), reset at every turn
        self._candidates    = []
        self._skipped   = False
        self._opening   = False

    @property
    def embedder(self):
        """ The embedder (resolved on first use : never call it in a job) """
        self._embedder = resolve_embedder(self._embedder)
        return self._embedder

    def __repr__(self):
        return '<EpisodicMemory turns={} summaries={} indexed={} pending={}>'.format(
            len(self.turn_log), len(self.summary_log), len(self.index), len(self._pending)
        )

    def __len__(self):
        return len(self.index)

    def units(self, kind = None):
        """ The logged units (copies), in log order """
        return [dict(unit) for unit in self._units.values() if kind is None or unit['kind'] == kind]

    def indexed_sessions(self):
        return set(self._indexed_sessions)

    ##############################
    #           Events           #
    ##############################

    def on_event(self, name, data = None):
        if self._backlog: self._submit_backlog()
        super().on_event(name, data)

    def on_session_open(self, session):
        """ A new session of an inner conversation : the summaries its parent wrote since are copied (see
            `parent_summaries`) """
        super().on_session_open(session)
        self._copy_parent_summaries()

    def on_turn_begin(self, turn):
        """ A new turn : the candidates of the previous one are forgotten (a scripted turn,
            without context selection, has none) """
        super().on_turn_begin(turn)
        self._candidates = []
        self._skipped    = False
        self._opening    = False

    def on_turn_end(self, turn):
        super().on_turn_end(turn)
        message = turn.message
        if message is None or not is_turn_message(message): return

        unit = _turn_unit(turn.session, message, tool_outputs = self.tool_outputs)
        if unit is not None: self._index([unit])

    def on_summary(self, record):
        """ Copies a summary of the `summaries` memory into the own log, then indexes it """
        unit = {
            'id'        : str(record['id']),
            'kind'      : SUMMARY,
            'messages'  : [str(i) for i in record.get('messages', [])],
            'text'      : record['text'],
            'session'   : record.get('session', None),
            't_start'   : record.get('t_start', None),
            't_end'     : record.get('t_end', None),
            'copied_from'   : record.get('copied_from', None)
        }
        if unit['text']: self._index([unit])

    def on_session_close(self, session):
        """ The turns of the session are all applied (the close flushes them before this event) :
            the session gets its watermark if none is missing ; the index is saved at the end of
            the close """
        super().on_session_close(session)
        self._maybe_mark(session)
        self._save_index = True

    ##############################
    #           Write            #
    ##############################

    def _index(self, units, *, force = False):
        """ Submits the embedding of `units` — the pending ones skipped, as the logged ones unless
            `force` (a re-embedding) ; the callback logs the new ones and indexes them all """
        units = [
            unit for unit in units
            if unit['id'] not in self._pending and (force or unit['id'] not in self._units)
        ]
        if not units: return

        self._pending.update(unit['id'] for unit in units)
        embedder = self.embedder
        texts    = [unit['text'] for unit in units]
        self.submit(partial(embed_texts, embedder, texts), partial(self._apply, units))

    def _submit_backlog(self):
        backlog, self._backlog = self._backlog, []
        for i in range(0, len(backlog), _BACKLOG_BATCH):
            self._index(backlog[i : i + _BACKLOG_BATCH], force = True)

    def _apply(self, units, vectors):
        """ Logs the new units and (re-)inserts their vectors (applied by the `MemoryList`) """
        self._pending.difference_update(unit['id'] for unit in units)
        if vectors is None:
            logger.warning('[episodic] {} unit(s) not indexed : retried at the next load'.format(len(units)))
            return

        sessions = set()
        for unit in units:
            if unit['id'] not in self._units:
                log = self.turn_log if unit['kind'] == TURN else self.summary_log
                log.append([unit])
                self._units[unit['id']] = dict(unit)
                if unit['kind'] == TURN: sessions.add(unit['session'])

        # the re-embedded units replace their stale vector
        stale = [unit['id'] for unit in units if unit['id'] in self.index]
        if stale: self.index.multi_pop(stale)
        self.index.multi_insert([self._entry(unit) for unit in units], vectors = vectors)
        self._index_updated = True

        for session_id in sessions:
            if session_id is None or session_id in self._indexed_sessions: continue
            session = self.get_session(session_id)
            if session is not None: self._maybe_mark(session)

    def _entry(self, unit):
        return {'id' : unit['id'], 'kind' : unit['kind'], 'model' : self.embedding_model, 'hash' : text_hash(unit['text'])}

    def _maybe_mark(self, session):
        """ Writes the watermark of a closed session whose turns are all logged """
        session_id = str(session.id)
        if not session.is_closed or session_id in self._indexed_sessions: return
        if _missing_units(session, self._units, tool_outputs = self.tool_outputs): return

        self.session_log.append([{'id' : session_id, 'time' : session.end}])
        self._indexed_sessions.add(session_id)

    ##############################
    #          Read face         #
    ##############################

    def get_selectors(self, turn):
        """ The `episodic` selector : the `k` nearest units of the query — of each kind with a
            `summary_items` quota, the summaries only at the opening of a session (none if the
            index is empty) """
        selectors = super().get_selectors(turn)
        if not len(self.index): return selectors
        if is_short_query(turn, self.min_query_words):
            self._skipped = True
            return selectors

        query = self.query_text(turn)
        if not query: return selectors

        self._opening = self.is_opening(turn)
        if self._opening:                   kinds = [SUMMARY]
        elif self.summary_items is None:    kinds = [None]
        else:                               kinds = [TURN, SUMMARY]

        candidates = []
        for kind in kinds:
            for entry in self.search(query, k = self.k, kind = kind):
                unit = self._units.get(entry['id'], None)
                if unit is not None: candidates.append({** unit, 'score' : entry['score']})

        self._candidates = [_candidate(unit) for unit in candidates]
        if not candidates: return selectors

        # the `rag` selector without embedder : the candidates are already retrieved
        selector = {
            'name' : 'rag', 'items' : candidates, 'dedup' : True, 'order' : 'time',
            'alpha' : self.alpha, 'threshold' : self.threshold, 'max_items' : self.max_items
        }
        if self.summary_items is not None: selector['quotas'] = {SUMMARY : self.summary_items}
        if self.max_length is not None: selector['max_length'] = self.max_length
        selectors['episodic'] = selector
        return selectors

    def is_opening(self, turn):
        """ Whether `turn` is one of the first `opening_turns` turns of its session (the copies of a
            resumed session excluded ; the message of the turn is not in the session yet) """
        return bool(self.opening_turns) and len(turn_messages(turn.session)) < self.opening_turns

    def query_text(self, turn):
        """ The embedded query : the last `query_turns` user messages of the session, then the
            query of the turn (see `utils.query`, shared with the other retrieval memories) """
        return query_text(turn, self.query_turns)

    def search(self, query, *, k = 10, kind = None):
        """ The `k` index entries nearest to `query` (`[{id, kind, score, ...}]`, best first), of
            the given `kind` only if any. The query embedding is shared with the other memories of
            the turn (`embed_query`) """
        vector  = self.embed_query(self.embedder, query, key = self.embedding_model)
        filters = {'kind' : kind} if kind is not None else None
        return self.index.search(vector, k = k, filters = filters)[0]

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        """
            Rebuilds the units from the logs and checks the index : the units without an up to
            date vector, and the turns of the sessions without watermark missing from the log,
            are queued (embedded at the next event, never here)
        """
        super().load()
        self._units     = {}
        for log in (self.turn_log, self.summary_log):
            for record in log: self._units[str(record['id'])] = dict(record)
        self._indexed_sessions  = set(str(record['id']) for record in self.session_log)
        self._pending   = set()

        # the index : orphan entries dropped, stale / missing vectors queued
        stale = [entry['id'] for entry in self.index if entry['id'] not in self._units]
        if stale: self.index.multi_pop(stale)

        backlog = []
        for unit in self._units.values():
            if unit['id'] in self.index:
                entry = self.index.get(unit['id'])
                if entry['model'] == self.embedding_model and entry['hash'] == text_hash(unit['text']): continue
            backlog.append(unit)

        # the catch-up : the turns missing from the log, in the sessions without watermark
        for session_id in self.conv.session_ids:
            if session_id in self._indexed_sessions: continue
            session = self.get_session(session_id)
            if session is None: continue

            missing = _missing_units(session, self._units, tool_outputs = self.tool_outputs)
            if missing: backlog.extend(missing)
            else:       self._maybe_mark(session)

        self._backlog = backlog
        if backlog:
            logger.info('[episodic] {} unit(s) of conversation {} to index'.format(len(backlog), self.conv.id))
        self._copy_parent_summaries()

    def _copy_parent_summaries(self):
        """ In an inner conversation with `parent_summaries` : the summaries of the log of this memory in its parent not
            copied yet (those it relayed from this inner conversation left out), queued to be logged and indexed
            (flagged `parent`) """
        if not self.parent_summaries or not getattr(self.conv, 'is_inner', False) or not self.conv.directory: return
        from ..conversations import Conversation

        parent = Conversation.load(self.conv.directory, self.conv.parent)
        path   = get_memory_path(parent, self.name, scope = CONVERSATION_SCOPE) if parent is not None else None
        if not path or not os.path.isdir(os.path.join(path, _SUMMARIES)): return

        own    = '{}/'.format(self.conv.inner_id)
        queued = {unit['id'] for unit in self._backlog} | self._pending
        units  = [
            {** record, 'parent' : True} for record in get_memory_log(os.path.join(path, _SUMMARIES))
            if record.get('text', None) and str(record['id']) not in self._units and str(record['id']) not in queued
            and not str(record['id']).startswith(own)
        ]
        if units:
            logger.info('[episodic] {} summaries of {} copied into its inner conversation {}'.format(len(units), parent.id, self.conv.id))
            self._backlog.extend(units)

    def save(self):
        """ Persists the logs, and the index at a session close (it is rewritten as a whole) """
        super().save()
        if self._save_index:
            if self.directory and self._index_updated and len(self.index):
                self.index.save()
                self._index_updated = False
            self._save_index = False

    def surface(self):
        return {
            ** super().surface(),
            'episodic_turns'    : len(self.turn_log),
            'episodic_summaries'    : len(self.summary_log),
            'episodic_pending'  : bool(self._pending or self._backlog),
            'episodic_candidates'   : [dict(candidate) for candidate in self._candidates],
            'episodic_skipped'  : self._skipped,
            'episodic_opening'  : self._opening
        }

    def get_config(self):
        return {
            ** super().get_config(),
            'embedder'  : self.embedding_model,
            'query_turns'   : self.query_turns,
            'k'         : self.k,
            'alpha'     : self.alpha,
            'max_items' : self.max_items,
            'max_length'    : self.max_length,
            'threshold' : self.threshold,
            'summary_items' : self.summary_items,
            'opening_turns' : self.opening_turns,
            'min_query_words'   : self.min_query_words,
            'tool_outputs'  : self.tool_outputs,
            'parent_summaries'  : self.parent_summaries
        }


def _candidate(unit):
    """ The observation of a retrieved unit (`surface`) : `{id, kind, score}`, plus the covered
        message ids of a summary (a recall scorer relates it to the turns it covers) """
    candidate = {'id' : unit['id'], 'kind' : unit['kind'], 'score' : round(unit['score'], SCORE_DECIMALS)}
    if unit['kind'] == SUMMARY: candidate['messages'] = list(unit.get('messages', None) or [])
    return candidate

def _turn_unit(session, message, *, tool_outputs = False):
    """ The unit of the turn opened by the user `message` : the message and the answers
        following it (`None` without text) — the outputs of the tools given back to the memories
        left out unless `tool_outputs` (e.g. the outcome of an inner conversation : its summaries are indexed
        apart, relayed by the resumption) """
    messages = turn_of(session, message)
    if not messages: return None

    user_text   = message.text or ''
    answers     = [message_text(msg, tool_outputs) for msg in messages[1:] if msg.role == 'assistant']
    answer_text = '\n'.join(text for text in answers if text)
    text        = '\n'.join(t for t in (user_text.strip(), answer_text.strip()) if t)
    if not text: return None

    return {
        'id'        : str(message.id),
        'kind'      : TURN,
        'messages'  : [str(msg.id) for msg in messages],
        'text'      : text,
        'user'      : message.user,
        'user_text' : user_text,
        'answer_text'   : answer_text,
        'session'   : str(session.id),
        't_start'   : message.time,
        't_end'     : messages[-1].time
    }

def _missing_units(session, units, *, tool_outputs = False):
    """ The units of the turns of `session` (copies excluded) missing from `units` (a turn
        without text has no unit : it is never missing) """
    missing = []
    for msg in turn_messages(session):
        if str(msg.id) in units: continue
        unit = _turn_unit(session, msg, tool_outputs = tool_outputs)
        if unit is not None: missing.append(unit)
    return missing
