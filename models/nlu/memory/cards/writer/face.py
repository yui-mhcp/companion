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
    `CardMemoryWriter` : the **writer face** of the `cards` memory — the conversation consolidated into the cards by
    background writing passes (`writer.py`).

    **Units** : the turns are cut into segments by an internal `Segmenter` (its `max_turns` guard, the session close, or
    the `segment_close` of a memory of segments when one is in the list). A closed segment is split into units of at
    most `max_turns` turns and `max_tokens` tokens of excerpt (`split_unit`). Each unit records the speakers of its
    turns (`lang`, `tz`, `agent`) and, in a room, its kind (`group`).

    **Passes** (`passes`) : the main pass (`MAIN`, the `writer`) and the **lenses** (`lens.py`), each one owning a
    family of cards the other passes neither see nor write (`scope.py`). The queue holds `(unit, pass)` couples, run one
    at a time in order (`u1.main -> u1.lens -> u2.main -> …`) as a source of the scheduler (`CONVERSATION_PRIORITY`). A
    pass runs once the passes it waits for on its unit have a decision (`CardWriter.after`). Its key, `pass_key`, is
    the unit of its commit and of its decision. A unit is due the lenses configured when it is queued : an older unit
    is written by a lens only when asked (`backfill`).

    **Commit** (the callback of a pass) : `CardStore.commit` under the scope of the pass, then the decision journaled
    (`decisions.decision_record`), then the new lines embedded. A failed pass is skipped until the next load.

    Storage (next to the store of the conversation, `{conv_dir}/memory/cards/`) :
        units/data.jsonl        the queued units (`id`, `session`, `turns`, `lang`, `tz`, `agent`, `kind`, `passes`)
        passes/data.jsonl       the passes of a lens asked on older units (`backfill`)
        decisions/data.jsonl    one decision per pass (`WriteResult`)
    `load` queues the passes without decision, commits again a decision missing from the store, and restores the open
    segment.

    Observability (`surface`) : `cards_write` (the last main pass), `cards_write_{lens}`, and `cards_snapshot` after a
    session close with `snapshot` (see `observation.py`).
"""

import os
import logging
import collections

from functools import partial

from ...utils import (
    SEGMENT, SESSION, Segmenter, Unit, exchanges, split_unit, trailing_heard, turn_messages, unit_messages
)
from ..base import CardMemoryBase, MigrationNeeded
from ..decisions import decision_record, has_effect, needs_commit
from ..family import CardFamily, check_families
from ..observation import Snapshot, provenance, write_surface
from ..options import task_kwargs
from ..scheduler import CONVERSATION_PRIORITY
from ..scope import CardScope
from ..space import check_layers
from ..special import pinned_names
from .lens import CardLens
from .prompts import GROUP
from .writer import KEY_SEP, MAIN, CardWriter, WriteResult, pass_key

logger = logging.getLogger(__name__)

_UNITS      = 'units'
_PASSES     = 'passes'
_DECISIONS  = 'decisions'

class CardMemoryWriter(CardMemoryBase):
    """
        Arguments :
            - writer    : the kwargs of the writing — the units (`max_turns`, `max_tokens`) and the `CardWriter`
              (`max_new_tokens`, `max_rounds`, `max_shown`, `model`, ...) —, `False` : nothing is written (the cards
              are only read)
            - snapshot  : the `cards_snapshot` of the surface after a session close (evaluation)
            - lenses    : `{name : kwargs}` of the lenses (`CardLens`, the kwargs of `writer` by default)
            - kwargs    : see `CardMemoryBase`
    """
    def __init__(self, conv, session, *, writer = None, snapshot = False, lenses = None, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.lenses     = {}                    # `{name : CardLens}`
        self.max_turns  = None
        self.max_tokens = None

        lenses = {name : dict(config) for name, config in (lenses or {}).items()}
        self.families   = {
            ** {name : CardFamily.build(config.get('family', None)) for name, config in lenses.items()}, ** self.pass_families()
        }
        check_families(self.families.values())
        check_layers(self.layers, self.families.values())
        self._lens_config   = lenses            # persisted as given without a writer
        writer = task_kwargs(writer)
        if writer is not None:
            self.max_turns  = writer.pop('max_turns', 10)
            self.max_tokens = writer.pop('max_tokens', 2048)
            # the views and the names of the children : the options of the memory
            writer.update(
                view_tokens = self.views['view_tokens'], recent = self.views['recent'],
                slug_length = self.grouping_options['slug_length']
            )
            self.writer_kwargs  = dict(writer)
            overrides = self.main_pass()
            if overrides is None:
                self.writer = None
            else:
                family = overrides.get('family', None)
                self.writer = CardWriter(
                    ** {** writer, ** overrides},
                    hidden = [other for other in self.families.values() if other is not family]
                )
            for name, config in lenses.items():
                scope = CardScope.of(self.families, name)
                self.lenses[name] = CardLens(name = name, ** {** writer, ** config, 'family' : scope.family}, hidden = scope.hidden)
        self.snapshot   = snapshot

        self.unit_log   = self.open_log(_UNITS)
        self.pass_log   = self.open_log(_PASSES)
        self.decisions  = self.open_log(_DECISIONS)

        self.segmenter  = self._new_segmenter(session)
        self._queue     = collections.deque()   # the passes `(unit record, pass name)` waiting for a writer
        self._decided   = set()                 # the keys of the passes with a decision
        self._last      = {}                    # `{pass name : decision}` : the last decision of each pass
        self._last_unit = None                  # the last `Unit` built (the passes of a unit share it)
        self._snapshot  = Snapshot(snapshot)

    @property
    def pending(self):
        """ The number of passes not written yet (queued, or the job in flight) """
        return len(self._queue) + self.scheduler.busy

    @property
    def passes(self):
        """ `{name : CardWriter}` : the passes of a unit, `MAIN` first (`{}` without writer) """
        return {MAIN : self.writer, ** self.lenses} if self.writer is not None else {}

    @property
    def _lens_names(self):
        """ The names of the lenses, configured with or without a writer """
        return list(self.lenses) or list(self._lens_config)

    ##############################
    #           Events           #
    ##############################

    def on_session_open(self, session):
        super().on_session_open(session)
        self.segmenter = self._new_segmenter(session)

    def on_turn_begin(self, turn):
        super().on_turn_begin(turn)
        self._snapshot.arm(False)

    def on_turn_end(self, turn):
        """ The turn joins the open segment (its `max_turns` guard may close it first) """
        super().on_turn_end(turn)
        if self.segmenter is None or turn.message is None or not self.writes_session: return
        self._enqueue(self.segmenter.append(turn.message.id, turn.now), self.session)

    def on_segment_close(self, boundary):
        """ A segment closed by a memory of segments : the open segment is cut right after it (a session boundary is
            left to `on_session_close`) """
        if self.segmenter is None or boundary.kind != SEGMENT or str(boundary.session) != str(self.session.id): return
        self._enqueue(self.segmenter.cut_after(boundary.after, time = boundary.time, reason = boundary.reason), self.session)

    def on_session_close(self, session):
        """ The rest of the open segment is a unit, the heard messages ending the session included """
        super().on_session_close(session)
        if self.segmenter is not None:
            if self.writes_session:
                trailing = trailing_heard(session)
                if trailing is not None: self._enqueue(self.segmenter.append(trailing.id, trailing.time), session)
            self._enqueue(self.segmenter.close(session.reason, time = session.end, kind = SESSION), session)
        self._snapshot.arm(True)

    ##############################
    #           Units            #
    ##############################

    def _new_segmenter(self, session):
        if self.writer is None: return None
        return Segmenter('{}/{}'.format(self.conv.id, session.id), min_turns = None, max_turns = self.max_turns)

    def _enqueue(self, boundary, session):
        """ Splits the closed segment `boundary` (of `session`) into units, logged then queued """
        if boundary is None or session is None or not boundary.turns: return

        turns   = [str(t) for t in boundary.turns]
        tokens  = self._turn_tokens(session, turns) if self.max_tokens else None
        passes  = {'passes' : list(self.lenses)} if self.lenses else {}
        kind    = {'kind' : GROUP} if self.is_group else {}
        records = [{
            'id' : unit, 'session' : str(session.id), 'turns' : list(chunk), 'lang' : self.lang,
            'tz' : str(self.tz) if self.tz is not None else None, 'agent' : self.agent, ** kind, ** passes
        } for unit, chunk in split_unit(
            boundary.segment, turns, self.max_turns, tokens = tokens, max_tokens = self.max_tokens if tokens else None
        )]
        records = [record for record in records if record['id'] not in self._decided and record['id'] not in self.unit_log]
        if not records: return

        self.unit_log.append(records)
        self._queue.extend(pair for record in records for pair in self._passes(record))
        self.scheduler.pump()

    def _passes(self, record):
        """ The passes `(record, name)` of the unit `record` without a decision, in order """
        return [
            (record, name) for name in [MAIN] + list(record.get('passes', None) or [])
            if pass_key(record['id'], name) not in self._decided
        ]

    def _turn_tokens(self, session, turns):
        """ The tokens of each turn of `turns` (its messages), `None` when a turn is not found """
        count  = self.token_counter().count
        tokens = [sum(count(msg) for msg in exchange) for key, exchange in exchanges(session).items() if key in turns]
        return tokens if len(tokens) == len(turns) else None

    def unit_sources(self):
        return super().unit_sources() + [(CONVERSATION_PRIORITY, self._next_pass)]

    def _next_pass(self):
        """ `(key, job, callback)` of the next pass of the queue (`None` : none), once the passes it waits for are
            decided """
        passes = self.passes
        while self._queue:
            record, name = self._queue.popleft()
            key = pass_key(record['id'], name)
            if key in self._decided: continue
            writer = passes.get(name, None)
            if writer is None:
                logger.warning('[cards] The pass {!r} of the unit {} is not configured : skipped'.format(name, record['id']))
                continue
            waiting = [other for other in writer.after if pass_key(record['id'], other) not in self._decided]
            if waiting:
                logger.warning('[cards] The pass(es) {} of the unit {} are not written : its pass {!r} is skipped'.format(
                    ['main' if other is MAIN else other for other in waiting], record['id'], name
                ))
                continue

            unit = self._unit(record)
            if unit is None:
                logger.warning('[cards] The unit {} has no message : skipped'.format(record['id']))
                continue
            if getattr(writer, 'agent_only', False) and not any(msg.role == 'assistant' for msg in unit.messages):
                logger.info('[cards] The unit {} has no message of the agent : its pass {!r} is skipped'.format(record['id'], name))
                continue

            return key, writer.job(unit, self.store, model = self.model, embedder = self.embedder), partial(self._receive, unit, name)
        return None

    def _unit(self, record):
        """ The `Unit` of a queued record (`None` if its messages are gone), shared by the passes of the unit (its query
            vectors computed once) """
        if self._last_unit is not None and self._last_unit.id == record['id']: return self._last_unit
        session  = self.get_session(record['session'])
        messages = unit_messages(session, record['turns']) if session is not None else None
        if not messages: return None
        self._last_unit = Unit(
            id = record['id'], conv = str(self.conv.id), session = str(session.id), messages = messages,
            lang = record.get('lang', None), tz = record.get('tz', None), agent = record.get('agent', None),
            kind = record.get('kind', None)
        )
        return self._last_unit

    def _receive(self, unit, name, result):
        """ The `WriteResult` of the pass `name` on `unit` : committed, then journaled (`None` : the pass failed) """
        if result is None:
            logger.error('[cards] The {} pass of the unit {} failed : skipped until the next load'.format(
                'main' if name is MAIN else '{!r}'.format(name), unit.id
            ))
            return
        self._journal(result, unit.t_end, * self._commit(result, unit.t_end))

    def backfill(self, units, lens):
        """ Asks the pass of the lens `lens` on the written units `units` (ids), logged and queued in the order of the
            units : the keys of the passes asked (an unknown unit, without its main pass, or already asked is skipped) """
        if lens not in self.lenses: raise ValueError('Unknown lens : {!r} (configured : {})'.format(lens, list(self.lenses)))
        records = {str(record['id']) : record for record in self.unit_log}
        order   = {unit : i for i, unit in enumerate(records)}
        asked   = []
        for unit in sorted(dict.fromkeys(map(str, units)), key = lambda u: order.get(u, len(order))):
            key = pass_key(unit, lens)
            if unit not in records or unit not in self._decided or key in self._decided or key in self.pass_log:
                logger.info('[cards] The pass {} is not asked (unknown unit, main pass not written, or already asked)'.format(key))
                continue
            asked.append({'id' : key, 'unit' : unit, 'pass_name' : lens})
        if not asked: return []

        self.pass_log.append(asked)
        self._queue.extend((records[record['unit']], lens) for record in asked)
        self.scheduler.pump()
        return [record['id'] for record in asked]

    ##############################
    #           Commit           #
    ##############################

    def _commit(self, result, t):
        """ Commits the accepted operations of `result` under the scope of its pass : `(rejected, grouped)` — nothing for
            a pass no longer configured """
        writer = self.passes.get(result.pass_name, None)
        if writer is None:
            logger.warning('[cards] The pass {!r} of the decision {} is not configured : not committed'.format(
                'main' if result.pass_name is MAIN else result.pass_name, result.unit
            ))
            return [], []
        prompts = result.prompts if result.prompts is not None else writer.prompts_for(result.lang, result.agent, result.kind)
        base    = result.base if result.base is not None else writer.base(self.store, result.user_name, prompts)
        return self.store.commit(
            result.operations, unit = result.unit, t = t, base = base, shown = result.shown, prompts = prompts,
            scope = writer.scope, grouping = self.grouping(result.user_name), people = result.people or None
        )

    def _journal(self, result, t, rejected, grouped):
        """ Journals the decision of `result` with its commit, then embeds the new lines """
        oversize = self._oversize()
        record   = decision_record(
            result, rejected, grouped, t = t, ** ({'oversize' : oversize} if oversize else {}),
            ** ({'rendered' : self._shown_provenance(result)} if self.layers else {})
        )
        self.decisions.append([record])
        self._decided.add(str(result.unit))
        self._last[result.pass_name] = record
        self.embed_missing()

    def _shown_provenance(self, result):
        """ The provenance of the lines of the cards shown to the pass of `result` (`observation.provenance`) """
        state = self.store.state
        return [
            item for name in (result.shown or {}) if name in state.cards
            for item in provenance(self.store, name, state.cards[name].lines)
        ]

    def _oversize(self):
        """ `{name : tokens}` of the cards still over their cap after the commit (logged) """
        if self.card_max_tokens is None: return {}
        # a pinned card over its cap is truncated by its section : expected
        oversize = {name : tokens for name, tokens in self.over_cap().items() if name not in pinned_names()}
        if oversize: logger.info('[cards] Card(s) over their cap : {}'.format(oversize))
        return oversize

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        """ Queues the passes without decision, commits again the decisions missing from the store (no LLM call) and
            restores the open segment """
        super().load()
        decisions = {str(record['unit']) : record for record in self.decisions}
        self._check_migrated(decisions)
        self._decided = set(decisions)
        for unit, record in decisions.items():
            if not needs_commit(record, self.store): continue
            logger.info('[cards] The decision of {} is committed again (no LLM call)'.format(unit))
            self._commit(WriteResult.from_record(record), record.get('t', None))

        self._queue = collections.deque(pair for record in self.unit_log for pair in self._passes(record))
        records = {str(record['id']) : record for record in self.unit_log}
        self._queue.extend(
            (records[str(asked['unit'])], asked['pass_name']) for asked in self.pass_log
            if str(asked['id']) not in self._decided and str(asked['unit']) in records
        )
        self._warn_captured()

        if self.segmenter is not None:
            session = str(self.session.id)
            covered = {str(t) for record in self.unit_log if record['session'] == session for t in record['turns']}
            self.segmenter.restore([
                {'id' : str(msg.id), 'time' : msg.time} for msg in turn_messages(self.session) if str(msg.id) not in covered
            ] if not self.session.is_closed else [])
        if self._queue: logger.info('[cards] {} pass(es) of conversation {} to write'.format(len(self._queue), self.conv.id))

    def _check_migrated(self, decisions):
        """ Raises `MigrationNeeded` when the store has no journal on disk while decisions of several sessions changed
            the cards : the store was moved without its data, and committing them again would rebuild a part of it only
            (a crash loses the decisions of one session at most : those are committed again) """
        store = self.store.own
        if store.journal_file is None or len(store.journal) or os.path.exists(store.journal_file): return
        sessions = {
            str(record['unit']).split('/')[1] for record in decisions.values()
            if str(record['unit']).count('/') >= 2 and has_effect(record)
        }
        if len(sessions) > 1:
            raise MigrationNeeded(
                'The store {} of the cards is empty while the conversation {} has decisions of {} sessions : move the store '
                'of the `{}` placement there (or remove its decisions)'.format(store.path, self.conv.id, len(sessions), self.placement)
            )

    def _warn_captured(self):
        """ Logs the cards of a family created by the main pass before the family was declared (the main pass no longer
            sees them) — a sub-card made by the grouping or the rethemer excepted """
        for name, family in self.families.items():
            captured = [
                card.name for card in self.store.state.cards.values() if family.contains(card.name) and card.sources
                and card.sources[0].get('unit', None) is not None and KEY_SEP not in str(card.sources[0]['unit'])
                and not (card.parent and family.contains(card.parent))
            ]
            if captured:
                logger.warning('[cards] The family {!r} of the pass {!r} holds cards created by the main pass : {}'.format(
                    family.name, name, captured
                ))

    def take_snapshot(self):
        """ The `cards_snapshot` of the last close (see `observation.Snapshot`) """
        return self._snapshot.take(self.store, self.decisions, nearest = self._embedder is not None)

    def surface(self):
        return {
            ** super().surface(),
            'cards_write'   : write_surface(self._last.get(MAIN, None)),
            ** {'cards_write_{}'.format(lens) : write_surface(self._last.get(lens, None)) for lens in self._lens_names},
            ** ({'cards_snapshot' : self.take_snapshot()} if self._snapshot.due else {})
        }

    def get_config(self):
        writer = False
        if self.writer is not None:
            writer = {'max_turns' : self.max_turns, 'max_tokens' : self.max_tokens, ** self.writer.get_config()}
        lenses = {name : lens.get_config() for name, lens in self.lenses.items()} if self.lenses else self._lens_config
        return {
            ** super().get_config(), 'writer' : writer, 'snapshot' : self.snapshot, ** ({'lenses' : lenses} if lenses else {})
        }
