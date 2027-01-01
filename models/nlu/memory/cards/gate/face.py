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
    `CardMemoryGate` : the **publication face** of the `cards` memory — what a conversation publishes of its lines into
    the shared layers of its agent (`space/`). Inert without `publish` : the layers are then read only (an admin or a
    seed writes them, a correction of a shared line stays in the conversation as a `hide`).

    **Publishers** (`publishers` : `all` or the ids of the conversations) : the lines of the roots of the layers they
    write go through the **gate**, a source of the scheduler (`GATE_PRIORITY`) run at the close of each session under
    `parallel`, at the handover under `exclusive`. Its queue is derived from the store and the journals (`context.py`).
    Its units, one at a time until the queue is empty :
        1. `cards` : the level of each card with lines to decide (the filter first, `filter.py`, then
           `GateQuestions.cards`) ;
        2. `pass`  : the status of each new or changed line, by batches of `batch_tokens` (`GateQuestions.lines`), each
           one capped by the filter and the levels of its card and of its theme ;
        3. `confirm` : the changes of status, the deletions of shared lines and the shared lines of a card sealed since
           (`GateQuestions.confirm`). A refusal changes nothing shared.
    Each record is journaled first (`GateLog`), then applied (`effects.py`), never with `dry_run`. `load` applies again
    a record whose effects are not in the stores.

    **Concurrency** : `parallel`, or `exclusive` — one publisher of the agent at a time, the **occupant**
    (`LayerSet.occupant`), which holds the agent across its sessions until it is handed over (`admit`, `on_handover`,
    then `idle` frees the agent). A gate that failed keeps the agent held : the next handover tries again.

    The policy of publication and the hard rules of the filter (`gate.caps`, `gate.names`) are the agent's (see
    `placement.py`). The gate needs the writer.

    Observability (`surface`) : `cards_gate` (`effects.gate_surface`), `cards_occupant` under `exclusive`.
"""

import logging

from dataclasses import asdict
from functools import partial

from ....conversations.audience import audience_of, closed_sessions, readable_sources, speaker_names
from ...admission import Occupant
from ..base import CardMemoryBase, owner_directories
from ..placement import GATE, CardPlacement
from ..scheduler import GATE_PRIORITY
from ..special import agent_card_name
from ..space import LayerSet
from ..store.store import CardStore
from ..writer.prompts import get_prompts as get_writer_prompts
from .context import batch, decision, gate_queue
from .effects import apply_effects, confirm_items, gate_surface, hidden_versions, move_allowed, unapplied
from .filter import PRIVATE as NAMES_PRIVATE, compile_caps, names_cap
from .log import CARDS, CONFIRM, PASS, PENDING, UNSURE, GateLog
from .prompts import get_prompts as get_gate_prompts
from .questions import GateContext, GateQuestions

logger = logging.getLogger(__name__)

# the prefix of the unit of a pass of the gate : `gate:{session}`, then `gate:{session}#{n}`
GATE_PREFIX     = 'gate:'

class CardMemoryGate(CardMemoryBase):
    """
        Arguments (of `CardMemoryBase`, the placement) :
            - publish   : `{publishers, concurrency, gate}` (see `placement.publish_options`) — `gate` : the options of
              `GATE` and the kwargs of the `GateQuestions`, `False` : no gate (the exclusivity alone), `None` : inert
            - kwargs    : see `CardMemoryBase`
    """
    def __init__(self, conv, session, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.gate       = None              # the `GateQuestions` of a publisher (`None` : no gate)
        options         = dict(GATE)
        if self.publish is not None and self.publish['gate'] is not False and self.is_publisher:
            questions   = dict(self.publish['gate'])
            options.update({key : questions.pop(key) for key in list(questions) if key in GATE})
            self.gate   = GateQuestions(workers = options['workers'], ** questions)
        self.dry_run    = bool(options['dry_run'])
        self.batch_tokens   = options['batch_tokens']
        self.caps       = compile_caps(options['caps'], self.layers)
        self.names      = options['names'] or NAMES_PRIVATE
        names_cap(self.names)
        self.card_lines_tokens  = options['card_lines_tokens']
        self.gate_log   = GateLog.open(self.store.own) if self.publish is not None else None
        self._gate_failed   = False         # a failed unit : tried again at the next handover (`parallel` : next close)
        self._handing_over  = False         # a handover in progress (`exclusive`)

    @property
    def publish(self):
        """ The resolved option `publish` of the placement (`None` : the face is inert) """
        return self.placement.publish

    @property
    def is_publisher(self):
        return self.placement.is_publisher(self.conv)

    @property
    def exclusive(self):
        """ Whether the conversation holds the agent while it is active (a publisher under `exclusive`) """
        return self.placement.is_exclusive(self.conv)

    @property
    def handing_over(self):
        return self._handing_over or super().handing_over

    ##############################
    #     Admission / occupant   #
    ##############################

    @classmethod
    def admit(cls, conv, config, *, now, participant = None):
        """ A publisher under `exclusive` becomes the occupant of the agent when there is none, else the occupant is to
            close first (see `Memory.admit`) """
        occupant = super().admit(conv, config, now = now, participant = participant)
        if not CardPlacement.of(config).is_exclusive(conv): return occupant

        layers = LayerSet.open(conv.directory)
        with layers.lock:
            holder = layers.occupant
            if holder is None or holder == str(conv.id):
                layers.occupy(conv.id)
                return occupant
        return occupant or Occupant(holder, conv.directory)

    @classmethod
    def occupant(cls, conv, config):
        """ Under `exclusive`, the conversation holding the agent when it is not `conv` (see `Memory.occupant`) """
        occupant = super().occupant(conv, config)
        if occupant is not None or not CardPlacement.of(config).is_exclusive(conv): return occupant
        holder = LayerSet.open(conv.directory).occupant
        return Occupant(holder, conv.directory) if holder is not None and holder != str(conv.id) else None

    @classmethod
    def serial_admission(cls, conv, config):
        """ A publisher under `exclusive` : its admission and the resolution of its session are atomic for the agent """
        return super().serial_admission(conv, config) or CardPlacement.of(config).is_exclusive(conv)

    @classmethod
    def vacate(cls, conv, config):
        """ Frees the agent held by `conv` (its close had nothing left to complete) """
        super().vacate(conv, config)
        if CardPlacement.of(config).is_exclusive(conv): LayerSet.open(conv.directory).vacate(conv.id)

    def on_session_close(self, session):
        """ Under `parallel`, a failed gate is tried again at each close """
        super().on_session_close(session)
        if not self.exclusive: self._retry_gate()

    def on_handover(self, session):
        """ Under `exclusive` : the gate of the lines written since the last handover, then the agent freed (`idle`) """
        super().on_handover(session)
        if not self.exclusive: return
        self._handing_over = True
        self._retry_gate()
        self.scheduler.pump()

    def job_failed(self, key):
        """ A unit of the gate failed : the gate failed (fail-closed) """
        super().job_failed(key)
        if not str(key).startswith(GATE_PREFIX): return
        logger.error('[cards] The gate of {} failed : tried again at the next {}'.format(
            key, 'handover' if self.exclusive else 'close'
        ))
        self._gate_failed = True

    def idle(self):
        """ No job left : a handover in progress is complete — the agent freed, unless the gate failed """
        super().idle()
        if not self._handing_over: return
        self._handing_over = False
        if self._gate_failed:
            logger.error('[cards] The gate of the conversation {} failed : it keeps the agent'.format(self.conv.id))
        elif self.layer_set.vacate(self.conv.id):
            logger.info('[cards] The conversation {} hands the agent over'.format(self.conv.id))

    def _retry_gate(self):
        """ A failed gate tried again : its records not applied applied first, its units submitted again """
        self._gate_failed = False
        self.scheduler.retry(GATE_PREFIX)
        self._replay_gate()

    ##############################
    #            Units           #
    ##############################

    def unit_sources(self):
        sources = super().unit_sources()
        return sources + [(GATE_PRIORITY, self._next_gate_job)] if self.gate is not None else sources

    def gate_unit(self):
        """ The unit of the next pass of the gate of the session : `gate:{session}`, then `gate:{session}#{n}` """
        prefix = '{}{}'.format(GATE_PREFIX, self.session.id)
        passes = sum(1 for record in self.gate_log.records() if record['id'] == prefix or record['id'].startswith(prefix + '#'))
        return prefix if not passes else '{}#{}'.format(prefix, passes)

    def gate_queue(self):
        """ The `GateQueue` of the conversation (see `context.py`) """
        names, ids = self._people()
        return gate_queue(
            self.store, self.gate_log, layers = self.layers, prompts = self._writer_prompts(), agent = self.agent,
            people = names, ids = ids, caps = self.caps, names = self.names, dry_run = self.dry_run,
            session = self.session.id, counter = self.token_counter().count_text, card_lines_tokens = self.card_lines_tokens
        )

    def _next_gate_job(self):
        """ `(key, job, callback)` of the next unit of the gate of the closed session — the cards, then a batch of lines,
            then the confirmations — `None` : nothing left (under `exclusive` : outside of a handover) """
        if self.gate is None or self._gate_failed or not self.session.is_closed: return None
        if self.exclusive and not self._handing_over: return None
        queue = self.gate_queue()
        if queue.empty: return None

        unit, t = self.gate_unit(), self.session.end
        if queue.cards or queue.sealed:
            job = partial(
                self.gate.cards, queue.cards, model = self.model, layers = self._layer_pairs(), levels = queue.levels,
                people = queue.people, lang = self.lang, agent = self.agent, t = t
            )
            return unit, job, partial(self._receive_cards, unit, queue)
        if queue.lines or queue.filtered or queue.described:
            lines   = batch(queue.lines, self.batch_tokens, self.token_counter().count_text)
            state   = self.store.state
            context = GateContext(
                lines = lines, levels = {item.card : queue.levels.get(item.card, None) for item in lines},
                people = queue.people, layers = self._layer_pairs(), t = t, lang = self.lang, agent = self.agent,
                display = self._writer_prompts().display, descriptions = {
                    item.card : state.cards[item.card].description for item in lines if item.card in state.cards
                }
            )
            return unit, partial(self.gate.lines, context, model = self.model), partial(self._receive_lines, unit, context, queue)
        items = confirm_items(
            queue, prompts = get_gate_prompts(self.lang, template = self.gate.template),
            display = self._writer_prompts().display, hidden = hidden_versions(self.store.own.state)
        )
        job   = partial(self.gate.confirm, [item['question'] for item in items], model = self.model,
                        people = queue.people, lang = self.lang, agent = self.agent, t = t)
        return unit, job, partial(self._receive_confirm, unit, items)

    def _receive_cards(self, unit, queue, result):
        """ The levels of the cards : journaled (`None` : the unit failed, see `job_failed`) """
        if result is None: return
        self.gate_log.append({
            'id' : unit, 'unit' : unit, 'kind' : CARDS, 'session' : str(self.session.id), 't' : self.session.end,
            'cards' : list(queue.sealed) + list(result.answers.values()), 'dry_run' : self.dry_run, ** result.to_record()
        })

    def _receive_lines(self, unit, context, queue, result):
        """ The statuses of a batch of lines and the descriptions of `queue` : journaled, then applied """
        if result is None: return
        layers    = dict(context.layers)
        decisions = list(queue.filtered)
        for k, item in enumerate(context.lines):
            status = result.statuses[k]
            decisions.append(decision(item, status if status in layers else None, UNSURE if status == UNSURE else 'llm'))
        hidden   = hidden_versions(self.store.own.state)
        resolved = [
            '{}@{}'.format(d['replaces'], hidden[d['replaces']]) for d in decisions
            if d['layer'] and d.get('replaces', None) and d.get('confirm', None) != PENDING and d['replaces'] in hidden
        ]
        self._journal_gate({
            'id' : unit, 'unit' : unit, 'kind' : PASS, 'session' : str(self.session.id), 't' : context.t,
            'decisions' : decisions, 'resolved' : resolved, 'answers' : result.answers,
            'described' : [asdict(item) for item in queue.described], 'dry_run' : self.dry_run, ** result.to_record()
        })

    def _receive_confirm(self, unit, items, result):
        """ The confirmations : journaled, then applied """
        if result is None: return
        confirmations = []
        for item in items:
            answer = result.answers.get(item['key'], {}).get('answer', False)
            confirmations.append({** {k : v for k, v in item.items() if k != 'question'}, 'answer' : answer})
        hides  = lambda answer: [
            '{}@{}'.format(c['replaces'], c['version']) for c in confirmations
            if c['answer'] == answer and c['replaces'] and c['version'] is not None
        ]
        self._journal_gate({
            'id' : unit, 'unit' : unit, 'kind' : CONFIRM, 'session' : str(self.session.id), 't' : self.session.end,
            'confirmations' : confirmations, 'resolved' : hides(True), 'kept' : hides(False), 'dry_run' : self.dry_run,
            ** result.to_record()
        })

    def _journal_gate(self, record):
        """ Journals `record`, then applies it (never in a dry run) """
        self.gate_log.append(record)
        if not self.dry_run: self._apply_gate(record)

    def _apply_gate(self, record):
        apply_effects(
            record, self.store, allowed = self._allowed, conv_id = self.conv.id, directory = self.conv.directory,
            agent_card = agent_card_name(self.agent), prompts = self._writer_prompts(), grouping = self.grouping()
        )

    def _allowed(self, move):
        return move_allowed(
            move, self.store, self.gate_log, layers = self.layers, resolve = self._writer_prompts().resolve,
            dry_run = self.dry_run, session = self.session.id
        )

    def _layer_pairs(self):
        return [(layer.name, layer.access) for layer in self.layers]

    def _writer_prompts(self):
        return get_writer_prompts(self.lang, agent = self.agent)

    def _people(self):
        """ `(names, ids)` of the people of the sessions written since the last pass of the gate : `names` the authors of
            their messages (shown to the gate), `ids` their participants (terms of the filter only) — and the authors of
            the sessions of the other conversations this one may read (`conversations.audience`) ended since the session
            before them : what they show (e.g. their summaries) may reach a line here, never their people """
        sessions = [str(session_id) for session_id in self.conv.session_ids]
        if str(self.session.id) not in sessions: sessions.append(str(self.session.id))
        gated = [sessions.index(record['session']) for record in self.gate_log.records() if record.get('session', None) in sessions]
        start = max(gated) if gated else 0
        names, ids = [], []
        for session_id in sessions[start :]:
            session = self.get_session(session_id)
            if session is None: continue
            ids   += [str(p) for p in getattr(session, 'participants', ())]
            names += [str(msg.user) for msg in session.messages if msg.role == 'user' and msg.user]
        names = list(dict.fromkeys(names))
        ids  += self._readable_people(sessions[start - 1] if start > 0 else None)
        return names, [i for i in dict.fromkeys(ids) if i not in names]

    def _readable_people(self, before = None):
        """ The names of the authors of the sessions of the conversations this one may read, ended since the end of its
            session `before` (`None` : all of them) """
        session = self.get_session(before) if before is not None else None
        since   = session.end if session is not None else None
        readers = audience_of(self.conv) or ()
        names   = []
        for source in readable_sources(self.conv):
            sessions = [info['id'] for info in closed_sessions(source, since = since)]
            if sessions: names += speaker_names(source, sessions, exclude = readers)[0]
        return names

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        super().load()
        self._replay_gate()

    def _replay_gate(self):
        """ The records whose effects are not in the stores applied again (no LLM call) : a failure fails the gate """
        if self.gate_log is None or self.dry_run: return
        try:
            for record in self.gate_log.records(dry_run = False):
                if unapplied(record, self.store):
                    logger.info('[cards] The gate record {} is applied again (no LLM call)'.format(record['unit']))
                    self._apply_gate(record)
        except Exception:
            logger.error('[cards] The records of the gate of {} failed to apply'.format(self.conv.id), exc_info = True)
            self._gate_failed = True

    def surface(self):
        surface = super().surface()
        summary = gate_surface(self.gate_log.records()) if self.gate_log is not None and self.publish is not None else None
        if summary is not None: surface['cards_gate'] = summary
        if self.exclusive: surface['cards_occupant'] = self.layer_set.occupant
        return surface

    @classmethod
    def release_directory(cls, directory):
        """ Forgets the logs of the gate of the stores of `directory` """
        for owner in owner_directories(directory):
            store = CardStore.opened(owner)
            if store is not None: GateLog.release_store(store)
        super().release_directory(directory)
