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
    `CardToolkit` : the tools of the card writer as **one** `Toolkit` — the state they share (a
    **working copy** of the state the writer was shown, the operations, the rounds) and the protocol of
    its review loop, given as is to `BaseLLM.infer(tools = [toolkit])` :

        tools       the `CardTool`s of `cards/tools/` (`write`, `edit`, `plan`, `reschedule`, `cancel`,
                    `before`, `after`), bound to the toolkit, in prompt order
        bindings()  the turns `T1…` (`TurnRef` : `T1.date`, `T1.month`, `T1.year`) and the agenda
                    entries `A1…` (`AgendaRef`, asked again before each block : an entry planned by the
                    program can be rescheduled by a review). The card names are strings
        finalize()  closes the executed block into a `Round` (the operations it made, the state
                    before / after it, see `review.py`), ends the loop by the stop rule
                    (`review.stop_after`), else gives its output (`review.format_feedback`) — a block
                    cut by `max_new_tokens` (`continue_truncated`) being continued by the next one
                    (`review.format_continuation`), its parts reviewed as a whole (`block`)
        lead / tools_format / profile   the forced start of a review block (`prompts.review_start`, or
                    `prompts.continue_start` after a cut block), the
                    `python_tools` section (`prompts.tools` : the API, the rules, the example), the
                    profile `expressions` — whose plain strings are read as f-strings whose fields may
                    call the pure tools (the dates : a forgotten `f` never leaves a literal
                    `{after(T1, 'month')}` in a card)

    Each call is validated by its tool (`CardTool.operation` : `duplicate`, evidence, then its own
    checks) and recorded as an `Operation` ; an accepted one is applied to the working copy (the model
    reads the result of its calls in the output of the review loop) and gets its `rank` (its journal id
    at the commit). A rejection is a `CardError` (the error of its statement, `'{code} : {message}'`)
    recorded with the operation. The summary a tool logs is shown in the output of the block.

    The identity card is written under its displayed name (`prompts.agent_card`, the slug of the agent's
    name) : the calls resolve it to its name in the store (`agent`), the summaries and errors keep the
    name the model wrote.

    **The scope of the pass** (`scope.py`, `CardScope`) : a `write` / `edit` (or an agenda tool) out of the
    cards the pass may write — out of the family it owns, or in a family hidden to it — is rejected `owned`
    (`check_owned`) before the own checks of the tool. `tools` restricts the tools offered (their names, e.g.
    without the agenda).
"""

from dataclasses import dataclass, field

from utils.translation import Translation, get_translation
from ....tools import EXPRESSIONS, Toolkit
from ...utils import DEFAULT_AGENT
from ...utils.units import ExcerptTurn
from ..card import Operation, CardError
from ..scope import CardScope
from ..special import get_special
from ..themes import canonical_themes
from .review import Round, check_round, format_continuation, format_feedback, stop_after
from ..tools import card_tool_classes, apply_operation
from ..tools.write import MAX_NAME_LENGTH, SLUG_LENGTH, single_week

@dataclass(frozen = True, repr = False)
class TurnRef(ExcerptTurn):
    """ A turn `T3` of a program : an `ExcerptTurn` whose subscript (`T3[:7]`, a model reaching for
        « the month of the message ») is an error telling what to use (`hint`) """
    hint    : str   = field(default = None, compare = False)

    def __getitem__(self, key):
        raise TypeError(self.hint.format(self.var))

@dataclass(frozen = True)
class AgendaRef:
    """ A pre-bound agenda entry of a program (`A2`) """
    var : str

    def __repr__(self):
        return self.var

class CardToolkit(Toolkit):
    """
        Arguments :
            - state : the `CardState` the writer is shown (default special cards included)
            - unit  : the `Unit` consolidated (its turns, its time zone, its id)
            - shown : the names of the cards shown in full (a `write` on another existing card is an
              `unseen_write`)
            - prompts   : the `WriterPrompts` (the language, the rendering of the cards and the output)
            - agent : the name of the agent (in the error messages)
            - max_rounds    : the maximal number of executed blocks (the stop rule, `None` = none)
            - today : the ISO day of the unit (the checks of the output, see `review.check_round`)
            - diff_context  : the unchanged lines kept around each change of a card in the output of
              a block (`review.format_feedback`), `None` = the whole card
            - scope     : the `CardScope` of the pass (the cards it may write), `None` : the main scope
            - tools     : the names of the tools offered (`None` : every `CardTool` offered by default)
            - partial   : the names of the cards of `shown` shown by a view (a part of their lines : an `edit` is
              accepted, a `write` is an `unseen_write`)
            - slug_length   : the longest slug of a child written by `write` (`None` : the class's)
            - people    : `{card : (key, name)}`, the cards of the members of a room (the `hearsay` check of the review,
              see `review.check_round`), `None` : a DM
            - variables : the variables of the writer (`writer_agent`, `writer_family`, …), rendered in the output of a
              block when its texts use them (`review.format_feedback`)
    """
    name    = 'cards'
    profile = EXPRESSIONS
    # the names of the evidence of a program (`T1…` : the turns of the excerpt), the prefix of its comments
    # resuming a cut block (`# T3 : …`, see `review.last_processed_turn`)
    ref_prefix  = 'T'
    # whether the review warns of the dates relative to the unit (« hier », « la semaine prochaine »), the longest
    # name of a root written by `write`, and the longest slug of a child (its name without the name of its parent)
    relative_dates  = True
    name_length = MAX_NAME_LENGTH
    slug_length = SLUG_LENGTH
    implicit_fstrings   = True
    # a block cut by `max_new_tokens` is executed by the loop, then continued (`finalize`)
    continue_truncated  = True
    # the messages shared by the tools (the validation of a call)
    messages    = {
        'duplicate'         : Translation(
            fr = 'cette instruction a déjà été appliquée : ne répète pas une instruction ✓',
            en = 'this statement has already been applied: do not repeat a ✓ statement'
        ),
        'missing_evidence'  : Translation(fr = 'il manque `evidence=[Tn, …]`', en = '`evidence=[Tn, …]` is missing'),
        'bad_evidence'      : Translation(
            fr = '`evidence` doit être une liste de messages, ex. [T1, T3], reçu {value!r}',
            en = '`evidence` must be a list of messages, e.g. [T1, T3], got {value!r}'
        ),
        'unknown_turn'      : Translation(fr = "pas un message de l'extrait : {values}", en = 'not a message of the excerpt: {values}'),
        'turn_subscript'    : Translation(
            fr = '{0} est un message, pas une date : utilise {0}.date, {0}.month ou {0}.year',
            en = '{0} is a message, not a date: use {0}.date, {0}.month or {0}.year'
        )
    }

    def __init__(self, state, unit, *, shown, prompts, agent = DEFAULT_AGENT, max_rounds = None, today = None,
                 diff_context = None, scope = None, tools = None, partial = (), slug_length = None, people = None,
                 variables = None):
        self.base       = state
        self.state      = state.copy()
        self.unit       = unit
        self.shown      = list(shown)
        self.partial    = set(partial)
        if slug_length is not None: self.slug_length = slug_length
        self.prompts    = prompts
        self.agent      = agent
        self.max_rounds = max_rounds
        self.today      = today
        self.diff_context   = diff_context
        self.scope      = scope if scope is not None else CardScope()
        self.people     = dict(people or {})
        self.variables  = dict(variables or {})

        self.created    = set()     # the cards written by the program (visible to it)
        self.operations = []        # every call, accepted or rejected, in order
        self.rounds     = []        # the closed `Round`s
        self.outputs    = []        # the output shown after each round (`None` : the last one)

        self.turns  = {ref.var : ref for ref in self.unit_refs(unit)}
        self._rank      = 0
        self._before    = state

        super().__init__([tool(self) for tool in tool_classes(tools)])

    @property
    def lang(self):
        return self.prompts.lang

    @property
    def tz(self):
        return self.unit.tz

    @property
    def t(self):
        """ The time of the operations : the end of the unit (never the clock) """
        return self.unit.t_end

    @property
    def lead(self):
        """ The forced start of the next block : the continuation of a cut block, else a review """
        if self.rounds and self.rounds[-1].truncated: return self.prompts.continue_start
        return self.prompts.review_start

    @property
    def speakers(self):
        """ `{turn : key}` : the authors of the user turns of the unit (`ExcerptTurn.speaker`) """
        return {var : ref.speaker for var, ref in self.turns.items() if ref.speaker is not None}

    @property
    def tools_format(self):
        return self.prompts.tools

    @property
    def accepted(self):
        return [op for op in self.operations if op.accepted]

    @property
    def rejected(self):
        return [op for op in self.operations if not op.accepted]

    def __repr__(self):
        return '<CardToolkit unit={} accepted={} rejected={}>'.format(self.unit.id, len(self.accepted), len(self.rejected))

    def unit_refs(self, unit):
        """ The evidence of the programs on `unit`, pre-bound by their names : its turns `T1…` (`TurnRef`) """
        hint = get_translation(self.messages['turn_subscript'], self.lang)
        return [
            TurnRef(** {f : getattr(turn, f) for f in ExcerptTurn.__dataclass_fields__}, hint = hint)
            for turn in unit.turns()
        ]

    def resolve(self, name):
        """ The name in the store of the card `name` written by the model """
        return self.prompts.resolve(name)

    def root(self, name):
        """ The root of the family of the card `name` (of the store, see `CardScope.root`) """
        return self.scope.root(name, self.state, self.prompts.agent_card, self.prompts.user_card_name)

    def parent(self, name):
        """ The direct parent of the card `name` (of the store, see `CardScope.parent`) """
        return self.scope.parent(name, self.state, self.prompts.agent_card, self.prompts.user_card_name)

    def canonical_text(self, text, name):
        """ `text` written into the card `name` (of the store), as recorded : a week written once
            (`single_week`), the themes canonical under the displayed names (`text.canonical_themes`) """
        display = self.prompts.display
        return canonical_themes(single_week(text), display(name), display(self.root(name)))

    def writable(self, name):
        """ Whether the pass may write the card `name` (of the store, see `check_owned`) """
        return self.scope.writable(name)

    def check_owned(self, name):
        """ Rejects (`owned`) a write of the card `name` (of the store) out of the scope of the pass """
        self.scope.check(name, display = self.prompts.display, lang = self.lang)

    def is_visible(self, name):
        """ Whether the card `name` (of the store) is shown to the writer (whole or by a view) or written by its
            program """
        return name in self.shown or name in self.created

    def is_whole(self, name):
        """ Whether the card `name` (of the store) is shown whole to the writer or written by its program (a
            `write` replaces it) """
        return name in self.created or (name in self.shown and name not in self.partial)

    ##############################
    #         Loop hooks         #
    ##############################

    def bindings(self):
        """ The pre-bound names of the next block : the turns, then the agenda entries of the current
            state """
        return {** self.turns, ** {entry_id : AgendaRef(entry_id) for entry_id in self.state.agenda}}

    def finalize(self, tool_round):
        """ Closes the executed block (its `Round`) : the end of the loop (`stop_after`, a successful review
            whose added lines raise a point to check being reviewed too), else its output — the request to
            continue a cut block (`format_continuation`), the review of a whole one """
        round_ = self.block(self.close_round(
            tool_round.program, truncated = tool_round.truncated, dropped = tool_round.dropped
        ))
        checked = round_.is_review and not round_.truncated and bool(
            check_round(round_, self.prompts, today = self.today, relative = self.relative_dates, people = self.people, speakers = self.speakers)
        )
        tool_round.stop = self.max_rounds is not None and stop_after(round_, self.max_rounds, checked = checked)
        if tool_round.stop: return

        if round_.truncated:
            tool_round.output = format_continuation(round_, self.prompts, prefix = self.ref_prefix)
        else:
            tool_round.output = format_feedback(
                round_, self.prompts, tz = self.tz, today = self.today, diff_context = self.diff_context,
                relative = self.relative_dates, people = self.people, speakers = self.speakers, variables = self.variables
            )
        self.outputs.append(tool_round.output)

    def close_round(self, program, *, truncated = False, dropped = None):
        """ Closes the executed block `program` (an interpreted `Program`) : its `Round` (the
            operations it made, the state before / after it) ; `truncated` : cut by `max_new_tokens`
            (`dropped` : its incomplete last statement), the next block being its continuation """
        start   = sum(len(r.operations) for r in self.rounds)
        current = self.state.copy()
        last    = self.rounds[-1] if self.rounds else None
        round_  = Round(
            index = len(self.rounds), program = program, operations = self.operations[start :],
            before = self._before, after = current, truncated = truncated, dropped = dropped,
            first = last.first if last is not None and last.truncated else None
        )
        self.rounds.append(round_)
        self._before = current
        return round_

    def block(self, round_):
        """ The whole block of which `round_` is the last part : itself, or a `Round` spanning its parts
            (the programs of the earlier ones, their operations, the state before the first one) """
        if round_.first == round_.index: return round_
        parts = self.rounds[round_.first : round_.index]
        return Round(
            index = round_.index, program = round_.program, previous = [part.program for part in parts],
            operations = [op for part in parts for op in part.operations] + round_.operations,
            before = parts[0].before, after = round_.after, truncated = round_.truncated, dropped = round_.dropped,
            first = round_.first
        )

    def records(self):
        """ The rounds as recorded in the decision of the unit : `[{index, code, output, program}]` (+
            `truncated` / `dropped` for a cut block) """
        return [{
            'index' : round_.index,
            'code'  : round_.program.code,
            'output'    : self.outputs[round_.index] if round_.index < len(self.outputs) else None,
            'program'   : round_.program.to_record(),
            ** ({'truncated' : True, 'dropped' : round_.dropped} if round_.truncated else {})
        } for round_ in self.rounds]

    ##############################
    #  Operations (`CardTool`)   #
    ##############################

    def record(self, op, target, args, evidence, *, reason = None):
        """ Records the call `op` on `target` (its `args`, its `evidence`) : a new `Operation` """
        if not isinstance(evidence, (list, tuple)) and evidence is not None: turns = [evidence]
        else: turns = list(evidence or [])

        operation = Operation(
            op  = op,
            target  = target,
            args    = _jsonable(args),
            evidence    = _jsonable(turns),
            messages    = [turn.message for turn in turns if isinstance(turn, ExcerptTurn)],
            reason  = reason,
            round   = len(self.rounds)
        )
        self.operations.append(operation)
        return operation

    def resolve_evidence(self, evidence):
        """ `evidence` with the turns named by a string (`"T1"`, a turn written between quotes) read as the turns """
        if not isinstance(evidence, (list, tuple)): return evidence
        return [self.turns.get(item.strip(), item) if isinstance(item, str) else item for item in evidence]

    def validate(self, op, evidence):
        """ The shared checks of a call : a call identical to an accepted one is a `duplicate`, then
            its `evidence` (a non-empty list of turns of the excerpt, a user turn expected) """
        if any(other.accepted and other.key == op.key for other in self.operations if other is not op):
            raise self.error('duplicate')
        if evidence is None or (isinstance(evidence, (list, tuple)) and not evidence):
            raise self.error('missing_evidence')
        if not isinstance(evidence, (list, tuple)):
            raise self.error('bad_evidence', value = evidence)
        turns = list(self.turns.values())
        bad   = [turn for turn in evidence if turn not in turns]
        if bad: raise self.error('unknown_turn', values = bad)
        if not any(turn.role == 'user' for turn in evidence): op.warnings.append('no_user_turn')

    def check_special(self, name, op, evidence):
        """ The policy of the special card at the root of the family of `name` (if it is one) on the
            operation `op` """
        special = get_special(self.root(name))
        if special is not None:
            special.check(op, evidence if isinstance(evidence, (list, tuple)) else [], self)

    def reject(self, op, error):
        """ Marks `op` as rejected by the `CardError` `error`, whose message is resolved in the language
            of the prompts (the error of the statement) """
        error.message = error.get_message(self.lang)
        op.reject(error, self.lang)

    def apply(self, op):
        """ Applies the accepted `op` to the working copy (the `apply` of its tool) : `(changed object,
            details | None)` ; a `CardError` rejects it """
        try:
            result = apply_operation(self.state, op, t = self.t, unit = self.unit.id, base = self.base)
        except CardError as error:
            self.reject(op, error)
            raise
        op.rank     = self._rank
        self._rank += 1
        return result

    def error(self, code, ** kwargs):
        """ The `CardError` `code` of the shared messages (in the language of the prompts) """
        return CardError(code, get_translation(self.message(code, ** kwargs), self.lang))

    ##############################
    #         Description        #
    ##############################

    @classmethod
    def describe(cls, tools = None):
        """ What defines the tools for the model (json-able : their stubs, descriptions and messages,
            the shared messages, those of the special cards), e.g. for the `prompt_version` ; `tools` : the
            names of the tools offered (`None` : all) """
        from ..special import special_cards

        tools = {tool.name : tool(None).to_record() for tool in tool_classes(tools)}
        return {
            'tools'     : tools,
            'messages'  : {k : v.to_dict() for k, v in cls.messages.items()},
            'special'   : {
                card.name : {k : v.to_dict() for k, v in card.messages.items()} for card in special_cards()
            }
        }

def tool_classes(names = None):
    """ The `CardTool` classes named `names` (`None` : those offered by default, `CardTool.offered`), in prompt order """
    classes = card_tool_classes()
    if names is None: return [tool for tool in classes if tool.offered]
    unknown = set(names) - {tool.name for tool in classes}
    if unknown: raise ValueError('Unknown card tool(s) : {}'.format(sorted(unknown)))
    return [tool for tool in classes if tool.name in names]

def _jsonable(value):
    """ The arguments as recorded : json-able values kept, anything else as its `repr` (a turn :
        `'T3'`, an agenda entry : `'A2'`) """
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    if isinstance(value, dict): return {k : _jsonable(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)): return value
    return repr(value)
