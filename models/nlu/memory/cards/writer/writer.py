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
    `CardWriter` : a **writing pass** of the `cards` memory — a `MemoryTask` turning a consolidation unit into
    operations on the cards (`write`, `edit`, the agenda), written by the model as a Python program, then reviewed. It
    produces, it never writes : the writer face commits its result.

    **A pass** : the main pass (`name = MAIN`) or a named one (a lens, `lens.py` ; the documents pass), with its texts
    (`template`, see `prompts.get_prompts`), its tools (`tools`), the passes it waits for on a unit (`after`) and its
    **scope** (`scope.py`, built from `family` / `hidden`) : the cards it sees, shows, lists, links and writes. The
    prompt data beyond the cards are its **blocks** (`ContextBlock`, the variable `writer_{name}`), none for the main
    pass. Its key on a unit (`pass_key`) is the id of the unit (main), else `{unit}~{name}`.

    1. `context(unit, store, embedder)` (in the worker) : a snapshot of the store (the special cards created at their
       first need added), then the cards shown in full (`select`) — the anchors of its scope, the cards named in the
       excerpt, then the nearest ones by embedding (from `min_score`, within `margin` of the nearest one, within
       `max_shown` cards and `max_shown_tokens`). A card longer than `view_tokens` is shown by its view
       (`store/views.py`) : the pass may `edit` it, never replace it with `write`. An anchor is whole, but without its
       pointers with `anchor_pointers = False` (the index lists its children) and within `anchor_tokens` (by its view).
       The prompt is kept within the budget of the model (`fit`, `prompt_budget`) : the shown cards are dropped first,
       then the blocks reduced, then the least recently updated lines of the index (`trimmed` ; with `index_relevance`,
       the entries farthest from the unit).
    2. `run(context, model)` : **one** `infer` whose tool loop is the review loop (`program_kwargs`, `CardToolkit`) —
       the program forced and greedy, each closed block run by the interpreter on a working copy, its output read by
       the model in the same message before its review block. A block cut by `max_new_tokens` is continued by the next
       one. The loop stops on a review without statement, a review whose statements all succeed, after `max_rounds`
       blocks, or before a pass whose prompt exceeds the budget (`budget_stopped`).
    3. the `WriteResult` : every operation (accepted with its rank, or rejected with its error), the blocks and their
       outputs, the cards shown and their versions, the model, `prompt_version`, the latency and tokens. Its record is
       the **decision** of the unit : its accepted operations are self-contained, committed again without LLM.

    The agent : its name in the prompts is the `agent_name` of the task, else the agent of the unit, else
    `DEFAULT_AGENT` ; its identity card is shown under the slug of that name (`special.agent_card_name`).
"""

import time
import logging

from functools import partial
from dataclasses import dataclass, field, fields
from typing import Any, Callable

from utils.text import format_text
from ...utils import SCORE_DECIMALS, MemoryTask, TokenCounter, dates, last_user_name, render_excerpt
from ....tools import PYTHON
from ..card import AGENDA, Operation
from ..family import CardFamily
from ..scope import CardScope
from .toolkit import CardToolkit
from .prompts import get_prompts
from ..agenda import recent_entries
from ..render import index_within, render_index, render_card, render_agenda
from ..people import participants as unit_participants
from ..special import pinned_names
from ..tools.write import SLUG_LENGTH
from ..store.views import RECENT, VIEW_TOKENS, card_view, line_scores, pointer_lines

logger = logging.getLogger(__name__)

# the name of the main pass (the other passes are named by a string)
MAIN    = None

# the separator of the key of a pass on a unit : `{unit}{KEY_SEP}{name}`
KEY_SEP = '~'

# the tokens of the prompt not measured by `CardWriter.fit` (the chat template, the stubs of the API in
# the `python_tools` section, the rendering of the variables) : an over-estimate is harmless
_PROMPT_MARGIN  = 600

# the forced start of the program, and the end of a block
ANSWER_START    = '```python\n'
FENCE           = '```'

def program_kwargs(toolkit, max_rounds):
    """ The kwargs of an `infer` whose answer is a forced Python program run by `toolkit` (its tool loop the review
        loop, at most `max_rounds` blocks) """
    return {
        'tools' : [toolkit], 'tool_mode' : PYTHON, 'max_tool_rounds' : max_rounds, 'answer_start' : ANSWER_START,
        'add_answer_start' : True, 'stop_words' : [FENCE]
    }

def pass_key(unit, name = MAIN):
    """ The key of the pass `name` on the unit `unit` (its id) : the unit for the main pass, else `{unit}~{name}` """
    return str(unit) if name is MAIN else '{}{}{}'.format(unit, KEY_SEP, name)

@dataclass
class ContextBlock:
    """ A block of the prompt of a pass beyond the cards : its text (the variable `writer_{name}`), its
        reduction when the prompt exceeds its budget (`trim` : `() -> text`, `trim_key` : its key in
        `trimmed`, `None` : the block stays whole), its statistics (recorded with the result, e.g.
        `diff_lines`) """
    name    : str
    text    : str   = ''
    trim    : Callable  = field(default = None, repr = False)
    trim_key    : str   = None
    stats   : dict  = field(default_factory = dict)

@dataclass
class WriterContext:
    """ What the writer of a unit is given (built in the worker, see `CardWriter.context`) """
    unit    : Any
    state   : Any       # the `CardState` snapshot (default special cards included)
    shown   : list      # the names of the cards shown, the anchors first
    rendered    : dict  # `{name : rendering}` of the shown cards
    prompts : Any       # the `WriterPrompts`
    user_name   : str
    agent   : str       # the name of the agent in the prompts
    index   : str       # the rendered prompt data
    agenda  : str
    excerpt : str
    # the embedding neighbours of `select` and their scores (shown or under `min_score`) : `{name : score}`
    neighbours  : dict  = field(default_factory = dict)
    # what `fit` dropped to keep the prompt within its budget : `{'cards' : [names], 'index' : n, ...}`
    trimmed : dict  = field(default_factory = dict)
    # the scope of the pass (its variables), and its blocks `{name : ContextBlock}`, in reduction order
    scope   : Any   = None
    blocks  : dict  = field(default_factory = dict)
    # `{name : the lines not shown}` of the shown cards shown by a view (a part of their lines)
    partial : dict  = field(default_factory = dict)
    # the cards of the index in the order its entries are kept by `fit` (empty : the shown cards, then the most
    # recently updated ones)
    index_order : list  = field(default_factory = list)
    # the members of a unit of a room and their cards of a person (`people.Participant`, empty : a DM)
    participants    : list  = field(default_factory = list)

    @property
    def tz(self):
        return self.unit.tz

    @property
    def today(self):
        """ The ISO day of the unit (its end) """
        return dates.format_iso(self.unit.t_end, 'day', tz = self.tz)

    @property
    def cards(self):
        """ The rendered shown cards, in order """
        return '\n\n'.join(self.rendered[name] for name in self.shown)

    @property
    def variables(self):
        """ The variables of the frame (`system`) and of the API (`python_tools`) """
        return {
            'writer_user' : self.user_name, 'writer_agent' : self.agent, 'writer_agent_card' : self.prompts.agent_card,
            ** ({'writer_room_card' : self.prompts.user_card_name} if self.prompts.is_group else {}),
            ** (self.scope.variables(self.prompts) if self.scope is not None else {})
        }

    @property
    def people(self):
        """ `{card : (key, name)}` : the cards of the members of a room (`participants`) """
        return {participant.card : (participant.key, participant.name) for participant in self.participants}

@dataclass
class WriteResult:
    """ The result of the writer on a unit (see the module docstring) ; `base` / `prompts` : the live
        snapshot the writer worked on and its prompts (never recorded) """
    unit    : str
    operations  : list  = field(default_factory = list)
    rounds  : list  = field(default_factory = list)     # [{index, code, output, program}]
    shown   : dict  = field(default_factory = dict)     # {name : version}
    neighbours  : dict  = field(default_factory = dict) # see `WriterContext.neighbours`
    model   : str   = None
    prompt_version  : str   = None
    lang    : str   = None
    tz      : str   = None
    user_name   : str   = None
    agent   : str   = None                              # the given name of the agent (`None` : none)
    latency : float = None
    n_input_tokens  : int   = None
    n_output_tokens : int   = None
    # a block was cut by `max_new_tokens` (then continued, see `CardToolkit.continue_truncated`)
    truncated   : bool  = False
    # the review loop stopped before a review whose prompt exceeded the budget of the model : the
    # blocks already executed are kept (recorded when set)
    budget_stopped  : bool  = field(default = False, metadata = {'optional' : True})
    trimmed : dict  = field(default_factory = dict, metadata = {'optional' : True})  # see `WriterContext.trimmed`
    # the pass that wrote it (`None` : the main one), and the lines (+ / -) of the diff it was shown (a lens)
    pass_name   : str   = field(default = None, metadata = {'optional' : True})
    diff_lines  : int   = field(default = None, metadata = {'optional' : True})
    # `{name : the lines not shown}` of the cards shown by a view (see `WriterContext.partial`)
    partial : dict  = field(default_factory = dict, metadata = {'optional' : True})
    # the kind of the conversation of a unit of a room (`group`, `None` : a DM), and its members `[[key, name, card]]`
    # (their cards bound to them by the commit of the main pass, see `people.py`)
    kind    : str   = field(default = None, metadata = {'optional' : True})
    people  : list  = field(default_factory = list, metadata = {'optional' : True})
    base    : Any   = field(default = None, repr = False, metadata = {'recorded' : False})
    prompts : Any   = field(default = None, repr = False, metadata = {'recorded' : False})

    @property
    def accepted(self):
        return [op for op in self.operations if op.accepted]

    @property
    def rejected(self):
        return [op for op in self.operations if not op.accepted]

    def to_record(self):
        """ The decision of the unit (json-able) : `id = write:{unit}`, then its recorded fields (an
            `optional` one only when set : neither `None`, `False` nor empty) """
        record = {'id' : 'write:{}'.format(self.unit)}
        for f in fields(self):
            value = getattr(self, f.name)
            if not f.metadata.get('recorded', True) or (f.metadata.get('optional', False) and _unset(value)): continue
            if f.name == 'operations': value = [op.to_record() for op in value]
            record[f.name] = dict(value) if isinstance(value, dict) else value
        return record

    @classmethod
    def from_record(cls, record):
        values = {k : v for k, v in record.items() if k in cls.__dataclass_fields__ and k != 'operations'}
        return cls(** values, operations = [Operation.from_record(op) for op in record.get('operations', [])])


class CardWriter(MemoryTask):
    """
        Arguments :
            - name      : the name of the pass (`MAIN` : the main pass), a string without `KEY_SEP` otherwise
            - template  : its texts (a task of the prompt templates, or `{key : {lang : text}}`, see
                          `prompts.get_prompts`), `None` : the texts of the writer
            - family    : the `CardFamily` the pass owns (or its configuration, see `CardFamily.build`),
                          `None` : the main pass
            - hidden    : the `CardFamily`s owned by the other passes, given by the memory (never configured)
            - tools     : the names of its tools (`None` : every tool of the writer)
            - max_new_tokens    : generation budget of one block (the program or a review)
            - max_rounds    : the maximal number of executed blocks (the program + the reviews)
            - max_shown     : the maximal number of cards shown in full (the anchors excluded)
            - min_score     : the score from which an embedding neighbour is shown (0.5 keeps 97 % of the
                              cards the unit edits, for half the cards)
            - margin        : a neighbour is shown only within `margin` of the nearest one (0.08 keeps the
                              same cards edited, for 16 % fewer cards shown), `None` = none
            - max_shown_tokens  : their token budget (estimated, see `TokenCounter`), `None` = none
            - view_tokens   : a card longer than it (the anchors excepted) is shown by its view (see `store/views.py`),
                              `None` = whole
            - anchor_pointers   : whether an anchor is shown with its pointers to its children (`False` : without them,
                              the index listing its children — a `write` on it is then `unseen_write`)
            - anchor_tokens : an anchor longer than it is shown by its view (its lines nearest to the unit),
                              `None` = whole
            - index_relevance   : whether the index, once trimmed by `fit`, keeps the cards shown then the entries
                              nearest to the unit (`False` : the cards shown then the most recently updated ones)
            - agenda_past   : the agenda of the pass shows the planned entries to come and those over for at most
                              `agenda_past` days before the day of the unit, the older ones counted by a closing line
                              (`None` : every planned entry)
            - recent        : the quota of the most recent lines of a view
            - slug_length   : the longest slug of a child written by `write`
            - max_turn_chars    : a longer message of the excerpt is truncated
            - diff_context  : the unchanged lines kept around each change of a card in the output of a
                              block (`review.format_feedback`), `None` = the whole card
            - feedback_tokens   : the estimated size of the output of a block (`review.format_feedback`)
            - review_tokens : the reserve of the first review pass over the prompt of the program
                              (the program and its output, in the same message), `None` = derived :
                              `max_new_tokens + feedback_tokens` (see `prompt_budget`)
            - kwargs    : see `MemoryTask` (`model`, `lang` : the language of the prompts when the unit
              has none, `agent_name`)
    """
    # the passes whose decision on a unit this pass waits for (their names)
    after   = ()

    def __init__(self,
                 *,
                 name   = MAIN,
                 template   = None,
                 family = None,
                 hidden = (),
                 tools  = None,
                 max_new_tokens = 1536,
                 max_rounds = 3,
                 max_shown  = 6,
                 min_score  = 0.5,
                 margin = 0.08,
                 max_shown_tokens   = 2400,
                 view_tokens    = VIEW_TOKENS,
                 anchor_pointers    = True,
                 anchor_tokens  = None,
                 index_relevance    = False,
                 agenda_past    = None,
                 recent     = RECENT,
                 slug_length    = SLUG_LENGTH,
                 max_turn_chars = 6000,
                 diff_context   = 1,
                 feedback_tokens    = 1024,
                 review_tokens  = None,
                 ** kwargs
                ):
        super().__init__(max_new_tokens = max_new_tokens, ** kwargs)
        if max_rounds < 1: raise ValueError('`max_rounds` must be >= 1, got {}'.format(max_rounds))
        if name is not MAIN and (not isinstance(name, str) or not name or KEY_SEP in name):
            raise ValueError('The name of a pass is a non-empty string without {!r}, got {!r}'.format(KEY_SEP, name))

        self.name   = name
        self.template   = template
        self.scope  = CardScope(family = CardFamily.build(family) if family is not None else None, hidden = hidden)
        self.tools  = tuple(tools) if tools is not None else None
        self.max_rounds = max_rounds
        self.max_shown  = max_shown
        self.min_score  = min_score
        self.margin = margin
        self.max_shown_tokens   = max_shown_tokens
        self.view_tokens    = view_tokens
        self.anchor_pointers    = bool(anchor_pointers)
        self.anchor_tokens  = anchor_tokens
        self.index_relevance    = bool(index_relevance)
        self.agenda_past    = agenda_past
        self.recent     = recent
        self.slug_length    = slug_length
        self.max_turn_chars = max_turn_chars
        self.diff_context   = diff_context
        self.feedback_tokens    = feedback_tokens
        self.review_tokens  = review_tokens

        self._counter   = TokenCounter()

    @property
    def family(self):
        """ The `CardFamily` owned by the pass (`None` : the main pass) """
        return self.scope.family

    @property
    def hidden(self):
        return self.scope.hidden

    @property
    def label(self):
        """ The prefix of its logs """
        return 'writer' if self.name is MAIN else 'writer {}'.format(self.name)

    def __repr__(self):
        return '<CardWriter max_rounds={} max_shown={}>'.format(self.max_rounds, self.max_shown)

    def key(self, unit):
        """ The key of the pass on the unit `unit` (its id, see `pass_key`) """
        return pass_key(unit, self.name)

    def get_prompts(self, lang = None, agent = None, kind = None):
        """ The prompts in `lang` for the agent `agent` (the name given to the unit, overridden by the
            task's `agent_name`), for a unit of a conversation of kind `kind` (a room : its texts) """
        return self.prompts_for(lang or self.lang, self.agent_name or agent, kind)

    def prompts_for(self, lang, agent, kind = None):
        """ The prompts of a recorded result (its `lang`, its `agent`, its `kind` : the commit of a decision again) """
        if self.template is None: return get_prompts(lang, agent = agent, kind = kind)
        return get_prompts(lang, agent = agent, template = self.template, kind = kind)

    def base(self, store, user_name, prompts):
        """ The state the pass works on (`CardScope.snapshot`) """
        return self.scope.snapshot(store, user_name, prompts)

    def describe(self):
        """ What defines the pass for the model beyond its prompts and its tools (the `prompt_version`) : its
            scope (`{}` for the main pass), its anchors and its index when they are not the default ones """
        return {
            ** ({'scope' : self.scope.describe()} if not self.scope.is_main else {}),
            ** ({'anchor_pointers' : False} if not self.anchor_pointers else {}),
            ** ({'anchor_tokens' : self.anchor_tokens} if self.anchor_tokens is not None else {}),
            ** ({'index_relevance' : True} if self.index_relevance else {}),
            ** ({'agenda_past' : self.agenda_past} if self.agenda_past is not None else {})
        }

    def prompt_version(self, prompts, agent = None):
        """ Digest of the texts of `prompts`, of the tools, of the pass and of the agent name : what "same
            prompt" means """
        return self.digest({
            ** prompts.parts(), 'card_tools' : CardToolkit.describe(self.tools), 'agent_name' : self.agent_name or agent,
            ** self.describe(), ** ({'hidden_pointers' : prompts.hidden_pointers} if not self.anchor_pointers else {}),
            ** ({'agenda_hidden' : prompts.agenda_hidden} if self.agenda_past is not None else {})
        })

    ##############################
    #           Write            #
    ##############################

    def job(self, unit, store, *, model, embedder = None):
        """ The function writing `unit` (`WriteResult`), safe to call from a worker : it reads a
            snapshot of `store` (replaced as a whole by its commits) and calls the model """
        return partial(self.write, unit, store, model = model, embedder = embedder)

    def write(self, unit, store, *, model, embedder = None):
        """ The `WriteResult` of `unit` (its context, within the prompt budget of `model`, then `run`) """
        model   = self.get_model(model)
        context = self.context(
            unit, store, embedder = embedder, budget = self.prompt_budget(model),
            counter = TokenCounter(getattr(model, 'tokenizer', None))
        )
        return self.run(context, model)

    def run(self, context, model):
        """ The program and its reviews on `context` : one `infer` call (see the module docstring) """
        t0      = time.time()
        model   = self.get_model(model)
        prompts = context.prompts
        toolkit = self.toolkit(context)

        output = self.infer(
            model,
            context.excerpt,
            lang    = prompts.lang,
            now     = context.unit.t_end,
            timezone    = context.tz,
            ** program_kwargs(toolkit, self.max_rounds),
            ** self.prompt_kwargs(context)
        )
        truncated = sum(round_.truncated for round_ in toolkit.rounds)
        if truncated:
            logger.warning('[{}] unit {} : {} block(s) cut by `max_new_tokens`, continued'.format(self.label, context.unit.id, truncated))
        logger.info('[{}] unit {} : {} operation(s) accepted, {} rejected, {} block(s) ({:.0f} ms)'.format(
            self.label, context.unit.id, len(toolkit.accepted), len(toolkit.rejected), len(toolkit.rounds), 1000 * (time.time() - t0)
        ))
        return WriteResult(
            unit    = self.key(context.unit.id),
            operations  = list(toolkit.operations),
            rounds  = toolkit.records(),
            shown   = {name : context.state.cards[name].version for name in context.shown},
            neighbours  = dict(context.neighbours),
            model   = getattr(model, 'name', None),
            prompt_version  = self.prompt_version(prompts, context.unit.agent),
            lang    = prompts.lang,
            tz      = str(context.tz) if context.tz is not None else None,
            user_name   = context.user_name,
            agent   = self.agent_name or context.unit.agent,
            latency = output.get('latency', None),
            n_input_tokens  = output.get('n_input_tokens', None),
            n_output_tokens = output.get('n_output_tokens', None),
            truncated   = bool(truncated),
            budget_stopped  = bool(output.get('budget_stopped', False)),
            trimmed = dict(context.trimmed),
            pass_name   = self.name,
            partial = {name : n for name, n in context.partial.items() if name in context.shown},
            kind    = getattr(context.unit, 'kind', None),
            people  = [participant.to_record() for participant in context.participants] if self.scope.is_main else [],
            base    = context.state,
            prompts = prompts,
            ** {key : value for block in context.blocks.values() for key, value in block.stats.items()}
        )

    def toolkit(self, context):
        """ The `CardToolkit` of a run on `context` """
        return CardToolkit(
            context.state, context.unit, shown = context.shown, prompts = context.prompts, agent = context.agent,
            max_rounds = self.max_rounds, today = context.today, diff_context = self.diff_context,
            scope = self.scope, tools = self.tools, partial = context.partial, slug_length = self.slug_length,
            people = context.people, variables = context.variables
        )

    def prompt_budget(self, model):
        """
            The token budget of the prompt P of the program (`None` : no budget), such that the first
            review fits in `model` — G being `max_new_tokens` and R the reserve `review_tokens`
            (default : `G + feedback_tokens`, the program and its output) :
                - its prompt within the input budget of the model : `P + R <= max_input_length` (the
                  engine's tokens per forward ; `max_seq_len` with chunked prefill) ;
                - its prompt and its generation within `max_seq_len` : `P + R + G <= max_seq_len`.
            The next reviews are bounded by the loop (`BaseLLM._exceeds_input_budget`)
        """
        new_tokens = self.max_new_tokens or 0
        reserve    = self.review_tokens if self.review_tokens is not None else new_tokens + (self.feedback_tokens or 0)

        budgets = []
        limit   = getattr(model, 'max_input_length', None)
        if limit and limit != float('inf'): budgets.append(limit - reserve)
        seq_len = getattr(model, 'max_seq_len', None)
        if seq_len: budgets.append(seq_len - reserve - new_tokens)
        return max(0, min(budgets)) if budgets else None

    ##############################
    #          Context           #
    ##############################

    def context(self, unit, store, *, embedder = None, shown = None, budget = None, counter = None):
        """ The `WriterContext` of `unit` on the current state of `store` (see the module docstring) ;
            `shown` : the cards to show in full instead of `select` (the anchors are added, the cards out of
            the scope dropped) ; `budget` : the token budget of the prompt (`fit`, measured with `counter`) """
        prompts   = self.get_prompts(unit.lang, unit.agent, getattr(unit, 'kind', None))
        # a room : its card (`user`) is the room's, the members are told their card of a person (`people.py`)
        if prompts.is_group: user_name = prompts.message('room_owner')
        else:                user_name = last_user_name(unit.messages) or prompts.message('default_user')
        state     = self.base(store, user_name, prompts)
        scope     = self.scope
        members   = self.participants(unit, state, prompts) if prompts.is_group else []
        anchors   = set(scope.anchors(state))
        views     = self.viewer(unit, store, state, prompts, embedder = embedder, counter = counter or self._counter)

        rendered, partial = {}, {}
        def render(name):
            if name not in rendered:
                card = state.cards[name]
                view = views(card, anchor = name in anchors)
                if view is not None and len(view) < len(card.lines): partial[name] = len(card.lines) - len(view)
                else: view = None
                pointers = pointer_lines(card, state, prompts) if name in anchors and not self.anchor_pointers else ()
                rendered[name] = render_card(card, prompts, tz = unit.tz, view = view, pointers = pointers)
            return rendered[name]

        neighbours = {}
        if shown is None:
            first = [member.card for member in members if member.exists]
            shown, neighbours = self.select(unit, state, store, render, embedder = embedder, first = first)
        else:
            anchors = scope.anchors(state)
            shown   = anchors + [
                name for name in shown if name not in anchors and name in state.cards and scope.writable(name)
            ]

        agent   = self.get_agent(unit.agent)
        context = WriterContext(
            unit    = unit,
            state   = state,
            shown   = shown,
            rendered    = {name : render(name) for name in shown},
            prompts = prompts,
            user_name   = user_name,
            agent   = agent,
            index   = render_index(scope.index_cards(state), prompts),
            agenda  = self.render_agenda(unit, state, prompts) if scope.writable(AGENDA) else '',
            excerpt = render_excerpt(
                unit, user_name = user_name, agent_name = agent, max_turn_chars = self.max_turn_chars, lang = prompts.lang
            ),
            neighbours  = neighbours,
            scope   = scope,
            blocks  = {block.name : block for block in self.blocks(unit, store, state, prompts, participants = members)},
            partial = {name : n for name, n in partial.items() if name in shown},
            index_order = self.relevance_order(unit, state, store, shown, embedder = embedder) if self.index_relevance else [],
            participants    = members
        )
        return self.fit(context, budget, counter or self._counter) if budget is not None else context

    def render_agenda(self, unit, state, prompts):
        """ The agenda of the prompt of the pass on `unit` : its planned entries, within `agenda_past` days before the
            day of the unit when it is set (the older ones counted by a closing line) """
        entries = list(state.agenda.values())
        if self.agenda_past is None or unit.t_end is None: return render_agenda(entries, prompts, tz = unit.tz)
        kept, hidden = recent_entries(entries, unit.t_end, past = self.agenda_past, tz = unit.tz)
        return render_agenda(kept, prompts, tz = unit.tz, hidden = hidden, hidden_text = prompts.agenda_hidden)

    def viewer(self, unit, store, state, prompts, *, embedder = None, counter = None):
        """ `(card, anchor = False) -> indices | None` : the view of a card longer than `view_tokens` (`None` : the
            whole card), its lines scored by the messages of `unit` (`Unit.query_vectors`, without embedder : its first
            and last lines), its pointers to its children kept — an `anchor` : its lines but its pointers
            (`anchor_pointers = False`), within `anchor_tokens` """
        count   = (counter or self._counter).count_text
        vectors = []
        def scores_of(card):
            if not vectors: vectors.append(
                unit.query_vectors(embedder) if embedder is not None and unit.queries() else None
            )
            return line_scores(store, card, vectors[0]) if vectors[0] is not None else None

        def view(card, anchor = False):
            if anchor and self.anchor_pointers and self.anchor_tokens is None: return None
            pointers = pointer_lines(card, state, prompts)
            if anchor:
                skip  = () if self.anchor_pointers else pointers
                lines = [line for i, line in enumerate(card.lines) if i not in set(skip)]
                over  = self.anchor_tokens is not None and count('\n'.join(lines)) > self.anchor_tokens
                return card_view(
                    card.lines, self.anchor_tokens, count, scores = scores_of(card) if over else None,
                    recent = self.recent, keep = pointers if self.anchor_pointers else (), skip = skip
                )
            if self.view_tokens is None or count('\n'.join(card.lines)) <= self.view_tokens: return None
            return card_view(
                card.lines, self.view_tokens, count, scores = scores_of(card), recent = self.recent, keep = pointers
            )
        return view

    def relevance_order(self, unit, state, store, shown, *, embedder = None):
        """ The names of the cards of the index in the order `fit` keeps them (`index_relevance`) : the cards `shown`,
            then the nearest ones to the messages of `unit`, then the most recently updated ones """
        cards   = self.scope.index_cards(state)
        names   = {card.name for card in cards}
        nearest = [
            name for name, _ in store.search(unit.query_vectors(embedder), k = len(cards), keep = names.__contains__)
        ] if embedder is not None and cards and unit.queries() else []
        recent  = [card.name for card in sorted(cards, key = lambda card: (-(card.updated or 0.), card.name))]
        return list(dict.fromkeys([name for name in shown if name in names] + nearest + recent))

    def participants(self, unit, state, prompts):
        """ The members of the unit of a room and their cards of a person (`people.participants`) : a new card never
            takes the displayed name of a pinned card """
        reserved = [prompts.display(name) for name in pinned_names()]
        return unit_participants(unit, state, reserved = reserved)

    def blocks(self, unit, store, state, prompts, *, participants = ()):
        """ The `ContextBlock`s of the prompt of the pass on `unit`, in reduction order : the members of a unit of a
            room and their cards (`participants`, the variable `writer_participants`), none for a DM """
        if not prompts.is_group: return []
        return [ContextBlock('participants', render_participants(participants, prompts))]

    def select(self, unit, state, store, render, *, embedder = None, first = ()):
        """
            `(shown, neighbours)` : the cards shown in full — the anchors of the scope (the pinned cards, or
            the root of the family), then the cards `first` (the cards of the members of a room) the pass may select,
            then the selectable cards whose name or alias appears in the excerpt (`linkable`), then the nearest ones by
            embedding (one query per message, see `Unit.queries`) from `min_score` and within `margin` of the nearest
            one — at most `max_shown` (anchors excluded) within `max_shown_tokens` (`render` : `name -> text`) ; and
            the scores of the `max_shown` nearest ones
        """
        anchors = self.scope.anchors(state)
        if not self.scope.selectable(state): return anchors, {}

        selectable = {card.name for card in self.scope.selectable(state)}
        first   = [name for name in dict.fromkeys(first) if name in selectable]
        linked  = first + [name for name in store.link(unit.text, cards = self.scope.linkable(state)) if name not in first]
        neighbours = self.neighbours(unit, state, store, embedder = embedder, exclude = anchors + linked, keep = self.scope.writable)
        return anchors + self.within_budget(linked + self.ranked(neighbours), render), neighbours

    def neighbours(self, unit, state, store, *, embedder = None, exclude = (), keep = None):
        """ `{name : score}` : the `max_shown` cards of `state` nearest to the messages of `unit` (one query
            per message, embedded once per unit : `Unit.query_vectors`), `exclude` / `keep` : see
            `CardStore.search` """
        if embedder is None or not self.max_shown or not unit.queries(): return {}
        return {
            name : round(score, SCORE_DECIMALS)
            for name, score in store.search(unit.query_vectors(embedder), k = self.max_shown, exclude = exclude, keep = keep)
            if name in state.cards
        }

    def ranked(self, neighbours):
        """ The `neighbours` shown : from `min_score`, within `margin` of the nearest one """
        floor = max(neighbours.values()) - self.margin if neighbours and self.margin is not None else None
        return [
            name for name, score in neighbours.items()
            if (self.min_score is None or score >= self.min_score) and (floor is None or score >= floor)
        ]

    def within_budget(self, names, render):
        """ The first `names` shown (whole or by their view) : at most `max_shown`, within `max_shown_tokens`
            (`render` : `name -> text`) """
        shown, budget = [], self.max_shown_tokens
        for name in names:
            if self.max_shown is not None and len(shown) >= self.max_shown: break
            cost = self._counter.count_text(render(name))
            if budget is not None:
                if cost > budget: continue
                budget -= cost
            shown.append(name)
        return shown

    def fit(self, context, budget, counter):
        """
            `context` within `budget` tokens (an estimate of the whole prompt of the program : the frame,
            the API and the query, with the index, the shown cards, the blocks, the agenda and the excerpt) :
            the shown cards are dropped first (the last shown one first : the embedding neighbours, then the
            linked ones ; the anchors stay), then the blocks are reduced (`ContextBlock.trim`, in their
            order), then the index keeps the whole entries that fit (the shown cards, then the most recently
            updated ones : `render.index_within` ; a closing line says how many are omitted) ; the excerpt
            is never cut (the unit is bounded by its `max_tokens`). What was dropped is in `context.trimmed`
        """
        prompts = context.prompts
        count   = counter.count_text
        blocks  = list(context.blocks.values())
        fixed   = sum(count(text) for text in (
            format_text(prompts.system, ** context.variables), prompts.tools, prompts.query, context.agenda, context.excerpt
        )) + _PROMPT_MARGIN
        variable    = lambda: count(context.cards) + sum(count(block.text) for block in blocks)
        cost    = lambda: fixed + count(context.index) + variable()
        if cost() <= budget: return context

        trimmed = {}
        scope   = context.scope if context.scope is not None else self.scope
        anchors = [name for name in scope.anchors(context.state) if name in context.shown]
        dropped = []
        while cost() > budget and len(context.shown) > len(anchors):
            dropped.insert(0, context.shown.pop())
        if dropped: trimmed['cards'] = dropped

        for block in blocks:
            if cost() > budget and block.text and block.trim is not None:
                block.text = block.trim()
                trimmed[block.trim_key or block.name] = True

        if cost() > budget:
            context.index, omitted = trim_index(
                self.index_cards(context), context.shown, prompts, budget - fixed - variable(), count, order = context.index_order
            )
            if omitted: trimmed['index'] = omitted

        context.trimmed = trimmed
        if cost() > budget:
            logger.warning('[{}] unit {} : the prompt (~{} tokens) exceeds its budget ({}) once trimmed'.format(
                self.label, context.unit.id, cost(), budget
            ))
        return context

    def index_cards(self, context):
        """ The cards of the index of the prompt of `context` (see `fit`) : those of its scope """
        scope = context.scope if context.scope is not None else self.scope
        return scope.index_cards(context.state)

    def prompt_kwargs(self, context):
        """ The prompt kwargs of the `infer` call : the system, the query `format` and its variables
            (prefixed `writer_` : no collision with a prompt key, the blocks being `writer_{name}`) — the
            `python_tools` section being the `tools_format` of the `CardToolkit` """
        prompts   = context.prompts
        variables = context.variables
        return {
            'system'    : format_text(prompts.system, ** variables),
            'format'    : prompts.query,
            'writer_index'  : context.index,
            'writer_cards'  : context.cards,
            'writer_agenda' : context.agenda,
            'writer_timezone'   : str(context.tz) if context.tz is not None else 'local',
            ** {'writer_{}'.format(block.name) : block.text for block in context.blocks.values()},
            ** variables
        }

    def get_config(self):
        return {
            ** super().get_config(),
            ** ({'template' : self.template} if self.template is not None else {}),
            ** ({'family' : self.family.get_config()} if self.family is not None else {}),
            ** ({'tools' : list(self.tools)} if self.tools is not None else {}),
            'max_rounds'    : self.max_rounds,
            'max_shown'     : self.max_shown,
            'min_score'     : self.min_score,
            'margin'        : self.margin,
            'max_shown_tokens'  : self.max_shown_tokens,
            'view_tokens'   : self.view_tokens,
            ** ({'anchor_pointers' : False} if not self.anchor_pointers else {}),
            ** ({'anchor_tokens' : self.anchor_tokens} if self.anchor_tokens is not None else {}),
            ** ({'index_relevance' : True} if self.index_relevance else {}),
            ** ({'agenda_past' : self.agenda_past} if self.agenda_past is not None else {}),
            'recent'        : self.recent,
            'slug_length'   : self.slug_length,
            'diff_context'  : self.diff_context,
            'feedback_tokens'   : self.feedback_tokens,
            'review_tokens' : self.review_tokens,
            'max_turn_chars'    : self.max_turn_chars
        }


def render_participants(participants, prompts):
    """ The block `participants` of a unit of a room : one line per member, their card (`people.Participant`) """
    lines = [
        prompts.message('participant' if member.exists else 'participant_new', name = member.name, card = member.card)
        for member in participants
    ]
    return '\n'.join(lines) or prompts.message('no_participant')

def base_state(store, user_name, prompts, *, hidden = ()):
    """ The state the main pass works on, the `hidden` families removed (`CardScope.snapshot`) """
    return CardScope(hidden = hidden).snapshot(store, user_name, prompts)

def trim_index(cards, shown, prompts, room, count, order = ()):
    """ `(index, omitted)` : the index of the whole entries of `cards` that fit in `room` tokens (the `shown`
        cards, then the most recently updated ones : `render.index_within` ; with `order`, the names in the order
        they are kept), a closing line saying how many are omitted (`index_omitted`, `index_omitted_other` with
        `order`) """
    message = 'index_omitted_other' if order else 'index_omitted'
    closing = prompts.message(message, n = 0)
    rank    = {name : i for i, name in enumerate(order)}
    key     = (lambda c: (rank.get(c.name, len(rank)), c.name)) if rank else \
              (lambda c: (c.name not in shown, -(c.updated or 0.), c.name))
    kept, omitted = index_within(cards, room - count(closing), count, key = key)
    parts = [render_index(kept, prompts)] if kept or not omitted else []
    if omitted: parts.append(prompts.message(message, n = omitted))
    return '\n\n'.join(parts), omitted

def _unset(value):
    """ Whether an `optional` field of a `WriteResult` is unset (not recorded) """
    return value is None or value is False or (isinstance(value, (dict, list)) and not value)
