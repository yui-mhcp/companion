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
    `CardThemer` : the **rethemer** — a `MemoryTask` giving finer themes to the lines of a card still over its cap
    once grouped (every line of a sub-card carries its name : nothing is eligible to a group). It **produces, it
    never writes** : the `cards` memory commits its operation (`face.py`), then the grouping of the
    commit makes the sub-cards (the largest themes first, down to the target of the card ; the other themes wait in
    the card, grouped later without LLM when they grow).

    1. `context(name, store)` : the card alone — its displayed name, its description, its lines themed by the card
       itself numbered `L1…` **without their theme**, and the finer themes already waiting in the card (their
       description, their lines, not numbered : they keep their theme, the model may give them to the numbered
       lines) ; its pointers (to the other cards of its tree) are neither shown nor numbered (they stay), never its children (shown,
       they draw lines that are not theirs) nor its siblings. A card without line themed by itself is not sent to the model (no
       operation). `held` : the lines the store written holds, the only ones numbered (`scopes.py`) ; `sorting` :
       `(numbered, waiting)` given by the caller, the lines numbered whatever their theme (`reorganizer/`) ;
    2. `run(context, model)` : **one** `infer` call whose tool loop is the review — the system prompt
       (`prompts.SYSTEM`, then the `python_tools` section : the task, the stub of `theme`, the rules, the example),
       the query (the card), the program forced (an opened python block), greedy, without reasoning ; a block whose
       calls raise a problem is followed by its output and a review block (`ThemeToolkit.finalize`), at most
       `max_rounds` blocks ;
    3. the `ThemeResult` : the `theme` operation folding the calls (`None` : no line themed), the calls, the problems
       and the outputs, the model, `prompt_version`, the latency and tokens — its record is the **decision** of the
       card (`theme:{name}@{version}`).
"""

import time
import logging

from dataclasses import dataclass, field
from functools import partial
from typing import Any

from utils.text import format_text
from ...utils import MemoryTask
from ..card import Operation
from ..writer.prompts import get_prompts as get_writer_prompts
from ..writer.writer import program_kwargs
from ..themes import line_theme, theme_slug
from ..tools.write import SLUG_LENGTH
from ..store.views import pointer_lines
from .prompts import get_prompts
from .toolkit import ThemeToolkit, bare_line

logger = logging.getLogger(__name__)

# the prefix of the key of a decision of the rethemer : `theme:{name}@{version}`
THEME_PREFIX    = 'theme:'

def theme_key(name, version):
    """ The key of the decision of the rethemer on the version `version` of the card `name` """
    return '{}{}@{}'.format(THEME_PREFIX, name, version)

@dataclass
class ThemeContext:
    """ What the rethemer of a card is given (see `CardThemer.context`) """
    card    : Any       # the `Card` (the version read)
    display : str       # its name as the model reads it
    root    : str       # the name of the root of its family, as the model reads it
    numbered    : list  # the indices of its lines numbered `L1…` (themed by the card itself)
    waiting : dict      # `{theme : [line indices]}` : the finer themes already waiting in the card
    prompts : Any       # the `ThemerPrompts`
    query   : str       # the rendered query
    agent   : str       # the name of the agent in the prompts
    agent_given : str = None    # the name given to the agent (`None` : none)
    version : int   = None      # the version decided (`None` : the one of `card`)

@dataclass
class ThemeResult:
    """ The result of the rethemer on a card (see the module docstring) """
    unit    : str                                       # `theme:{name}@{version}`
    card    : str
    version : int
    t       : float = None                              # the time of the version read (that of its commit)
    operation   : Any   = None                          # the `theme` `Operation` (`None` : no line themed)
    calls   : list  = field(default_factory = list)
    problems    : list  = field(default_factory = list)
    outputs : list  = field(default_factory = list)
    overridden  : list  = field(default_factory = list) # `[[line index, before, after]]`
    missing : list  = field(default_factory = list)     # the numbers `k` of the lines `Lk` left without theme
    numbered    : int   = 0
    waiting : int   = 0                                 # the number of themes already waiting in the card
    model   : str   = None
    prompt_version  : str   = None
    lang    : str   = None
    agent   : str   = None
    latency : float = None
    n_input_tokens  : int   = None
    n_output_tokens : int   = None

    def to_record(self):
        """ The decision of the card (json-able) """
        return {
            'id' : self.unit, 'unit' : self.unit, 'card' : self.card, 'version' : self.version, 't' : self.t,
            'operation' : self.operation.to_record() if self.operation is not None else None,
            'calls' : self.calls, 'problems' : self.problems, 'outputs' : self.outputs, 'overridden' : self.overridden,
            'missing' : self.missing, 'numbered' : self.numbered, 'waiting' : self.waiting, 'model' : self.model,
            'prompt_version' : self.prompt_version, 'lang' : self.lang, 'agent' : self.agent, 'latency' : self.latency,
            'n_input_tokens' : self.n_input_tokens, 'n_output_tokens' : self.n_output_tokens
        }

    @classmethod
    def from_record(cls, record):
        values = {k : v for k, v in record.items() if k in cls.__dataclass_fields__ and k != 'operation'}
        operation = record.get('operation', None)
        return cls(** values, operation = Operation.from_record(operation) if operation else None)

class CardThemer(MemoryTask):
    """
        Arguments :
            - max_rounds    : the maximal number of executed blocks (the program, then a review on problem)
            - slug_length   : the longest slug of a theme (its name without the name of the card)
            - kwargs    : see `MemoryTask` (`max_new_tokens`, `model`, `lang` : the language of the prompts when the
              memory gives none, `agent_name`)
    """
    def __init__(self, *, max_new_tokens = 1536, max_rounds = 3, slug_length = SLUG_LENGTH, ** kwargs):
        super().__init__(max_new_tokens = max_new_tokens, ** kwargs)
        if max_rounds < 1: raise ValueError('`max_rounds` must be >= 1, got {}'.format(max_rounds))
        self.max_rounds = max_rounds
        self.slug_length    = slug_length

    def __repr__(self):
        return '<CardThemer max_rounds={} slug_length={}>'.format(self.max_rounds, self.slug_length)

    def prompt_version(self, prompts, agent = None):
        """ Digest of the texts, of the tool and of the agent name : what "same prompt" means """
        return self.digest({
            ** prompts.parts(), 'slug_length' : self.slug_length, 'max_rounds' : self.max_rounds,
            'agent_name' : self.agent_name or agent
        })

    ##############################
    #           Theme            #
    ##############################

    def job(self, name, store, *, model, lang = None, agent = None, holder = None):
        """ The function rethemeing the card `name` of `store` (`ThemeResult`), safe to call from a worker : it reads
            the current state of `store` (replaced as a whole by its commits) """
        return partial(self.theme, name, store, model = model, lang = lang, agent = agent, holder = holder)

    def theme(self, name, store, *, model, lang = None, agent = None, holder = None):
        """ The `ThemeResult` of the card `name` of `store` (`None` : the card is gone) — `holder` : the store written
            (default : `store`), whose lines only are rethemed and whose version of the card is decided """
        state   = store.state
        written = holder.state.cards.get(name, None) if holder is not None else state.cards.get(name, None)
        if name not in state.cards or written is None: return None
        context = self.context(name, state, lang = lang, agent = agent, held = written.lines if holder is not None else None)
        context.version = written.version
        return self.run(context, model)

    def context(self, name, state, *, lang = None, agent = None, held = None, sorting = None):
        """ The `ThemeContext` of the card `name` of `state` (see the module docstring for `held` and `sorting`) """
        prompts = get_prompts(lang or self.lang)
        names   = get_writer_prompts(prompts.lang, agent = self.agent_name or agent)
        card    = state.cards[name]
        display = names.display(name)
        pointers = set(pointer_lines(card, state, names))
        numbered, waiting = sorting if sorting is not None else ([], {})
        for i, line in enumerate(card.lines) if sorting is None else ():
            if i in pointers: continue
            theme = line_theme(line)
            if theme is None or theme == '#' + display:
                if held is None or line in held: numbered.append(i)
            elif theme_slug(theme[1 :], display):
                waiting.setdefault(theme[1 :], []).append(i)

        query = prompts.query.format(
            name = display, description = card.description, n = len(numbered), max_name = self.slug_length,
            lines = '\n'.join(prompts.line.format(k = k, line = bare_line(card.lines[i])) for k, i in enumerate(numbered, start = 1)),
            waiting = prompts.waiting.format(themes = '\n'.join(
                _waiting_block(prompts, card, display, theme, indices) for theme, indices in waiting.items()
            )) if waiting else ''
        )
        return ThemeContext(
            card = card, display = display, root = names.display(state.root_of(name)), numbered = numbered,
            waiting = waiting, prompts = prompts, query = query,
            agent = self.get_agent(agent), agent_given = self.agent_name or agent
        )

    def toolkit(self, context):
        return ThemeToolkit(
            context.card, display = context.display, root = context.root, numbered = context.numbered,
            prompts = context.prompts, slug_length = self.slug_length, max_rounds = self.max_rounds,
            waiting = {theme : len(indices) for theme, indices in context.waiting.items()}
        )

    def run(self, context, model):
        """ The program and its review on `context` : one `infer` call (see the module docstring) """
        t0      = time.time()
        model   = self.get_model(model)
        prompts = context.prompts
        toolkit = self.toolkit(context)
        card    = context.card
        version = context.version if context.version is not None else card.version

        # nothing to retheme : every line of the card already has a finer theme
        output = {} if not context.numbered else self.infer(
            model,
            context.query,
            lang    = prompts.lang,
            now     = card.updated,
            system  = format_text(prompts.system, themer_agent = context.agent),
            ** program_kwargs(toolkit, self.max_rounds)
        )
        _, overridden = toolkit.assignment()
        result = ThemeResult(
            unit    = theme_key(card.name, version),
            card    = card.name,
            version = version,
            t       = card.updated,
            operation   = toolkit.operation(card.name),
            calls   = list(toolkit.calls),
            problems    = list(toolkit.problems),
            outputs = list(toolkit.outputs),
            overridden  = overridden,
            missing = toolkit.missing(),
            numbered    = len(context.numbered),
            waiting = len(context.waiting),
            model   = getattr(model, 'name', None),
            prompt_version  = self.prompt_version(prompts, context.agent_given),
            lang    = prompts.lang,
            agent   = context.agent_given,
            latency = output.get('latency', None),
            n_input_tokens  = output.get('n_input_tokens', None),
            n_output_tokens = output.get('n_output_tokens', None)
        )
        logger.info('[themer] {} : {} theme(s) on {} / {} line(s), {} problem(s) ({:.0f} ms)'.format(
            card.name, len({theme for _, theme in (result.operation.data['lines'] if result.operation else [])}),
            len(result.operation.data['lines']) if result.operation else 0, len(context.numbered), len(result.problems),
            1000 * (time.time() - t0)
        ))
        return result

    def get_config(self):
        return {** super().get_config(), 'max_rounds' : self.max_rounds, 'slug_length' : self.slug_length}

def _waiting_block(prompts, card, display, theme, indices):
    """ A theme waiting in the card as the query shows it : its slug, its description, its lines (not numbered) """
    description = card.themes.get(theme, None)
    header = prompts.waiting_theme.format(
        name = theme_slug(theme, display), description = ' ({})'.format(description) if description else ''
    )
    return '\n'.join([header] + ['- {}'.format(bare_line(card.lines[i])) for i in indices])
