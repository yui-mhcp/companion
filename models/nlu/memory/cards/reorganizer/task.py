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
    `CardReorganizer` : the **reorganizer** — a `MemoryTask` spreading the lines a card over its cap keeps for want of a
    sub-card (the lines of its core, and its themes of fewer than `min_lines` lines) among all the cards of its family.
    It **produces, it never writes** : the `cards` memory commits its operation (`face.py`).

    One rule : **a line moves only when two answers agree**, else it stays as it was. The core of a pinned card never
    moves. No option depends on the card nor on its family.

    1. **group** (`_group`) : the rethemer (`CardThemer`, its prompt and its review) groups the lines to sort, shown without
       theme. A group of at least `min_lines` lines about one topic (`coherent`) gets an existing card, or keeps its new
       theme (`group`), then each of its lines confirms alone (`line`) ; a new theme confirmed by fewer than `min_lines`
       lines is given up ;
    2. **route** (`_route`) : each line left names its card in the **catalogue** (every card of the family, with one of its
       lines), then chooses among the nearest ones shown with some of their lines (`line`). When the two answers are two
       cards, the last question is asked again in the reverse order : its answer must be one of them ;
    3. **join** (`_join`) : each line left is asked twice, in both orders, for one of the themes of the card without card yet.

    The answers are single letters (`possible_answers` when the runtime supports it), but in the catalogue (the name of a
    card). The result, `ReorganizeResult` : the `theme` operation of the lines that move (`tools/theme.py` : only their
    theme changes, the grouping of the commit moves them), the calls of the grouping and every question with its answer
    — the **decision** of the card (`reorganize:{name}@{version}`), committed again without LLM.

    **Interruption** : `stop` is read first of all, then before each call of the model ; the result is then `interrupted` (nothing to commit nor
    to journal). The answers obtained are kept by the task (`_memory`, the last card of each key) : the same job, launched
    again, asks only what is left.
"""

import time
import logging
import collections

from dataclasses import dataclass, field
from functools import partial
from typing import Any

from utils.text import format_text
from ...utils import MemoryTask, embed_texts
from ..card import Operation
from ..special import pinned_names
from ..store.grouping import MIN_LINES, pointer_lines
from ..themer.prompts import get_prompts as get_themer_prompts
from ..themer.task import CardThemer
from ..themes import line_theme, normalize, strip_theme
from ..tools.theme import THEME
from ..tools.write import SLUG_LENGTH
from ..writer.prompts import get_prompts as get_writer_prompts
from .family import Encoder, FamilyView
from .prompts import BULLET, EXAMPLE, LETTERS, NO, NONE, YES, get_prompts

logger = logging.getLogger(__name__)

# the prefix of the key of a decision of the reorganizer : `reorganize:{name}@{version}`
REORGANIZE_PREFIX   = 'reorganize:'

# the kinds of the questions
CATALOGUE, COHERENT, GROUP, LINE    = 'catalogue', 'coherent', 'group', 'line'

# the budget of the name of a card, and the longest line shown in the catalogue (characters)
NAME_TOKENS = 48
MAX_EXAMPLE = 140

# the cards whose answers are kept for a job launched again
MAX_KEPT    = 4

def reorganize_key(name, version):
    """ The key of the decision of the reorganizer on the version `version` of the card `name` """
    return '{}{}@{}'.format(REORGANIZE_PREFIX, name, version)

class Interrupted(Exception):
    """ The job was asked to stop """

@dataclass
class ReorganizeResult:
    """ The result of the reorganizer on a card (see the module docstring) """
    unit    : str                                       # `reorganize:{name}@{version}`
    card    : str
    version : int
    t       : float = None                              # the time of the version read
    operation   : Any   = None                          # the `theme` `Operation` (`None` : no line moves)
    calls   : list  = field(default_factory = list)     # the calls of the grouping
    problems    : list  = field(default_factory = list)
    asked   : list  = field(default_factory = list)     # `[{kind, theme, lines, candidates, answer, parsed}]`
    numbered    : int   = 0                             # the number of lines to sort
    dropped : int   = 0                                 # the number of new themes given up
    interrupted : bool  = False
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
            'calls' : self.calls, 'problems' : self.problems, 'asked' : self.asked, 'numbered' : self.numbered,
            'dropped' : self.dropped, 'model' : self.model, 'prompt_version' : self.prompt_version, 'lang' : self.lang,
            'agent' : self.agent, 'latency' : self.latency, 'n_input_tokens' : self.n_input_tokens,
            'n_output_tokens' : self.n_output_tokens
        }

    @classmethod
    def from_record(cls, record):
        values = {k : v for k, v in record.items() if k in cls.__dataclass_fields__ and k != 'operation'}
        operation = record.get('operation', None)
        return cls(** values, operation = Operation.from_record(operation) if operation else None)

class CardReorganizer(MemoryTask):
    """
        Arguments :
            - min_lines : the lines from which a theme may become a sub-card (the `min_lines` of the grouping)
            - slug_length   : the longest slug of a theme (its name without the name of the card)
            - k / k_all : the cards offered to a question : the `k` nearest, all of them in a family of at most `k_all`
            - examples  : the lines shown with a card
            - max_new_tokens / max_rounds   : the budget and the blocks of the grouping (see `CardThemer`)
            - kwargs    : see `MemoryTask` (`model`, `lang`, `agent_name`)
    """
    def __init__(self, *, min_lines = MIN_LINES, slug_length = SLUG_LENGTH, k = 8, k_all = 20, examples = 2,
                 max_new_tokens = 1536, max_rounds = 3, ** kwargs):
        super().__init__(max_new_tokens = 1, ** kwargs)
        # the nearest cards, then the card itself, the one of the catalogue and the target of a group
        if max(k + 3, k_all + 1) > len(LETTERS):
            raise ValueError('At most {} cards may be offered to a question, got k = {}, k_all = {}'.format(len(LETTERS), k, k_all))
        self.min_lines  = min_lines
        self.k, self.k_all, self.examples   = k, k_all, examples
        self.grouper    = CardThemer(max_new_tokens = max_new_tokens, max_rounds = max_rounds, slug_length = slug_length, ** kwargs)
        self._memory    = collections.OrderedDict()     # `{key : {question : output}}`

    def __repr__(self):
        return '<CardReorganizer min_lines={} k={} k_all={}>'.format(self.min_lines, self.k, self.k_all)

    def prompt_version(self, prompts, grouping, agent = None):
        """ Digest of the texts (those of the grouping included), of the options and of the agent name """
        return self.digest({
            ** prompts.parts(), 'grouping' : self.grouper.prompt_version(grouping, agent), 'min_lines' : self.min_lines,
            'k' : self.k, 'k_all' : self.k_all, 'examples' : self.examples, 'agent_name' : self.agent_name or agent
        })

    def job(self, name, store, *, model, embedder, lang = None, agent = None, holder = None, stop = None):
        """ The function reorganizing the card `name` of `store` (`ReorganizeResult`), safe to call from a worker : it reads
            the current state of `store` (replaced as a whole by its commits) — `embedder` : already resolved """
        return partial(
            self.reorganize, name, store, model = model, embed = partial(embed_texts, embedder), lang = lang, agent = agent,
            holder = holder, stop = stop
        )

    def reorganize(self, name, store, *, model, embed, lang = None, agent = None, holder = None, stop = None):
        """
            The `ReorganizeResult` of the card `name` of `store` (`None` : the card is gone).
                - embed     : `texts -> (n, dim)`, the embeddings of the lines
                - holder    : the store written (default : `store`), whose lines only move and whose version of the card is
                              decided
                - stop      : `() -> bool`, whether the job has to stop (`None` : never)
        """
        state   = store.state
        written = (holder.state if holder is not None else state).cards.get(name, None)
        if name not in state.cards or written is None: return None
        if stop is not None and stop():
            # nothing is computed (the lines of the family not even encoded)
            return ReorganizeResult(unit = reorganize_key(name, written.version), card = name, version = written.version, interrupted = True)

        run = _Run(self, name, state, written, model = self.get_model(model), embed = embed, lang = lang, agent = agent, stop = stop)
        run.memory = self._memory.setdefault(run.result.unit, {})
        self._memory.move_to_end(run.result.unit)
        while len(self._memory) > MAX_KEPT: self._memory.popitem(last = False)
        try:
            result = run()
        except Interrupted:
            run.result.interrupted = True
            return run.result
        self._memory.pop(result.unit, None)
        logger.info('[reorganizer] {} : {} / {} line(s) moved, {} question(s) ({:.0f} ms)'.format(
            name, len(result.operation.data['lines']) if result.operation else 0, result.numbered, len(result.asked),
            1000 * result.latency
        ))
        return result

    def sorting(self, card, state, names):
        """ `(lines to sort, {theme : [lines]})` of `card` (indices) : its core (but the one of a pinned card) with the lines of
            its themes of fewer than `min_lines` lines, and the larger themes waiting in it ; never its pointers """
        display, pointers   = names.display(card.name), set(pointer_lines(card, state, names))
        core, themes    = [], {}
        for i, line in enumerate(card.lines):
            if i in pointers: continue
            theme = line_theme(line)
            if theme is None or theme == '#' + display: core.append(i)
            else: themes.setdefault(theme[1 :], []).append(i)
        small   = [i for indices in themes.values() if len(indices) < self.min_lines for i in indices]
        waiting = {theme : indices for theme, indices in themes.items() if len(indices) >= self.min_lines}
        return sorted(small + ([] if card.name in pinned_names() else core)), waiting

    def get_config(self):
        grouper = self.grouper.get_config()
        return {
            ** super().get_config(), ** {key : grouper[key] for key in ('max_new_tokens', 'max_rounds', 'slug_length')},
            'min_lines' : self.min_lines, 'k' : self.k, 'k_all' : self.k_all, 'examples' : self.examples
        }

class _Run:
    """ The reorganization of one card : its family, its questions, the lines placed so far (`placed` : `{line index : name of a
        card or of a theme, as displayed}`) """
    def __init__(self, task, name, state, written, *, model, embed, lang, agent, stop):
        self.t0     = time.time()
        self.task, self.state, self.model   = task, state, model
        self.stop   = stop
        self.lang, self.agent   = lang, agent
        self.memory = {}
        self.prompts    = get_prompts(lang or task.lang)
        self.names  = get_writer_prompts(self.prompts.lang, agent = task.agent_name or agent)
        self.card   = state.cards[name]

        sorted_lines, self.waiting  = task.sorting(self.card, state, self.names)
        held        = set(written.lines)
        # every line to sort (shown with the card), and those which may move
        self.sorted = sorted_lines
        self.lines  = [i for i in sorted_lines if self.card.lines[i] in held]
        self.view   = FamilyView(
            state, name, names = self.names, encode = Encoder(embed), numbered = sorted_lines, k = task.k, k_all = task.k_all,
            examples = task.examples
        )
        self.hints  = {}
        self.placed = {}
        self.descriptions   = {}
        self.catalogue  = None
        self.result = ReorganizeResult(
            unit = reorganize_key(name, written.version), card = name, version = written.version, t = self.card.updated,
            numbered = len(self.lines), model = getattr(model, 'name', None), lang = self.prompts.lang,
            agent = task.agent_name or agent, n_input_tokens = 0, n_output_tokens = 0,
            prompt_version = task.prompt_version(self.prompts, get_themer_prompts(self.prompts.lang), agent)
        )

    def __call__(self):
        if self.lines:
            for theme, indices in self.waiting.items():
                if theme not in self.view.cards: self.view.add_theme(theme, indices)
            self.catalogue = self._catalogue()
            self._group()
            self._route()
            self._join()
        self.result.operation   = self._operation()
        self.result.latency     = time.time() - self.t0
        return self.result

    @property
    def left(self):
        """ The lines not placed yet """
        return [i for i in self.lines if i not in self.placed]

    ##############################
    #          The steps         #
    ##############################

    def _group(self):
        """ The groups of the lines to sort, each line confirming the card or the theme of its group """
        task, view, own = self.task, self.view, self.view.display
        if len(self.lines) < task.min_lines: return
        # the themes waiting are shown with every line of the card only : a part of its lines is grouped alone
        whole   = len(self.lines) == len(self.sorted)
        context = task.grouper.context(
            self.card.name, self.state, lang = self.prompts.lang, agent = self.agent,
            sorting = (list(self.lines), dict(self.waiting) if whole else {})
        )
        grouped = self._call(('grouping', context.query), lambda: task.grouper.run(context, self.model))
        self._count(grouped.n_input_tokens, grouped.n_output_tokens)
        self.result.calls.extend(grouped.calls)
        self.result.problems.extend(grouped.problems)
        if grouped.operation is None: return
        self.descriptions.update(grouped.operation.data['themes'])

        by_text = {normalize(line) : theme for line, theme in grouped.operation.data['lines']}
        groups  = {}
        for i in self.lines:
            theme = by_text.get(normalize(strip_theme(self.card.lines[i])), None)
            if theme: groups.setdefault(theme, []).append(i)

        for theme, indices in groups.items():
            waiting = theme in view.themes
            if not waiting and (len(indices) < task.min_lines or self._ask(COHERENT, indices, theme = theme) != YES): continue
            target  = theme
            if not waiting:
                answer = self._ask(GROUP, indices, theme = theme, cards = {** view.cards, ** view.own(indices)})
                if answer not in (NONE, own): target = answer
            is_new  = target == theme and theme not in view.cards and not waiting
            if is_new: view.add_theme(theme, indices)

            confirmed = []
            for i in indices:
                # the card itself is no answer against one of its own finer themes
                cards = {** view.cards, ** ({} if target.startswith(own + '-') else view.own([i])), ** view.without(target, i)}
                if self._ask(LINE, [i], cards = cards, keep = (target, * self._hinted(i))) == target: confirmed.append(i)
            if is_new:
                if len(confirmed) < task.min_lines:
                    del view.themes[target]
                    self.result.dropped += 1
                    continue
                view.add_theme(target, confirmed)
            self.placed.update({i : target for i in confirmed})

    def _route(self):
        """ The lines whose two answers are the same existing card """
        own = self.view.display
        for i in self.left:
            card = self._hint(i)
            if card in (NONE, own): continue
            cards = {** self.view.cards, ** self.view.own([i])}
            close = self._ask(LINE, [i], cards = cards, keep = (card, ))
            if close in (NONE, own): continue
            if close != card:
                # two cards may both be right : a third answer decides, among these two only
                last = self._ask(LINE, [i], cards = cards, keep = (card, ), reverse = True)
                if last not in (card, close): continue
                card = last
            self.placed[i] = card

    def _join(self):
        """ The lines answering twice the same theme of the card, new or waiting """
        themes = {theme : lines for theme, lines in self.view.themes.items() if lines}
        if not themes: return
        cards = {** self.view.cards, ** themes}
        for i in self.left:
            answers = {self._ask(LINE, [i], cards = cards, keep = self._hinted(i), reverse = reverse) for reverse in (False, True)}
            if len(answers) == 1 and answers <= set(themes): self.placed[i] = answers.pop()

    def _operation(self):
        """ The `theme` operation of the lines placed (`None` : none), without the new themes of too few lines """
        counts = collections.Counter(self.placed.values())
        placed = {
            i : target for i, target in sorted(self.placed.items())
            if target in self.view.cards or target in self.waiting or counts[target] >= self.task.min_lines
        }
        if not placed: return None
        targets = set(placed.values())
        return Operation(op = THEME, target = self.card.name, rank = 0, data = {
            'name' : self.card.name, 'lines' : [[strip_theme(self.card.lines[i]).strip(), target] for i, target in placed.items()],
            'themes' : {theme : text for theme, text in self.descriptions.items() if theme in targets}
        })

    ##############################
    #        The questions       #
    ##############################

    def _catalogue(self):
        """ The system prompt of the catalogue : every card a line may go to, the card itself among them unless it is a root """
        view, rows = self.view, []
        cards = {** view.cards, ** view.own()}
        for name in sorted(cards):
            if not cards[name]:
                rows.append('- ' + view.titles[name])
                continue
            line = view.central_line(cards[name])
            if len(line) > MAX_EXAMPLE: line = line[: MAX_EXAMPLE].rsplit(' ', 1)[0] + '…'
            rows.append(self.prompts.catalogue_row.format(title = view.titles[name], line = line))
        return self._system() + self.prompts.catalogue.format(
            feeling = self.prompts.feeling, none = self.prompts.catalogue_none, cards = '\n'.join(rows)
        )

    def _hint(self, i):
        """ The card the line `i` names in the catalogue (`NONE` : none), asked once """
        if i not in self.hints:
            view, line  = self.view, self.view.text(i)
            answer  = self._infer(
                self.prompts.catalogue_query.format(line = line, none = self.prompts.catalogue_none), self.catalogue,
                max_new_tokens = NAME_TOKENS
            ).split('\n')[0].strip(' `.-').lower()
            known   = answer in view.cards or (answer == view.display and not view.is_root)
            self.hints[i] = answer if known else NONE
            self._record(CATALOGUE, None, [line], view.cards, self.hints[i], known or answer == self.prompts.catalogue_none)
        return self.hints[i]

    def _hinted(self, i):
        card = self._hint(i)
        return (card, ) if card in self.view.cards else ()

    def _ask(self, kind, indices, *, theme = None, cards = None, keep = (), reverse = False):
        """ The name chosen for the lines `indices` among `cards` (`NONE` : none), or the letter answered without `cards` """
        prompts, view   = self.prompts, self.view
        texts   = [view.text(i) for i in indices]
        given   = view.candidates(cards, texts, keep = keep) if cards else {}
        if reverse: given = dict(reversed(given.items()))
        letters = dict(zip(LETTERS, given))
        text    = getattr(prompts, kind).format(
            lines = '\n'.join(BULLET.format(line) for line in texts), feeling = prompts.feeling,
            theme = (theme or '').replace(view.display + '-', '', 1),
            candidates = '\n'.join('\n'.join(
                [prompts.candidate.format(letter = letter, title = view.titles[name])] + [EXAMPLE.format(line) for line in given[name]]
            ) for letter, name in letters.items())
        )
        allowed = [* letters, NONE] if cards else [YES, NO]
        guided  = getattr(getattr(self.model, 'model', None), 'supports_guided_decoding', False)
        answer  = self._infer(
            text, self._system() + prompts.letter_only, key = kind, ** ({'possible_answers' : allowed} if guided else {})
        ).lower()[: 1]
        parsed  = answer in allowed
        if not parsed:
            logger.warning('[reorganizer] Unparseable answer to a question `{}`'.format(kind))
            answer = NONE if cards else NO
        chosen  = letters.get(answer, answer) if cards else answer
        self._record(kind, theme, texts, given, chosen, parsed)
        return chosen

    def _system(self):
        return format_text(self.prompts.system, reorganizer_agent = self.task.get_agent(self.agent))

    def _infer(self, text, system, *, key = CATALOGUE, ** kwargs):
        """ The text answered to a question """
        output = self._call((key, system, text), lambda: self.task.infer(
            self.model, text, lang = self.prompts.lang, now = self.card.updated, system = system, ** kwargs
        ))
        output = output if isinstance(output, dict) else {}
        self._count(output.get('n_input_tokens', None), output.get('n_output_tokens', None))
        return (output.get('predicted', None) or '').strip()

    def _call(self, key, fn):
        """ The output of `fn`, the one kept when this call was already made (`Interrupted` when the job has to stop) """
        if key not in self.memory:
            if self.stop is not None and self.stop(): raise Interrupted()
            self.memory[key] = fn()
        return self.memory[key]

    def _count(self, n_input, n_output):
        self.result.n_input_tokens  += n_input or 0
        self.result.n_output_tokens += n_output or 0

    def _record(self, kind, theme, lines, candidates, answer, parsed):
        self.result.asked.append({
            'kind' : kind, 'theme' : theme, 'lines' : lines, 'candidates' : list(candidates), 'answer' : answer, 'parsed' : parsed
        })
