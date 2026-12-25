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
    `GateQuestions` : the task of the gate — closed questions, each one answered by a **single letter** (`max_new_tokens
    = 1`, the answers restricted with `possible_answers` when the runtime supports it, else the first letter of the free
    text parsed, a default otherwise) : the contract of `utils.classifier.Classifier`, on another frame. It **produces,
    it never writes** (see `face.py`).

        - `cards(items, ...)` : the **level of each card** (`context.CardItem`) — `a` open, `b` announced, `c` private
          (sealed with its descendants, the default), `d` unsure (private for this session) ; the answers offered stop at
          the cap of the card, the lowest of the filter's and of the level of its parent : the cards are asked by depth,
          a child of a card answered private is not asked (its level is inherited). The questions of a depth are asked
          in parallel (`workers`) ;
        - `lines(context, ...)` : the **status of each line** of a `GateContext`, one question per line — its card (its
          name, its level, its description) and the line alone : `a` the open layer, `b` the announced one, `c` private
          (the default), `d` unsure ; the answers offered stop at the cap of the line. The frame (the task, the
          statuses, the rules) is the system prompt of every line ; the lines are asked in parallel (`workers`) ;
        - `confirm(items, ...)` : the **confirmation** of a change of status (a line of a pass, a line of a layer deleted
          by the conversation, a line of a card sealed since it was shared) — `a` yes, `b` no (the default : nothing
          shared changes).
    Each one gives a `GateResult`.

    A question shares the frame of the questions of its kind (the system prompt, the people of the conversation) : the
    KV cache of the runtime is reused.
"""

import time
import logging

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from utils.text import format_text
from ...utils import MemoryTask
from ..space.layer import ANNOUNCED, OPEN
from ..themes import strip_theme
from .filter import lowest, rank
from .log import PRIVATE, UNSURE
from .prompts import get_prompts

logger = logging.getLogger(__name__)

# the answers of a card : its level (`None` : private), the default
CARD_ANSWERS    = {'a' : OPEN, 'b' : ANNOUNCED, 'c' : PRIVATE, 'd' : UNSURE}
CARD_DEFAULT    = 'c'
# the answers of a line : its status (an access, `private`, `unsure`), the default
LINE_ANSWERS    = {'a' : OPEN, 'b' : ANNOUNCED, 'c' : PRIVATE, 'd' : UNSURE}
LINE_DEFAULT    = 'c'
# the answers of a confirmation
YES, NO         = 'a', 'b'

@dataclass
class GateContext:
    """ The lines of a pass of the gate (built by the face from its queue, `context.py`) """
    lines   : list              # `LineItem`s : the lines to decide `L1…`, grouped by card
    levels  : dict              # `{card : access}` : the level of the cards of the lines
    people  : list              # the names of the people of the conversation
    layers  : list              # `[(name, access)]` : the layers a line may be shared in
    t       : float = None      # the time of the pass
    lang    : str   = None
    agent   : str   = None
    display : Any   = None      # `name -> name as the model reads it`
    descriptions    : dict  = None  # `{card : description}` : the cards of the lines

@dataclass
class GateResult:
    """ The answers of a batch of questions : `answers` — the cards `{name : {name, digest, layer, stage, answer,
        parsed}}`, the confirmations `{key : {answer, parsed}}`, the lines `[{ref, answer, parsed, allowed}]` —, the
        `statuses` of the lines (`{L index : layer | private | unsure}`), the model, `prompt_version`, the latency and the
        tokens """
    answers : Any   = None
    statuses    : dict  = field(default_factory = dict)
    model   : str   = None
    prompt_version  : str   = None
    lang    : str   = None
    latency : float = None
    n_input_tokens  : int   = 0
    n_output_tokens : int   = 0

    def to_record(self):
        """ What a record of the log keeps of the task (its answers are recorded by the face) """
        return {
            'model' : self.model, 'prompt_version' : self.prompt_version, 'lang' : self.lang, 'latency' : self.latency,
            'n_input_tokens' : self.n_input_tokens, 'n_output_tokens' : self.n_output_tokens
        }

class GateQuestions(MemoryTask):
    """
        Arguments :
            - workers   : the questions of a depth (the cards) or of a pass (the lines, the confirmations) asked at once
              (`1` : one by one)
            - template  : the texts of the agent (see `prompts.py`)
            - kwargs    : see `MemoryTask` (`model`, `lang`, `agent_name`)
    """
    def __init__(self, *, workers = 1, template = None, ** kwargs):
        kwargs.pop('max_new_tokens', None)
        super().__init__(max_new_tokens = 1, ** kwargs)
        self.workers    = max(1, int(workers or 1))
        self.template   = template

    def __repr__(self):
        return '<GateQuestions workers={}>'.format(self.workers)

    def prompt_version(self, prompts, agent = None):
        """ The `prompt_version` of the questions on the cards and of the confirmations """
        return self.digest({'card' : prompts.card, 'confirm' : prompts.confirm, 'system' : prompts.system,
                            'answers' : prompts.answers, 'effects' : prompts.effects, 'agent_name' : self.agent_name or agent})

    def lines_version(self, prompts, agent = None):
        """ The `prompt_version` of the question on a line """
        return self.digest({
            'line_system' : prompts.line_system, 'line_question' : prompts.line_question, 'line_answers' : prompts.line_answers,
            'access' : prompts.access, 'unsure' : prompts.unsure_status, 'none' : prompts.none,
            'agent_name' : self.agent_name or agent
        })

    def cards(self, items, *, model, layers, levels, people = (), lang = None, agent = None, t = None):
        """
            The levels of the cards `items` (`CardItem`s, by depth) : `answers` = `{name : {name, digest, layer, stage,
            answer, parsed}}` (`layer` : the name of the layer of the level, `None` : private) — `layers` : `[(name,
            access)]`, `levels` : `{name : access | None}` (the known levels of their ancestors)
        """
        t0, model = time.time(), self.get_model(model)
        prompts   = get_prompts(lang or self.lang, template = self.template)
        agent     = self.get_agent(agent)
        names     = {access : name for name, access in reversed(layers)}
        levels    = dict(levels)
        answers, outputs = {}, []
        for depth in sorted({item.depth for item in items}):
            batch = []
            for item in [item for item in items if item.depth == depth]:
                parent = levels.get(item.parent, OPEN) if item.parent is not None else OPEN
                if parent is None:
                    levels[item.name] = None
                    continue
                batch.append((item, _offered(CARD_ANSWERS, names, lowest(item.cap, parent))))
            asked = self._map(lambda args: self._card(model, prompts, agent, people, names, * args, lang = lang, t = t), batch)
            for (item, _), (answer, parsed, output) in zip(batch, asked):
                level  = CARD_ANSWERS[answer]
                access = level if level in (OPEN, ANNOUNCED) else None
                parent = levels.get(item.parent, OPEN) if item.parent is not None else OPEN
                levels[item.name] = lowest(access, parent) if access is not None and parent is not None else None
                answers[item.name] = {
                    'name' : item.name, 'digest' : item.digest, 'layer' : names.get(access, None) if access else None,
                    'stage' : UNSURE if level == UNSURE else 'llm', 'answer' : answer, 'parsed' : parsed
                }
                outputs.append(output)
        return self._result(answers, outputs, model, prompts, self.prompt_version(prompts, agent), t0)

    def lines(self, context, *, model):
        """ The status of each line of `context` (a `GateContext`) by one question each : `statuses` = `{L index : layer
            | private | unsure}`, `answers` = `[{ref, answer, parsed, allowed}]` """
        t0, model = time.time(), self.get_model(model)
        prompts   = get_prompts(context.lang or self.lang, template = self.template)
        agent     = self.get_agent(context.agent)
        display   = context.display or (lambda name: name)
        names     = {access : name for name, access in reversed(context.layers)}
        statuses  = '\n'.join(
            [prompts.access[access].format(name = name) for name, access in context.layers] + [prompts.unsure_status]
        )
        system    = format_text(prompts.line_system, gate_agent = agent, gate_statuses = statuses)
        people    = ', '.join(context.people) if context.people else prompts.none
        descriptions = context.descriptions or {}

        questions = []
        for k, item in enumerate(context.lines):
            allowed = _offered(LINE_ANSWERS, names, item.cap)
            answers = '\n'.join(
                prompts.line_answers[_answer_key(LINE_ANSWERS[key])].format(name = names.get(LINE_ANSWERS[key], ''))
                for key in allowed
            )
            text = prompts.line_question.format(
                people = people, card = display(item.card), level = layer_name(context.layers, context.levels.get(item.card, None)),
                description = descriptions.get(item.card, None) or prompts.none, line = strip_theme(item.line).strip(),
                answers = answers
            )
            questions.append(('L{}'.format(k + 1), text, allowed))

        asked  = self._map(lambda question: self._ask(
            model, prompts, agent, question[1], question[2], LINE_DEFAULT, lang = context.lang, t = context.t, system = system
        ), questions)
        result = self._result([], [output for _, _, output in asked], model, prompts, self.lines_version(prompts, context.agent), t0)
        for k, ((ref, _, allowed), (answer, parsed, _)) in enumerate(zip(questions, asked)):
            level = LINE_ANSWERS[answer]
            result.statuses[k] = names[level] if level in (OPEN, ANNOUNCED) else level
            result.answers.append({'ref' : ref, 'answer' : answer, 'parsed' : parsed, 'allowed' : ''.join(allowed)})
        logger.info('[gate] {} line(s) asked, {} unparsed ({:.0f} ms)'.format(
            len(questions), sum(1 for a in result.answers if not a['parsed']), 1000 * result.latency
        ))
        return result

    def confirm(self, items, *, model, people = (), lang = None, agent = None, t = None):
        """ The confirmations of `items` (`[{key, card, before, after, effect}]`, texts rendered by the face) : `answers`
            = `{key : {answer : bool, parsed}}` """
        t0, model = time.time(), self.get_model(model)
        prompts   = get_prompts(lang or self.lang, template = self.template)
        agent     = self.get_agent(agent)
        def ask(item):
            text = prompts.confirm.format(
                people = ', '.join(people) if people else prompts.none, agent = agent, card = item['card'],
                before = item['before'], after = item['after'], effect = item['effect']
            )
            return self._ask(model, prompts, agent, text, [YES, NO], NO, lang = lang, t = t)
        asked   = self._map(ask, items)
        answers = {item['key'] : {'answer' : answer == YES, 'parsed' : parsed} for item, (answer, parsed, _) in zip(items, asked)}
        return self._result(answers, [output for _, _, output in asked], model, prompts, self.prompt_version(prompts, agent), t0)

    def _card(self, model, prompts, agent, people, names, item, allowed, *, lang, t):
        lines   = '\n'.join('- {}'.format(line) for line in item.lines) or prompts.none
        answers = '\n'.join(
            prompts.answers[CARD_ANSWERS[key]].format(name = names.get(CARD_ANSWERS[key], '')) for key in allowed
        )
        text = prompts.card.format(
            people = ', '.join(people) if people else prompts.none, agent = agent, card = item.display,
            description = item.description or prompts.none, path = ' > '.join(item.path) or prompts.none,
            lines = lines, answers = answers
        )
        return self._ask(model, prompts, agent, text, allowed, CARD_DEFAULT, lang = lang, t = t)

    def _ask(self, model, prompts, agent, text, allowed, default, *, lang, t, system = None):
        """ `(answer, parsed, output)` of one question (an error is raised : the job fails, tried again) — `system` : the
            system prompt (`None` : the frame of the questions on the cards and of the confirmations) """
        kwargs = {'system' : system if system is not None else format_text(prompts.system, gate_agent = agent)}
        if getattr(getattr(model, 'model', None), 'supports_guided_decoding', False): kwargs['possible_answers'] = list(allowed)
        output = self.infer(model, text, lang = prompts.lang, now = t, ** kwargs)
        output = output if isinstance(output, dict) else {}
        raw    = output.get('predicted', None)
        for char in (raw or '').strip().lower():
            if char in allowed: return char, True, output
        logger.warning('[gate] Unparseable answer {!r} : {!r} retained'.format(raw, default))
        return default, False, output

    def _map(self, fn, items):
        items = list(items)
        if self.workers <= 1 or len(items) <= 1: return [fn(item) for item in items]
        with ThreadPoolExecutor(max_workers = min(self.workers, len(items)), thread_name_prefix = 'gate') as pool:
            return list(pool.map(fn, items))

    def _result(self, answers, outputs, model, prompts, prompt_version, t0):
        return GateResult(
            answers = answers, model = getattr(model, 'name', None), prompt_version = prompt_version, lang = prompts.lang,
            latency = time.time() - t0,
            n_input_tokens  = sum(output.get('n_input_tokens', None) or 0 for output in outputs),
            n_output_tokens = sum(output.get('n_output_tokens', None) or 0 for output in outputs)
        )

    def get_config(self):
        return {** super().get_config(), 'workers' : self.workers, 'template' : self.template}

def layer_name(layers, access):
    """ The name of the highest layer of `layers` (`[(name, access)]`) within `access` (`None` : none) """
    names = [(name, value) for name, value in layers if rank(value) <= rank(access)]
    return max(names, key = lambda item: rank(item[1]))[0] if names else None

def _offered(answers, names, cap):
    """ The letters of `answers` offered under `cap` : private and unsure always, a level when a layer has it within `cap` """
    return [key for key, level in answers.items() if level in (PRIVATE, UNSURE) or (level in names and rank(level) <= rank(cap))]

def _answer_key(level):
    return {OPEN : 'open', ANNOUNCED : 'announced', PRIVATE : 'private', UNSURE : 'unsure'}[level]
