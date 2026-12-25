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
    `Classifier` : asks the LLM a closed `Question` about a completed turn — the cheap per-turn
    triage of the write path.

    It **classifies, it never writes** : the `Question` belongs to the memory asking it (see
    `QuestionMemory.question`), which defines its text and turns the `Decision` into actions (pin a
    message, close a segment). The classifier knows neither the labels nor the memories : it
    renders the common **frame** of this module (the system prompt, then the exchange : a few
    previous turns, the user message and the agent's answer) followed by the text of the
    question, asks the model and parses the answer. The exchange comes first : the questions
    asked on the same turn share the prompt up to the question (KV cache reuse).

    Output contract — a **single token** per answer. Not a stylistic choice : the runtime's
    `allowed_tokens` is a *vocabulary* restriction (union of the answers' tokens, EOS excluded), not
    a sequence constraint. Multi-token answers could drift and never stop ; with single characters
    and `max_new_tokens = 1`, the restriction is exactly a choice among the answers. Without
    guided decoding (keras runtime), the first answer character of the free text is parsed.

    Bias : an unparseable answer yields the question's `default` (the bias of the memory asking it,
    e.g. in doubt, pin).

    It runs **after** the turn (in a memory worker, see `MemoryList.submit`), so it sees the agent's
    answer, and a few previous turns of the session. It is a `MemoryTask` (`task.py`) : a separate,
    greedy `infer` call (a classification must never trigger another one). `prompt_version`
    (digest of the frame and of the question's text) and the model name are recorded with the
    decision, so a run is replayable from the log without calling the LLM.
"""

import time
import logging

from typing import Any
from functools import partial
from dataclasses import dataclass, field, asdict

from utils import dedent
from .task import MemoryTask
from .turns import DEFAULT_AGENT, turn_agent
from .turns import history_before, message_get, message_text
from ...prompts import get_translation

logger = logging.getLogger(__name__)

# The frame of every question, per language : the system prompt (`agent` = the agent's name, elided in French),
# and the query `format` rendering the exchange, then the question (`classifier_question_text`,
# the text of the `Question`, already rendered)
_SYSTEM = {
    'fr' : (
        "Tu es le module de triage mémoire {{ agent | elide }}, une compagne IA. Tu ne réponds pas à "
        "l'utilisateur : tu classes le dernier échange, et tu réponds uniquement par un chiffre."
    ),
    'en' : (
        "You are the memory triage module of {agent}, an AI companion. You do not answer the "
        "user: you classify the latest exchange, and you answer with a single digit only."
    )
}

_FORMAT = {
    'fr' : dedent("""
        {%- if classifier_history -%}
            {{- "Échanges précédents :\n" -}}
            {%- for m in classifier_history -%}
                {{- ((m['user'] or "Utilisateur") if m['role'] == 'user' else classifier_agent) + " : " + m['text']|trim + "\n" -}}
            {%- endfor -%}
            {{- "\n" -}}
        {%- endif -%}
        {{- "Dernier échange :\n" + (classifier_user or "Utilisateur") + " : " + text|trim + "\n" -}}
        {%- if classifier_answer -%}
            {{- classifier_agent + " : " + classifier_answer|trim + "\n" -}}
        {%- endif -%}
        {{- classifier_question_text -}}
    """),
    'en' : dedent("""
        {%- if classifier_history -%}
            {{- "Previous exchanges:\n" -}}
            {%- for m in classifier_history -%}
                {{- ((m['user'] or "User") if m['role'] == 'user' else classifier_agent) + ": " + m['text']|trim + "\n" -}}
            {%- endfor -%}
            {{- "\n" -}}
        {%- endif -%}
        {{- "Latest exchange:\n" + (classifier_user or "User") + ": " + text|trim + "\n" -}}
        {%- if classifier_answer -%}
            {{- classifier_agent + ": " + classifier_answer|trim + "\n" -}}
        {%- endif -%}
        {{- classifier_question_text -}}
    """)
}

@dataclass(frozen = True)
class Question:
    """
        A closed question about a turn, defined by the memory asking it (`QuestionMemory.question`).

            - name  : the name of the question (e.g. `pin`), in the logs and the `Classifier` repr
            - answers   : `{answer : values}`, each answer a **single character** (single token)
              and `values` the `dict` of decisions it stands for (e.g. `{'pin' : True}`)
            - default   : the answer retained when the model answers outside of `answers` (the bias)
            - text  : the multilingual text of the question (`{lang : jinja template}`, `agent`
              being the agent's name), rendered after the exchange : it ends with the expected
              answers. `None` for a question that is never rendered (tests)
            - requires_history  : without previous exchange in the session, `default` is retained
              without calling the model
    """
    name    : str
    answers : dict
    default : str
    text    : dict  = field(default = None, repr = False)
    requires_history    : bool  = False

    def __post_init__(self):
        if any(not isinstance(answer, str) or len(answer) != 1 for answer in self.answers):
            raise ValueError('The answers must be single characters, got {}'.format(list(self.answers)))
        if self.default not in self.answers:
            raise ValueError('The default answer {!r} is not one of {}'.format(self.default, list(self.answers)))

    @property
    def keys(self):
        """ The names of the decided values (e.g. `('pin', 'new_topic')`) """
        keys = []
        for values in self.answers.values():
            keys.extend(k for k in values if k not in keys)
        return tuple(keys)

    def get_text(self, lang):
        """ The (not rendered) text of the question in `lang` (fallback : english) """
        if self.text is None:
            raise ValueError('The question `{}` has no text'.format(self.name))
        return get_translation(self.text, lang)

    def render(self, lang, *, agent = DEFAULT_AGENT):
        """ The text of the question in `lang`, rendered for `agent` """
        return get_translation(self.get_text(lang), lang, agent = agent)

    def parse(self, text):
        """ `(answer, parsed)` : the first answer character of `text` (`default` if none) """
        for char in text or '':
            if char in self.answers: return char, True
        return self.default, False


@dataclass
class Decision:
    """
        The answer to a `Question` on one turn (`message` = id of the user message), plus what
        makes it auditable / replayable : the raw answer, whether it parsed, the model and prompt
        version that produced it. `time` is the turn's `now`
    """
    message : str
    answer  : str
    values  : dict
    time    : float
    raw     : Any   = None
    parsed  : bool  = True
    model   : str   = None
    prompt_version  : str   = None
    context : dict  = field(default = None, repr = False)

    @property
    def record_id(self):
        return 'decision:{}'.format(self.message)

    def to_record(self):
        """ The persisted form (a record of the `decisions` log, see `QuestionMemory`) """
        data = {k : v for k, v in asdict(self).items() if k != 'context'}
        return {'id' : self.record_id, ** data}

    @classmethod
    def from_record(cls, record):
        return cls(** {k : v for k, v in record.items() if k in cls.__dataclass_fields__})


class Classifier(MemoryTask):
    """
        Arguments :
            - question  : the `Question` to ask
            - context_turns : number of previous turns (user + assistant messages) shown to the
              model, before the current turn
            - max_new_tokens    : generation budget (1 with guided decoding, see the module docstring)
            - kwargs    : see `MemoryTask` (`model`, `lang`, `agent_name`)
    """
    def __init__(self, question, *, context_turns = 3, max_new_tokens = 1, ** kwargs):
        super().__init__(max_new_tokens = max_new_tokens, ** kwargs)
        self.question   = question
        self.context_turns  = context_turns

    def __repr__(self):
        return '<Classifier question={}>'.format(self.question.name)

    def prompt_version(self, lang):
        """ Digest of the frame and of the question's text for `lang`, and of the agent name :
            what "same prompt" means (a change of another question leaves it untouched) """
        return self.digest({
            'system'    : get_translation(_SYSTEM, lang),
            'format'    : get_translation(_FORMAT, lang),
            'question'  : self.question.get_text(lang),
            'agent_name'    : self.agent_name
        })

    def build_context(self, history, message, answer, *, group = False):
        """
            The model input : the `context_turns` last turns of `history` (a list of `Message`
            preceding the current turn), then the current user `message` and the agent's
            `answer` (text). Returns the variables of the query `format`. In a room (`group`), each
            user message is shown under the name of its author
        """
        speaker = lambda msg: (message_get(msg, 'user', None) or None) if group else None
        turns, n = [], 0
        for msg in reversed(history):
            role = message_get(msg, 'role')
            if role not in ('user', 'assistant'): continue

            turns.append({'role' : role, 'text' : message_text(msg), 'user' : speaker(msg)})
            if role == 'user':
                n += 1
                if n >= self.context_turns: break

        # `classifier_` prefix : these entries travel in the `infer` kwargs, next to the prompt
        # configuration keys (`answer_start`, ...) — the names must not collide
        return {
            'classifier_history'    : turns[::-1],
            'classifier_user'       : speaker(message),
            'text'                  : message_text(message),
            'classifier_answer'     : answer or ''
        }

    def get_prompt_kwargs(self, context, lang, agent = None):
        """
            The prompt kwargs of the classification `infer` call : the `system` prompt, the query
            `format` and its variables (the `context` of `build_context` but its `text`, which is
            the query itself, the agent's name — see `get_agent`, `agent` being the turn's — and the
            rendered question). The name of the question (`classifier_question`) travels with
            them : it reaches the runtime and the `infer` output, which tells the classification
            calls apart
        """
        agent = self.get_agent(agent)
        return {
            'system'    : get_translation(_SYSTEM, lang, agent = agent),
            'format'    : get_translation(_FORMAT, lang),
            'classifier_agent'      : agent,
            'classifier_question'   : self.question.name,
            'classifier_question_text'  : self.question.render(lang, agent = agent),
            ** {k : v for k, v in context.items() if k != 'text'}
        }

    def job(self, turn, *, model):
        """
            Snapshot of a completed `turn` (the answer is in the session) : returns the function
            running the classification, safe to call from a worker thread — it only reads the
            snapshot taken here and calls the model
        """
        return partial(
            self,
            model,
            history = history_before(turn.session, turn.message),
            message = turn.message,
            answer  = turn.pred,
            now     = turn.now,
            lang    = turn.kwargs.get('lang', None),
            agent   = turn_agent(turn),
            group   = bool(getattr(getattr(turn, 'conv', None), 'is_group', False))
        )

    def __call__(self, model, *, history, message, answer, now, lang = None, agent = None, group = False):
        """
            Asks the question on one turn and returns its `Decision`.

            Arguments :
                - model : the conversational `BaseLLM` (used unless the classifier has its own model)
                - history   : the session messages **before** the current turn
                - message   : the current user `Message`
                - answer    : the agent's answer text
                - now   : the turn's injectable time (stamps the decision and the prompt)
                - lang  : the turn's prompt language (default : the classifier's, then the model's)
                - agent : the name of the agent given to the turn (see `get_agent`)
                - group : whether the conversation is a room (the authors of the messages shown)
        """
        t0      = time.time()
        model   = self.get_model(model)
        lang    = self.get_lang(model, lang)
        context = self.build_context(history, message, answer, group = group)

        raw = None
        if self.question.requires_history and not context['classifier_history']:
            # no previous exchange to compare with : nothing to ask
            choice, parsed = self.question.default, True
        else:
            raw = self._ask(model, context, lang = lang, now = now, message = message, agent = agent)
            choice, parsed = self.question.parse(raw)

        values = dict(self.question.answers[choice])
        # observability of the live runs (bots) : the decision and its cost, logged rather than
        # recorded — the records stay identical between a live run and its replay
        logger.info('[classifier {}] message {} : {} ({:.0f} ms)'.format(
            self.question.name, message.id, values, 1000 * (time.time() - t0)
        ))
        if not parsed:
            logger.warning('Unparseable `{}` answer for message {} : {!r}'.format(
                self.question.name, message.id, raw
            ))

        return Decision(
            message = str(message.id),
            answer  = choice,
            values  = values,
            time    = now,
            raw     = raw,
            parsed  = parsed,
            model   = getattr(model, 'name', None),
            prompt_version  = self.prompt_version(lang),
            context = context
        )

    def _ask(self, model, context, *, lang, now, message, agent = None):
        """ One model call : the raw answer (`None` if the call failed) """
        kwargs = self.get_prompt_kwargs(context, lang, agent)
        # the runtime capability is checked here (rather than letting `infer` raise) so the keras
        # runtime still answers, through the free-text parsing
        if getattr(getattr(model, 'model', None), 'supports_guided_decoding', False):
            kwargs['possible_answers'] = list(self.question.answers)

        try:
            output = self.infer(model, context['text'], lang = lang, now = now, ** kwargs)
            return output.get('predicted', None) if isinstance(output, dict) else None
        except Exception:
            logger.error('The `{}` classification failed on message {}'.format(
                self.question.name, message.id
            ), exc_info = True)
            return None

    def get_config(self):
        return {'context_turns' : self.context_turns, ** super().get_config()}
