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
    `Summarizer` : asks the LLM a summary of a block of turns — the producer of the
    `SummaryMemory` (`models/nlu/memory/summary_memory.py`).

    A `MemoryTask` (`task.py`), like the `Classifier` : it **summarizes, it never writes**.
    `job` takes a snapshot (the messages of the blocks, the previous summary, the time and the
    language) and returns the function running the summaries, safe to call from a memory worker :
    it only reads that snapshot and calls the model (a separate, greedy `infer` per summary : a
    summary must never trigger a memory). `prompt_version` (digest of the frame) and the model
    name are recorded with each summary, so a run is replayable from the log without calling the
    LLM.

    Prompt : a single frame per language — the summaries are read in the prompt (continuity of
    the session) **and**, later, retrieved out of context (episodic memory), whose constraints
    include the former ones :
        - entities named explicitly (no pronoun referring to the previous summary, given as
          context only) ;
        - concrete details kept (identifiers, figures, names, decisions, open points), no
          generalization, nothing invented ;
        - no date in the text (the times are metadata, rendered by each use) ;
        - a length proportional to the content.
    An agent may add its own `instructions` (e.g. the emotion of the exchange, not only its
    facts) : extra lines appended to the instructions of the frame, part of the `prompt_version`.

    Blocks : `summarize` produces the summaries of several consecutive blocks, **chained** (each
    one receives the previous summary as context). It never raises : it stops at the first
    failure (exception, empty answer) and returns the summaries produced so far — the caller keeps
    the remaining messages raw (no gap).

    Truncation : a summary whose generation reached `max_new_tokens` is kept, flagged
    `truncated` (and logged).
"""

import time
import logging

from functools import partial
from dataclasses import dataclass

from utils import dedent
from .task import MemoryTask
from .turns import message_get, message_text
from ...prompts import get_translation

logger = logging.getLogger(__name__)

# the default name of the user in the rendered block (a message with a `user` name uses it)
_USER = {'fr' : 'Utilisateur', 'en' : 'User'}

_SYSTEM = {
    'fr' : (
        "Tu es le module de mémoire {{ agent | elide }}, une compagne IA. Tu ne réponds pas à "
        "l'utilisateur : tu résumes un extrait de sa conversation avec {{ agent }}, afin "
        "{{ agent | elide('que') }} puisse s'en souvenir plus tard sans relire l'extrait."
    ),
    'en' : (
        "You are the memory module of {agent}, an AI companion. You do not answer the user: you "
        "summarize an excerpt of their conversation with {agent}, so that {agent} can remember it "
        "later without reading the excerpt again."
    )
}

# the query `format` : the previous summary (context), the excerpt (`text`, rendered by
# `render_block`), then the instructions
_FORMAT = {
    'fr' : dedent("""
        {%- if summarizer_previous -%}
            {{- "Résumé de la partie précédente (contexte uniquement : ne le répète pas et n'y fais pas référence) :\n" + summarizer_previous|trim + "\n\n" -}}
        {%- endif -%}
        {{- "Extrait à résumer :\n" + text|trim + "\n\n" -}}
        {{- "Consignes : écris en français un résumé factuel de cet extrait, à la troisième personne.\n" -}}
        {{- "- Nomme explicitement les personnes, lieux, objets et projets : aucun pronom ne doit renvoyer à la partie précédente.\n" -}}
        {{- "- Conserve les détails concrets : identifiants, codes, chiffres, noms, décisions prises et points restés en suspens.\n" -}}
        {{- "- Ne généralise pas, n'invente rien, n'ajoute aucun commentaire, et n'indique pas de date.\n" -}}
        {{- "- Longueur proportionnelle au contenu : une phrase pour un échange anodin, quelques phrases pour un échange riche, un paragraphe au plus.\n" -}}
        {%- if summarizer_instructions -%}
            {{- summarizer_instructions|trim + "\n" -}}
        {%- endif -%}
        {{- "Réponds uniquement par le résumé." -}}
    """),
    'en' : dedent("""
        {%- if summarizer_previous -%}
            {{- "Summary of the previous part (context only: do not repeat it nor refer to it):\n" + summarizer_previous|trim + "\n\n" -}}
        {%- endif -%}
        {{- "Excerpt to summarize:\n" + text|trim + "\n\n" -}}
        {{- "Instructions: write in English a factual summary of this excerpt, in the third person.\n" -}}
        {{- "- Name people, places, objects and projects explicitly: no pronoun may refer to the previous part.\n" -}}
        {{- "- Keep the concrete details: identifiers, codes, figures, names, decisions made and open points.\n" -}}
        {{- "- Do not generalize, do not invent anything, add no comment, and give no date.\n" -}}
        {{- "- Length proportional to the content: one sentence for a trivial exchange, a few sentences for a rich one, one paragraph at most.\n" -}}
        {%- if summarizer_instructions -%}
            {{- summarizer_instructions|trim + "\n" -}}
        {%- endif -%}
        {{- "Answer with the summary only." -}}
    """)
}

@dataclass
class Summary:
    """ The summary of one block : its text, and what makes it auditable / replayable """
    text    : str
    model   : str   = None
    prompt_version  : str   = None
    truncated   : bool  = False


class Summarizer(MemoryTask):
    """
        Arguments :
            - max_new_tokens    : generation budget of one summary (a cap : the length is asked
              by the prompt ; reaching it flags the summary `truncated`)
            - instructions  : extra instructions appended to the frame's (a `str` or `{lang : text}`,
              e.g. a `- ...` line ; `None` = the frame alone)
            - kwargs    : see `MemoryTask` (`model`, `lang`, `agent_name`)
    """
    def __init__(self, *, max_new_tokens = 512, instructions = None, ** kwargs):
        super().__init__(max_new_tokens = max_new_tokens, ** kwargs)
        self.instructions   = instructions

    def __repr__(self):
        return '<Summarizer max_new_tokens={}{}>'.format(
            self.max_new_tokens, ' instructions' if self.instructions else ''
        )

    def prompt_version(self, lang):
        """ Digest of the frame for `lang`, of the agent name and of the extra `instructions` (only
            when given : the digest of a frame alone never changes) : what "same prompt" means """
        parts = {
            'system'    : get_translation(_SYSTEM, lang),
            'format'    : get_translation(_FORMAT, lang),
            'user'      : get_translation(_USER, lang),
            'agent_name'    : self.agent_name
        }
        instructions = self.get_instructions(lang)
        if instructions: parts['instructions'] = instructions
        return self.digest(parts)

    def get_instructions(self, lang):
        """ The extra `instructions` in `lang` (`''` without) """
        return get_translation(self.instructions, lang).strip() if self.instructions else ''

    def render_block(self, messages, lang, agent = None):
        """ The excerpt : one line per message, `{speaker} : {text}` (the user's name when the
            message has one, e.g. in a multi-user session ; the agent's : see `get_agent`) """
        agent = self.get_agent(agent)
        user  = get_translation(_USER, lang)
        sep   = ' : ' if lang == 'fr' else ': '
        lines = []
        for message in messages:
            text = message_text(message).strip()
            if not text: continue

            role = message_get(message, 'role')
            if role == 'user':          speaker = message_get(message, 'user') or user
            elif role == 'assistant':   speaker = agent
            else:                       continue
            lines.append(speaker + sep + text)
        return '\n'.join(lines)

    def get_prompt_kwargs(self, previous, lang, agent = None):
        """ The prompt kwargs of a summary `infer` call (`summarizer_` prefix : no collision
            with the prompt configuration keys) """
        return {
            'system'    : get_translation(_SYSTEM, lang, agent = self.get_agent(agent)),
            'format'    : get_translation(_FORMAT, lang),
            'summarizer_previous'   : previous or '',
            'summarizer_instructions'   : self.get_instructions(lang)
        }

    def job(self, blocks, *, model, previous = None, now = None, lang = None, agent = None):
        """
            Snapshot of the `blocks` to summarize (lists of `Message`, oldest first) : returns
            the function running `summarize`, safe to call from a worker thread
        """
        return partial(
            self.summarize, model,
            blocks = [list(block) for block in blocks], previous = previous, now = now, lang = lang, agent = agent
        )

    def summarize(self, model, *, blocks, previous = None, now = None, lang = None, agent = None):
        """
            The chained summaries of `blocks` (see the module docstring) : a list of `Summary`,
            shorter than `blocks` if a summary failed (never raises)
        """
        summaries = []
        for block in blocks:
            summary = self(model, messages = block, previous = previous, now = now, lang = lang, agent = agent)
            if summary is None: break

            summaries.append(summary)
            previous = summary.text
        return summaries

    def __call__(self, model, *, messages, previous = None, now = None, lang = None, agent = None):
        """
            Summarizes one block of `messages` : the `Summary`, `None` on failure.

            Arguments :
                - model : the conversational `BaseLLM` (used unless the summarizer has its own)
                - messages  : the messages of the block (`Message` or message `dict`)
                - previous  : the text of the previous summary (context, `None` if none)
                - now   : the injectable time of the call (default : the last message's time)
                - lang  : the prompt language (default : the summarizer's, then the model's)
                - agent : the name of the agent given to the turns (see `get_agent`)
        """
        t0 = time.time()
        try:
            model = self.get_model(model)
            lang  = self.get_lang(model, lang)
            text  = self.render_block(messages, lang, agent)
            if not text: return None
            if now is None: now = message_get(messages[-1], 'time')

            output = self.infer(model, text, lang = lang, now = now, ** self.get_prompt_kwargs(previous, lang, agent))
        except Exception:
            logger.error('The summary of {} message(s) failed'.format(len(messages)), exc_info = True)
            return None

        predicted = output.get('predicted', None) if isinstance(output, dict) else None
        if not predicted or not predicted.strip():
            logger.warning('Empty summary for {} message(s)'.format(len(messages)))
            return None

        n_tokens  = output.get('n_output_tokens', None)
        truncated = n_tokens is not None and n_tokens >= self.max_new_tokens
        if truncated:
            logger.warning('A summary reached `max_new_tokens` ({}) : it is truncated'.format(self.max_new_tokens))
        logger.info('[summarizer] {} message(s) summarized ({:.0f} ms)'.format(
            len(messages), 1000 * (time.time() - t0)
        ))

        return Summary(
            text    = predicted.strip(),
            model   = getattr(model, 'name', None),
            prompt_version  = self.prompt_version(lang),
            truncated   = truncated
        )

    def get_config(self):
        return {** super().get_config(), 'instructions' : self.instructions}
