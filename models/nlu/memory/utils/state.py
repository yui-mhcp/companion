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
    `StateTracker` : asks the LLM how the latest exchange changes the **current state** of the
    conversation — the producer of the `StateMemory` (`models/nlu/memory/state_memory.py`).

    The state is a few **slots** (`StateSlot`), each a short free text where the last value wins
    (by default `agent` and `user` : where each person is and what they are doing right now, a shared
    activity in both). The tracker sees the slots, the current state (each value with
    its age), a few previous turns and the latest exchange (the user message **and** the agent's
    answer : what the agent tells it does counts), and answers one line per changed slot. A slot is
    named by its **label** in the prompt and in the answer (the label of the `user` slot is the name
    of the user, `Anna` : the name the exchange already uses), its `name` being the key of the state :

        Totoro : à table avec Anna
        Anna : -                                (`-` : the slot is cleared)
        rien                                    (nothing changes : the usual answer)

    A `MemoryTask` (`task.py`), like the `Classifier` and the `Summarizer` : it **produces, it never
    writes**. `job` takes a snapshot of a completed turn and of the state, and returns the function
    running the call, safe to call from a memory worker. `prompt_version` (digest of the frame and of
    the slots) and the model name are recorded with each `StateUpdate`, so a run is replayable from
    the log without calling the LLM.

    Parsing : a line `label : value` (or `name : value`) of a known slot (a leading `-` / `*`, backticks
    and quotes tolerated, case and accents ignored) ; an unknown slot is ignored ; the first line of a
    slot wins. An
    answer without any slot line is `parsed` only when it says that nothing changes (`rien` /
    `nothing`) : the state never changes on an unparseable answer.
"""

import re
import time
import logging
import unicodedata

from functools import partial
from dataclasses import dataclass, asdict

from utils import dedent
from .task import MemoryTask
from .turns import history_before, message_get, message_text, turn_agent, turn_user
from ...dates import elapsed_time
from ...prompts import get_translation

logger = logging.getLogger(__name__)

# the value clearing a slot, in the answer of the tracker
CLEAR       = '-'

# the name of the user when the turn gives none
_USER       = {'fr' : "l'utilisateur", 'en' : 'the user'}
_USER_LABEL = {'fr' : 'Utilisateur', 'en' : 'User'}
# an empty slot in the current state shown to the tracker
_EMPTY      = {'fr' : '(vide)', 'en' : '(empty)'}
# the answers saying that nothing changes
_NOTHING    = ('rien', 'nothing', 'none', 'aucun', 'aucune')

_LINE_RE    = re.compile(r'^[\s\-\*•`"«]*([^:`"»\n]+?)[`"»]?\s*:\s*(.*?)\s*$')

_SYSTEM = {
    'fr' : dedent("""
        {{- "Tu es le module d'état " + (agent | elide) + ", une compagne IA. Tu ne réponds pas à l'utilisateur : tu tiens à jour la situation actuelle de sa conversation avec " + agent + ", case par case, d'après le dernier échange.\n\n" -}}
        {{- "Les cases de l'état :\n" + state_slots -}}
    """),
    'en' : dedent("""
        {{- "You are the state module of " + agent + ", an AI companion. You do not answer the user: you keep the current situation of their conversation with " + agent + " up to date, slot by slot, from the latest exchange.\n\n" -}}
        {{- "The slots of the state:\n" + state_slots -}}
    """)
}

# the query `format` : the previous turns (context), the latest exchange (`text`), the current state,
# then the instructions
_FORMAT = {
    'fr' : dedent("""
        {%- if state_history -%}
            {{- "Échanges précédents :\n" + state_history|trim + "\n\n" -}}
        {%- endif -%}
        {{- "Dernier échange :\n" + text|trim + "\n\n" -}}
        {{- "État actuel :\n" + state_current|trim + "\n\n" -}}
        {{- "Consignes :\n" -}}
        {{- "- Une case dit où est la personne et ce qu'elle fait en ce moment : son lieu, sa posture ou son activité. Jamais un ressenti ni une humeur.\n" -}}
        {{- "- Change une case seulement si le dernier échange la change, explicitement ou de façon évidente (« on passe à table », « je file manger »). Ce " + (state_agent | elide('que')) + " raconte faire compte autant que ce que dit l'utilisateur.\n" -}}
        {{- "- Seul compte ce que la personne fait maintenant ou part faire tout de suite. Un projet, une habitude, un souvenir, une envie, une question ou un conseil demandé ne changent rien.\n" -}}
        {{- "- Une activité commune s'écrit dans les deux cases. Un départ ne change que la case de celui qui part.\n" -}}
        {{- "- Un retour (« je suis rentré », « je suis de retour ») termine une absence : vide la case, ou écris ce que la personne fait maintenant.\n" -}}
        {{- "- Ne réécris pas une case qui reste vraie, même pour la préciser ou la reformuler.\n" -}}
        {{- "- N'ajoute aucun détail que l'échange ne donne pas : ni lieu, ni objet, ni moment.\n" -}}
        {{- "- Pour chaque case qui change, écris une ligne qui commence par son nom (`" + state_agent + " : …` ou `" + state_user + " : …`), en une phrase courte au présent.\n" -}}
        {{- "- Écris `" + state_user + " : -` (ou `" + state_agent + " : -`) pour vider une case qui n'est plus vraie (une absence terminée, une activité finie).\n" -}}
        {{- "- Si rien ne change, réponds seulement : rien" -}}
    """),
    'en' : dedent("""
        {%- if state_history -%}
            {{- "Previous exchanges:\n" + state_history|trim + "\n\n" -}}
        {%- endif -%}
        {{- "Latest exchange:\n" + text|trim + "\n\n" -}}
        {{- "Current state:\n" + state_current|trim + "\n\n" -}}
        {{- "Instructions:\n" -}}
        {{- "- A slot says where the person is and what they are doing right now: their place, their posture or their activity. Never a feeling nor a mood.\n" -}}
        {{- "- Change a slot only if the latest exchange changes it, explicitly or obviously (“let's eat”, “I'm off to have lunch”). What " + state_agent + " tells it does counts as much as what the user says.\n" -}}
        {{- "- Only what the person does now or leaves to do right away counts. A plan, a habit, a memory, a wish, a question or a requested advice change nothing.\n" -}}
        {{- "- A shared activity is written in both slots. A departure only changes the slot of the one who leaves.\n" -}}
        {{- "- A return (“I'm home”, “I'm back”) ends an absence: clear the slot, or write what the person does now.\n" -}}
        {{- "- Do not write again a slot that is still true, not even to make it more precise or to rephrase it.\n" -}}
        {{- "- Add no detail the exchange does not give: no place, no object, no moment.\n" -}}
        {{- "- For each slot that changes, write one line starting with its name (`" + state_agent + ": …` or `" + state_user + ": …`), as a short sentence in the present tense.\n" -}}
        {{- "- Write `" + state_user + ": -` (or `" + state_agent + ": -`) to clear a slot that is no longer true (an absence over, an activity finished).\n" -}}
        {{- "- If nothing changes, answer only: nothing" -}}
    """)
}

def _fold(text):
    """ The comparable form of a slot name : lowercase, without accents, surrounding spaces nor a trailing
    parenthesis (the age copied from the current state : `Anna (il y a 5 min)`) """
    text = unicodedata.normalize('NFKD', re.sub(r'\s*\([^)]*\)\s*$', '', text.strip('*_ ')).strip('*_ ').lower())
    return ''.join(char for char in text if not unicodedata.combining(char))

@dataclass(frozen = True)
class StateSlot:
    """
        One slot of the state.

            - name  : its key (`[A-Za-z_][\\w-]*`), written by the tracker and in the logs
            - label : the multilingual label rendered to the agent (`{lang : text}`, `{agent}` / `{user}`
              being the names of the agent and of the user)
            - description   : the multilingual description of what it holds, shown to the tracker
              (same placeholders)
    """
    name    : str
    label   : dict
    description : dict

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r'[A-Za-z_][\w\-]*', self.name):
            raise ValueError('Invalid slot name : {!r}'.format(self.name))

    def get_label(self, lang, *, agent, user):
        label = get_translation(self.label, lang, agent = agent, user = user).strip()
        return label[:1].upper() + label[1:]

    def get_description(self, lang, *, agent, user):
        return get_translation(self.description, lang, agent = agent, user = user).strip()

    def get_config(self):
        return {'name' : self.name, 'label' : self.label, 'description' : self.description}

    @classmethod
    def from_config(cls, config):
        if isinstance(config, cls): return config
        return cls(** config)

# the slots of a companion : where each person is and what they are doing (a shared activity : both)
DEFAULT_SLOTS   = (
    StateSlot('agent', label = {'fr' : '{agent}', 'en' : '{agent}'}, description = {
        'fr' : "où se trouve {agent} et ce que fait {agent} en ce moment, d'après ce qu'ils se racontent.",
        'en' : 'where {agent} is and what {agent} is doing right now, from what they tell each other.'
    }),
    StateSlot('user', label = {'fr' : '{user}', 'en' : '{user}'}, description = {
        'fr' : "où se trouve {user} et ce que fait {user} en ce moment, d'après ce qu'ils se racontent.",
        'en' : 'where {user} is and what {user} is doing right now, from what they tell each other.'
    })
)

def get_slots(slots = None):
    """ The `StateSlot`s of a configuration (`None` : `DEFAULT_SLOTS`), names unique """
    slots = tuple(StateSlot.from_config(slot) for slot in (DEFAULT_SLOTS if slots is None else slots))
    names = [slot.name for slot in slots]
    if not slots or len(set(names)) != len(names):
        raise ValueError('The slots must be non-empty with unique names, got {}'.format(names))
    return slots

def user_name(user, lang):
    """ The name of the user in the prompts (`user`, else « l'utilisateur ») """
    return user or get_translation(_USER, lang)

@dataclass
class StateUpdate:
    """
        The answer of the tracker on one turn (`message` = id of the user message) : the changed
        slots (`changes`, `{slot : value}`, `None` = cleared, `{}` = nothing changes), and what makes
        it auditable / replayable. `time` is the turn's `now`, the time of every value it sets
    """
    message : str
    changes : dict
    time    : float
    session : str   = None
    raw     : str   = None
    parsed  : bool  = True
    model   : str   = None
    prompt_version  : str   = None

    @property
    def record_id(self):
        return 'state:{}'.format(self.message)

    def to_record(self):
        return {'id' : self.record_id, ** asdict(self)}

    @classmethod
    def from_record(cls, record):
        return cls(** {k : v for k, v in record.items() if k in cls.__dataclass_fields__})


class StateTracker(MemoryTask):
    """
        Arguments :
            - slots : the `StateSlot`s of the state (those of the memory)
            - context_turns : number of previous turns shown before the latest exchange
            - max_new_tokens    : generation budget of one call
            - system / format   : the texts of the prompt (`{lang : jinja text}`), replacing those of the frame
              (`None` : the frame's) — the system prompt receives `agent` and `state_slots`, the query `format`
              `text` (the latest exchange), `state_history`, `state_current`, `state_agent` and `state_user` (the
              names of the agent and of the user)
            - tool_outputs  : whether the previous turns it is shown include the outputs of the tools given back to
              the memories (e.g. the outcome of an inner conversation)
            - kwargs    : see `MemoryTask` (`model`, `lang`, `agent_name`)
    """
    def __init__(self, slots = None, *, context_turns = 1, max_new_tokens = 96, system = None, format = None,
                 tool_outputs = False, ** kwargs):
        super().__init__(max_new_tokens = max_new_tokens, ** kwargs)
        self.slots  = get_slots(slots)
        self.tool_outputs   = tool_outputs
        self.context_turns  = context_turns
        self.system = system
        self.format = format
        self._system    = system or _SYSTEM
        self._format    = format or _FORMAT

    def __repr__(self):
        return '<StateTracker slots={}>'.format([slot.name for slot in self.slots])

    def prompt_version(self, lang):
        """ Digest of the frame for `lang`, of the slots and of the agent name : what "same prompt" means """
        return self.digest({
            'system'    : get_translation(self._system, lang),
            'format'    : get_translation(self._format, lang),
            'slots'     : [slot.get_config() for slot in self.slots],
            'agent_name'    : self.agent_name
        })

    def render_messages(self, messages, lang, *, agent, user):
        """ One line per message, `{speaker} : {text}` (the user's name, else the default one) """
        sep, lines = ' : ' if lang == 'fr' else ': ', []
        for message in messages:
            text = message_text(message, self.tool_outputs).strip()
            role = message_get(message, 'role')
            if not text or role not in ('user', 'assistant'): continue

            speaker = agent if role == 'assistant' else (message_get(message, 'user') or user or get_translation(_USER_LABEL, lang))
            lines.append(speaker + sep + text)
        return '\n'.join(lines)

    def labels(self, lang, *, agent, user):
        """ `{slot name : label}` : how each slot is named in the prompt and in the answer """
        return {slot.name : slot.get_label(lang, agent = agent, user = user) for slot in self.slots}

    def render_state(self, state, now, lang, *, agent, user, tz = None):
        """ The current state shown to the tracker : one line per slot (its label), its age, `(vide)` when empty """
        labels = self.labels(lang, agent = agent, user = user)
        sep, lines = ' : ' if lang == 'fr' else ': ', []
        for slot in self.slots:
            entry = state.get(slot.name, None)
            if entry is None or entry.get('value', None) is None:
                lines.append('- ' + labels[slot.name] + sep + get_translation(_EMPTY, lang))
            else:
                age = elapsed_time(entry['t'], now, lang, tz)
                lines.append('- {} ({}){}{}'.format(labels[slot.name], age, sep, entry['value']))
        return '\n'.join(lines)

    def previous_turns(self, history):
        """ The messages of the `context_turns` last turns of `history` (user and assistant only) """
        if self.context_turns <= 0: return []

        messages, n = [], 0
        for msg in reversed(history):
            role = message_get(msg, 'role')
            if role not in ('user', 'assistant'): continue

            messages.append(msg)
            if role == 'user':
                n += 1
                if n >= self.context_turns: break
        return messages[::-1]

    def get_prompt_kwargs(self, history, state, now, lang, *, agent, user, tz = None):
        """ The prompt kwargs of the call (`state_` prefix : no collision with the prompt configuration keys) """
        sep    = ' : ' if lang == 'fr' else ': '
        labels = self.labels(lang, agent = agent, user = user)
        slots  = '\n'.join(
            '- ' + labels[slot.name] + sep + slot.get_description(lang, agent = agent, user = user) for slot in self.slots
        )
        return {
            'system'    : get_translation(self._system, lang, agent = agent, state_slots = slots),
            'format'    : get_translation(self._format, lang),
            'state_agent'   : agent,
            'state_user'    : user,
            'state_history' : self.render_messages(self.previous_turns(history), lang, agent = agent, user = user),
            'state_current' : self.render_state(state, now, lang, agent = agent, user = user, tz = tz)
        }

    def parse(self, text, labels = None):
        """ `(changes, parsed)` : the changed slots of the answer `text` (see the module docstring), a slot named
            by its `name` or by its label (`labels`, `{slot name : label}`, see `labels`) """
        names = {_fold(slot.name) : slot.name for slot in self.slots}
        names.update({_fold(label) : name for name, label in (labels or {}).items()})
        changes, nothing = {}, False
        for line in (text or '').splitlines():
            line = line.strip()
            if not line: continue
            if line.strip('.!` ').lower() in _NOTHING:
                nothing = True
                continue

            match = _LINE_RE.match(line)
            if match is None or _fold(match.group(1)) not in names: continue

            name, value = names[_fold(match.group(1))], match.group(2).strip().strip('`').strip()
            if name in changes: continue
            changes[name] = None if value in ('', CLEAR, '—', '–') else value
        return changes, bool(changes) or nothing

    def job(self, turn, *, model, state, tz = None):
        """
            Snapshot of a completed `turn` (the answer is in the session) and of the `state`
            (`{slot : {'value', 't'}}`) : returns the function running the call, safe to call from a
            worker thread (`tz` : the time zone of the ages, default : the turn's)
        """
        return partial(
            self,
            model,
            history = history_before(turn.session, turn.message),
            message = turn.message,
            answer  = turn.pred,
            state   = {name : dict(entry) for name, entry in state.items()},
            now     = turn.now,
            session = str(getattr(turn.session, 'id', None)),
            lang    = turn.kwargs.get('lang', None),
            agent   = turn_agent(turn),
            user    = turn_user(turn),
            tz      = tz or getattr(turn, 'tz', None)
        )

    def __call__(self, model, *, history, message, answer, state, now, session = None, lang = None, agent = None,
                 user = None, tz = None):
        """
            The `StateUpdate` of one turn, `None` when the call failed (never raises).

            Arguments :
                - model : the conversational `BaseLLM` (used unless the tracker has its own model)
                - history   : the session messages **before** the current turn
                - message   : the current user `Message`
                - answer    : the agent's answer text
                - state : the current state, `{slot : {'value', 't'}}`
                - now   : the turn's injectable time (stamps the update and the ages of the prompt)
                - session   : the id of the session of the turn (recorded)
                - lang  : the turn's prompt language (default : the tracker's, then the model's)
                - agent / user  : the names of the agent and of the user given to the turn
                - tz    : the time zone the ages are read in
        """
        t0 = time.time()
        try:
            model = self.get_model(model)
            lang  = self.get_lang(model, lang)
            agent = self.get_agent(agent)
            user  = user_name(user, lang)
            text  = self.render_messages([message, {'role' : 'assistant', 'content' : answer or ''}], lang, agent = agent, user = user)
            kwargs = self.get_prompt_kwargs(history, state, now, lang, agent = agent, user = user, tz = tz)

            output = self.infer(model, text, lang = lang, now = now, ** kwargs)
        except Exception:
            logger.error('The state update of message {} failed'.format(getattr(message, 'id', None)), exc_info = True)
            return None

        raw = output.get('predicted', None) if isinstance(output, dict) else None
        if raw is None: return None

        changes, parsed = self.parse(raw, self.labels(lang, agent = agent, user = user))
        logger.info('[state] message {} : {} ({:.0f} ms)'.format(message.id, changes, 1000 * (time.time() - t0)))
        if not parsed:
            logger.warning('Unparseable state answer for message {} : {!r}'.format(message.id, raw))

        return StateUpdate(
            message = str(message.id),
            changes = changes,
            time    = now,
            session = session,
            raw     = raw,
            parsed  = parsed,
            model   = getattr(model, 'name', None),
            prompt_version  = self.prompt_version(lang)
        )

    def get_config(self):
        config = {'context_turns' : self.context_turns, ** super().get_config()}
        if self.system: config['system'] = self.system
        if self.format: config['format'] = self.format
        return config
