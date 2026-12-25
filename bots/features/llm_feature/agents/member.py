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
    `PromptedMember` : an agent of the model (`models.nlu.agents.Agent`, e.g. a coding agent) taking part in an inner
    conversation — never listening by itself : the bot prompts it, **one run per message addressing it**, in the folder
    the tool of the inner conversation gives (`AgentMember.workspace`), with what it gives besides (`resources` of its
    view, `InnerTool.agent_resources` : the repository it reads, the folders first on its `PATH`).

        - **its first run** starts when the inner conversation opens (never when the bot starts again) : the message
          `first_message` (a Jinja template : the copies of the conversation it was opened from, the name of the inner
          conversation…), a run of an opening ;
        - **its run of a reopening** : the inner conversation opened again by another call (its `call_id`, kept in the
          state of its agent) continues its session with the message `reopen_message` (the copies of the new opening,
          how the previous one ended : `previous`), a run of an opening too ;
        - **its next runs** : each message addressing it, after the messages heard since its last run (a buffer :
          « Depuis ton dernier message : … »), one run at a time. The events of the journal of the inner conversation
          join its buffer too (`event_texts` : the proposal of the delivery, a refusal with its reason, a failed
          delivery, the edits of an approver with their differences) ;
        - **what it does** during a run (`AgentMember.activity`, `think` then what its agent tells) : the clients show it,
          and a delivery waits while it runs (`busy`) ;
        - **its role** (`role`, a Jinja template) is the same at every run : the prefix of its session stays the same ;
        - **what enters the inner conversation** : the final text of a run only (`Agent.answer`), said through the
          decision of speech of the agent of the bot (it answers when it is named). A run that fails, or that its agent
          refuses (`Agent.refusal`, said once), says why, heard only ;
        - **its folder** (`AgentMember.directory`) is the folder of its agent : its state, its journal — each run
          recorded with the messages it answered ;
        - **its budget** (`budget : {runs, duration, cost_usd}`, its own, else the `budget` of the policy of the inner
          conversation) : read from the journal of its agent before each run, a run beyond it is not made (said once,
          heard) ;
        - **stopped** with its inner conversation : the run of its agent killed.
"""

import asyncio
import logging

from .. import sessions
from ..inner import AGENT_ACTOR_ID, CLOSED_STATUSES, AgentMember

logger = logging.getLogger(__name__)

# the most characters of the answer of a run said in the inner conversation
MAX_TEXT    = 4000
DEFAULT_LANG    = 'en'

# the texts of the member when nothing else is set (Jinja templates, `{lang : text}` when they hold words)
FIRST_MESSAGE   = (
    '{% for message in copies %}{{ message.author }} : {{ message.text }}\n{% endfor %}'
    '{% for message in buffer %}{{ message.author }} : {{ message.text }}\n{% endfor %}'
)
_BUFFER     = '{% for message in buffer %}{{ message.author }} : {{ message.text }}\n{% endfor %}'
FOLLOWUP    = {
    'en'    : '{% if buffer | length > 1 %}Since your last message:\n{% endif %}' + _BUFFER,
    'fr'    : '{% if buffer | length > 1 %}Depuis ton dernier message :\n{% endif %}' + _BUFFER
}
REOPEN_MESSAGE  = FIRST_MESSAGE
FAILED      = {
    'en'    : '[The run of {{ member }} failed: {{ error }}]',
    'fr'    : '[Le run de {{ member }} a échoué : {{ error }}]'
}
OVER_BUDGET = {
    'en'    : '[The budget of {{ member }} is reached ({{ runs }} runs, ${{ cost }}): a decision is needed.]',
    'fr'    : '[Le budget de {{ member }} est atteint ({{ runs }} runs, {{ cost }} $) : il attend une décision.]'
}
# the events of the journal of the inner conversation joining its buffer, after the name of their author (Jinja
# templates : `by`, `reason`, `edits` `{key : difference}`, `agent`), the edits first
_EDITED     = '{% for key in edits %}`{{ key }}`{% if not loop.last %}, {% endif %}{% endfor %}'
_DIFFS      = '{% for key, diff in edits.items() %}```diff\n{{ diff }}```\n{% endfor %}'
EVENT_TEXTS = {
    'edits'         : {
        'en'    : '[edited ' + _EDITED + ':]\n' + _DIFFS,
        'fr'    : '[a modifié ' + _EDITED + ' :]\n' + _DIFFS
    },
    'finish'        : {'en' : '[proposes to deliver.]', 'fr' : '[propose de livrer.]'},
    'refuse_close'  : {
        'en'    : '[asks for changes{% if reason %}: {{ reason }}{% endif %}]',
        'fr'    : '[demande des retouches{% if reason %} : {{ reason }}{% endif %}]'
    },
    'delivery_failed'   : {
        'en'    : '[The delivery failed{% if reason %}: {{ reason }}{% endif %}]',
        'fr'    : '[La livraison a échoué{% if reason %} : {{ reason }}{% endif %}]'
    }
}
# the author of an event of the journal decided by nobody (a failed delivery)
EVENT_AUTHOR    = {'en' : 'Workshop', 'fr' : 'Atelier'}

class PromptedMember(AgentMember):
    """
        Arguments (besides those of `AgentMember`) :
            - agent     : its `Agent` (see `models.nlu.agents`)
            - role / first_message / reopen_message / followup : its texts (Jinja templates, see the module docstring),
              a `str` or `{lang : text}` ; their variables : `agent`, `user` (the names of the agent and the user of the
              bot), `member` (its own name), `name` (the name of the inner conversation, `None` : none yet), `arguments`
              (the arguments of the call that opened it, e.g. a name suggested), `inner`, `workspace`, `copies` and
              `buffer` (`[{author, text}]`), `previous` (in `reopen_message` : how its previous opening ended,
              `{status, reason}`, `None` : unknown), `repository` (of its resources) and those of `variables`
            - event_texts : the texts of the events of the journal joining its buffer (`{event : template}`, `edits`
              for the edits of an approver, default : `EVENT_TEXTS`)
            - variables : extra variables of its texts
            - lang      : the language of its texts (`None` : the one of the bot)
            - budget    : `{runs, duration, cost_usd}` (`None` : the budget of the policy of the inner conversation)
    """
    def __init__(self,
                 id,
                 agent,
                 *,
                 name   = None,
                 role   = None,
                 first_message  = FIRST_MESSAGE,
                 reopen_message = REOPEN_MESSAGE,
                 followup   = FOLLOWUP,
                 event_texts    = None,
                 variables  = None,
                 lang   = None,
                 budget = None
                ):
        # before `AgentMember`, which sets its folder (the folder of its agent)
        self.agent  = agent
        super().__init__(id, name = name)
        self.texts  = {
            'role' : role, 'first_message' : first_message, 'reopen_message' : reopen_message, 'followup' : followup
        }
        self.event_texts    = {** EVENT_TEXTS, ** (event_texts or {})}
        self.variables  = dict(variables or {})
        self._lang      = lang
        self.budget     = budget

        self._buffer    = []        # `[{author, text, message_id}]` : the messages since its last run
        self._lock      = asyncio.Lock()
        self._stopped   = False
        self._budget_told   = False
        self._refusal_told  = False

    @property
    def lang(self):
        """ The language of its texts : its own one, else the one of the bot """
        bot = getattr(self.conversations, 'bot', None)
        return self._lang or getattr(bot, 'lang', None) or DEFAULT_LANG

    @property
    def directory(self):
        """ Its folder in the inner conversation : the folder of its agent """
        return self.agent.directory

    @directory.setter
    def directory(self, value):
        self.agent.directory = value

    @property
    def busy(self):
        """ Whether a run is in progress (or waits for the previous one) """
        return self._lock.locked()

    @property
    def resources(self):
        """ What the tool of the inner conversation gives it (`{repository, path}`, `{}` : nothing) """
        return dict((self.view or {}).get('resources', None) or {})

    ##############################
    #         Membership         #
    ##############################

    async def start(self, view, *, restarted = False):
        """ The state of its agent read again, then unless the bot started again : its first run, or the run of a
            reopening when its session started for another opening (another call) """
        state = self.agent.load_state()
        if restarted: return
        if not self.agent.session_id:
            self.conversations.bot.schedule(self._run(first = True))
        elif (view or {}).get('call_id', None) and state.get('call_id', None) != view['call_id']:
            self.conversations.bot.schedule(self._run(reopened = True))

    async def deliver(self, event, *, addressed = False):
        """ The message joins its buffer, a run follows when it addresses it """
        text = (getattr(event, 'text', None) or '').strip()
        if not text: return
        author = getattr(event, 'user', None) or self._agent_name()
        self._buffer.append({'author' : author, 'text' : text, 'message_id' : getattr(event, 'exchange_id', None)})
        if addressed: await self._run()

    async def on_event(self, event):
        """ An event of the journal joins its buffer (the edits of an approver first, then the event) : never a run """
        name   = event.get('event', None)
        author = event.get('by_name', None) or (self._agent_name() if event.get('by', None) == AGENT_ACTOR_ID else None)
        if event.get('edits', None) and self.event_texts.get('edits', None):
            editor = event.get('edited_by_name', None) or author or self._user_name()
            self._buffer.append({
                'author' : editor, 'text' : self._render(self.event_texts['edits'], by = editor, edits = event['edits'])
            })
        if self.event_texts.get(name, None):
            nobody = self._localize(EVENT_AUTHOR)
            by = author or (self._user_name() if event.get('by', None) is not None else nobody)
            text = self._render(self.event_texts[name], by = by, reason = event.get('reason', None))
            self._buffer.append({'author' : by if event.get('by', None) is not None else nobody, 'text' : text})

    async def stop(self, status):
        """ The run of its agent killed : the inner conversation is over """
        self._stopped = True
        self.agent.stop()

    ##############################
    #            Runs            #
    ##############################

    async def _run(self, *, first = False, reopened = False):
        """ One run (one at a time) : its prompt (the first message, the message of a reopening, else the buffer), its
            agent, its journal, its answer said in the inner conversation """
        async with self._lock:
            if self._stopped: return None
            first = first or not self.agent.session_id
            reopened = reopened and not first
            if not first and not reopened and not self._buffer: return None
            over = self._over_budget()
            if over is not None:
                if not self._budget_told:
                    self._budget_told = True
                    await self.say(self._render(OVER_BUDGET, ** over), answer = False)
                return None

            if not self.workspace or not self.resources: await self._refresh()
            refusal = self.agent.refusal(self.resources)
            if refusal is not None:
                if not self._refusal_told:
                    self._refusal_told = True
                    await self.say(self._render(FAILED, error = refusal), answer = False)
                logger.error('[agents] {} refuses to run in {} : {}'.format(self.id, (self.view or {}).get('inner', None), refusal))
                return None

            buffer, self._buffer = self._buffer, []
            prompt = self._prompt(buffer, first = first, reopened = reopened)
            if (first or reopened) and (self.view or {}).get('call_id', None):
                self.agent.state['call_id'] = self.view['call_id']
            role = self._render(self.texts['role']) if self.texts['role'] else None
            await self._activity('think')
            try:
                record = await self.agent.run(
                    prompt, opening = first or reopened, system = role, workdir = self.workspace or self.directory,
                    resources = self.resources, on_activity = self._activity
                )
            finally:
                await self._activity(None)
            if reopened: record['reopened'] = True
            record['answered'] = [m['message_id'] for m in buffer if m.get('message_id', None)]
            record['buffered'] = len(buffer)
            self.agent.log(record)

        if self._stopped: return record
        text = self.agent.answer(record)
        if record.get('error', None) or not text or not text.strip():
            await self.say(self._render(FAILED, error = record.get('error', None) or 'no answer'), answer = False)
        else:
            text = text.strip()
            if len(text) > MAX_TEXT: text = text[: MAX_TEXT].rstrip() + ' […]'
            await self.say(text)
        return record

    async def _refresh(self):
        """ Its view read again (its `workspace`, its `resources` : unknown while the model was not loaded), never failing
            a run """
        refresh = getattr(self.conversations, 'refresh_member', None)
        if refresh is None: return
        try:
            await refresh(self)
        except Exception as e:
            logger.warning('[agents] The view of {} could not be read again : {}'.format(self.id, repr(e)))

    async def _activity(self, action, target = None):
        """ Tells what it does (`AgentMember.activity`), never failing a run """
        if self._stopped and action is not None: return
        try:
            await self.activity(action, target)
        except Exception as e:
            logger.warning('[agents] The activity of {} could not be told : {}'.format(self.id, repr(e)))

    def _over_budget(self):
        """ The totals of its agent when one exceeds its budget (`None` : within) """
        budget = self.budget if self.budget is not None else ((self.view or {}).get('budget', None) or {})
        if not isinstance(budget, dict) or not budget: return None
        totals = self.agent.totals()
        if (budget.get('runs', None) is not None and totals['runs'] >= budget['runs']) or (
            budget.get('duration', None) is not None and totals['duration'] >= budget['duration']
        ) or (budget.get('cost_usd', None) is not None and totals['cost'] >= budget['cost_usd']):
            return totals
        return None

    ##############################
    #           Texts            #
    ##############################

    def _prompt(self, buffer, *, first = False, reopened = False):
        if first:       return self._render(self.texts['first_message'], buffer = buffer, copies = self._copies())
        if reopened:    return self._render(
            self.texts['reopen_message'], buffer = buffer, copies = self._copies(last = True), previous = self._previous()
        )
        return self._render(self.texts['followup'], buffer = buffer, copies = [])

    def _localize(self, text):
        """ `text` (a `str` or `{lang : text}`) in the language of the member (else in English, else the first one) """
        if not isinstance(text, dict): return text
        return text.get(self.lang, None) or text.get(DEFAULT_LANG, None) or next(iter(text.values()), '')

    def _render(self, template, ** kwargs):
        """ `template` (a `str` or `{lang : text}`) rendered with the variables of the member """
        import jinja2

        template = self._localize(template)
        variables = {
            'agent' : self._agent_name(), 'user' : self._user_name(), 'member' : self.name,
            'name' : (self.view or {}).get('name', None), 'arguments' : dict((self.view or {}).get('arguments', None) or {}),
            'inner' : (self.view or {}).get('inner', None), 'workspace' : self.workspace,
            'repository' : self.resources.get('repository', None), ** self.variables, ** kwargs
        }
        return jinja2.Template(template or '', keep_trailing_newline = False).render(** variables).strip()

    def _agent_name(self):
        llm = getattr(self.conversations, 'llm', None)
        return (getattr(llm, 'config', None) or {}).get('agent', None) or 'Assistant'

    def _user_name(self):
        llm = getattr(self.conversations, 'llm', None)
        return (getattr(llm, 'config', None) or {}).get('user', None) or 'User'

    def _copies(self, last = False):
        """ The copies of the conversation the inner conversation was opened from (see `sessions.inner_copies`) : those
            of its first session, or of its last one (`last`, the copies of its last opening) """
        llm = getattr(self.conversations, 'llm', None)
        agent_dir = getattr(llm, 'agent_dir', None)
        if not agent_dir or self.origin is None or not (self.view or {}).get('inner', None): return []
        return sessions.inner_copies(
            agent_dir, self.conversations.conv_id_of(self.origin), self.view['inner'], last = last,
            agent = self._agent_name(), user = self._user_name()
        )

    def _previous(self):
        """ How the previous opening of the inner conversation ended (`{status, reason}`, from the journal of its view :
            the event closing it before its last opening), `None` : unknown """
        events = list((self.view or {}).get('events', None) or ())
        opened = max((i for i, event in enumerate(events) if event.get('event', None) == 'open'), default = None)
        if not opened: return None
        closing = events[opened - 1]
        if closing.get('status', None) not in CLOSED_STATUSES: return None
        return {'status' : closing['status'], 'reason' : closing.get('reason', None)}
