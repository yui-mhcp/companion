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
    `ConversationMode` : the base of the features answering the exchanges of a modality with the LLM of the bot
    (`TextChat`, `PushToTalk`). The models are those of the `ResourceManager` of the bot, by role.
"""

import time

from .feature import Feature
from ..core.displays import display_event
from ..core.document_manager import DocumentManager
from ..core.events import (
    INNER_CLOSED, INTERNAL_ERROR, TOO_LONG, UNAUTHORIZED, UNAVAILABLE, USER, Activity, MessageEvent, Trace
)
from ..core.exchange import ExchangeError
from ..core.message import GROUP_KIND, conversation_kind

# what the model reports when a turn is rolled back without answer (its `error`, see `BaseLLM.infer`), or refused by
# its conversation or its memories (the `code` of a `TurnRefused`, see `models/nlu/conversations/refusal.py`)
NO_ANSWER_DETAILS   = {
    None    : 'The model gave no answer',
    'context_overflow'  : 'The answer did not fit in the context of the model',
    'no_answer' : 'The model stopped before answering',
    'busy'      : 'The assistant is in another conversation : try again later',
    'handover'  : 'The assistant could not leave its previous conversation : try again later',
    'policy'    : 'The memory configuration of this channel contradicts the one of the agent',
    'kind'      : 'This channel was declared of another kind (a DM or a room)',
    'dm'        : 'This conversation is the DM of another user',
    'multi_users'   : 'The memory of the assistant admits a single user per session',
    'owner'     : 'This user is not an owner of the memory of the assistant',
    'account'   : 'This account is not known by the assistant',
    'presence'  : 'The assistant does not take part in this room',
    'room'      : 'The assistant does not take part in this room',
    'suspended' : 'The conversation is suspended on an inner conversation : it resumes once it is over',
    'not_suspended' : 'The conversation is not suspended : nothing to resume',
    'speaker'   : 'This user may not speak in this inner conversation',
    'thread_closed' : 'This inner conversation is closed',
    'unknown_thread'    : 'This inner conversation does not exist'
}
# the code of the exchange error of a refused turn (`INTERNAL_ERROR` by default)
REFUSAL_CODES   = {
    'busy' : UNAVAILABLE, 'handover' : UNAVAILABLE, 'owner' : UNAUTHORIZED, 'dm' : UNAUTHORIZED, 'account' : UNAUTHORIZED,
    'presence' : UNAUTHORIZED, 'room' : UNAUTHORIZED, 'context_overflow' : TOO_LONG, 'suspended' : UNAVAILABLE,
    'speaker' : UNAUTHORIZED, 'thread_closed' : INNER_CLOSED, 'unknown_thread' : INNER_CLOSED
}

class ConversationMode(Feature):
    """
        Arguments :
            - models    : `{role : model name}`, the names of the models of its `roles` in the `ResourceManager` of the
              bot (default : the role itself)
    """
    roles   = ('llm', )

    def __init__(self, *, models = None):
        super().__init__()
        unknown = set(models or {}) - set(self.roles)
        if unknown: raise ValueError('`{}` has no model role {}'.format(self.__class__.__name__, sorted(unknown)))
        self.model_names    = {** {role : role for role in self.roles}, ** (models or {})}

    @property
    def llm(self):
        return self.model('llm')

    def model(self, role):
        """ The model of `role` in the `ResourceManager` of the bot """
        if self.bot is None or self.bot.resources is None:
            raise RuntimeError('`{}` needs a bot with a `ResourceManager`'.format(self.__class__.__name__))
        return self.bot.resources.models[self.model_names[role]]

    async def open_turn(self, exchange, text):
        """ Open the turn of `exchange` : the session it closes (inactivity) announced, then the `message` of its user
            (`text`, its attachments, its author in a room and in an inner conversation — an agent by its id). Return
            the time of the turn, which the model must be given (`now`) """
        now = time.time()
        await self.llm.announce_boundary(exchange.origin, now)
        authors = conversation_kind(exchange.origin) == GROUP_KIND or exchange.inner is not None
        author  = getattr(exchange.origin, 'agent', None) or exchange.user_id
        await self.bot.emit(exchange.origin, MessageEvent(
            exchange.id, USER, text,
            final   = True,
            attachments = exchange.attachments or None,
            files   = exchange.attached_files or None,
            user    = exchange.user if authors else None,
            user_id = str(author) if authors and author is not None else None
        ))
        return now

    def turn_config(self, exchange, now, files, ** kwargs):
        """ The kwargs of the request of `exchange` (see `LLMFeature.prepare_config`) with its `files` (explicit, even
            empty : no other file of the channel is given) """
        return {
            'now'   : now,
            'lang'  : self.bot.lang,
            'user'  : exchange.user,
            'user_id'   : exchange.user_id,
            'channel_id'    : exchange.channel_id,
            'kind'      : conversation_kind(exchange.origin),
            'origin'    : exchange.origin,
            # persisted with the messages of the turn : it matches the history with the exchanges
            'exchange_id'   : exchange.id,
            'attachments'   : DocumentManager.map_files_to_format(files),
            ** kwargs
        }

    def activity_listener(self, exchange, before = None):
        """ The `on_event` of the request of `exchange` : the activities of its turn and the views its calls show, emitted
            while it is valid, after `before()` when given (e.g. the pending update of the answer) """
        async def on_event(event):
            told = display_event(exchange.id, event) or Activity.from_event(exchange.id, event)
            if told is None or not exchange.is_valid: return
            if before is not None: await before()
            await self.bot.emit(exchange.origin, told)
        return on_event

    def request_state(self, exchange):
        """ The `state` of the request of `exchange` (filled by `LLMFeature.astream`) : aborting the exchange aborts
            its request, even before its first token """
        state = {}
        exchange.on_abort(lambda: self.llm.abort_request(state.get('request_id', None)))
        return state

    async def trace(self, exchange, name, ** data):
        await self.bot.emit(exchange.origin, Trace(name, exchange.id, data = data or None))

def refusal_error(code):
    """ The `ExchangeError` of a turn refused with `code` (see `NO_ANSWER_DETAILS`) """
    return ExchangeError(REFUSAL_CODES.get(code, INTERNAL_ERROR), NO_ANSWER_DETAILS.get(code, NO_ANSWER_DETAILS[None]))
