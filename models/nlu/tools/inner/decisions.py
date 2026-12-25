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
    The tools of the agent in an inner conversation opened by a tool (`agent_tools`) : `finish` (it proposes the
    delivery) and `abandon`. Both emit an `InnerDecision`, recorded when the turn is committed, and end the turn on the
    round of the call.
"""

import logging

from utils.translation import Translation
from ...conversations.inner import ABANDON, FINISH, PENDING
from ..effects import emit_effect
from ..tool import Tool
from .tool import InnerDecision

logger = logging.getLogger(__name__)

class FinishTool(Tool):
    """ The agent proposes the delivery of its inner conversation (`finish`), approved by the approvers of its policy :
        the turn ends on its call — `proposed` : the delivery is already proposed, a call is an error
        (`already_proposed`). With the `tool` of the inner conversation and its context `ctx` : why the delivery may not
        be proposed yet (`tool.ready`), a call is then an error (`not_ready`) telling why, the turn goes on — so is a
        call while `ready` fails (`cannot_check` : nothing is proposed unchecked) ; what the agent is asked when it called
        it without a word (`tool.finish_prompt`, `InnerDecision.prompt`) """
    name    = 'finish'
    ends_turn   = True
    description = Translation(
        fr = 'Propose de livrer le résultat du fil. Ton tour s\'arrête sur cet appel : dis avant ce que tu as à dire. '
             'Le résultat attend ensuite une validation.',
        en = 'Proposes to deliver the result of the thread. Your turn ends on this call: say what you have to say '
             'before it. The result then waits for an approval.'
    )
    messages    = {
        'proposed'  : Translation(
            fr = 'Ta proposition de livrer est envoyée. Le résultat attend une validation : il n\'est pas encore '
                 'livré.',
            en = 'Your proposal to deliver is sent. The result waits for an approval: it is not delivered yet.'
        ),
        'already_proposed'  : Translation(
            fr = 'Tu as déjà proposé de livrer : le résultat attend une validation. Il n\'y a rien d\'autre à faire.',
            en = 'You already proposed to deliver: the result waits for an approval. There is nothing else to do.'
        ),
        'not_ready' : Translation(fr = '{reason}', en = '{reason}'),
        'cannot_check'  : Translation(
            fr = 'Impossible de vérifier pour l\'instant que le résultat est prêt à être livré. Il ne peut pas encore être '
                 'proposé.',
            en = 'It cannot be checked for now that the result is ready to be delivered. It cannot be proposed yet.'
        )
    }

    def __init__(self, function = None, *, proposed = False, tool = None, ctx = None, ** kwargs):
        super().__init__(function, ** kwargs)
        self.proposed   = proposed
        self.tool       = tool
        self.ctx        = ctx

    def call(self):
        if self.proposed: raise self.error('already_proposed')
        reason, failed = self._ask('ready')
        if failed: raise self.error('cannot_check')
        if reason: raise self.error('not_ready', reason = reason)
        emit_effect(InnerDecision(FINISH, prompt = self._ask('finish_prompt')[0]))
        self.log('proposed')
        return None

    def _ask(self, hook):
        """ `(value, failed)` : the hook `hook` of the tool of the inner conversation (`None` : no tool), and whether it
            failed (logged) """
        if self.tool is None or self.ctx is None: return None, False
        try:
            return getattr(self.tool, hook)(self.ctx), False
        except Exception as e:
            logger.error('[LLM] The hook `{}` of the inner conversation {} failed : {}'.format(hook, self.ctx.inner.id, repr(e)))
            return None, True

class AbandonTool(Tool):
    """ The agent abandons its inner conversation (`abandon`) : the conversation resumes without its result, the turn
        ends on its call """
    name    = 'abandon'
    ends_turn   = True
    description = Translation(
        fr = 'Abandonne le fil. Ton tour s\'arrête sur cet appel, puis la conversation reprend sans son résultat.',
        en = 'Abandons the thread. Your turn ends on this call, then the conversation resumes without its result.'
    )
    parameters  = {
        'reason'    : Translation(fr = 'Pourquoi le fil est abandonné.', en = 'Why the thread is abandoned.')
    }
    messages    = {
        'abandoned' : Translation(fr = 'Le fil est abandonné.', en = 'The thread is abandoned.')
    }

    def call(self, reason : str = None):
        emit_effect(InnerDecision(ABANDON, reason = reason))
        self.log('abandoned')
        return None

def agent_tools(ctx = None, tool = None):
    """ `finish` and `abandon`, the tools of the agent in the inner conversation of `ctx` (an `InnerContext`, `None` :
        unknown) opened by `tool` (`None` : not given) : `finish` an error telling the delivery waits for its approval
        when it is already proposed, or why it may not be proposed yet (see `FinishTool`) """
    status = getattr(ctx.inner, 'status', None) if ctx is not None else None
    return [FinishTool(proposed = status == PENDING, tool = tool, ctx = ctx), AbandonTool()]
