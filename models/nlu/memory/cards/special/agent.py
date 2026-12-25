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
    `agent` : the identity of the agent — pinned, created empty at its first need (shown to the
    writer with no line, like `user`), and **protected** : a `write` / `edit` is accepted only with
    a turn **of the agent** in its evidence (its own message, not the user's) and a `reason` — and
    so are its sub-cards (`totoro-tenues`, see `special.family_root`). A concession under pressure is
    no reason (a rule of the prompt) ; the opinions of the user *about* the agent go to `user`. The
    model reads and writes it under the slug of the agent's name (`agent_card_name`).
"""

from utils.translation import Translation
from .base import SpecialCard
from ..card import AGENT, Card, CardError

class AgentCard(SpecialCard):
    name    = AGENT
    pinned  = True
    messages    = {
        'protected' : Translation(
            fr = "la fiche `{name}` ne change qu'avec un message écrit par {agent} dans `evidence` et une `reason`",
            en = 'the card `{name}` only changes with a message of {agent} in `evidence` and a `reason`'
        )
    }

    def default(self, user_name, prompts):
        data = prompts.agent_card_data
        return Card(name = self.name, kind = data['kind'], description = data['description'].format(agent = prompts.agent))

    def check(self, op, turns, toolkit):
        if not op.reason or not any(getattr(turn, 'role', None) == 'assistant' for turn in turns or ()):
            raise CardError('protected', self.messages['protected'].format(
                name = toolkit.prompts.display(op.target), agent = toolkit.agent
            ))
