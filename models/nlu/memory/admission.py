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
    The **admission** of a turn by the memories (`Memory.admit`, asked by `MemoryManager.admit` before the session of
    the turn is resolved) : a memory may refuse a turn (`MemoryAdmissionError`), or ask that another conversation be
    closed first (an `Occupant` : the conversation holding a resource the turn needs, e.g. the single active
    conversation of an agent). The caller (`BaseLLM`) closes the session of an inactive occupant, **hands it over**
    (`MemoryManager.handover` : its memories complete what must precede another conversation, then free the resource),
    then asks again ; an occupant still active refuses the turn (`ConversationBusy`), which the caller (a bot) may
    queue, and so does an occupant whose handover did not free the resource (`HandoverFailed`, e.g. a failed task :
    tried again at the next turn).
"""

from dataclasses import dataclass

from ..conversations import TurnRefused

@dataclass(frozen = True)
class Occupant:
    """ The conversation holding a resource of the agent : `conv_id`, in the agent `directory` (`None` : in memory) """
    conv_id     : str
    directory   : str   = None

class MemoryAdmissionError(TurnRefused):
    """ A turn refused by a memory : `code` (`multi_users`, `owner`, `policy`, `busy`, `handover`, …) and a message (never
        shown to the model) — picklable (it crosses the process of a served model, see `TurnRefused`) """

class ConversationBusy(MemoryAdmissionError):
    """ The turn waits for another conversation (`occupant`, an `Occupant`) still active — `until` : the time it becomes
        inactive without a new turn (its last activity plus its inactivity gap, `None` : unknown), when a turn may be
        admitted again (a bot may queue the turn until then) """
    def __init__(self, occupant, message = None, until = None):
        super().__init__('busy', message or 'the conversation {} is active'.format(occupant.conv_id))
        self.occupant   = occupant
        self.until      = until

    def __reduce__(self):
        return type(self), (self.occupant, self.message, self.until)

class HandoverFailed(ConversationBusy):
    """ The handover of the occupant (`occupant`) did not free the resource : the turn waits (tried again at the next one) """
    def __init__(self, occupant, message = None, until = None):
        MemoryAdmissionError.__init__(self, 'handover', message or 'the handover of the conversation {} failed'.format(occupant.conv_id))
        self.occupant   = occupant
        self.until      = until
