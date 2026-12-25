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
    `QuestionMemory` : a `Memory` asking a closed **question** on every completed turn — the
    memories of the session write path (`working_memory`, `segments`, `session_memory`).

    The memory defines its `Question` (its text included) ; the `Classifier` asks it to the LLM
    at `turn_end`, **asynchronously** (a background job, see `MemoryList.submit`). The `Decision`
    is recorded in the `decisions` log (`{directory}/decisions/data.jsonl`, keyed by the decided
    message), then applied by the `apply_decision` hook — the only place where a decision turns
    into actions (pin a message, cut a segment). `load` reads the recorded decisions back, so a
    reconstruction never calls the LLM.

    A combined memory (e.g. `SessionMemory(WorkingMemory, SegmentMemory)`) holds this class once
    in its MRO : its single question is asked once per turn, and `apply_decision` follows the
    cooperative chain (every override calls `super()`, see `Memory`).
"""

from .base_memory import Memory
from .utils import Classifier, Decision

class QuestionMemory(Memory):
    """
        Arguments :
            - classifier    : the `Classifier` kwargs of its `question` (`context_turns`,
              `max_new_tokens`, `model`, `lang`, `agent_name`), or `False` to ask nothing (the
              decisions are then never taken, but the recorded ones are still read back)
            - kwargs    : see `Memory` (`directory`)
    """
    # the `Question` asked on every completed turn (required)
    question    = None

    def __init__(self, conv, session, *, classifier = None, ** kwargs):
        if self.question is None:
            raise TypeError('`{}` must define its `question`'.format(self.__class__.__name__))

        super().__init__(conv, session, ** kwargs)
        self.classifier = None
        if classifier is not False:
            self.classifier = Classifier(self.question, ** (classifier or {}))

        self.decisions  = self.open_log('decisions')
        self.last_decision  = None

    ##############################
    #           Events           #
    ##############################

    def on_turn_end(self, turn):
        """ Asks the `question` on the completed turn (its decision is applied later, see `_receive`) """
        super().on_turn_end(turn)
        if self.classifier is not None:
            self.submit(self.classifier.job(turn, model = self.model), self._receive)

    def _receive(self, decision):
        """ The `Decision` of a completed turn (applied by the `MemoryList`) : recorded, then applied
            (`None` : the job failed, nothing is decided) """
        if decision is None: return

        self.decisions.append([decision.to_record()])
        self.last_decision = decision
        self.apply_decision(decision)

    def apply_decision(self, decision):
        """ Hook : turns a `Decision` into actions (e.g. pins a message) """

    ##############################
    #    State / storage / misc  #
    ##############################

    def recorded_decisions(self):
        """ The recorded `Decision`s, in application order """
        return [Decision.from_record(record) for record in self.decisions]

    def load(self):
        """ Reads the recorded decisions back (never asks the question) """
        super().load()
        decisions = self.recorded_decisions()
        self.last_decision = decisions[-1] if decisions else None

    def surface(self):
        """ The last decision, one entry per decided value (`{'pin' : {'message', 'value', 'parsed'}}`) ;
            nothing without classifier """
        surface = super().surface()
        if self.classifier is None: return surface

        decision = self.last_decision
        surface.update({
            key : None if decision is None else {
                'message' : decision.message, 'value' : decision.values.get(key, None), 'parsed' : decision.parsed
            }
            for key in self.question.keys
        })
        return surface

    def get_config(self):
        return {
            ** super().get_config(),
            'classifier' : False if self.classifier is None else self.classifier.get_config()
        }
