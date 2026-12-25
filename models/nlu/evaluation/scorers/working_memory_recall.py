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

from .scorer import Scorer


class WorkingMemoryRecallScorer(Scorer):
    """
        Mechanistic check of the intra-session recall : a turn the scenario marks `now: true` must
        end up **pinned** in the working memory, and must still be there when the probe comes.

        This is deliberately *not* the judge's job : whether the agent answers the probe correctly is a
        judge question (`answer_correctness`), which mixes the memory with the generation. Here
        only the memory is observed, so a model swap that degrades the answer while the pin was
        correct is attributable — and vice versa.

        Gold : the turns labelled `now: true`. Observed : `surface.memory` — `message` (the id of
        the turn's user message, always present when the memory is on) and `working_memory` (the
        pinned ids, at the end of the turn). A pin is
            - **applied** if the id is pinned at the end of the very next turn of the session
              (the classifier runs after the turn : the evaluation target waits for it, so a
              missing pin is a classification / dispatch failure, not a scheduling artefact) ;
            - **retained** if it is still pinned at the last turn of its session (`max_items`
              eviction, a `clear` too early, ...).

        Only the sessions of scenarios carrying the label are scored ; turns without a memory
        surface (memory off) are skipped, and a labelled turn that is the last of its session is
        counted as unobservable (`n_unobserved`) rather than as a failure.
    """

    name    = 'working_memory_recall'

    def score(self, artifact):
        applied, retained, n_pins, n_unobserved = 0, 0, 0, 0
        per_scenario = {}

        for record in artifact:
            if not any(t.labels.get('now', False) for s in record.sessions for t in s.turns):
                continue

            scenario_pins, scenario_applied = 0, 0
            for session in record.sessions:
                turns = [t for t in session.turns if _pins(t) is not None]
                if len(turns) < 2: continue

                for i, turn in enumerate(turns):
                    if not turn.labels.get('now', False): continue

                    message = _memory(turn).get('message', None)
                    if message is None or i + 1 >= len(turns):
                        n_unobserved += 1
                        continue

                    n_pins += 1
                    scenario_pins += 1
                    if message in _pins(turns[i + 1]):
                        applied += 1
                        scenario_applied += 1
                    if message in _pins(turns[-1]):
                        retained += 1

            if scenario_pins:
                per_scenario[record.scenario_id] = scenario_applied / scenario_pins

        if not n_pins:
            return {'n_unobserved' : n_unobserved} if n_unobserved else {}
        return {
            'n_pins'    : n_pins,
            'n_unobserved'  : n_unobserved,
            'applied'   : applied / n_pins,
            'retained'  : retained / n_pins,
            'per_scenario'  : per_scenario
        }


def _memory(turn):
    return (turn.surface or {}).get('memory', None) or {}

def _pins(turn):
    """ The pinned ids observed at the end of `turn`, `None` when it has no memory surface """
    pins = _memory(turn).get('working_memory', None)
    return None if pins is None else [str(pin) for pin in pins]
