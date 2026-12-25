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
from .write_gate import binary_metrics

# the turn label of the gold state updates : the slots the exchange of the turn changes (`state: [agent]`, `[]` = none)
STATE_LABEL = 'state'

class StateUpdatesScorer(Scorer):
    """
        Per-slot precision / recall / F1 of the `state` memory's tracker : the gold changes are the
        scenario turn labels (`state: [agent, user]` = the slots the exchange of the turn sets, replaces or
        clears), the predicted ones the slots the update of the turn actually changed in `surface.memory`
        (`state_update.applied`, else its `changes` : see `StateMemory.surface` — a value written again or a
        cleared empty slot changes nothing ; the evaluation target flushes the jobs after every turn, so it is
        the update of *this* turn). `any` = whether the turn changes the state at all.

        The scripted turns are scored too : the tracker reads them like the others, and a shared scene
        is best set by a scripted answer (the agent's narration is part of the exchange). Labels are sparse : a
        scenario is gold as soon as one of its turns carries the label (a precision scenario declares
        `state: []` once), every other turn of it is then a turn without change, for every slot.

        Turns without observation (memory off) are skipped ; an update of another turn (a failed job)
        is counted as `n_missing`, an unparsed answer as `n_unparsed`. `unchanged_rate` = the share of
        the observed turns whose update changes nothing (the usual answer). `errors` lists every false
        positive / negative (`scenario_id`, `session`, `turn`, `slot`, `gold`).
    """

    name    = 'state_updates'

    def score(self, artifact):
        observed, errors = [], []
        n_unparsed = n_missing = 0
        for record in artifact:
            turns = [(s, t) for s, session in enumerate(record.sessions) for t in session.turns]
            if not any(STATE_LABEL in t.labels for _, t in turns): continue

            for session_idx, turn in turns:
                memory = turn.surface.get('memory', None) or {}
                if 'state_update' not in memory: continue

                update = memory['state_update']
                if not update or _is_stale(memory, update):
                    n_missing += 1
                    continue
                if update.get('parsed', True) is False: n_unparsed += 1

                gold      = _gold_slots(turn.labels.get(STATE_LABEL, None))
                predicted = set(update.get('applied', update.get('changes', None)) or {})
                observed.append((record.scenario_id, session_idx, turn.index, gold, predicted))

        slots  = sorted(set().union(* ([gold | predicted for *_, gold, predicted in observed] or [set()])))
        result = {}
        for slot in slots:
            pairs = [(slot in gold, slot in predicted) for *_, gold, predicted in observed]
            result[slot] = binary_metrics(pairs)
            errors.extend(
                {'scenario_id' : scenario_id, 'session' : session, 'turn' : index, 'slot' : slot, 'gold' : slot in gold}
                for scenario_id, session, index, gold, predicted in observed if (slot in gold) != (slot in predicted)
            )
        if observed:
            result['any'] = binary_metrics([(bool(gold), bool(predicted)) for *_, gold, predicted in observed])
            result['unchanged_rate'] = sum(1 for *_, predicted in observed if not predicted) / len(observed)
        if result or n_missing:
            result.update({'n_unparsed' : n_unparsed, 'n_missing' : n_missing, 'errors' : errors})
        return result


def _gold_slots(label):
    """ The slots of a `state` label : a list, a single name, or nothing """
    if not label: return set()
    if isinstance(label, str): return {label}
    return set(str(slot) for slot in label)

def _is_stale(memory, update):
    """ Whether the observed update belongs to another turn (both ids known and different) """
    message, update_message = memory.get('message', None), update.get('message', None)
    return message is not None and update_message is not None and str(message) != str(update_message)
