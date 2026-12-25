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

# Gold turn labels -> the decision observed in `surface.memory` (see `QuestionMemory.surface` :
# one entry per decided value)
GATE_LABELS = {'now' : 'pin', 'boundary' : 'new_topic'}


def binary_metrics(pairs):
    """ Confusion counts + precision / recall / F1 of `(gold, predicted)` boolean pairs
        (`None` when undefined, e.g. no positive at all) """
    tp = sum(1 for g, p in pairs if g and p)
    fp = sum(1 for g, p in pairs if not g and p)
    fn = sum(1 for g, p in pairs if g and not p)
    tn = sum(1 for g, p in pairs if not g and not p)

    precision   = tp / (tp + fp) if tp + fp else None
    recall      = tp / (tp + fn) if tp + fn else None
    f1          = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {
        'n' : len(pairs), 'tp' : tp, 'fp' : fp, 'fn' : fn, 'tn' : tn,
        'precision' : precision, 'recall' : recall, 'f1' : f1
    }


class WriteGateScorer(Scorer):
    """
        Per-label precision / recall / F1 of the write path's classifiers : the gold flags are the
        scenario turn labels (`now: true`, `boundary: true`), the predicted ones the decisions of the turn in `surface.memory` (`pin` for `now`, `new_topic` for
        `boundary` — produced by one joint question with `session_memory`, or by one question per
        memory with `working_memory` + `segments` ; the evaluation target flushes the classifiers
        after every turn, so they are the decisions of *this* turn).

        Labels are sparse : a scenario only marks the positive turns. A scenario is gold for a
        label as soon as one of its turns carries it — every other played turn of the scenario
        is then a negative. Turns without observation of a label (memory off, memory or
        classifier disabled) are skipped for it ; unparsed answers are counted apart (once per
        turn).

        The observed decision must be the one of **this** turn : `surface.memory.pin` is the last
        decision *applied*, so a classification that failed leaves the previous turn's there. A
        decision whose `message` differs from the turn's (`surface.memory.message`) is counted as
        `n_missing` (once per turn), never scored. The first turn of a session is not scored for
        `boundary` : the session start is already a hard cut, and the classifier has no previous
        exchange to compare with.

        `errors` lists every false positive / negative (`scenario_id`, `session`, `turn`,
        `label`, `gold`), the material of the error analysis.
    """

    name    = 'write_gate'

    def score(self, artifact):
        pairs, errors = {label : [] for label in GATE_LABELS}, []
        n_unparsed = n_missing = 0
        for record in artifact:
            turns = [
                (s, t) for s, session in enumerate(record.sessions) for t in session.turns
                if not t.scripted
            ]
            gold_labels = [
                label for label in GATE_LABELS if any(label in t.labels for _, t in turns)
            ]
            if not gold_labels: continue

            for session_idx, turn in turns:
                memory  = turn.surface.get('memory', None) or {}
                missing = unparsed = False
                for label in gold_labels:
                    decision = memory.get(GATE_LABELS[label], None)
                    if not decision: continue
                    if _is_stale(memory, decision):
                        missing = True
                        continue
                    if decision.get('parsed', True) is False: unparsed = True
                    if label == 'boundary' and turn.index == 0: continue

                    gold, predicted = bool(turn.labels.get(label, False)), bool(decision.get('value', False))
                    pairs[label].append((gold, predicted))
                    if gold != predicted:
                        errors.append({
                            'scenario_id'   : record.scenario_id,
                            'session'   : session_idx,
                            'turn'      : turn.index,
                            'label'     : label,
                            'gold'      : gold
                        })

                n_missing  += int(missing)
                n_unparsed += int(unparsed)

        result = {label : binary_metrics(p) for label, p in pairs.items() if p}
        if result or n_missing:
            result.update({'n_unparsed' : n_unparsed, 'n_missing' : n_missing, 'errors' : errors})
        return result


def _is_stale(memory, decision):
    """ Whether the observed decision belongs to another turn (both ids known and different) """
    message, decision_message = memory.get('message', None), decision.get('message', None)
    return message is not None and decision_message is not None and str(message) != str(decision_message)
