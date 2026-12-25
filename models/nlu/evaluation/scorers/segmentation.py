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


def _segment_indices(boundaries):
    """ Segment index of each turn from the per-turn "opens a new segment" flags """
    indices, current = [], 0
    for i, boundary in enumerate(boundaries):
        if i > 0 and boundary: current += 1
        indices.append(current)
    return indices


def window_errors(gold, predicted, k = None):
    """
        `(pk_errors, window_diff_errors, n_windows)` of one sequence of turns, from the gold /
        predicted per-turn "opens a new segment" flags (turn 0 always opens one).

        `k` defaults to half the mean gold segment length (Beeferman et al.) : Pk counts the
        windows `(i, i + k)` whose ends are in the same segment for one side only, WindowDiff
        (Pevzner & Hearst) those whose number of boundaries differs
    """
    n = len(gold)
    ref, hyp = _segment_indices(gold), _segment_indices(predicted)
    if k is None: k = max(1, round(n / (2 * (ref[-1] + 1)))) if n else 1
    if n <= k: return 0, 0, 0

    pk = wd = 0
    for i in range(n - k):
        if (ref[i] == ref[i + k]) != (hyp[i] == hyp[i + k]): pk += 1
        if (ref[i + k] - ref[i]) != (hyp[i + k] - hyp[i]): wd += 1
    return pk, wd, n - k


class SegmentationScorer(Scorer):
    """
        Pk / WindowDiff of the memory segmentation against the gold topic boundaries, per session,
        pooled over the windows of every scored session (lower is better, 0 = perfect).

        Gold : the turns labelled `boundary: true` open a new topic. Predicted : the segment
        actually produced by the memory layer (`surface.memory.segment` changes), i.e. the
        segmenter **output**, hysteresis (`min_turns`, `max_turns`) included — not the raw
        `new_topic` decision, which `write_gate` scores. Only the scenarios with gold boundaries and a memory
        surface are scored.
    """

    name    = 'segmentation'

    def score(self, artifact):
        pk = wd = windows = n_sessions = 0
        for record in artifact:
            if not any('boundary' in t.labels for s in record.sessions for t in s.turns):
                continue

            for session in record.sessions:
                turns = [t for t in session.turns if not t.scripted]
                segments = [(t.surface.get('memory', None) or {}).get('segment', None) for t in turns]
                if len(turns) < 2 or any(s is None for s in segments): continue

                gold = [bool(t.labels.get('boundary', False)) for t in turns]
                predicted = [i > 0 and segments[i] != segments[i - 1] for i in range(len(turns))]

                s_pk, s_wd, s_windows = window_errors(gold, predicted)
                pk, wd, windows = pk + s_pk, wd + s_wd, windows + s_windows
                n_sessions += 1

        if not windows: return {}
        return {
            'n_sessions'    : n_sessions,
            'n_windows'     : windows,
            'pk'    : pk / windows,
            'window_diff'   : wd / windows
        }
