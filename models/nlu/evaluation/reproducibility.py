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
    Reproducibility of the repetitions of a run (`RunGroup`) : what differs between runs of the
    same experiment on the same suite — the generated answers, and the programs of the writer of the
    memory cards (its blocks, unit by unit, from the `cards_snapshot` of the session closes).

    The turns of two repetitions are matched by **order** within a scenario : the k-th generated
    turn of a scenario has the same input in every repetition as long as everything before it was
    reproduced. `first_divergence` points at the first one that differs.
"""

def reproducibility(group):
    """
        `{'n_repeats', 'answers' : {...}, 'programs' : {...}, 'scenarios' : [...]}` : `n` (generated
        turns / written units compared, matched by position) and `identical` (the share reproduced by
        **every** repetition) ; per scenario, the counts and the first diverging turn
        (`first_divergence`, `None` when all were reproduced)
    """
    artifacts = list(group)
    total    = {'n' : 0, 'same' : 0}
    programs = {'n' : 0, 'same' : 0}
    if len(artifacts) < 2:
        return {
            'n_repeats' : len(artifacts), 'answers' : {'n' : 0, 'identical' : None},
            'programs' : {'n' : 0, 'identical' : None}, 'scenarios' : []
        }

    scenarios = []
    shared = set.intersection(* [{record.scenario_id for record in artifact} for artifact in artifacts])
    for scenario_id in sorted(shared):
        records = [artifact.get(scenario_id) for artifact in artifacts]
        values  = [[t.predicted for s in r.sessions for t in s.turns if not t.scripted] for r in records]

        n    = min(len(v) for v in values)
        same = [all(v[i] == values[0][i] for v in values[1:]) for i in range(n)]
        total['n']    += n
        total['same'] += sum(same)

        blocks  = [_programs(r) for r in records]
        m       = min(len(b) for b in blocks)
        written = [all(b[i] == blocks[0][i] for b in blocks[1:]) for i in range(m)]
        programs['n']    += m
        programs['same'] += sum(written)
        scenarios.append({
            'scenario_id'   : scenario_id,
            'answers'       : {'n' : n, 'same' : sum(same), 'lengths' : [len(v) for v in values]},
            'programs'      : {'n' : m, 'same' : sum(written), 'lengths' : [len(b) for b in blocks]},
            'first_divergence'  : None if all(same) else same.index(False)
        })

    return {
        'n_repeats' : len(artifacts),
        'answers'   : {'n' : total['n'], 'identical' : total['same'] / total['n'] if total['n'] else None},
        'programs'  : {'n' : programs['n'], 'identical' : programs['same'] / programs['n'] if programs['n'] else None},
        'scenarios' : scenarios
    }


def _programs(record):
    """ The blocks of the writer, unit by unit (`[[code, ...], ...]`), in the order of the session closes """
    from .scorers._cards import decisions

    return [[round_.get('code', None) for round_ in decision.get('rounds', None) or []] for decision in decisions(record)]
