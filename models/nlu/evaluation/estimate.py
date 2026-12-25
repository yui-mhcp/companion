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
    Duration of a run **before** playing it : a cost profile measured on played runs, applied to
    the structure of the selected scenarios — no model, no GPU.

    ```python
    from models.nlu.evaluation import RunArtifact, load_scenarios, cost_profile, estimate

    profile  = cost_profile([RunArtifact.load('runs/reference_run')])
    selected = load_scenarios('longmemeval', source_options = {'longmemeval' : {'variant' : 'oracle', ...}})
    estimate(selected, profile)     # {'total' : seconds, 'per_scenario' : {...}, ...}
    ```

    The profile is three linear costs in the number of characters (`a + b x kchars`), fitted by
    least squares on the played turns / sessions of the reference runs :
        - `ingest`  : a scripted turn (`surface.ingest_latency` : the memory classifiers, and the
          waits of the background jobs ended at that turn : summary folds, memory writer)
          against the characters of the exchange (user text + scripted answer) ;
        - `generate`    : a generated turn (`surface.latency` + `gate_wait`) against the user
          text ;
        - `close`   : a session close (`close_surface.close_latency` : final fold, extraction of
          the last unit) against the characters of the session.
    The fit extrapolates to longer turns (e.g. from the hand-authored corpus to LongMemEval) : it
    is an order of magnitude, to be re-fitted on a short pilot of the target suite. `estimate`
    also gives the **flat** reading (`total_flat` : the mean cost of each item, whatever its
    length) : the cost of the background jobs follows the facts / summaries generated more than
    the length of the history, the truth of a much longer suite usually lies between the two.

    The writer of the memory cards is in these costs when the reference runs had it
    (`profile['writer']` : a `cards` memory wrote units) ; otherwise `estimate(unit_cost = ...)`
    adds a flat cost per unit it would write (a session cut in units of `unit_turns` turns).
"""

import math

import logging

logger = logging.getLogger(__name__)

# the costs of the profile (a cost without data in the reference runs is 0)
_COSTS  = ('ingest', 'generate', 'close')

def cost_profile(artifacts):
    """
        The cost profile of played runs (`RunArtifact`s, `RunGroup`s) : `{cost : {'a', 'b', 'n',
        'mean', 'kchars'}}` (seconds, seconds per 1000 characters, number of points, mean cost and
        mean size of the points) plus the `runs` it was measured on
    """
    points  = {cost : [] for cost in _COSTS}
    run_ids = []
    for artifact in _flatten(artifacts):
        run_ids.append(artifact.run_id)
        for record in artifact:
            for session in record.sessions:
                for turn in session.turns:
                    surface = turn.surface or {}
                    if turn.scripted:
                        if surface.get('ingest_latency', None) is not None:
                            points['ingest'].append((_kchars(turn.query, turn.predicted or ''), surface['ingest_latency']))
                    elif surface.get('latency', None) is not None:
                        points['generate'].append((
                            _kchars(turn.query), surface['latency'] + (surface.get('gate_wait', None) or 0.)
                        ))
                close = (session.close_surface or {}).get('close_latency', None)
                if close is not None:
                    points['close'].append((
                        _kchars(* [text for t in session.turns for text in (t.query, (t.predicted or '') if t.scripted else '')]), close
                    ))

    profile = {cost : _fit(points[cost]) for cost in _COSTS}
    profile['runs']   = run_ids
    profile['writer'] = any(_has_writer(artifact) for artifact in _flatten(artifacts))
    return profile

def estimate(scenarios, profile, *, repeats = 1, unit_cost = None, unit_turns = 10):
    """
        The estimated duration (seconds) of playing `scenarios` (`Scenario`s, e.g. from
        `load_scenarios`) with the system of `profile` : `{'total', 'total_flat', 'per_scenario' :
        {id : seconds}, 'n_scenarios', 'n_scripted', 'n_generated', 'n_sessions', 'n_units',
        'kchars', 'repeats'}` — `total` with the linear costs, `total_flat` with the mean cost per
        item ; both cover `repeats` repetitions (the warm-up and the model loading are not counted).
        `unit_cost` (seconds) : the cost of a unit of the cards writer, added per unit of
        `unit_turns` turns of each session when the profile was measured without writer
    """
    if profile.get('writer', False): unit_cost = None
    per_scenario, flat = {}, 0.
    counts = {'n_scripted' : 0, 'n_generated' : 0, 'n_sessions' : 0, 'n_units' : 0, 'kchars' : 0.}
    for scenario in scenarios:
        seconds = 0.
        for session in scenario.sessions:
            texts = []
            for i, text in enumerate(session.turns):
                if session.is_heard(i):
                    # recorded without answer : an ingestion of its text only
                    seconds += _cost(profile['ingest'], _kchars(text))
                    flat    += profile['ingest']['mean'] or 0.
                    texts.append(text)
                    counts['n_scripted'] += 1
                elif session.is_scripted(i):
                    seconds += _cost(profile['ingest'], _kchars(text, session.scripted[i]))
                    flat    += profile['ingest']['mean'] or 0.
                    texts.extend((text, session.scripted[i]))
                    counts['n_scripted'] += 1
                else:
                    seconds += _cost(profile['generate'], _kchars(text))
                    flat    += profile['generate']['mean'] or 0.
                    texts.append(text)
                    counts['n_generated'] += 1
            seconds += _cost(profile['close'], _kchars(* texts))
            flat    += profile['close']['mean'] or 0.
            if unit_cost:
                units = math.ceil(len(session.turns) / unit_turns)
                seconds += units * unit_cost
                flat    += units * unit_cost
                counts['n_units'] += units
            counts['n_sessions'] += 1
            counts['kchars'] += _kchars(* texts)
        per_scenario[scenario.id] = seconds

    return {
        'total' : repeats * sum(per_scenario.values()),
        'total_flat'    : repeats * flat,
        'per_scenario'  : per_scenario,
        'n_scenarios'   : len(per_scenario),
        'repeats'   : repeats,
        ** counts
    }

def format_duration(seconds):
    """ `1 h 05 min` / `4 min 10 s` / `12 s` """
    seconds = int(round(seconds))
    if seconds >= 3600: return '{} h {:02d} min'.format(seconds // 3600, (seconds % 3600) // 60)
    if seconds >= 60:   return '{} min {:02d} s'.format(seconds // 60, seconds % 60)
    return '{} s'.format(seconds)


def _flatten(artifacts):
    if not isinstance(artifacts, (list, tuple)): artifacts = [artifacts]
    for artifact in artifacts:
        if hasattr(artifact, 'artifacts'): yield from artifact.artifacts
        else: yield artifact

def _has_writer(artifact):
    """ Whether a `cards` memory wrote units in `artifact` (its `cards_write` surface) """
    for record in artifact:
        for session in record.sessions:
            surfaces = [session.close_surface or {}] + [turn.surface or {} for turn in session.turns]
            if any(((surface.get('memory', None) or {}).get('cards_write', None)) for surface in surfaces): return True
    return False

def _kchars(* texts):
    return sum(len(text or '') for text in texts) / 1000.

def _fit(points):
    """ Least-squares `y = a + b x` (`b` clipped at 0, a constant cost when the sizes do not
        vary) : `{'a', 'b', 'n', 'mean', 'kchars'}` """
    if not points: return {'a' : 0., 'b' : 0., 'n' : 0, 'mean' : None, 'kchars' : None}

    n  = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    var = sum((x - mx) ** 2 for x, _ in points)
    b  = max(0., sum((x - mx) * (y - my) for x, y in points) / var) if var > 0 else 0.
    a  = max(0., my - b * mx)
    return {'a' : a, 'b' : b, 'n' : n, 'mean' : my, 'kchars' : mx}

def _cost(fit, kchars):
    return fit['a'] + fit['b'] * kchars
