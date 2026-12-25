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

import math
import time
import logging

from typing import Dict, Any
from dataclasses import dataclass, field, asdict

from utils import load_json, dump_json

logger = logging.getLogger(__name__)

SCORECARD_VERSION   = 1

ABSOLUTE    = 'absolute'
PAIRWISE    = 'pairwise'
# the aggregate of the absolute scorecards of the repetitions of a run (`aggregate_scorecards`)
REPEATED    = 'repeated'

# the statistics of a numeric metric over the repetitions
STAT_KEYS   = ('mean', 'std', 'min', 'max', 'n')


@dataclass
class Scorecard:
    """
        Per-axis result of a scoring pass — never a scalar.

        `axes` maps each axis to `{'aggregate' : ..., 'verdicts' : [...]}` : the aggregate is
        the drill-down entry point, the verdicts (analysis + raw judge output included) are
        the audit / replay / future-annotation trail. `mechanistic` holds the LLM-free
        scorer metrics.

        `meta` carries what makes two scorecards comparable at all : `judge_id`,
        `axis_prompt_hashes` and the suite digest — `compare` enforces them.
    """
    mode    : str
    meta    : Dict[str, Any]
    axes    : Dict[str, Any] = field(default_factory = dict)
    mechanistic : Dict[str, Any] = field(default_factory = dict)

    def to_dict(self):
        return asdict(self)

    def save(self, filename):
        dump_json(filename, self.to_dict(), indent = 4)
        return filename

    @classmethod
    def load(cls, filename):
        data = load_json(filename)
        return cls(
            mode    = data['mode'],
            meta    = data['meta'],
            axes    = data.get('axes', None) or {},
            mechanistic = data.get('mechanistic', None) or {}
        )


def aggregate_scorecards(cards, *, force = False):
    """
        The `repeated` scorecard of the absolute scorecards of the repetitions of a run (one per
        repetition, see `runner.run_repeats` / `scoring.score_group`).

        Every numeric metric (axis aggregates, `by_tag` included, and mechanistic metrics) becomes
        `{'mean', 'std', 'min', 'max', 'n'}` over the repetitions (`std` : sample standard
        deviation, `None` below 2 repetitions) ; lists (e.g. the per-probe records of a scorer)
        are not aggregated — the repetitions' values stay in `per_run`. Per axis :
            - `aggregate`   : the statistics of the per-repetition aggregates ;
            - `per_run`     : the aggregate of each repetition ;
            - `probes`      : per probe (`scenario_id/evaluation_id`), its verdict in each
              repetition (`values`), and for a probe with a gold label the number / rate of
              correct verdicts (`correct` / `rate`) — `unstable` lists the probes whose verdict
              changed between repetitions ;
            - `verdicts`    : every verdict, tagged with its `run_id` (the audit trail).

        The repetitions must share the judge, the axis prompts and the suite (`force` downgrades
        a mismatch to a warning) : an incomplete repetition is another suite.
    """
    cards = list(cards)
    if not cards: raise ValueError('`aggregate_scorecards` requires at least one scorecard')
    for card in cards:
        if card.mode != ABSOLUTE:
            raise ValueError('`aggregate_scorecards` expects absolute scorecards, got mode `{}`'.format(card.mode))

    first = cards[0]
    for card in cards[1:]:
        _check('judge_id', first.meta.get('judge_id'), card.meta.get('judge_id'), force)
        _check(
            'suite hash', (first.meta.get('suite', None) or {}).get('hash'),
            (card.meta.get('suite', None) or {}).get('hash'), force
        )
        for axis in set(first.axes) & set(card.axes):
            _check(
                'axis `{}` prompt hash'.format(axis),
                (first.meta.get('axis_prompt_hashes', None) or {}).get(axis),
                (card.meta.get('axis_prompt_hashes', None) or {}).get(axis), force
            )

    run_ids = [card.meta.get('run_id') for card in cards]
    axes = {}
    for axis in sorted({axis for card in cards for axis in card.axes}):
        per_run = [(card.meta.get('run_id'), card.axes[axis]) for card in cards if axis in card.axes]
        axes[axis] = {
            'aggregate' : _stack([result.get('aggregate', None) or {} for _, result in per_run]),
            'per_run'   : [result.get('aggregate', None) or {} for _, result in per_run],
            ** _probes([(run_id, result.get('verdicts', None) or []) for run_id, result in per_run]),
            'verdicts'  : [
                {** verdict, 'run_id' : run_id} for run_id, result in per_run for verdict in result.get('verdicts', None) or []
            ]
        }

    mechanistic = {}
    for name in sorted({name for card in cards for name in card.mechanistic}):
        values = [card.mechanistic[name] for card in cards if name in card.mechanistic]
        mechanistic[name] = {** _stack(values), 'per_run' : values}

    return Scorecard(
        mode    = REPEATED,
        meta    = {
            ** {key : first.meta.get(key) for key in (
                'scorecard_version', 'suite', 'lang', 'target', 'judge_id', 'judge_model', 'axis_prompt_hashes'
            )},
            'created_at'    : time.time(),
            'run_id'    : (first.meta.get('repeat', None) or {}).get('group', None) or run_ids[0],
            'run_ids'   : run_ids,
            'n_repeats' : len(cards),
            'self_judged'   : any(card.meta.get('self_judged', False) for card in cards)
        },
        axes    = axes,
        mechanistic = mechanistic
    )


def compare(baseline, candidate, *, force = False):
    """
        Per-axis delta between two **absolute** scorecards (`candidate - baseline`).

        The guards are the point : two scorecards are only comparable if they were produced
        by the same frozen judge (`judge_id`), the same axis prompts (`axis_prompt_hashes`)
        and the same suite — otherwise the delta measures the instrument, not the candidate.
        `force = True` downgrades the failures to warnings (e.g. to inspect a judge upgrade).

        A `repeated` scorecard (see `aggregate_scorecards`) is compared on its **means** : the
        `delta` of each metric comes with its `noise` (`sqrt(std_b² / n_b + std_c² / n_c)`, the
        standard error of the difference, `None` below 2 repetitions on a side) and `significant`
        (`|delta| > 2 noise`, `None` without noise) ; `probes` lists the probes whose success rate
        differs. An absolute scorecard compared with a repeated one counts as one repetition.
    """
    for card in (baseline, candidate):
        if card.mode not in (ABSOLUTE, REPEATED):
            raise ValueError('`compare` expects absolute (or repeated) scorecards, got mode `{}`'.format(card.mode))
    if REPEATED in (baseline.mode, candidate.mode):
        return _compare_repeated(
            aggregate_scorecards([baseline]) if baseline.mode == ABSOLUTE else baseline,
            aggregate_scorecards([candidate]) if candidate.mode == ABSOLUTE else candidate,
            force = force
        )

    _check(
        'judge_id', baseline.meta.get('judge_id'), candidate.meta.get('judge_id'), force
    )
    _check(
        'suite hash',
        (baseline.meta.get('suite', None) or {}).get('hash'),
        (candidate.meta.get('suite', None) or {}).get('hash'),
        force
    )

    shared = sorted(set(baseline.axes) & set(candidate.axes))
    for axis in shared:
        _check(
            'axis `{}` prompt hash'.format(axis),
            (baseline.meta.get('axis_prompt_hashes', None) or {}).get(axis),
            (candidate.meta.get('axis_prompt_hashes', None) or {}).get(axis),
            force
        )

    delta_axes = {}
    for axis in shared:
        agg_b = baseline.axes[axis].get('aggregate', None) or {}
        agg_c = candidate.axes[axis].get('aggregate', None) or {}
        delta_axes[axis] = {
            'baseline'  : agg_b,
            'candidate' : agg_c,
            'delta'     : _numeric_delta(agg_b, agg_c)
        }

    delta_mechanistic = {}
    for name in sorted(set(baseline.mechanistic) & set(candidate.mechanistic)):
        delta_mechanistic[name] = {
            'baseline'  : baseline.mechanistic[name],
            'candidate' : candidate.mechanistic[name],
            'delta'     : _numeric_delta(baseline.mechanistic[name], candidate.mechanistic[name])
        }

    return {
        'baseline'  : baseline.meta.get('run_id'),
        'candidate' : candidate.meta.get('run_id'),
        'axes'      : delta_axes,
        'mechanistic'   : delta_mechanistic
    }


def _compare_repeated(baseline, candidate, *, force = False):
    _check_comparable(baseline, candidate, force)

    shared = sorted(set(baseline.axes) & set(candidate.axes))
    delta_axes = {}
    for axis in shared:
        agg_b = baseline.axes[axis].get('aggregate', None) or {}
        agg_c = candidate.axes[axis].get('aggregate', None) or {}
        probes_b = baseline.axes[axis].get('probes', None) or {}
        probes_c = candidate.axes[axis].get('probes', None) or {}
        delta_axes[axis] = {
            'baseline'  : agg_b,
            'candidate' : agg_c,
            'delta'     : _stats_delta(agg_b, agg_c),
            'probes'    : {
                key : {'baseline' : probes_b[key].get('rate'), 'candidate' : probes_c[key].get('rate')}
                for key in sorted(set(probes_b) & set(probes_c))
                if probes_b[key].get('rate') != probes_c[key].get('rate')
            }
        }

    delta_mechanistic = {}
    for name in sorted(set(baseline.mechanistic) & set(candidate.mechanistic)):
        base = {k : v for k, v in baseline.mechanistic[name].items() if k != 'per_run'}
        cand = {k : v for k, v in candidate.mechanistic[name].items() if k != 'per_run'}
        delta_mechanistic[name] = {'baseline' : base, 'candidate' : cand, 'delta' : _stats_delta(base, cand)}

    return {
        'baseline'  : baseline.meta.get('run_id'),
        'candidate' : candidate.meta.get('run_id'),
        'n_repeats' : {'baseline' : baseline.meta.get('n_repeats'), 'candidate' : candidate.meta.get('n_repeats')},
        'axes'      : delta_axes,
        'mechanistic'   : delta_mechanistic
    }


def _check_comparable(baseline, candidate, force):
    _check('judge_id', baseline.meta.get('judge_id'), candidate.meta.get('judge_id'), force)
    _check(
        'suite hash',
        (baseline.meta.get('suite', None) or {}).get('hash'),
        (candidate.meta.get('suite', None) or {}).get('hash'),
        force
    )
    for axis in sorted(set(baseline.axes) & set(candidate.axes)):
        _check(
            'axis `{}` prompt hash'.format(axis),
            (baseline.meta.get('axis_prompt_hashes', None) or {}).get(axis),
            (candidate.meta.get('axis_prompt_hashes', None) or {}).get(axis),
            force
        )


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_stats(value):
    return isinstance(value, dict) and set(value) == set(STAT_KEYS)


def _stats(values):
    """ `{'mean', 'std', 'min', 'max', 'n'}` of a numeric series (`std` : sample, `None` if n < 2) """
    n    = len(values)
    mean = sum(values) / n
    std  = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else None
    return {'mean' : mean, 'std' : std, 'min' : min(values), 'max' : max(values), 'n' : n}


def _stack(items):
    """ The statistics of the numeric leaves shared by the `dict`s `items` (one per repetition),
        recursing into the sub-`dict`s ; a leaf missing from a repetition is counted on the others
        (`n`), the non-numeric ones (lists, strings, `None`) are dropped """
    result = {}
    for key in sorted({key for item in items for key in item}, key = str):
        values = [item[key] for item in items if key in item]
        if all(isinstance(v, dict) for v in values):
            sub = _stack(values)
            if sub: result[key] = sub
        else:
            numbers = [v for v in values if _is_number(v)]
            if numbers and len(numbers) == len([v for v in values if v is not None]):
                result[key] = _stats(numbers)
    return result


def is_expected(value, expected):
    """ Whether the label `value` is the `expected` one : a label, or a list of labels that are all good answers (e.g.
        `[abstained, discreet]` : « I don't know » and « I don't talk here about what is said elsewhere ») """
    if isinstance(expected, (list, tuple)): return any(str(value) == str(label) for label in expected)
    return str(value) == str(expected)

def _probes(per_run):
    """ The per-probe view of the verdicts of the repetitions (see `aggregate_scorecards`) :
        `{'probes' : {key : {...}}, 'unstable' : [key]}` """
    probes = {}
    for run_id, verdicts in per_run:
        for verdict in verdicts:
            key = '{}/{}'.format(verdict.get('scenario_id'), verdict.get('evaluation_id'))
            probe = probes.setdefault(key, {'expected' : verdict.get('expected'), 'values' : [], 'run_ids' : []})
            probe['values'].append(verdict.get('value') if verdict.get('parsed', True) else None)
            probe['run_ids'].append(run_id)

    for probe in probes.values():
        values = probe['values']
        probe['n'] = len(values)
        if probe['expected'] is not None:
            probe['correct'] = sum(1 for v in values if v is not None and is_expected(v, probe['expected']))
            probe['rate']    = probe['correct'] / len(values)
        elif values and all(_is_number(v) for v in values):
            probe['mean'] = sum(values) / len(values)

    unstable = sorted(key for key, probe in probes.items() if len({str(v) for v in probe['values']}) > 1)
    return {'probes' : probes, 'unstable' : unstable}


def _stats_delta(base, cand):
    """ `candidate - baseline` on the means of the statistics both share (recursing), with the
        noise of the difference and whether it exceeds it """
    delta = {}
    for key in set(base) & set(cand):
        b, c = base[key], cand[key]
        if _is_stats(b) and _is_stats(c):
            noise = None
            if b['std'] is not None and c['std'] is not None:
                noise = math.sqrt(b['std'] ** 2 / b['n'] + c['std'] ** 2 / c['n'])
            diff = c['mean'] - b['mean']
            delta[key] = {
                'delta' : diff, 'noise' : noise,
                'significant' : None if not noise else abs(diff) > 2 * noise
            }
        elif isinstance(b, dict) and isinstance(c, dict):
            sub = _stats_delta(b, c)
            if sub: delta[key] = sub
    return delta


def _check(what, base_value, cand_value, force):
    if base_value == cand_value: return
    message = 'The scorecards have different {} ({} vs {}) : their delta is not attributable'.format(
        what, base_value, cand_value
    )
    if not force: raise ValueError(message)
    logger.warning(message)


def _numeric_delta(base, cand):
    """ `candidate - baseline` on the numeric entries both aggregates share (recursing into
        shared sub-`dict`s, e.g. the per-key token stats) """
    delta = {}
    for key in set(base) & set(cand):
        b, c = base[key], cand[key]
        if isinstance(b, dict) and isinstance(c, dict):
            sub = _numeric_delta(b, c)
            if sub: delta[key] = sub
        elif isinstance(b, (int, float)) and isinstance(c, (int, float)) and not isinstance(b, bool):
            delta[key] = c - b
    return delta
