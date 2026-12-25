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

import time
import logging

from dataclasses import asdict

from loggers import timer

from .judge import Verdict
from .scenario import Evaluation, suite_hash, normalize_selectors
from .scorecard import Scorecard, SCORECARD_VERSION, ABSOLUTE, PAIRWISE, aggregate_scorecards, is_expected
from .axes import get_axis, CLASSIFIER, PAIRWISE_LABELS
from .axes.axis import answer_at, turn_at
from .scorers import get_scorers, get_scorer

logger = logging.getLogger(__name__)

# How the two pairwise orders combine : the reversed verdict is unswapped before comparison
_UNSWAP = {'A' : 'B', 'B' : 'A', 'tie' : 'tie'}


@timer
def score(artifact, judge = None, *, scenarios = None, axes = None, scorers = None, allow_self_judge = False):
    """
        Absolute scoring pass over a persisted `RunArtifact` : the judge stage of the harness
        (the artifact was produced by `runner.run`, possibly long ago — only the judge has to
        be loaded here).

        Arguments :
            - artifact  : the `RunArtifact` to score
            - judge : the frozen `Judge`. `None` skips the judge tiers (mechanistic-only card)
            - scenarios : restricts the scoring (judge **and** mechanistic) to the scenarios
              matching these selectors (same syntax as `run`, e.g. `'en.qa'`)
            - axes  : restricts the judge pass to these axis names (default : every probe)
            - scorers   : mechanistic scorer names (default : every registered scorer)
            - allow_self_judge  : explicitly allows the judge to be the candidate model itself
              (pipeline tests only : the scores are then **not** a measurement). Otherwise a
              self-judged run raises. The scorecard records it (`meta.self_judged`)
        Return :
            - scorecard : the absolute `Scorecard` (per-axis aggregates + full verdict log)
    """
    self_judged = judge is not None and _check_self_judge(judge, [artifact], allow_self_judge)

    artifact = _select(artifact, scenarios)

    verdicts = {}
    if judge is not None:
        for record in artifact:
            for ev_data in record.evaluations:
                ev = Evaluation.from_dict(ev_data)
                if axes is not None and ev.axis not in axes: continue

                verdict = _judge_evaluation(judge, record, ev)
                if verdict is not None:
                    verdicts.setdefault(ev.axis, []).append(verdict)

    axes_result = {}
    for axis_name, axis_verdicts in sorted(verdicts.items()):
        axes_result[axis_name] = {
            'aggregate' : _aggregate(get_axis(axis_name), axis_verdicts),
            'verdicts'  : [asdict(v) for v in axis_verdicts]
        }

    mechanistic = {}
    for scorer in (get_scorers() if scorers is None else {s : get_scorer(s) for s in scorers}).values():
        metrics = scorer.score(artifact)
        if metrics: mechanistic[scorer.name] = metrics

    return Scorecard(
        mode    = ABSOLUTE,
        meta    = {
            'scorecard_version' : SCORECARD_VERSION,
            'created_at'    : time.time(),
            'run_id'    : artifact.run_id,
            'repeat'    : artifact.meta.get('repeat', None),
            'suite'     : _scored_suite(artifact, scenarios),
            'lang'      : artifact.meta.get('lang', None),
            'target'    : artifact.meta.get('target', None),
            'judge_id'  : judge.judge_id if judge is not None else None,
            'judge_model'   : judge.model_name if judge is not None else None,
            'self_judged'   : self_judged,
            'axis_prompt_hashes'    : {
                name : get_axis(name).prompt_hash() for name in axes_result
            }
        },
        axes    = axes_result,
        mechanistic = mechanistic
    )


@timer
def score_group(group, judge = None, *, force = False, ** kwargs):
    """
        Scores every repetition of a `RunGroup` (`score`, same kwargs : `scenarios`, `axes`,
        `scorers`, `allow_self_judge`) and aggregates their scorecards into a `repeated` one (mean
        / spread per metric, success rate per probe, see `scorecard.aggregate_scorecards`). A
        single `RunArtifact` is a group of one. `force` : see `aggregate_scorecards`
    """
    artifacts = [group] if not hasattr(group, 'artifacts') else list(group)
    return aggregate_scorecards([score(artifact, judge, ** kwargs) for artifact in artifacts], force = force)


@timer
def score_pairwise(artifact_a, artifact_b, judge, *, scenarios = None, axes = None, allow_self_judge = False):
    """
        Pairwise scoring pass between two runs of the same suite — the low-variance mode for
        model swaps (a constant judge bias cancels out in the comparison).

        Every probe is judged **in both orders** (A/B then B/A) : agreeing verdicts settle the
        probe, disagreeing ones are counted `inconsistent` — so the position-bias guard metric
        is measured continuously on real runs, for free.

        Probes are matched by `(scenario_id, evaluation_id)` ; a scenario whose content hash
        differs between the two artifacts is a **corpus divergence** and raises.

        The judge must be neither of the two candidate models (self-preference bias), unless
        `allow_self_judge` (see `score`). `scenarios` restricts the comparison (see `score`).
    """
    self_judged = _check_self_judge(judge, [artifact_a, artifact_b], allow_self_judge)

    artifact_a, artifact_b = _select(artifact_a, scenarios), _select(artifact_b, scenarios)

    records_a = {record.scenario_id : record for record in artifact_a}
    records_b = {record.scenario_id : record for record in artifact_b}

    only = set(records_a).symmetric_difference(records_b)
    if only:
        logger.warning('Scenarios only present in one run are skipped : {}'.format(sorted(only)))

    results = {}
    for scenario_id in sorted(set(records_a) & set(records_b)):
        rec_a, rec_b = records_a[scenario_id], records_b[scenario_id]
        if rec_a.scenario_hash != rec_b.scenario_hash:
            raise ValueError(
                'Scenario {} differs between the two runs (content hash mismatch) : the '
                'corpus diverged, the comparison would be meaningless'.format(scenario_id)
            )

        for ev_data in rec_a.evaluations:
            ev = Evaluation.from_dict(ev_data)
            if axes is not None and ev.axis not in axes: continue

            try:
                axis = get_axis(ev.axis)
            except KeyError:
                logger.warning('Skipping evaluation {} : unknown axis {}'.format(ev.id, ev.axis))
                continue

            if answer_at(rec_a, ev.anchor) is None or answer_at(rec_b, ev.anchor) is None:
                logger.warning('Skipping evaluation {}/{} : missing answer'.format(scenario_id, ev.id))
                continue

            # same scenario content (checked above) => same virtual clock in both runs
            now = turn_at(rec_a, ev.anchor).now
            forward  = judge.evaluate(
                axis.build_pairwise_prompt(rec_a, rec_b, ev), labels = PAIRWISE_LABELS, now = now
            )
            reversed_ = judge.evaluate(
                axis.build_pairwise_prompt(rec_b, rec_a, ev), labels = PAIRWISE_LABELS, now = now
            )

            results.setdefault(ev.axis, []).append({
                'scenario_id'   : scenario_id,
                'evaluation_id' : ev.id,
                'axis'      : ev.axis,
                'result'    : _combine_pairwise(forward, reversed_),
                'forward'   : forward,
                'reversed'  : reversed_
            })

    axes_result = {
        axis_name : {
            'aggregate' : _aggregate_pairwise(axis_results),
            'verdicts'  : axis_results
        }
        for axis_name, axis_results in sorted(results.items())
    }

    return Scorecard(
        mode    = PAIRWISE,
        meta    = {
            'scorecard_version' : SCORECARD_VERSION,
            'created_at'    : time.time(),
            'run_id_a'  : artifact_a.run_id,
            'run_id_b'  : artifact_b.run_id,
            'scenarios' : _selectors(scenarios),
            'lang_a'    : artifact_a.meta.get('lang', None),
            'lang_b'    : artifact_b.meta.get('lang', None),
            'target_a'  : artifact_a.meta.get('target', None),
            'target_b'  : artifact_b.meta.get('target', None),
            'judge_id'  : judge.judge_id,
            'judge_model'   : judge.model_name,
            'self_judged'   : self_judged,
            'axis_prompt_hashes'    : {
                name : get_axis(name).prompt_hash() for name in axes_result
            }
        },
        axes    = axes_result
    )


def _judge_evaluation(judge, record, evaluation):
    """ Judges one probe of one played scenario, returning its `Verdict` (or `None` when the
        probe cannot be judged — unknown axis, missing answer — which is logged, not counted) """
    try:
        axis = get_axis(evaluation.axis)
    except KeyError:
        logger.warning('Skipping evaluation {} : unknown axis {}'.format(
            evaluation.id, evaluation.axis
        ))
        return None

    if answer_at(record, evaluation.anchor) is None:
        logger.warning('Skipping evaluation {}/{} : missing answer (aborted turn ?)'.format(
            record.scenario_id, evaluation.id
        ))
        return None

    axis.check(evaluation)

    # the axis owns the output contract (default `Verdict:` / `Score:` protocol, or an
    # external one such as LongMemEval's raw yes / no) : the judge applies it
    result = judge.evaluate(
        axis.build_prompt(record, evaluation),
        labels  = axis.labels if axis.mode == CLASSIFIER else None,
        scale   = axis.scale if axis.mode != CLASSIFIER else None,
        now     = turn_at(record, evaluation.anchor).now,
        axis    = axis
    )

    return Verdict(
        scenario_id     = record.scenario_id,
        evaluation_id   = evaluation.id,
        axis    = evaluation.axis,
        expected    = evaluation.params.get('expected', axis.default_expected),
        tags    = list(record.tags or []),
        ** result
    )


def _select(artifact, scenarios):
    selected = artifact.select(scenarios)
    if not len(selected):
        logger.warning('No scenario of run {} matches {}'.format(artifact.run_id, scenarios))
    return selected


def _selectors(scenarios):
    selectors = normalize_selectors(scenarios)
    return None if selectors is None else list(selectors)


def _scored_suite(artifact, scenarios):
    """ The suite actually scored — what `compare` checks : digested from the scored
        **records** (not the run selection), so an unfinished run or a sub-selection never
        passes for the full suite """
    selection = _selectors(scenarios)
    if selection is None: selection = (artifact.meta.get('suite', None) or {}).get('scenarios', None)
    return {'scenarios' : selection, 'size' : len(artifact), 'hash' : suite_hash(artifact)}


def _check_self_judge(judge, artifacts, allow_self_judge):
    """
        Whether `judge` is the candidate model of one of `artifacts` (same model name as
        recorded in `meta.target.model`) — a self-preference bias (a model judging its own
        answers). Raises unless `allow_self_judge`, in which case it is logged
        and the returned flag lands in the scorecard `meta`
    """
    candidates = [(artifact.meta.get('target', None) or {}).get('model', None) for artifact in artifacts]
    if judge.model_name not in candidates:
        return False

    message = 'The judge ({}) is the candidate model of the scored run : its scores are biased (self-preference)'.format(
        judge.model_name
    )
    if not allow_self_judge:
        raise ValueError(message + '. Pass `allow_self_judge = True` for a pipeline test')
    logger.warning(message + ' — allowed (`allow_self_judge = True`), pipeline test only')
    return True


def _aggregate(axis, verdicts, *, by_tag = True):
    """
        Per-axis aggregate : distribution + rates for a classifier, summary stats for a
        rubric. Unparsed verdicts are **reported**, never silently counted.

        When the verdicts carry scenario `tags`, the same aggregate is also computed per tag
        (`by_tag`) : this is how an external benchmark's official per-category table is read
        (e.g. the LongMemEval question types), and how a family of hand-authored scenarios is
        drilled into
    """
    parsed = [v for v in verdicts if v.parsed]

    aggregate = {'n' : len(verdicts), 'n_parsed' : len(parsed), 'n_unparsed' : len(verdicts) - len(parsed)}

    if by_tag:
        tags = sorted({tag for v in verdicts for tag in (v.tags or [])})
        if tags:
            aggregate['by_tag'] = {
                tag : _aggregate(axis, [v for v in verdicts if tag in (v.tags or [])], by_tag = False)
                for tag in tags
            }

    if not parsed: return aggregate

    if axis.mode == CLASSIFIER:
        distribution = {str(label) : 0 for label in axis.labels}
        for v in parsed: distribution[str(v.value)] += 1

        aggregate['distribution'] = distribution
        aggregate['rates'] = {
            label : count / len(parsed) for label, count in distribution.items()
        }

        with_expected = [v for v in parsed if v.expected is not None]
        if with_expected:
            aggregate['accuracy'] = sum(
                1 for v in with_expected if is_expected(v.value, v.expected)
            ) / len(with_expected)
    else:
        scores = [v.value for v in parsed]
        aggregate.update({
            'mean'  : sum(scores) / len(scores),
            'min'   : min(scores),
            'max'   : max(scores)
        })

    return aggregate


def _combine_pairwise(forward, reversed_):
    """ Settles a probe from its two ordered verdicts (the reversed one unswapped first) """
    if not forward['parsed'] or not reversed_['parsed']:
        return 'unparsed'

    unswapped = _UNSWAP[reversed_['value']]
    if forward['value'] != unswapped:
        return 'inconsistent'
    return {'A' : 'a_wins', 'B' : 'b_wins', 'tie' : 'tie'}[forward['value']]


def _aggregate_pairwise(results):
    counts = {key : 0 for key in ('a_wins', 'b_wins', 'tie', 'inconsistent', 'unparsed')}
    for result in results:
        counts[result['result']] += 1

    aggregate = {'n' : len(results), ** counts}

    settled = counts['a_wins'] + counts['b_wins'] + counts['tie']
    if settled:
        aggregate['a_win_rate'] = counts['a_wins'] / settled
        aggregate['b_win_rate'] = counts['b_wins'] / settled
    if len(results):
        aggregate['inconsistency_rate'] = counts['inconsistent'] / len(results)

    return aggregate
