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
    Judge-based evaluation harness of the LLM sub-project (the conversational agent) : scenarios
    (hand-authored YAML files, or an external benchmark), experiment / judge configs (YAML) and
    the persisted runs.

    Two decoupled stages, `RunArtifact` (a persisted directory of raw observations) being the
    contract between them — so the candidate and the judge are never loaded together, a new
    judge / axis re-scores old runs without regenerating, and any two runs of a same suite
    can be compared pairwise months apart :

    ```python
    from models.nlu.evaluation import run, score, score_pairwise, compare, Judge

    # 1) generation stage : plays the selected scenarios, persists transcripts + the mechanistic
    #    surface. Re-running on the same run_id resumes / extends (already-played scenarios skipped)
    artifact = run('configs/my_experiment.yaml', run_id = 'baseline_all')
    #    selection (`.`-separated id prefixes, union) and forced prompt language : here the
    #    french prompts on the english scenarios (default : each scenario in its own language)
    artifact = run('configs/my_experiment.yaml', 'en', lang = 'fr',
                   run_id = 'baseline_en_fr-prompts')
    artifact = run('configs/my_experiment.yaml', ['en.qa', 'en.chat'], run_id = 'baseline_en-qa-chat')
    #    or with an already-loaded model (e.g. a TRT-LLM engine) : `gen_params` still come from
    #    the config, the instance `name` is recorded in the artifact meta
    artifact = run('configs/my_experiment.yaml', 'fr', model = model,
                   run_id = 'baseline_fr')

    # 2) judge stage : absolute scorecard (capability curve) and/or pairwise (model swaps),
    #    optionally restricted to a sub-selection of the run (`scenarios = 'en.qa'`)
    judge   = Judge.from_config('configs/my_judge.yaml')
    card    = score(artifact, judge)
    card.save('scorecards/baseline_fr.json')

    #    pipeline test : the candidate judges itself (`model` override, like `run`). A
    #    self-judged run raises unless explicitly allowed, and is flagged `meta.self_judged`
    judge   = Judge.from_config('configs/my_judge.yaml', model = model)
    card    = score(artifact, judge, allow_self_judge = True)

    duel    = score_pairwise(artifact, other_artifact, judge)

    #    offline judge (an annotator outside of the harness, see `offline_judge.py`) : export the
    #    exact judge prompts, then score the recorded answers like a live judge
    export_judge_requests(artifact, 'requests.jsonl', axes = ['answer_correctness'])
    card    = score(artifact, OfflineJudge('answers.jsonl', name = 'annotator-1'))
    ```

    `artifact.relabel()` scores a run against the **current** gold labels of the corpus (a label
    fixed after the run counts), without touching the persisted run.

    External benchmarks plug in as registered `sources` (namespace = source name, e.g.
    `run(..., 'longmemeval')`), see `sources/source.py`. LongMemEval, with its official
    judging protocol (`longmemeval` axis) and judge (`gpt-4o` through `RemoteLLM`) :

    ```python
    artifact = run('configs/my_longmemeval_experiment.yaml', 'longmemeval',
                   source_options = {'longmemeval' : {'variant' : 's'}}, run_id = 'lme_s_full')
    judge = Judge.from_config('configs/my_longmemeval_judge.yaml')
    card  = score(artifact, judge, axes = ['longmemeval'])
    card.axes['longmemeval']['aggregate']['accuracy']       # the official overall score
    card.axes['longmemeval']['aggregate']['by_tag']         # per question type + abstention
    ```

    Repetitions (the same run played N times : what varies is the system itself) and time-boxed
    runs, then the duration of a run estimated before playing it :

    ```python
    group = run_repeats(experiment, 'en.qa', repeats = 3, run_id = 'x', max_duration = 600)
    card  = score_group(group, judge)       # mean / std per metric, success rate per probe
    compare(card_a, card_b)                 # delta of the means, with its noise

    profile = cost_profile([RunArtifact.load('runs/x')])
    estimate(load_scenarios('longmemeval', source_options = {...}), profile)['total']
    ```
"""

from ..remote_llm import RemoteLLM

from .scenario import (
    Scenario, ScenarioSession, Evaluation, Anchor,
    load_scenario, parse_scenario, suite_hash, canonical_json, normalize_selectors, match_selectors
)
from .sources import Source, DirectorySource, get_source, get_sources, load_scenarios, DEFAULT_SCENARIOS_DIR
from .artifact import RunArtifact, RunGroup, ScenarioRecord, SessionRecord, TurnRecord, repeat_id
from .targets import Target, LLMTarget, build_target
from .runner import run, run_repeats, play_scenario
from .replay import replay_memory, replay_scenario
from .judge import Judge, Verdict, parse_verdict, verdict_pattern
from .axes import Axis, get_axis, get_axes, CLASSIFIER, RUBRIC
from .scorers import Scorer, get_scorer, get_scorers
from .scoring import score, score_group, score_pairwise
from .scorecard import Scorecard, compare, aggregate_scorecards
from .offline_judge import OfflineJudge, OfflineAnswers, export_judge_requests, request_key
from .estimate import cost_profile, estimate
from .reproducibility import reproducibility
