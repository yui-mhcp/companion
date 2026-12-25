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
    Offline judge : the judge stage played **outside** of the harness — by a human annotator, or
    by a model that cannot be loaded as a `BaseLLM` (a chat assistant, another machine, ...).

    Two steps around the regular scoring, so that the verdicts land in a standard `Scorecard`
    (same axis prompts, same output contract, same aggregates, comparable with `compare` like
    any judge) :

    ```python
    from models.nlu.evaluation import export_judge_requests, OfflineJudge, score

    # 1) the exact prompts the judge would receive (one JSON line per probe)
    export_judge_requests(artifact, 'requests.jsonl', axes = ['answer_correctness'])

    # 2) the annotator writes `answers.jsonl` : one `{"key" : ..., "answer" : ...}` line per
    #    request, `answer` following the axis contract (analysis, then `Verdict: <label>` /
    #    `Score: <n>`) ; the answers are then scored like a live judge
    judge = OfflineJudge('answers.jsonl', name = 'annotator-1')
    card  = score(artifact, judge, axes = ['answer_correctness'])
    ```

    A request is keyed by its **input** (the axis prompt and the judge clock `now`) : an answer
    stays attached to the exact input it judged, so a request whose prompt changed (another
    answer of the candidate, an edited axis prompt) has no answer anymore — it is reported
    unparsed, never silently reused. `name` is the identity of the annotator : it is digested in
    `judge_id`, so the scorecards of two annotators are never mixed by `compare`.
"""

import logging

from utils import load_data, dump_data

from utils import hash_text
from .judge import Judge
from .scenario import Evaluation, canonical_json, normalize_selectors
from .axes import get_axis, CLASSIFIER
from .axes.axis import answer_at, turn_at

logger = logging.getLogger(__name__)


def request_key(prompt, now = None):
    """ The key of a judge request : digest of its whole input (the prompt and its clock) """
    return hash_text(canonical_json({'prompt' : prompt, 'now' : now}))


def export_judge_requests(artifact, filename = None, *, axes = None, scenarios = None):
    """
        The judge requests of `artifact` — the prompts `score(artifact, judge, axes = ...,
        scenarios = ...)` would send, in the same order — written to `filename` (JSON lines)
        when given.

        Each request is a `dict` : `key` (see `request_key`), `scenario_id`, `evaluation_id`,
        `axis`, the output contract (`labels` for a classifier axis, `scale` for a rubric one),
        `now` and the `prompt` itself. The probes `score` would skip (unknown axis, missing
        answer) are skipped as well.

        `artifact` may be a `RunGroup` (the repetitions of a run) : the requests are then
        de-duplicated by key across the repetitions, each one listing the `run_ids` it comes from
    """
    if normalize_selectors(scenarios) is not None: artifact = artifact.select(scenarios)
    if hasattr(artifact, 'artifacts'):
        # a `RunGroup` : the requests of every repetition, each one once (an answer identical
        # from one repetition to the next is the same request : judged once, scored everywhere)
        requests, index = [], {}
        for repetition in artifact:
            for request in export_judge_requests(repetition, axes = axes):
                if request['key'] in index:
                    index[request['key']]['run_ids'].append(repetition.run_id)
                    continue
                request['run_ids'] = [repetition.run_id]
                index[request['key']] = request
                requests.append(request)
        if filename: dump_data(filename, requests)
        return requests

    requests = []
    for record in artifact:
        for ev_data in record.evaluations:
            evaluation = Evaluation.from_dict(ev_data)
            if axes is not None and evaluation.axis not in axes: continue

            try:
                axis = get_axis(evaluation.axis)
            except KeyError:
                logger.warning('Skipping evaluation {} : unknown axis {}'.format(evaluation.id, evaluation.axis))
                continue
            if answer_at(record, evaluation.anchor) is None:
                logger.warning('Skipping evaluation {}/{} : missing answer'.format(record.scenario_id, evaluation.id))
                continue

            axis.check(evaluation)
            prompt  = axis.build_prompt(record, evaluation)
            now     = turn_at(record, evaluation.anchor).now
            requests.append({
                'key'   : request_key(prompt, now),
                'scenario_id'   : record.scenario_id,
                'evaluation_id' : evaluation.id,
                'axis'  : evaluation.axis,
                'labels'    : list(axis.labels) if axis.mode == CLASSIFIER else None,
                'scale'     : list(axis.scale) if axis.mode != CLASSIFIER else None,
                'now'   : now,
                'prompt'    : prompt
            })

    if filename: dump_data(filename, requests)
    return requests


class OfflineAnswers:
    """
        A `BaseLLM`-like stand-in (the `infer` protocol `Judge.evaluate` relies on) answering
        each request with its recorded answer — `''` (an unparsed verdict) when there is none.

        Arguments :
            - answers   : `{key : answer}`, a list of `{'key', 'answer'}` records, or a JSON
              lines filename of such records
            - name  : the annotator identity (digested in the `judge_id`)
    """
    def __init__(self, answers, *, name):
        if isinstance(answers, str): answers = load_data(answers, default = []) or []
        if isinstance(answers, (list, tuple)):
            answers = {record['key'] : record['answer'] for record in answers}

        self.name       = name
        self.answers    = dict(answers)
        self.missing    = []

    def infer(self, prompt, *, now = None, ** kwargs):
        key = request_key(prompt, now)
        if key not in self.answers:
            self.missing.append(key)
            logger.warning('No offline answer for the judge request {}'.format(key))
        return {'predicted' : self.answers.get(key, '')}


def OfflineJudge(answers, *, name, ** gen_params):
    """ The `Judge` replaying the offline `answers` of the annotator `name` (see `OfflineAnswers`) """
    return Judge(OfflineAnswers(answers, name = name), ** gen_params)
