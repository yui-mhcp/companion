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
    `Agent` : an agent answering prompts in a session of its own, run on demand by its owner — **one run per prompt**
    (`run`), its session kept between its runs. Its folder (`directory`, `None` : nothing kept) holds :
        - its **state** (`state.json`, `state`) : its session (`session_id`, given by the run that starts it), and the
          keys its owner keeps there ;
        - its **journal** (`runs.jsonl`) : a record per run, completed then written by its owner (`log`), read again for
          its totals (`totals` : its runs, their seconds, their cost — what the budget of its owner reads).

    A subclass implements `run` and `stop` (a run in progress killed), and says what a record answered (`answer`), what
    it cost (`cost`) and why it cannot run with what its owner gives it (`refusal`).
"""

import os
import json

STATE_FILE  = 'state.json'
RUNS_FILE   = 'runs.jsonl'

class Agent:
    """
        Arguments :
            - directory : its folder (its state, its journal), `None` : nothing kept
    """
    def __init__(self, *, directory = None):
        self.directory  = directory
        self.state      = {}

    def __repr__(self):
        return '<{} session={}>'.format(self.__class__.__name__, self.session_id)

    @property
    def session_id(self):
        """ The id of its session (`None` : none yet, its next run starts one) """
        return self.state.get('session_id', None)

    async def run(self, prompt, *, opening = False, system = None, workdir = None, resources = None, on_activity = None):
        """
            One run on `prompt` : its record (`{start, end, error, …}`, see `answer` / `cost`), never raising for a failed
            run (its `error`). `opening` : the run of an opening (its first prompt, or the prompt of a reopening),
            `system` : its role (the same at every run), `workdir` : the folder it works in, `resources` : what its owner
            gives it besides (`{repository, path}`), `on_activity(action, target)` : awaited with what it does
        """
        raise NotImplementedError()

    def stop(self):
        """ Its run in progress killed : its owner is over """

    def refusal(self, resources = None):
        """ Why it cannot run with `resources` (`None` : it can) """
        return None

    def answer(self, record):
        """ The text a run answered (`None` : none) """
        return record.get('text', None)

    def cost(self, record):
        """ The cost of a run (in US dollars, `0` : unknown) """
        return float(record.get('cost', None) or 0.)

    def load_state(self):
        """ Its state read from its folder (`{}` : none) """
        path = os.path.join(self.directory, STATE_FILE) if self.directory else None
        self.state = {}
        if path is None or not os.path.isfile(path): return self.state
        try:
            with open(path, encoding = 'utf-8') as file:
                self.state = json.load(file)
        except (OSError, ValueError):
            self.state = {}
        return self.state

    def save_state(self):
        if not self.directory: return
        os.makedirs(self.directory, exist_ok = True)
        with open(os.path.join(self.directory, STATE_FILE), 'w', encoding = 'utf-8') as file:
            json.dump(self.state, file, ensure_ascii = False)

    def log(self, record):
        """ The record of a run written in its journal """
        if not self.directory: return
        os.makedirs(self.directory, exist_ok = True)
        with open(os.path.join(self.directory, RUNS_FILE), 'a', encoding = 'utf-8') as file:
            file.write(json.dumps(record, ensure_ascii = False) + '\n')

    def runs(self):
        """ The records of its runs (its journal) """
        path = os.path.join(self.directory, RUNS_FILE) if self.directory else None
        if path is None or not os.path.isfile(path): return []
        with open(path, encoding = 'utf-8') as file:
            return [json.loads(line) for line in file if line.strip()]

    def totals(self):
        """ `{runs, duration, cost}` : its runs, their seconds and their cost, from its journal """
        runs = self.runs()
        return {
            'runs'      : len(runs),
            'duration'  : sum(max(0., (run.get('end', None) or 0.) - (run.get('start', None) or 0.)) for run in runs),
            'cost'      : round(sum(self.cost(run) for run in runs), 4)
        }
