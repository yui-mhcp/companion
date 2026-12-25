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

from .scorer import Scorer, summarize


class IngestionScorer(Scorer):
    """
        Cost of the **write path** on the scripted turns (external memory benchmarks) : the
        `ingest_latency` the target observed per scripted turn (the scripted `BaseLLM.infer` + the write
        gate wait, memory on), summarized per turn and per scenario (total ingestion time of a
        history). Only the scripted turns carrying an ingestion surface are counted (an
        `EchoTarget` reports none)
    """

    name    = 'ingestion'

    def score(self, artifact):
        per_turn, per_scenario, n_scripted = [], [], 0
        for record in artifact:
            total, observed = 0., False
            for session in record.sessions:
                for turn in session.turns:
                    if not turn.scripted: continue
                    n_scripted += 1

                    latency = (turn.surface or {}).get('ingest_latency', None)
                    if latency is None: continue
                    per_turn.append(latency)
                    total   += latency
                    observed = True
            if observed: per_scenario.append(total)

        if not per_turn: return {}
        return {
            'n_scripted'    : n_scripted,
            'ingest_latency'    : summarize(per_turn),
            'per_scenario'  : summarize(per_scenario)
        }
