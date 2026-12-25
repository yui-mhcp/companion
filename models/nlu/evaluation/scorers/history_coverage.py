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


class HistoryCoverageScorer(Scorer):
    """
        Share of the scenario history a generated turn actually saw in its prompt : the
        messages retained by the `messages` selector (`surface.context_digest.messages`, the
        current user message excluded) over every message of the scenario before the turn
        (two per previous turn, scripted or generated, across sessions).

        1.0 = the whole history was in the prompt (a genuine full-context run), lower = the
        selector truncated it (recent window, token budget) — which is what tells a
        "full-context" baseline apart from a "recent window" one on a long-history benchmark,
        and what a memory layer is expected to make irrelevant. Only the turns with a
        context digest and a non-empty history are scored
    """

    name    = 'history_coverage'

    def score(self, artifact):
        coverages, n_truncated, per_scenario = [], 0, {}
        for record in artifact:
            n_before, scenario_values = 0, []
            for session in record.sessions:
                for turn in session.turns:
                    if not turn.scripted and n_before:
                        digest = (turn.surface or {}).get('context_digest', None) or {}
                        selected = digest.get('messages', None)
                        if selected is not None:
                            # the current user message is part of the digest
                            seen = max(0, len(selected) - 1)
                            coverage = min(1., seen / n_before)
                            coverages.append(coverage)
                            scenario_values.append(coverage)
                            if coverage < 1.: n_truncated += 1
                    n_before += 2
            if scenario_values:
                per_scenario[record.scenario_id] = min(scenario_values)

        stats = summarize(coverages)
        if not stats: return {}
        return {
            ** stats,
            'n_truncated'   : n_truncated,
            'truncation_rate'   : n_truncated / stats['n'],
            'min_per_scenario'  : per_scenario
        }
