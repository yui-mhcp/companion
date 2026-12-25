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

class Scorer:
    """
        Mechanistic scorer : LLM-free metrics computed on the `surface` entries of a
        `RunArtifact`. This is the cheap, deterministic, attributable tier — everything that
        *can* be scored here must never go through the judge.

        Scorers are auto-registered by package scan (see `scorers/__init__.py`) and are pure
        functions of the artifact : they run at scoring time, so the artifact keeps raw
        observations only and every scorecard stays recomputable.
    """

    name    = None

    def score(self, artifact):
        """ Returns the metrics `dict` of the artifact (empty if nothing to measure) """
        raise NotImplementedError()


def iter_turns(artifact, *, include_scripted = False):
    """ Iterates every **played** `TurnRecord` of the artifact, in deterministic order — the
        scripted turns (injected, not generated : an ingestion surface at most) only with
        `include_scripted` """
    for record in artifact:
        for session in record.sessions:
            for turn in session.turns:
                if include_scripted or not turn.scripted:
                    yield turn


def summarize(values):
    """ Minimal aggregate of a numeric series (`None` -> no data) """
    values = [v for v in values if v is not None]
    if not values: return None
    return {
        'mean'  : sum(values) / len(values),
        'min'   : min(values),
        'max'   : max(values),
        'total' : sum(values),
        'n'     : len(values)
    }
