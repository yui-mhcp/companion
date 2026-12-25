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

from .scorer import Scorer, iter_turns, summarize


class TokensScorer(Scorer):
    """ Input / output token counts per turn (cost surface of the run) """

    name    = 'tokens'

    def score(self, artifact):
        result = {}
        for key in ('n_input_tokens', 'n_output_tokens'):
            stats = summarize(turn.surface.get(key, None) for turn in iter_turns(artifact))
            if stats: result[key] = stats
        return result
