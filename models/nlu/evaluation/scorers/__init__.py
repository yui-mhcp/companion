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

from utils.generic_utils import import_submodules

from .scorer import Scorer, iter_turns, summarize

_scorers = {}

for module in import_submodules(__package__):
    for v in vars(module).values():
        if isinstance(v, type) and issubclass(v, Scorer) and v.name:
            _scorers[v.name] = v()


def get_scorer(scorer):
    if isinstance(scorer, Scorer): return scorer
    if scorer not in _scorers:
        raise KeyError('The scorer {} does not exist. Available scorers : {}'.format(
            scorer, tuple(sorted(_scorers))
        ))
    return _scorers[scorer]


def get_scorers():
    return dict(_scorers)
