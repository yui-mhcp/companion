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

from .axis import Axis, CLASSIFIER, RUBRIC, PAIRWISE_LABELS

_axes = {}

for module in import_submodules(__package__):
    for v in vars(module).values():
        if isinstance(v, type) and issubclass(v, Axis) and v.name:
            _axes[v.name] = v()


def get_axis(axis):
    if isinstance(axis, Axis): return axis
    if axis not in _axes:
        raise KeyError('The axis {} does not exist. Available axes : {}'.format(
            axis, tuple(sorted(_axes))
        ))
    return _axes[axis]


def get_axes():
    return dict(_axes)
