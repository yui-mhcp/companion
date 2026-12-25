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
    The **tools of the application** : one folder per tool (its code, its texts), auto-registered — the `Tool` classes and
    instances its package exports are found by their name (`models.nlu.tools.registry`, once this package is registered
    : `components.tool_packages`).

        - `create_skill/`   : the atelier writing a skill with a coding agent
"""

from utils.generic_utils import import_submodules
from models.nlu.tools import Tool

# auto-registration : the `Tool` subclasses and instances of every (non-`_`) tool folder
for module in import_submodules(__package__):
    globals().update({
        k : v for k, v in vars(module).items()
        if isinstance(v, Tool) or (isinstance(v, type) and issubclass(v, Tool))
    })
