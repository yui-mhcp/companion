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
    The **rethemer** of the cards : a card still over its cap once grouped gets finer themes, line by line, by a
    background LLM task — the commit then groups the card as usual. Lossless : only the themes of its lines change.
        - `prompts.py`  : its texts (fr + en)
        - `toolkit.py`  : `ThemeToolkit`, its tool `theme(name, lines, description)`, the review of the program, the fold
          of the calls into a `theme` operation
        - `task.py`     : `CardThemer`, the task (its context, one `infer`, its `ThemeResult`)
        - `log.py`      : `ThemeLog`, its decisions for a store and the cards in flight
        - `face.py`     : `CardMemoryThemer`, the face of the `cards` memory
"""

from .prompts import get_prompts
from .toolkit import BAD_NAME, MISSING, OWN, TOO_LONG, ThemeToolkit
from .task import CardThemer, ThemeResult, theme_key
from .log import THEMED, UNTHEMABLE, ThemeLog
