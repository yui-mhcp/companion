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
    The **read face** of the memory cards :
        - `render.py`   : the rendering of what the agent reads (the frozen sections, `read`, the extracts, the agenda block)
        - `prefetch.py` : the selection of the prefetched lines and the items of the `cards` block
        - `face.py`     : `CardMemoryReader`, the face of the `cards` memory
        - `open.py`     : `OpenTool`, the `open` of every face that opens something
"""

from .render import (
    CHILDREN, FOUND, IN_CONTEXT, UNKNOWN, FrozenSections, close_names, freeze, get_texts, read_card, render_agenda_block,
    render_agenda_read, render_memory_index, render_children, render_pinned, render_read, render_view, resolve
)
from .prefetch import PREFETCH, select_lines
from .face import AGENDA_WINDOW, CardMemoryReader
from .open import OpenTool
