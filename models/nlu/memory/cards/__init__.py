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
    The **memory cards** of the agent : the building blocks of the `cards` memory (`memory/card_memory.py`).

    - the data model and the forms of a text (pure code) :
        - `card.py`         : `Card`, `AgendaEntry`, `CardState`, `Operation`, `CardError`
        - `themes.py`       : the forms of a line (its theme, its normalized form, the slugs)
        - `agenda.py`       : the dates of the agenda entries
        - `special/`        : the special cards (`agent`, `user`, `agenda`, `documents`), registered by scan
        - `family.py`       : `CardFamily`, a family of cards owned by a writing pass
        - `scope.py`        : `CardScope`, what a writing pass sees and writes
        - `people.py`       : the members of a room and their cards
        - `render.py`       : the rendering of a card, of the index and of the agenda for the writing passes
        - `tools/`          : the operations of the writing passes (`write`, `edit`, the agenda, the dates, `theme`)
    - the configuration and the jobs :
        - `options.py`      : the resolution of the options given as a `dict` over defaults
        - `placement.py`    : `CardPlacement`, where the cards of a conversation live and what it shares
        - `scheduler.py`    : `UnitScheduler`, the background jobs, one in flight, by priority
        - `decisions.py`    : the records of the decisions of the background tasks
        - `observation.py`  : the evaluation surface
    - the storage :
        - `store/`          : `CardStore` (journal, commit, index), the grouping of the themes, the views of a long card
        - `space/`          : the shared layers of an agent, `CardSpace` (a store merged with them), the publication
        - `admin.py`        : the administration of the cards of an agent (its spaces, the journal of its layers, the
          retract and the share of a line)
    - the memory : `base.py` (`CardMemoryBase`) and one sub-package per face, each one with its `face.py` :
        - `reader/`         : `CardMemoryReader`
        - `writer/`         : `CardMemoryWriter`, the writing passes (`CardWriter`, `CardLens`)
        - `documents/`      : `CardMemoryDocuments`, the documents pass
        - `themer/`         : `CardMemoryThemer`, the rethemer
        - `gate/`           : `CardMemoryGate`, the gate of the shared layers
        - `elsewhere/`      : `CardMemoryElsewhere`, the cards borrowed from the other conversations
        - `inner/`          : `CardMemoryInner`, the cards of the inner conversations
        - `skills/`         : `CardMemorySkills`, the skills of the agent (a catalog of deferred tools)
"""

from .card import (
    AGENDA, AGENT, CANCELLED, DOCUMENTS, OK, REJECTED, USER, AgendaEntry, Card, CardError, CardState, Operation
)
from .family import CardFamily, check_families, family_of
from .scope import OWNED, CardScope
from .special import agent_card_name, display_names, get_special, pinned_names, readable_cards, special_cards
from .render import render_card_diff
from .store.grouping import Grouping, group_card
from .store.views import card_view, line_scores, pointer_lines
from .store.store import CardStore
from .space import CardSpace, Layer
from .placement import CardPlacement
from .writer.prompts import WriterPrompts, get_prompts
from .writer.review import check_round, format_feedback, stop_after, summary_of
from .writer.toolkit import CardToolkit
from .writer.writer import CardWriter, WriteResult, base_state
from .writer.lens import CardLens
from .base import CARD_MAX_TOKENS, GROUPING, PINNED_MAX_TOKENS, CardMemoryBase, card_cap
from . import reader
from .reader.prefetch import PREFETCH
from .reader.face import CardMemoryReader
from .writer.face import CardMemoryWriter
from .documents.face import CardMemoryDocuments, documents_options
from .documents.planning import DOCUMENT_FAMILY
from .themer import ThemeLog
from .themer.face import CardMemoryThemer
from .gate.face import CardMemoryGate
