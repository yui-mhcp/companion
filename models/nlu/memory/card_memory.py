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
    `CardMemory` : the memory cards of the agent — what the agent durably knows. The conversation is consolidated into
    the cards in the background, and the agent reads them.

    The memory is the union of its **faces**, cooperative mixins of `cards/` over `CardMemoryBase` (`cards/base.py` :
    the store, the index, the caps, the scheduler of the background jobs) :
        - `CardMemoryReader`    (`cards/reader/`)   : what the agent reads (system sections, `read`, agenda, prefetch) ;
        - `CardMemoryWriter`    (`cards/writer/`)   : the writing passes over the units of the conversation ;
        - `CardMemoryDocuments` (`cards/documents/`): the documents of the agent, read into cards, `open` / `search` ;
        - `CardMemoryThemer`    (`cards/themer/`)   : finer themes for the cards still over their cap ;
        - `CardMemoryReorganizer` (`cards/reorganizer/`) : the lines the rethemer could not sort, spread among the cards of
          their family (off by default) ;
        - `CardMemoryGate`      (`cards/gate/`)     : what a conversation publishes into the shared layers of its agent ;
        - `CardMemoryElsewhere` (`cards/elsewhere/`): the cards borrowed, read only, from the other conversations it may
          read (the rule of `conversations.audience`) ;
        - `CardMemoryInner`     (`cards/inner/`)    : the inner conversations — their families of cards, their cards in
          the store of their parent, their writing pass (it adjusts the options of the other faces in an inner
          conversation) ;
        - `CardMemorySkills`    (`cards/skills/`)   : the skills of the turn presented as a catalog of deferred tools,
          their cards built from the offer of the turn (first : it sees the families of the other faces, and `open` a
          skill before a document).
    When several faces open things, the memory offers the `open` of every face (`get_tools`, `cards/reader/open.py`).

    The flow, event by event (each hook calls `super()` : the faces in the order of the class, then the base) :

        event / hook        base                writer                          reader
        ------------------  ------------------  ------------------------------  ------------------------------
        any event           resumes the work    -                               -
                            of `load`
        session_open        -                   new internal segmenter          sections stale
        turn_begin          speakers of turn    no snapshot due                 new observations ; sections
                                                                                stale every `refresh_turns`
        get_tools           -                   -                               `read` if offered (frozen)
        get_selectors       -                   -                               frozen sections, agenda block,
                                                                                prefetch
        `read` call         -                   -                               `read_card`
        turn_end            -                   turn -> segment -> unit queue   turns since the rendering
        segment_close       -                   segment cut -> unit queue       -
        summary             -                   -                               sections stale
        session_close       index to save       rest of segment -> unit queue ;  -
                                                snapshot due
        layers_changed      -                   -                               sections stale
        (job callback)      next job            commit -> decision -> embed     -

    The other faces : the documents (`turn_begin` : the attachments and the tree, their units queued), the rethemer
    (the cards over their cap, between the turns), the reorganizer (after it, once the units are written) and the gate (`session_close` under `parallel`, `handover` under
    `exclusive`) and the borrowed cards (`session_open` : the sources found again, `read('{prefix}:{name}')`).
    `layers_changed` is an event of the agent, outside of any turn (`MemoryManager.notify_agent`).

    A job : a source of a face -> `UnitScheduler.pump` -> the job in a worker -> its callback, applied by the
    `MemoryList` (commit, decision, embedding) -> the next job (`cards/scheduler.py`).

    Scope `conversation` : one instance per conversation. Its cards are the conversation's (`store : conversation`, the
    default), merged with the shared layers of the agent (`layers`), or the agent's (`store : agent`, one user). See
    `cards/placement.py`.
"""

from .cards import CardMemoryReader, CardMemoryWriter, CardMemoryDocuments, CardMemoryThemer
from .cards.gate import CardMemoryGate
from .cards.elsewhere import CardMemoryElsewhere
from .cards.inner import CardMemoryInner
from .cards.reader import OpenTool
from .cards.reorganizer.face import CardMemoryReorganizer
from .cards.skills import CardMemorySkills
from .utils import CONVERSATION_SCOPE

class CardMemory(CardMemorySkills, CardMemoryInner, CardMemoryReader, CardMemoryWriter, CardMemoryDocuments, CardMemoryReorganizer,
                 CardMemoryThemer, CardMemoryGate, CardMemoryElsewhere):
    name    = 'cards'
    scope   = CONVERSATION_SCOPE

    def __init__(self, conv, session, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        # checked once every face is initialized (the writer face sets `writer` after the gate face)
        if self.gate is not None and self.writer is None:
            raise ValueError('The gate of `publish` is a source of units of the writer : it needs the writer (`publish.gate : False` without it)')

    def __repr__(self):
        return '<CardMemory cards={} pending={} decisions={}>'.format(
            len(self.store.state.cards), self.pending, len(self.decisions)
        )

    def get_tools(self, turn):
        """ The tools of the faces, then the `open` of every face (`reader/open.py`) when they have something to open and
            no face offers its own """
        tools = super().get_tools(turn)
        if self.opens(turn) and not any(tool.name == OpenTool.name for tool in tools):
            tools = tools + [OpenTool(self, turn, self.open_kinds())]
        return tools
