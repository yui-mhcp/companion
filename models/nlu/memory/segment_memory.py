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
    `SegmentMemory` : the memory of segments — the topic split of a session (the `Segmenter`, see
    `utils/segmenter.py`), unit of extraction (write) and, later, of history compression (read :
    no read face yet).

    Session-scoped : a segment never crosses a session, the session close is its hard cut. Its
    question, `new_topic`, proposes a soft cut, honored or not by the hysteresis of the
    `Segmenter` ; the `max_turns` guard is applied when a turn is appended. Every closed segment is
    emitted as a `segment_close` event (a `Boundary`). The question is not asked on the first turn
    of a session (no previous exchange : the session start is already a cut), and its bias is
    "same topic" (a spurious cut fragments the segments).

    A `new_topic` decision applied after a hard cut that already holds its message (`max_turns`,
    when the classifier is slower than the next user turn) is ignored : the cut stays valid. The
    evaluation waits for the decisions after every turn (`MemoryList.flush`), so its runs are
    deterministic.

    Storage : the closed segments are **recorded** in the `boundaries` log (one `Boundary` per
    record) next to its decisions. The reconstruction (`load`) reads them back — the open segment
    being the remaining turns of the session — and never re-derives a cut from the configuration :
    changing `min_turns` / `max_turns` does not reshape the past.
"""

from utils import dedent

from .question_memory import QuestionMemory
from .utils import Question, Segmenter, Boundary, SESSION, turn_messages

class SegmentMemory(QuestionMemory):
    """
        Arguments :
            - min_turns / max_turns : see `Segmenter`
            - kwargs    : see `QuestionMemory` (`directory`, `classifier`)
    """
    name    = 'segments'
    question    = Question(
        'new_topic', answers = {'1' : {'new_topic' : True}, '0' : {'new_topic' : False}},
        default = '0', requires_history = True, text = {
            'fr'    : dedent("""
                {{- "\nQuestion : le dernier message de l'utilisateur ouvre-t-il un nouveau sujet, sans rapport avec les échanges précédents ? Un retour à un sujet plus ancien compte comme nouveau sujet.\n" -}}
                {{- "Ne sont pas un nouveau sujet : une suite, une précision ou un autre aspect du même sujet, ni une information ou une consigne confiée en passant (un code, une demande de retenir quelque chose).\n" -}}
                {{- "\nRéponds par un seul chiffre : 1 = oui, 0 = non." -}}
            """),
            'en'    : dedent("""
                {{- "\nQuestion: does the user's latest message open a new topic, unrelated to the previous exchanges? Going back to an older topic counts as a new topic.\n" -}}
                {{- "Not a new topic: a follow-up, a precision or another aspect of the same topic, nor a piece of information or an instruction entrusted in passing (a code, a request to remember something).\n" -}}
                {{- "\nAnswer with a single digit: 1 = yes, 0 = no." -}}
            """)
        }
    )

    def __init__(self, conv, session, *, min_turns = 3, max_turns = 15, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.segmenter  = Segmenter(
            '{}/{}'.format(conv.id, session.id), min_turns = min_turns, max_turns = max_turns
        )
        self.boundary_log   = self.open_log('boundaries')
        self.boundaries     = []

    @property
    def segment_id(self):
        return self.segmenter.segment_id

    def __repr__(self):
        return '<SegmentMemory segment={} turns={} closed={}>'.format(
            self.segment_id, len(self.segmenter), len(self.boundaries)
        )

    def _close(self, boundary):
        """ Records a closed segment and emits it (`segment_close`) ; `None` is ignored """
        if boundary is None: return None

        boundary.session = self.session.id
        self.boundaries.append(boundary)
        self.boundary_log.append([boundary.to_record()])
        self.emit('segment_close', boundary)
        return boundary

    ##############################
    #           Events           #
    ##############################

    def on_turn_end(self, turn):
        """ Registers the turn in the open segment (the `max_turns` guard may close it first),
            then asks the question (`QuestionMemory.on_turn_end`) """
        self._close(self.segmenter.append(turn.message.id, turn.now))
        super().on_turn_end(turn)

    def apply_decision(self, decision):
        """ Soft cut **on** the message of a new topic (honored or not by the hysteresis) """
        super().apply_decision(decision)
        if decision.values.get('new_topic', False):
            self._close(self.segmenter.cut_at(decision.message))

    def on_session_close(self, session):
        """ Hard cut : the open segment is closed at the session end, with the session reason """
        super().on_session_close(session)
        self._close(self.segmenter.close(session.reason, time = session.end, kind = SESSION))

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        """
            Rebuilds the segments from the recorded boundaries : the open segment gathers the
            turns (user messages of the session, copies excluded) that no closed segment holds
        """
        super().load()
        self.boundaries = [Boundary.from_record(record) for record in self.boundary_log]

        closed = set()
        for boundary in self.boundaries: closed.update(str(t) for t in boundary.turns)

        turns = []
        if not any(boundary.kind == SESSION for boundary in self.boundaries):
            turns = [
                {'id' : str(msg.id), 'time' : msg.time} for msg in turn_messages(self.session)
                if str(msg.id) not in closed
            ]
        self.segmenter.restore(turns)

    def surface(self):
        return {
            ** super().surface(),
            'segment'   : self.segment_id,
            'segment_turns' : len(self.segmenter),
            'n_boundaries'  : len(self.boundaries)
        }

    def get_config(self):
        return {** super().get_config(), ** self.segmenter.get_config()}
