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
    `Segmenter` : splits the turn stream of a session into coherent **segments**, the unit
    of consolidation, of history compression and of sticky-memory refresh. Pure python : the
    `SegmentMemory` (`models/nlu/memory/segment_memory.py`) wires it to the memory events and
    persists it.

    Hysteresis :
        - the **session** boundary is a hard cut (`close`, on the structural session close) ;
          a segment never crosses a session ;
        - a **topic change** (`new_topic` decision) is a soft cut, honored only if the segment
          already holds at least `min_turns` turns *before* the flagged turn — otherwise
          meandering conversations would fragment into micro-batches ;
        - `max_turns` is the anti-giant-buffer guard, applied when a turn is appended.

    The flagged turn **opens** the new segment (it belongs to the topic it introduces) : the
    cut is *positioned* on that message, whatever turns were appended after it in the meantime
    (the classifier runs asynchronously). Together with `min_turns` evaluated on the turns
    *before* the flagged one, this makes the segmentation a pure function of (messages,
    decisions, explicit closes), independent of the classifier latency — replaying the log
    reproduces the same segments, with the same ids.

    Segment id = `{prefix}/{id of its first user message}`, the prefix being
    `{conv_id}/{session_id}` : stable, derived from the log (the idempotence of a background
    writer — its journal keyed by unit, see `units.py` — relies on it).

    A **turn** is a user message (and the answer that follows it) : `append` receives the user
    message id and its `time` (the turn's injectable `now`), nothing else.

    Every boundary time is derived from the message times (or the recorded session end), never
    from the clock at which the decision happens (an asynchronous decision applies late), so the
    recorded `Boundary` entries are byte-identical between a live run and a replay.
"""

from dataclasses import dataclass, field, asdict

# `Boundary.kind`
SEGMENT = 'segment'
SESSION = 'session'

# `Boundary.reason` (a session boundary carries the reason of the session close, see
# `models.nlu.conversations.session`)
TOPIC       = 'topic'
MAX_TURNS   = 'max_turns'

@dataclass
class Boundary:
    """
        A closed segment (`kind = 'segment'`) or a closed session — which closes its open
        segment as well (`kind = 'session'`).

            - segment / session : ids of what was closed (`session` is filled by the
              `SegmentMemory`, the segmenter does not know the session)
            - after : id of the last user message of the closed segment (the boundary lies
              right after it ; the next user message opens the new segment)
            - turns : ids of the user messages of the closed segment, in order
            - time  : boundary time, derived from the messages (see the module docstring)
    """
    kind    : str
    reason  : str
    segment : str
    after   : str
    time    : float
    turns   : list  = field(default_factory = list)
    session : str   = None

    @property
    def record_id(self):
        """
            A segment (or a session) closes exactly once : the id de-duplicates a replayed
            record. A session closed while no segment was open (`segment = None`) is keyed by
            its session id
        """
        return 'boundary:{}:{}'.format(self.kind, self.segment or self.session)

    def to_record(self):
        """ The persisted form (a record of the `segments` log, see `SegmentMemory`) """
        return {'id' : self.record_id, ** asdict(self)}

    @classmethod
    def from_record(cls, record):
        return cls(** {k : v for k, v in record.items() if k in cls.__dataclass_fields__})


class Segmenter:
    """
        Arguments :
            - prefix    : prefix of the segment ids (`{conv_id}/{session_id}`)
            - min_turns : minimum number of turns **before** the flagged turn for a soft cut
              (`cut_at`) to be honored
            - max_turns : maximum number of turns per segment (`None` = unbounded) ; reaching
              it closes the segment before the next turn is appended
    """
    def __init__(self, prefix, *, min_turns = 3, max_turns = 15):
        self.prefix     = str(prefix)
        self.min_turns  = min_turns
        self.max_turns  = max_turns

        self._segment   = None
        self._turns     = []    # [{'id' : user message id, 'time' : turn time}, ...]

    @property
    def segment_id(self):
        """ The id of the open segment (`None` when no turn has been appended since the last cut) """
        return self._segment

    @property
    def turns(self):
        return [t['id'] for t in self._turns]

    def __len__(self):
        return len(self._turns)

    def __contains__(self, message_id):
        return self._index(message_id) is not None

    def __repr__(self):
        return '<Segmenter segment={} turns={}>'.format(self._segment, len(self._turns))

    def make_id(self, message_id):
        return '{}/{}'.format(self.prefix, message_id)

    def _index(self, message_id):
        message_id = str(message_id)
        for i, turn in enumerate(self._turns):
            if turn['id'] == message_id: return i
        return None

    def append(self, message_id, time):
        """
            Appends a turn (user message `message_id` at `time`) to the open segment, opening
            one if needed. Returns the `Boundary` closed by the `max_turns` guard, or `None`
        """
        boundary = None
        if self.max_turns is not None and len(self._turns) >= self.max_turns:
            boundary = self.close(MAX_TURNS, time = time)

        message_id = str(message_id)
        if self._segment is None: self._segment = self.make_id(message_id)
        self._turns.append({'id' : message_id, 'time' : time})
        return boundary

    def cut_at(self, message_id, *, reason = TOPIC):
        """
            Soft cut positioned **on** `message_id` (a user message of the open segment) : the
            turns before it form the closed segment, `message_id` and the turns appended after
            it open the new one.

            Returns the closed `Boundary`, or `None` when the cut is not honored : unknown
            message (already in a closed segment), message already opening the segment, or
            fewer than `min_turns` turns before it (hysteresis)
        """
        idx = self._index(message_id)
        if idx is None or idx == 0:  return None
        if self.min_turns and idx < self.min_turns: return None

        before, after = self._turns[:idx], self._turns[idx:]
        boundary = Boundary(
            kind    = SEGMENT,
            reason  = reason,
            segment = self._segment,
            after   = before[-1]['id'],
            time    = after[0]['time'],
            turns   = [t['id'] for t in before]
        )

        self._segment   = self.make_id(after[0]['id'])
        self._turns     = after
        return boundary

    def cut_after(self, message_id, *, time, reason = TOPIC):
        """
            Hard cut positioned **after** `message_id` (a user message of the open segment) : the
            turns up to it form the closed segment (at `time`), the turns appended after it open
            the new one — a cut decided elsewhere (e.g. the `segment_close` of another memory),
            whatever this segmenter received since. Returns `None` when `message_id` is not in the
            open segment (e.g. already closed by the `max_turns` guard)
        """
        idx = self._index(message_id)
        if idx is None: return None

        before, after = self._turns[: idx + 1], self._turns[idx + 1 :]
        boundary = Boundary(
            kind    = SEGMENT,
            reason  = reason,
            segment = self._segment,
            after   = before[-1]['id'],
            time    = time,
            turns   = [t['id'] for t in before]
        )

        self._segment   = self.make_id(after[0]['id']) if after else None
        self._turns     = after
        return boundary

    def close(self, reason, *, time, kind = SEGMENT):
        """
            Hard cut : closes the open segment (session boundary, `max_turns` guard).
            Idempotent : returns `None` when no segment is open
        """
        if not self._turns: return None

        boundary = Boundary(
            kind    = kind,
            reason  = reason,
            segment = self._segment,
            after   = self._turns[-1]['id'],
            time    = time,
            turns   = [t['id'] for t in self._turns]
        )

        self._segment   = None
        self._turns     = []
        return boundary

    def restore(self, turns):
        """ Restores the open segment from its `turns` (`[{'id', 'time'}, ...]`, in order) : its
            id is derived from its first turn (no open segment without turn) """
        self._turns     = [{'id' : str(t['id']), 'time' : t['time']} for t in turns]
        self._segment   = self.make_id(self._turns[0]['id']) if self._turns else None

    def get_config(self):
        return {'min_turns' : self.min_turns, 'max_turns' : self.max_turns}
