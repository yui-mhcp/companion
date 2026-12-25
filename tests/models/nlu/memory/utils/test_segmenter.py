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

""" Tests for ``models.nlu.memory.utils.segmenter`` : the pure-python ``Segmenter`` and ``Boundary``.

The segmentation must be a **pure function** of (messages, gate flags, explicit closes) : the cut
of a (possibly late) ``boundary`` flag is positioned on the flagged message, the ``min_turns``
hysteresis is evaluated on the turns *before* it, and every boundary time derives from the
messages — so a live run and a replay record byte-identical boundaries.
"""

import uuid

from models.nlu.memory import Segmenter, Boundary
from models.nlu.memory.utils import SEGMENT, SESSION, TOPIC, MAX_TURNS


def _segmenter(n = 0, ** kwargs):
    """ A `Segmenter` (prefix `p`) holding the turns `m1` .. `m{n}` (turn `mi` at time `i`) """
    kwargs.setdefault('min_turns', 0)
    kwargs.setdefault('max_turns', None)
    segmenter = Segmenter('p', ** kwargs)
    for i in range(1, n + 1): segmenter.append('m{}'.format(i), float(i))
    return segmenter


# --- append ------------------------------------------------------------------------

def test_empty_segmenter():
    segmenter = Segmenter('c1/s1')
    assert segmenter.segment_id is None and len(segmenter) == 0
    assert segmenter.turns == []

def test_append_opens_a_segment_named_after_its_first_turn():
    segmenter = Segmenter('c1/s1')
    assert segmenter.append('m1', 1.) is None
    assert segmenter.append('m2', 2.) is None

    assert segmenter.segment_id == 'c1/s1/m1'
    assert segmenter.turns == ['m1', 'm2'] and len(segmenter) == 2
    assert 'm2' in segmenter and 'm3' not in segmenter

def test_append_stringifies_ids():
    message_id = uuid.uuid4()
    segmenter  = _segmenter()
    segmenter.append(message_id, 1.)
    assert segmenter.turns == [str(message_id)]
    assert str(message_id) in segmenter and message_id in segmenter

def test_max_turns_guard_closes_before_the_append():
    segmenter = _segmenter(2, max_turns = 2)
    boundary  = segmenter.append('m3', 3.)

    assert boundary == Boundary(
        kind = SEGMENT, reason = MAX_TURNS, segment = 'p/m1', after = 'm2', time = 3., turns = ['m1', 'm2']
    )
    # the new turn opens the next segment
    assert segmenter.segment_id == 'p/m3' and segmenter.turns == ['m3']

def test_max_turns_none_is_unbounded():
    segmenter = _segmenter(50, max_turns = None)
    assert len(segmenter) == 50 and segmenter.segment_id == 'p/m1'


# --- cut_at : soft cut -------------------------------------------------------------

def test_cut_at_is_positioned_on_the_flagged_turn():
    segmenter = _segmenter(4, min_turns = 2)
    boundary  = segmenter.cut_at('m3')

    assert boundary == Boundary(
        kind = SEGMENT, reason = TOPIC, segment = 'p/m1', after = 'm2', time = 3., turns = ['m1', 'm2']
    )
    # the flagged turn opens the new segment, with the turns appended after it
    assert segmenter.segment_id == 'p/m3' and segmenter.turns == ['m3', 'm4']

def test_cut_at_hysteresis():
    segmenter = _segmenter(3, min_turns = 3)
    # only 2 turns before `m3` (< min_turns) : not honored, nothing changes
    assert segmenter.cut_at('m3') is None
    assert segmenter.segment_id == 'p/m1' and len(segmenter) == 3

    segmenter.append('m4', 4.)
    assert segmenter.cut_at('m4') is not None       # 3 turns before it

def test_min_turns_zero_disables_the_hysteresis():
    segmenter = _segmenter(2, min_turns = 0)
    assert segmenter.cut_at('m2').turns == ['m1']

def test_cut_at_first_or_unknown_turn_is_ignored():
    segmenter = _segmenter(3)
    assert segmenter.cut_at('m1') is None           # already opens the segment
    assert segmenter.cut_at('unknown') is None      # e.g. already in a closed segment
    assert segmenter.segment_id == 'p/m1' and len(segmenter) == 3

def test_cut_at_custom_reason():
    assert _segmenter(2).cut_at('m2', reason = 'manual').reason == 'manual'

# --- cut_after : a cut decided elsewhere ------------------------------------------------

def test_cut_after_closes_the_turns_up_to_the_message():
    segmenter = _segmenter(4, min_turns = 3)        # no hysteresis : the cut was decided elsewhere
    boundary  = segmenter.cut_after('m2', time = 2.5)

    assert boundary == Boundary(
        kind = SEGMENT, reason = TOPIC, segment = 'p/m1', after = 'm2', time = 2.5, turns = ['m1', 'm2']
    )
    assert segmenter.segment_id == 'p/m3' and segmenter.turns == ['m3', 'm4']

def test_cut_after_the_last_turn_closes_the_segment():
    segmenter = _segmenter(2)
    assert segmenter.cut_after('m2', time = 3., reason = MAX_TURNS).turns == ['m1', 'm2']
    assert segmenter.segment_id is None and len(segmenter) == 0

def test_cut_after_an_unknown_turn_is_ignored():
    segmenter = _segmenter(3)
    assert segmenter.cut_after('unknown', time = 4.) is None      # e.g. already closed by the guard
    assert segmenter.segment_id == 'p/m1' and len(segmenter) == 3

def test_late_flag_gives_the_same_segments_as_an_immediate_one():
    # live : the flag on `m3` is applied only after `m5` was appended (asynchronous gate)
    late = _segmenter(5, min_turns = 2)
    late_boundary = late.cut_at('m3')

    # replay : the flag applied right after `m3`
    immediate = _segmenter(3, min_turns = 2)
    immediate_boundary = immediate.cut_at('m3')
    for i in (4, 5): immediate.append('m{}'.format(i), float(i))

    assert late_boundary == immediate_boundary
    assert (late.segment_id, late._turns) == (immediate.segment_id, immediate._turns)


# --- close : hard cut --------------------------------------------------------------

def test_close():
    segmenter = _segmenter(2)
    boundary  = segmenter.close('inactivity', time = 10., kind = SESSION)

    assert boundary == Boundary(
        kind = SESSION, reason = 'inactivity', segment = 'p/m1', after = 'm2', time = 10., turns = ['m1', 'm2']
    )
    assert segmenter.segment_id is None and len(segmenter) == 0

def test_close_is_idempotent():
    segmenter = _segmenter(1)
    segmenter.close('explicit', time = 2.)
    assert segmenter.close('explicit', time = 3.) is None

def test_close_empty_returns_none():
    assert _segmenter().close('explicit', time = 1.) is None


# --- restore / config --------------------------------------------------------------

def test_restore_the_open_segment():
    """ The open segment is named after its first turn, like when it was opened """
    segmenter = _segmenter(4, min_turns = 2)
    segmenter.cut_at('m3')

    restored = _segmenter()
    restored.restore([{'id' : 'm3', 'time' : 3.}, {'id' : 'm4', 'time' : 4.}])
    assert (restored.segment_id, restored._turns) == (segmenter.segment_id, segmenter._turns)

    restored.restore([])
    assert restored.segment_id is None and len(restored) == 0

def test_restore_copies_the_turns():
    turns     = [{'id' : 'm1', 'time' : 1.}]
    segmenter = _segmenter()
    segmenter.restore(turns)
    turns[0]['id'] = 'junk'
    turns.append({'id' : 'junk', 'time' : 0.})
    assert segmenter.turns == ['m1']

def test_get_config():
    assert Segmenter('p', min_turns = 2, max_turns = 7).get_config() == {'min_turns' : 2, 'max_turns' : 7}


# --- Boundary ----------------------------------------------------------------------

def test_boundary_record_round_trip():
    boundary = Boundary(
        kind = SEGMENT, reason = TOPIC, segment = 'p/m1', after = 'm2', time = 3., turns = ['m1', 'm2'],
        session = 's1'
    )
    record = boundary.to_record()

    assert record['id'] == 'boundary:segment:p/m1'
    assert Boundary.from_record(record) == boundary
    # unknown keys (e.g. a future field) are ignored
    assert Boundary.from_record({** record, 'extra' : 1}) == boundary

def test_boundary_record_id_of_a_session_without_open_segment():
    boundary = Boundary(kind = SESSION, reason = 'explicit', segment = None, after = None, time = 1., session = 's1')
    assert boundary.record_id == 'boundary:session:s1'
