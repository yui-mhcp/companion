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

""" The units of a document (`cards/documents/units.py`) : balanced, in the order of the document, cut at the start of a
section when one is near the share of a unit, the bibliography never read ; their ids ; the unit protocol (the
passages `P1…` of the unit as evidence, its excerpt) """

import pytest

from models.nlu.memory.cards.documents import PassageRef, parse_unit_id, split_units, unit_bounds, unit_id
from models.nlu.memory.utils import TokenCounter

from ._helpers import ROOT, document, half_tokens, units

def test_units_are_balanced_and_cut_at_a_section():
    doc = document(6)
    assert unit_bounds(doc, 10 ** 6) == [(0, 6)]
    (first, second) = unit_bounds(doc, half_tokens(doc))
    assert first == (0, 3) and second == (3, 6)                       # the start of `2. Results`

    count = TokenCounter().count_text
    for n_units in range(1, 6):
        bounds = split_units(doc.passages, max(1, sum(count(p.text) for p in doc.passages) // n_units), count)
        assert bounds[0][0] == 0 and bounds[-1][1] == 6 and all(a[1] == b[0] for a, b in zip(bounds, bounds[1 :]))

def test_the_bibliography_is_never_read():
    doc = document(6)
    doc.bibliography = 4
    assert unit_bounds(doc, 10 ** 6) == [(0, 4)]

def test_the_unit_protocol():
    doc = document(6)
    first, second = units(doc, unit_tokens = half_tokens(doc))
    assert (first.id, first.k, first.n, first.root) == (unit_id(doc.sha, 1), 1, 2, ROOT)
    assert parse_unit_id(second.id) == (doc.sha, 2) and parse_unit_id(second.id + '~documents') == (doc.sha, 2)
    assert parse_unit_id('c/s/m1') is None
    assert first.t_end == first.t and first.turns() == [] and first.queries() == [p.text for p in doc.passages[: 3]]

    refs = second.refs()
    assert [ref.var for ref in refs] == ['P1', 'P2', 'P3'] and all(ref.role == 'user' for ref in refs)
    assert refs[0].message == '{}/p4'.format(doc.sha) and refs[0].page == 2 and refs[0].section == '2. Results'
    with pytest.raises(TypeError): refs[0][:3]

    excerpt = second.excerpt().split('\n')
    assert excerpt[0].startswith('[P1] (p. 2 · 2. Results) word3')
    assert second.passage_text('P2') == doc.passages[4].text and second.passage_text('P9') is None
    assert isinstance(refs[0], PassageRef)
