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

""" The lineage of the lines of a conversation (`cards/gate/lineage.py`), derived from the journal of its store : a write
changing a single line links it to the line it replaced (of the store, or of a layer it hid), a change of theme is no
change, a write of several lines links nothing, the groups / publications never link ; `previous` walks back to the
first line with a status, `reached` gives the lines of the layers still succeeded. """

from models.nlu.memory.cards.gate import line_key, lineage, previous
from models.nlu.memory.cards.gate.lineage import LINE, SHARED, reached

def _record(n, content, op = 'edit', overrides = None, card = 'agent'):
    state = {'content' : content, ** ({'overrides' : overrides} if overrides else {})}
    return {'id' : 'u{}#0'.format(n), 'op' : op, 'card' : card, 'entry' : None, 'version' : n, 't' : float(n), 'unit' : 'u{}'.format(n), 'state' : state}

K = line_key

def test_the_links_of_a_journal():
    records = [
        _record(1, "- Aime l'automne.\n- Aime le the."),
        _record(2, "- Aime l'hiver.\n- Aime le the."),                         # one line replaced
        _record(3, "- Aime l'hiver. #totoro-saisons\n- Aime le the."),         # a theme : no change
        _record(4, '- Aime le thé vert.\n- Aime la neige.'),                  # two lines : no link
        _record(5, '- Aime le thé vert.\n- Aime la neige.\n- Aime la pluie.', overrides = {'public:S1' : ['hide', 1]}),
        _record(6, '- Aime la pluie.', op = 'put'),                           # a publication : never a link
    ]
    texts = {}
    links = lineage(records, texts = texts)
    assert links == {K("- Aime l'hiver.") : (LINE, K("- Aime l'automne.")), K('- Aime la pluie.') : (SHARED, 'public:S1')}
    assert texts == {K("- Aime l'automne.") : "- Aime l'automne."}
    assert lineage(records, covers = lambda name: name != 'agent') == {}

def test_previous_and_reached():
    links = {'c' : (LINE, 'b'), 'b' : (LINE, 'a'), 'a' : (SHARED, 'public:S1'), 'x' : (LINE, 'y')}
    hidden = {'public:S1' : 1}
    assert previous('c', links, {}, hidden) == ('public', 'public:S1', 'public:S1')
    assert previous('c', links, {'b' : 'private'}, hidden) == ('private', None, 'b')
    assert previous('c', links, {}, {}) is None and previous('x', links, {}, hidden) is None
    assert previous('new', links, {}, hidden) is None
    assert reached(['c', 'x'], links, {}) == {'public:S1'} and reached(['c'], links, {'b' : 'public'}) == set()
