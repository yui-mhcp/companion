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

""" The merge of a store with the shared layers and the split of a merged card (`cards/space/merge.py`) : the order and
the provenance of the lines, the overrides (`hide` whatever the version, `show` of an announced line), the masking by a
line of the conversation, the metadata, the versions ; the split : the lines of a layer stay in it, a removed one gets a
`hide`, `merge(split(x)) == x` up to the order of the lines. """

import random

from models.nlu.memory.cards import Card, CardState
from models.nlu.memory.cards.space import HIDE, SHOW, Layer, merge, merge_card, split

from .._helpers import card, state

PUBLIC      = Layer('public')
PROTECTED   = Layer('protected', access = 'announced')
SOURCE      = {'unit' : 'u', 'messages' : []}

def shared(name, * lines, ids = None, ** kwargs):
    """ A card of a layer : its lines with the ids `S1`, `S2`… (or `ids`) """
    ids = ids or ['S{}'.format(i + 1) for i in range(len(lines))]
    return card(name, * lines, ids = {line : [line_id, 1] for line, line_id in zip(lines, ids)}, ** kwargs)

def test_no_layer_card_is_the_own_state_itself():
    own = state(card('user', '- Aime le vélo.'))
    assert merge(own, [(PUBLIC, CardState())]).state is own

def test_the_lines_of_the_layers_come_first_and_the_own_lines_prevail():
    own    = state(card('agent', '- Aime le thé.', '- aime l\'automne !', overrides = {}))
    public = state(shared('agent', '- Aime l\'automne.', '- Porte une robe.', description = 'Totoro'))
    view   = merge(own, [(PUBLIC, public)]).views['agent']
    # the line of the layer masked by the line of the conversation of the same normalized form
    assert view.card.lines == ['- Porte une robe.', '- Aime le thé.', '- aime l\'automne !']
    assert view.shared == {'- Porte une robe.' : ('public:S2', 1)}
    assert view.masked == {'- aime l\'automne !' : [('public:S1', 1)]}
    assert view.card.version == 2 and view.card.description == 'Totoro'

def test_a_hidden_line_stays_hidden_whatever_its_version():
    own    = state(card('agent', '- Préfère le thé.', overrides = {'public:S1' : [HIDE, 1]}))
    public = state(card('agent', '- Préfère le café (depuis peu).', ids = {'- Préfère le café (depuis peu).' : ['S1', 3]}))
    assert merge(own, [(PUBLIC, public)]).state.cards['agent'].lines == ['- Préfère le thé.']

def test_an_announced_line_is_out_of_the_view_unless_shown():
    protected = state(shared('agent', '- Un avis politique.', '- Une peur.'))
    merged    = merge(CardState(), [(PROTECTED, protected)])
    assert 'agent' not in merged.state.cards and merged.announced.cards['agent'].lines == ['- Un avis politique.', '- Une peur.']

    own    = state(card('agent', overrides = {'protected:S2' : [SHOW, 1]}))
    merged = merge(own, [(PROTECTED, protected)])
    assert merged.state.cards['agent'].lines == ['- Une peur.'] and merged.announced.cards['agent'].lines == ['- Un avis politique.']

def test_the_metadata_of_the_conversation_prevail():
    own    = state(card('totoro-gouts', '- Aime le jazz.', description = 'Mes goûts', aliases = ['goûts']))
    public = state(shared('totoro-gouts', '- Aime l\'automne.', description = 'Ses goûts', parent = 'agent', aliases = ['gouts'],
                          themes = {'totoro-gouts-musique' : 'La musique'}))
    merged = merge(own, [(PUBLIC, public)]).state.cards['totoro-gouts']
    assert (merged.description, merged.parent, merged.aliases) == ('Mes goûts', 'agent', ['goûts', 'gouts'])
    assert merged.themes == {'totoro-gouts-musique' : 'La musique'}

def _split(own, public, after_lines, ** changes):
    view   = merge(own, [(PUBLIC, public)]).views['agent']
    after  = view.card.next(t = 2., source = SOURCE, content = '\n'.join(after_lines), ** changes)
    live   = {'public:{}'.format(line_id) for line_id, _ in public.cards['agent'].ids.values()}
    return split(view, after, own.cards.get('agent', None), live = live, t = 2., source = SOURCE)

def test_the_split_keeps_the_layer_lines_in_the_layer():
    public = state(shared('agent', '- Aime l\'automne.', '- Porte une robe.'))
    own    = _split(CardState(), public, ['- Aime l\'automne.', '- Porte une robe.', '- Aime le thé.'])
    assert own.lines == ['- Aime le thé.'] and not own.overrides and own.version == 1

def test_a_removed_or_changed_layer_line_gets_a_hide():
    public = state(shared('agent', '- Aime l\'automne.', '- Porte une robe.'))
    own    = _split(CardState(), public, ['- Aime l\'hiver.', '- Porte une robe.'])
    assert own.lines == ['- Aime l\'hiver.'] and own.overrides == {'public:S1' : [HIDE, 1]}

def test_removing_a_masking_line_hides_the_masked_line():
    """ A line of the conversation and its copy in a layer : removing it removes both """
    public = state(shared('agent', '- Aime l\'automne.'))
    own    = state(card('agent', '- Aime l\'automne !'))
    after  = _split(own, public, [])
    assert after.lines == [] and after.overrides == {'public:S1' : [HIDE, 1]}

def test_an_unchanged_part_is_the_own_card_and_no_part_is_none():
    public = state(shared('agent', '- Aime l\'automne.'))
    own    = state(card('agent', '- Aime le thé.'))
    assert _split(own, public, ['- Aime l\'automne.', '- Aime le thé.']) is own.cards['agent']
    assert _split(CardState(), public, ['- Aime l\'automne.']) is None

def test_an_override_of_a_retired_id_is_forgotten():
    public = state(shared('agent', '- Aime l\'automne.', ids = ['S7']))
    own    = state(card('agent', '- Aime le thé.', overrides = {'public:S1' : [HIDE, 1]}))
    assert _split(own, public, ['- Aime l\'automne.', '- Aime le thé.', '- Lit.']).overrides == {}

def test_merge_of_split_is_the_working_card():
    """ Random edits of a merged card : the merge of its split is the working card, up to the order of the lines """
    rng   = random.Random(0)
    pool  = ['- Ligne {}.'.format(i) for i in range(12)]
    for _ in range(200):
        layer_lines = rng.sample(pool, rng.randint(0, 5))
        own_lines   = rng.sample([line for line in pool if line not in layer_lines], rng.randint(0, 4))
        public = state(shared('agent', * layer_lines)) if layer_lines else CardState()
        own    = state(card('agent', * own_lines)) if own_lines else CardState()
        held   = [(PUBLIC, public.cards['agent'])] if layer_lines else []
        view   = merge_card('agent', own.cards.get('agent', None), held, {})
        current = view.card or Card('agent')
        after_lines = [line for line in current.lines if rng.random() < .7] + rng.sample(pool, rng.randint(0, 2))
        after_lines = list(dict.fromkeys(after_lines))
        after  = current.next(t = 2., source = SOURCE, content = '\n'.join(after_lines))
        live   = {'public:S{}'.format(i + 1) for i in range(len(layer_lines))}
        part   = split(view, after, own.cards.get('agent', None), live = live, t = 2., source = SOURCE)
        own_after = state(part) if part is not None else CardState()
        merged = merge_card('agent', own_after.cards.get('agent', None), held, {
            key : tuple(value) for key, value in (part.overrides if part is not None else {}).items()
        }).card
        assert sorted(merged.lines if merged is not None else []) == sorted(after_lines)
