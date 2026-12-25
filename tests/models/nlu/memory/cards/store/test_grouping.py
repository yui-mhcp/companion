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

""" The grouping of the themes of a card into sub-cards (`cards/grouping.py`) : the routing to a card of the
family, the cap of every card (its largest eligible children move, from `min_lines` lines, down to its target), the
pointer line left in the card, the description of a new sub-card (waiting in the card, else a template), the accents of
their topic, the pointers of a card to all its children """

from models.nlu.memory.cards import AGENT, Grouping, group_card
from models.nlu.memory.cards.store.grouping import names_card, names_line, point_children, pointer_lines, prune_themes

from .._helpers import PROMPTS, card, state

SOURCE = {'unit' : 'u1', 'messages' : []}

def _grouping(cap = None, ** kwargs):
    """ One token per line ; `cap` : the cap of every card """
    return Grouping(count = lambda text: len(text.split('\n')), cap = lambda card: cap, ** kwargs)

def _group(current, name, grouping):
    return group_card(current, name, grouping, prompts = PROMPTS, t = 5., source = SOURCE)

def _pointer(topic, target, owner):
    return '{} #{}'.format(PROMPTS.message('group_pointer', topic = topic, name = target), owner)

def test_the_lines_of_a_card_of_the_family_are_routed_to_it():
    current = state(
        card('user', '- Prénom : anna. #user', '- Aime Satie. #user-musique', description = 'anna'),
        card('user-musique', '- Aime Max Richter. #user-musique', parent = 'user', description = 'anna : musique')
    )
    (target, n_lines, changed), = _group(current, 'user', _grouping())
    assert (target, n_lines, [c.name for c in changed]) == ('user-musique', 1, ['user', 'user-musique'])
    assert current.cards['user'].lines == ['- Prénom : anna. #user', _pointer('Musique', 'user-musique', 'user')]
    assert current.cards['user-musique'].lines == ['- Aime Max Richter. #user-musique', '- Aime Satie. #user-musique']
    assert current.cards['user-musique'].version == 2 and current.cards['user'].version == 2

def test_the_cap_moves_the_largest_eligible_themes():
    lines = ['- Prénom : anna. #user'] + ['- Sport {}. #user-sport'.format(i) for i in range(3)] + \
            ['- Musique {}. #user-musique'.format(i) for i in range(4)] + ['- Lecture {}. #user-lecture'.format(i) for i in range(2)]
    current = state(card('user', * lines, description = 'anna'))

    groups = _group(current, 'user', _grouping(cap = 5, user_name = 'anna'))
    # musique (4 lines) first, then sport : the card fits (1 + 2 lines of lecture, under `min_lines` ; a pinned card is
    # measured without its pointers)
    assert [(target, n) for target, n, _ in groups] == [('user-musique', 4), ('user-sport', 3)]
    assert current.cards['user'].lines == [
        '- Prénom : anna. #user', _pointer('Sport', 'user-sport', 'user'), _pointer('Musique', 'user-musique', 'user'),
        '- Lecture 0. #user-lecture', '- Lecture 1. #user-lecture'
    ]
    musique = current.cards['user-musique']
    assert (musique.parent, musique.kind, musique.version) == ('user', 'topic', 1)
    assert musique.description == PROMPTS.message('group_description', owner = 'anna', topic = 'musique')
    assert len(musique.lines) == 4

def test_a_theme_waiting_for_a_deeper_card_is_relayed_to_its_nearest_descendant():
    """ `#nausicaa-musique-piano` written in `nausicaa` while `nausicaa-musique` exists : its lines wait in `nausicaa-musique` (the parent of
    the card to come), never a card made a child of `nausicaa`, its waiting description moved with them """
    piano   = ['- Piano {}. #nausicaa-musique-piano'.format(i) for i in range(4)]
    current = state(
        card('nausicaa', '- Prénom. #nausicaa', * piano, '- Musique : fiche nausicaa-musique. #nausicaa', description = 'nausicaa'),
        card('nausicaa-musique', '- Aime Satie. #nausicaa-musique', parent = 'nausicaa', description = 'nausicaa : musique')
    )
    current.cards['nausicaa'] = current.cards['nausicaa'].copy(themes = {'nausicaa-musique-piano' : 'Le piano de Nausicaä'})

    (target, n_lines, changed), = _group(current, 'nausicaa', _grouping(cap = 2))
    assert (target, n_lines, [c.name for c in changed]) == ('nausicaa-musique', 4, ['nausicaa', 'nausicaa-musique'])
    assert 'nausicaa-musique-piano' not in current.cards
    assert current.cards['nausicaa'].lines == ['- Prénom. #nausicaa', '- Musique : fiche nausicaa-musique. #nausicaa'] and not current.cards['nausicaa'].themes
    assert current.cards['nausicaa-musique'].lines == ['- Aime Satie. #nausicaa-musique'] + piano
    assert current.cards['nausicaa-musique'].themes == {'nausicaa-musique-piano' : 'Le piano de Nausicaä'}

def test_a_theme_of_the_namespace_out_of_the_card_waits():
    """ A name of the namespace of the root that is not under the card (`#nausicaa-sport` in `nausicaa-musique`) stays """
    lines   = ['- Aime Satie. #nausicaa-musique'] + ['- Sport {}. #nausicaa-sport'.format(i) for i in range(3)]
    current = state(card('nausicaa', '- Prénom. #nausicaa'), card('nausicaa-musique', * lines, parent = 'nausicaa'))
    assert _group(current, 'nausicaa-musique', _grouping(cap = 1)) == [] and current.cards['nausicaa-musique'].lines == lines

def test_a_card_within_its_cap_or_without_cap_keeps_its_themes():
    lines   = ['- Musique {}. #user-musique'.format(i) for i in range(4)]
    current = state(card('user', * lines))
    assert _group(current, 'user', _grouping(cap = 10)) == [] and _group(current, 'user', _grouping()) == []
    assert current.cards['user'].lines == lines and _group(current, 'absent', _grouping(cap = 1)) == []

def test_a_card_over_its_cap_goes_down_to_its_target():
    """ An ordinary card is grouped down to `group_ratio` x its cap, a pinned one down to its cap """
    lines = ['- Prénom. #nausicaa'] + ['- Sport {}. #nausicaa-sport'.format(i) for i in range(3)] + \
            ['- Musique {}. #nausicaa-musique'.format(i) for i in range(4)] + ['- Lecture {}. #nausicaa-lecture'.format(i) for i in range(3)]
    current = state(card('nausicaa', * lines))
    # 11 lines > 10 : musique (11 -> 8 lines), then sport (a tie with lecture, by name : 8 -> 6 <= 7.5)
    groups = _group(current, 'nausicaa', _grouping(cap = 10))
    assert [target for target, _, _ in groups] == ['nausicaa-musique', 'nausicaa-sport']
    assert len(current.cards['nausicaa'].lines) == 6
    # without the hysteresis : a single group
    current = state(card('nausicaa', * lines))
    assert [target for target, _, _ in _group(current, 'nausicaa', _grouping(cap = 10, group_ratio = 1.))] == ['nausicaa-musique']
    # a pinned card : down to its cap only
    current = state(card('user', * [line.replace('#nausicaa', '#user') for line in lines]))
    assert [target for target, _, _ in _group(current, 'user', _grouping(cap = 10))] == ['user-musique']

def test_a_pinned_card_is_measured_without_its_pointers():
    """ Its pointers are never rendered : out of its cap, like the reader ; an ordinary card counts them """
    pointers = [_pointer('Travail {}'.format(i), 'user-travail{}'.format(i), 'user') for i in range(6)]
    children = [card('user-travail{}'.format(i), '- x.', parent = 'user') for i in range(6)]
    lines    = ['- Prénom. #user'] + ['- Musique {}. #user-musique'.format(i) for i in range(3)] + pointers
    current  = state(card('user', * lines), * children)
    grouping = _grouping(cap = 5)
    # 10 lines, 4 of them measured : within its cap, nothing moves
    assert grouping.size(current.cards['user'], current) == 4 and not grouping.over_cap(current.cards['user'], current)
    assert _group(current, 'user', grouping) == [] and current.cards['user'].lines == lines
    # the same lines in an ordinary card : over its cap
    nausicaa = state(card('nausicaa', * [line.replace('user', 'nausicaa') for line in lines]), * [
        card(c.name.replace('user', 'nausicaa'), '- x.', parent = 'nausicaa') for c in children
    ])
    assert grouping.size(nausicaa.cards['nausicaa'], nausicaa) == 10 and [target for target, _, _ in _group(nausicaa, 'nausicaa', grouping)] == ['nausicaa-musique']

def test_a_sub_card_groups_its_own_children():
    current = state(
        card('user', '- Prénom : anna. #user'),
        card('user-piano', '- Joue du piano. #user-piano', * ['- Concert {}. #user-piano-concerts'.format(i) for i in range(3)], parent = 'user')
    )
    (target, n_lines, _), = _group(current, 'user-piano', _grouping(cap = 3))
    assert (target, n_lines) == ('user-piano-concerts', 3) and current.cards[target].parent == 'user-piano'
    assert current.cards['user-piano'].lines == ['- Joue du piano. #user-piano', _pointer('Concerts', target, 'user-piano')]
    assert current.cards[target].lines == ['- Concert {}. #user-piano-concerts'.format(i) for i in range(3)]
    # the depth grows : a grandchild groups its own children too, its topic relative to its parent
    current.cards[target] = current.cards[target].copy(content = '\n'.join(
        current.cards[target].lines + ['- Lieu {}. #user-piano-concerts-lieux'.format(i) for i in range(3)]
    ))
    (child, _, _), = _group(current, target, _grouping(cap = 4))
    assert child == 'user-piano-concerts-lieux' and current.cards[child].parent == target
    assert current.cards[target].lines[-1] == _pointer('Lieux', child, target)
    assert current.root_of(child) == 'user' and current.depth(child) == 3
    # grouped again : nothing moves (idempotent)
    assert _group(current, target, _grouping(cap = 4)) == [] and _group(current, 'user-piano', _grouping(cap = 3)) == []

def test_a_name_of_the_namespace_of_the_root_waits_in_a_sub_card():
    """ `#user-concerts` written in `user-piano` is not a child of it : it waits until `user-concerts` exists """
    lines   = ['- Concert {}. #user-concerts'.format(i) for i in range(3)]
    current = state(card('user'), card('user-piano', '- Joue du piano. #user-piano', * lines, parent = 'user'))
    assert _group(current, 'user-piano', _grouping(cap = 1)) == [] and 'user-concerts' not in current.cards

def test_the_lines_of_another_card_of_the_tree_are_routed_to_it():
    current = state(
        card('user', '- Prénom : anna. #user'),
        card('user-musique', '- Aime Satie. #user-musique', parent = 'user'),
        card('user-piano', '- Joue du piano. #user-piano', '- Aime Max Richter. #user-musique', '- Habite à Lyon. #user', parent = 'user')
    )
    groups = _group(current, 'user-piano', _grouping(cap = 100))
    assert [(target, n) for target, n, _ in groups] == [('user-musique', 1), ('user', 1)]
    # a pointer towards a cousin, never towards an ancestor
    assert current.cards['user-piano'].lines == ['- Joue du piano. #user-piano', _pointer('Musique', 'user-musique', 'user-piano')]
    assert current.cards['user'].lines == ['- Prénom : anna. #user', '- Habite à Lyon. #user']

def test_the_description_of_a_theme_waits_in_the_card():
    lines   = ['- Prénom. #nausicaa'] + ['- Poste {}. #nausicaa-travail'.format(i) for i in range(3)] + ['- Ville. #nausicaa-logement']
    current = state(card('nausicaa', * lines, themes = {'nausicaa-travail' : 'Le travail de Nausicaä', 'nausicaa-logement' : 'Où vit Nausicaä', 'nausicaa-x' : 'x'}))
    _group(current, 'nausicaa', _grouping(cap = 4))
    assert current.cards['nausicaa-travail'].description == 'Le travail de Nausicaä'
    # taken from the card, the themes without line forgotten
    assert current.cards['nausicaa'].themes == {'nausicaa-logement' : 'Où vit Nausicaä'}
    assert prune_themes({'nausicaa-a' : 'a', 'nausicaa-b' : 'b'}, ['- x. #nausicaa-a']) == {'nausicaa-a' : 'a'}

def test_an_existing_pointer_is_not_written_twice():
    pointer = _pointer('Musique', 'user-musique', 'user')
    current = state(
        card('user', pointer, '- Aime Satie. #user-musique'),
        card('user-musique', '- Aime Max Richter. #user-musique', parent = 'user')
    )
    _group(current, 'user', _grouping())
    assert current.cards['user'].lines == [pointer]

def test_the_identity_card_groups_under_its_displayed_name():
    """ The identity card is `agent` in the store, `totoro` for the model : its themes are `#totoro-…` """
    lines   = ['- Aime le thé. #totoro'] + ['- Porte du noir {}. #totoro-tenues'.format(i) for i in range(3)]
    current = state(card(AGENT, * lines))
    (target, _, _), = _group(current, AGENT, _grouping(cap = 2))
    assert target == 'totoro-tenues' and current.cards['totoro-tenues'].parent == AGENT
    assert current.cards[AGENT].lines == ['- Aime le thé. #totoro', _pointer('Tenues', 'totoro-tenues', 'totoro')]
    assert current.cards['totoro-tenues'].description == PROMPTS.message('group_description', owner = 'Totoro', topic = 'tenues')

def test_an_ordinary_root_owns_its_sub_cards():
    current = state(card('nausicaa', '- Soeur. #nausicaa', * ['- Poste {}. #nausicaa-travail'.format(i) for i in range(3)]))
    _group(current, 'nausicaa', _grouping(cap = 2))
    assert current.cards['nausicaa-travail'].description == PROMPTS.message('group_description', owner = 'nausicaa', topic = 'travail')

def test_the_topic_keeps_the_accents_of_the_lines():
    lines   = ['- Elle a une personnalité calme. #user-personnalite', '- Sa personnalité est discrète. #user-personnalite',
               '- Personnalite (sic). #user-personnalite']
    current = state(card('user', '- Prénom : anna. #user', * lines))
    (target, _, _), = _group(current, 'user', _grouping(cap = 1, user_name = 'anna'))
    # the card keeps its slug name : the accents are only those of its texts
    assert target == 'user-personnalite' and 'user-personnalité' not in current.cards
    assert current.cards['user'].lines[-1] == _pointer('Personnalité', 'user-personnalite', 'user')
    assert current.cards[target].description == PROMPTS.message('group_description', owner = 'anna', topic = 'personnalité')

def test_a_topic_without_its_words_in_the_lines_keeps_the_name():
    current = state(card('user', * ['- Ligne {}. #user-projet-velo'.format(i) for i in range(3)]))
    _group(current, 'user', _grouping(cap = 1))
    assert current.cards['user'].lines == [_pointer('Projet velo', 'user-projet-velo', 'user')]

def test_an_old_pointer_without_accents_is_not_doubled():
    """ A pointer written before the accents (« Personnalite ») still names its card : the lines routed to it leave no
        second pointer """
    old     = _pointer('Personnalite', 'user-personnalite', 'user')
    current = state(
        card('user', old, '- Sa personnalité est discrète. #user-personnalite'),
        card('user-personnalite', '- Calme. #user-personnalite', parent = 'user')
    )
    _group(current, 'user', _grouping())
    assert current.cards['user'].lines == [old] and len(current.cards['user-personnalite'].lines) == 2

def test_a_pointer_rewritten_by_the_writer_is_not_doubled():
    rewritten = '- Ses goûts musicaux sont détaillés dans user-musique. #user'
    current = state(
        card('user', rewritten, '- Aime Satie. #user-musique'),
        card('user-musique', '- Aime Max Richter. #user-musique', parent = 'user')
    )
    _group(current, 'user', _grouping())
    assert current.cards['user'].lines == [rewritten]
    assert point_children(current, 'user', prompts = PROMPTS, t = 6., source = SOURCE) is None

def test_a_card_names_another_by_a_whole_word_never_by_a_theme():
    root = card('doc-x', '- Voir doc-x-methode-detail. #doc-x', '- Une ligne. #doc-x-resultats')
    assert names_card(root, 'doc-x-methode-detail', PROMPTS)
    assert not names_card(root, 'doc-x-methode', PROMPTS)      # a longer name
    assert not names_card(root, 'doc-x-resultats', PROMPTS)    # a theme only
    assert names_card(card(AGENT, '- Tenues : fiche totoro-tenues. #totoro'), 'totoro-tenues', PROMPTS)
    assert names_line('- Voir doc-x-methode-detail. #doc-x', 'doc-x-methode-detail') and not names_line('- x. #doc-x', 'doc-x')

def test_a_card_points_to_its_children_it_does_not_name():
    current = state(
        card('user', '- Prénom : anna. #user', _pointer('Musique', 'user-musique', 'user')),
        card('user-musique', '- Aime Satie. #user-musique', parent = 'user'),
        card('user-cinema', '- Ses films préférés : Amélie. #user-cinema', parent = 'user', description = 'Le cinéma de anna'),
        card('user-musique-piano', '- Joue du piano. #user-musique-piano', parent = 'user-musique')
    )
    root, targets = point_children(current, 'user', prompts = PROMPTS, t = 6., source = SOURCE)
    assert targets == ['user-cinema'] and root.version == 2 and current.cards['user'] is root
    assert root.lines[-1] == _pointer('Cinéma', 'user-cinema', 'user')
    # a grandchild is pointed by its own parent, its topic relative to it
    musique, targets = point_children(current, 'user-musique', prompts = PROMPTS, t = 6., source = SOURCE)
    assert targets == ['user-musique-piano'] and musique.lines[-1] == _pointer('Piano', 'user-musique-piano', 'user-musique')
    # it names them all now, and a card without child or an absent card points to nothing
    assert point_children(current, 'user', prompts = PROMPTS, t = 7., source = SOURCE) is None
    assert point_children(current, 'user-cinema', prompts = PROMPTS, t = 7., source = SOURCE) is None
    assert point_children(current, 'absent', prompts = PROMPTS, t = 7., source = SOURCE) is None

def test_only_the_movable_lines_are_routed_and_counted():
    """ `Grouping.movable` (a composite store moves the lines it owns) : an unmovable line stays in its card, is never
    routed, and never counts in the lines of a theme """
    fixed   = {'- Aime Satie. #user-musique', '- Sport 0. #user-sport'}
    current = state(
        card('user', '- Prénom : anna. #user', '- Aime Satie. #user-musique', '- Aime Bach. #user-musique',
             '- Sport 0. #user-sport', '- Sport 1. #user-sport', '- Sport 2. #user-sport', description = 'anna'),
        card('user-musique', '- Aime Max Richter. #user-musique', parent = 'user', description = 'anna : musique')
    )
    grouping = _grouping(cap = 3, user_name = 'anna', min_lines = 3, movable = lambda name, line: line not in fixed)
    groups   = _group(current, 'user', grouping)
    # musique : the movable line routed ; sport : 2 movable lines only, under `min_lines`
    assert [(target, n) for target, n, _ in groups] == [('user-musique', 1)]
    assert '- Aime Satie. #user-musique' in current.cards['user'].lines
    assert current.cards['user-musique'].lines == ['- Aime Max Richter. #user-musique', '- Aime Bach. #user-musique']
    assert sum(line.endswith('#user-sport') for line in current.cards['user'].lines) == 3

def test_the_pointers_of_a_card_name_the_other_cards_of_its_tree():
    """ A pointer names a child, a deeper card (lines routed to a grandchild) or a cousin, never an ancestor (its name is
        a word of the lines : `nous`) nor a card of another tree """
    current = state(
        card('nous', '- Jeux : fiche nous-jeux. #nous', '- Quiz : fiche nous-jeux-quiz. #nous', '- Ce que nous aimons. #nous',
             '- Voir haku. #nous'),
        card('nous-jeux', '- Le jeu des photos. #nous-jeux', '- Quiz : fiche nous-jeux-quiz. #nous-jeux', '- Photos : fiche nous-photos. #nous-jeux',
             '- Entre nous. #nous-jeux', parent = 'nous'),
        card('nous-jeux-quiz', '- Le quiz du jeudi. #nous-jeux-quiz', parent = 'nous-jeux'),
        card('nous-photos', '- Les Fagnes. #nous-photos', parent = 'nous'),
        card('haku', '- Aime le jazz. #haku')
    )
    assert pointer_lines(current.cards['nous'], current, PROMPTS) == [0, 1]
    assert pointer_lines(current.cards['nous-jeux'], current, PROMPTS) == [1, 2]
    assert pointer_lines(current.cards['nous-jeux-quiz'], current, PROMPTS) == []
    assert pointer_lines(current.cards['haku'], current, PROMPTS) == []

def test_a_pointer_never_moves_whatever_its_theme():
    """ A pointer themed out of its card (rethemed before it was known as one) stays : neither routed, grouped nor relayed """
    pointer = '- Quiz : fiche nous-jeux-quiz. #nous-refs'
    lines   = ['- Moment {}. #nous-refs'.format(i) for i in range(3)] + [pointer, '- Photo. #nous-jeux-quiz-photos']
    current = state(
        card('nous', * lines),
        card('nous-jeux', '- Le jeu. #nous-jeux', '- Quiz : fiche nous-jeux-quiz. #nous-jeux', parent = 'nous'),
        card('nous-jeux-quiz', '- Le quiz. #nous-jeux-quiz', parent = 'nous-jeux')
    )
    groups = _group(current, 'nous', _grouping(cap = 3))
    assert [target for target, _, _ in groups] == ['nous-jeux-quiz', 'nous-refs']
    assert pointer in current.cards['nous'].lines and pointer not in current.cards['nous-refs'].lines
    assert len(current.cards['nous-refs'].lines) == 3
