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

""" `CardStore` : journal of versions (projection, history, replay), seeds, commit (idempotence, version
control of a `write`, `edit` on the current state, agenda ids, the grouping of the themes), index of the
lines (claims, prune, scores, search, nearest, link) """

import numpy as np
import pytest

from models.nlu.memory.cards import Card, CardStore, Grouping, Operation
from models.nlu.memory.cards.store.index import card_lines

from .._helpers import PROMPTS

def _op(op, target, rank, ** data):
    return Operation(op = op, target = target, data = data, rank = rank, messages = ['m1'], evidence = ['T1'])

def _write(name, content, rank = 0, ** kwargs):
    return _op('write', name, rank, name = name, description = kwargs.get('description', name), content = content,
               kind = kwargs.get('kind', 'topic'), aliases = kwargs.get('aliases', []), parent = kwargs.get('parent', None))

def _edit(name, old, new, rank = 0):
    return _op('edit', name, rank, name = name, old = old, new = new, description = None)

def _commit(store, operations, unit, t, ** kwargs):
    """ `(rejected, grouped)` of the commit of `operations` on the current state """
    return store.commit(operations, unit = unit, t = t, base = kwargs.pop('base', store.state), prompts = PROMPTS, ** kwargs)

def _rejected(store, operations, unit, t, ** kwargs):
    rejected, _ = _commit(store, operations, unit, t, ** kwargs)
    return [op.error for op in rejected]

@pytest.fixture
def store():
    store = CardStore(None)
    store.seed([{'name' : 'user', 'kind' : 'user', 'description' : 'anna', 'content' : '- Habite à Paris.'}], t = 10.)
    return store

##############################
#      Journal / commit      #
##############################

def test_seed_is_idempotent(store):
    assert store.seed([{'name' : 'user', 'content' : 'autre'}], t = 20.) == 0
    assert store.get('user').content == '- Habite à Paris.' and store.get('user').created == 10.

def test_commit_applies_and_journals(store):
    base = store.state
    assert _commit(store, [_write('nausicaa', '- Soeur.'), _edit('user', '- Habite à Paris.', '- Habite à Lyon.', rank = 1)], 'u1', 100.) == ([], [])
    assert store.get('nausicaa').version == 1 and store.get('user').version == 2 and store.get('user').updated == 100.
    assert [record['id'] for record in store.journal][-2 :] == ['u1#0', 'u1#1']
    assert store.is_consolidated('u1') and store.state is not base      # replaced as a whole
    assert [card.content for card in store.history('user')] == ['- Habite à Paris.', '- Habite à Lyon.']
    assert store.get('user').sources[-1] == {'unit' : 'u1', 'messages' : ['m1']}

    # committing the unit again writes nothing
    assert _commit(store, [_write('nausicaa', '- Autre.')], 'u1', 200.) == ([], [])
    assert store.get('nausicaa').content == '- Soeur.'

def test_the_journal_is_the_truth(tmp_path):
    persisted = CardStore(str(tmp_path / 'cards'))
    persisted.seed([{'name' : 'user', 'content' : '- A.'}], t = 1.)
    _commit(persisted, [_edit('user', '- A.', '- B.')], 'u', 2.)
    persisted.save()

    reloaded = CardStore(str(tmp_path / 'cards'))
    assert reloaded.get('user') == persisted.get('user') and reloaded.is_consolidated('u')

def test_a_stale_write_is_rejected_and_an_edit_applies_on_the_current_state(store):
    base = store.state
    _commit(store, [_edit('user', '- Habite à Paris.', '- Habite à Paris.\n- Aime le thé.')], 'other', 50.)

    rejected, _ = _commit(store, [_write('user', '- Remplacée.'), _edit('user', '- Aime le thé.', '- Aime le café.', rank = 1)], 'u2', 60., base = base)
    assert [op.error for op in rejected] == ['stale_write'] and rejected[0].rank is None
    assert store.get('user').content == '- Habite à Paris.\n- Aime le café.'

def test_the_version_control_uses_the_shown_versions(store):
    """ A commit again after a crash : the current state is no base, the versions shown to the writer are """
    _commit(store, [_edit('user', '- Habite à Paris.', '- Habite à Lyon.')], 'other', 50.)
    assert _rejected(store, [_write('user', '- Remplacée.')], 'u2', 60., shown = {'user' : 1}) == ['stale_write']
    assert _rejected(store, [_write('user', '- Remplacée.')], 'u3', 70., shown = {'user' : 2}) == []
    assert store.get('user').content == '- Remplacée.'

def test_a_rejected_operation_is_not_journaled(store):
    rejected, _ = _commit(store, [_edit('user', '- Absent.', '- x.'), _write('nausicaa', '- Soeur.', rank = 1)], 'u1', 5.)
    assert [op.error for op in rejected] == ['no_match']
    assert [record['id'] for record in store.records()] == ['seed:user', 'u1#1']

##############################
#          Agenda            #
##############################

def test_agenda_ids_are_remapped_at_the_commit(store):
    base = store.state
    store.seed(agenda = [{'id' : 'A1', 'when' : '2027-01-01', 'text' : 'Autre conversation'}], t = 5.)
    plan = _op('plan', 'A1', 0, when = '2027-02-01', text = 'Dentiste', until = None)
    move = _op('reschedule', 'A1', 1, entry = 'A1', when = '2027-02-03', until = None)
    _commit(store, [plan, move], 'u3', 70., base = base)
    agenda = {entry.id : entry for entry in store.agenda()}
    assert agenda['A1'].when == '2027-01-01' and agenda['A2'].text == 'Dentiste' and agenda['A2'].when == '2027-02-03'

def test_seeded_agenda_ids_default_to_their_rank():
    store = CardStore(None)
    store.seed(agenda = [
        {'when' : '2027-01-01', 'text' : 'Un'}, {'when' : '2027-01-02', 'text' : 'Deux'}, {'id' : 'B7', 'when' : '2027-01-03', 'text' : 'Trois'}
    ], t = 5.)
    assert [(entry.id, entry.text) for entry in store.agenda()] == [('A1', 'Un'), ('A2', 'Deux'), ('B7', 'Trois')]
    assert [record['id'] for record in store.records()] == ['seed:agenda:A1', 'seed:agenda:A2', 'seed:agenda:B7']
    assert store.seed(agenda = [{'when' : '2027-01-01', 'text' : 'Un'}], t = 6.) == 0           # idempotent

def test_a_plan_never_reuses_a_seeded_entry_id():
    store = CardStore(None)
    store.seed(agenda = [{'id' : 'A1', 'when' : '2027-01-01', 'text' : 'Un'}, {'id' : 'A3', 'when' : '2027-01-03', 'text' : 'Trois'}], t = 1.)
    _commit(store, [_op('plan', None, 0, when = '2027-02-01', text = 'Nouveau', until = None)], 'u', 2.)
    assert sorted(entry.text for entry in store.agenda()) == ['Nouveau', 'Trois', 'Un']

def test_seed_with_a_duplicate_entry_id():
    store  = CardStore(None)
    seeded = store.seed(agenda = [{'id' : 'A2', 'when' : '2027-01-01', 'text' : 'Un'}, {'when' : '2027-01-03', 'text' : 'Deux'}], t = 1.)
    # the entry without id gets the first free one ; an explicit id given twice is refused
    assert seeded == 2 and [entry.id for entry in store.agenda()] == ['A2', 'A3']
    with pytest.raises(ValueError):
        CardStore(None).seed(agenda = [{'id' : 'A1', 'when' : '2027-01-01', 'text' : 'Un'}, {'id' : 'A1', 'when' : '2027-01-02', 'text' : 'Deux'}])

##############################
#          Grouping          #
##############################

MUSIC = ['- Aime Satie. #user-musique', '- Aime Max Richter. #user-musique', '- Joue du piano. #user-musique']

def _grouping(cap):
    return Grouping(count = lambda text: len(text.split('\n')), cap = lambda card: None if card.parent else cap, user_name = 'anna')

def test_the_commit_groups_the_themes_of_the_changed_cards(store):
    rejected, grouped = _commit(store, [_edit('user', None, '\n'.join(MUSIC))], 'u1', 5., grouping = _grouping(cap = 2))
    assert rejected == [] and grouped == [{'card' : 'user', 'target' : 'user-musique', 'lines' : 3}]
    assert store.get('user-musique').parent == 'user' and len(store.get('user').lines) == 2
    # one `group` record per changed card, ranked after the operations of the unit
    assert [(record['id'], record['op'], record['card']) for record in store.records(1)] == [
        ('u1#0', 'edit', 'user'), ('u1#1', 'group', 'user'), ('u1#1.1', 'group', 'user-musique')
    ]

def test_the_groups_are_replayed_from_the_journal(tmp_path):
    persisted = CardStore(str(tmp_path / 'cards'))
    persisted.seed([{'name' : 'user', 'kind' : 'user', 'description' : 'anna', 'content' : '- Prénom : anna. #user'}], t = 1.)
    _commit(persisted, [_edit('user', None, '\n'.join(MUSIC))], 'u1', 5., grouping = _grouping(cap = 2))
    persisted.save()
    assert CardStore(str(tmp_path / 'cards')).state.cards == persisted.state.cards

def test_the_commit_points_a_root_to_a_sub_card_written_by_the_writer(store):
    """ A sub-card created by a `write` (not by a group) : its root gets its pointer, once """
    rejected, grouped = _commit(
        store, [_write('user-cinema', '- Va au cinéma chaque semaine. #user-cinema', parent = 'user')], 'u1', 5.,
        grouping = _grouping(cap = 10)
    )
    assert rejected == [] and grouped == [{'card' : 'user', 'target' : 'user-cinema', 'pointer' : True}]
    pointer = '{} #user'.format(PROMPTS.message('group_pointer', topic = 'Cinéma', name = 'user-cinema'))
    assert store.get('user').lines[-1] == pointer
    assert [(record['id'], record['op'], record['card']) for record in store.records(1)] == [
        ('u1#0', 'write', 'user-cinema'), ('u1#1', 'group', 'user')
    ]

    # the writer rewrites the pointer : still named, never added again
    rewritten = '- Les films de anna sont dans user-cinema. #user'
    _commit(store, [_edit('user', pointer, rewritten)], 'u2', 6., grouping = _grouping(cap = 10))
    _commit(store, [_edit('user-cinema', None, '- Aime Tati. #user-cinema')], 'u3', 7., grouping = _grouping(cap = 10))
    assert store.get('user').lines.count(rewritten) == 1 and pointer not in store.get('user').lines

def test_the_commit_points_the_parent_of_a_grandchild(store):
    """ A card written under a sub-card : its direct parent gets its pointer, never the root """
    _commit(store, [_write('user-cinema', '- Va au cinéma. #user-cinema', parent = 'user')], 'u1', 5., grouping = _grouping(cap = 10))
    rejected, grouped = _commit(
        store, [_write('user-cinema-tati', '- Aime Tati. #user-cinema-tati', parent = 'user-cinema')], 'u2', 6., grouping = _grouping(cap = 10)
    )
    assert rejected == [] and grouped == [{'card' : 'user-cinema', 'target' : 'user-cinema-tati', 'pointer' : True}]
    assert 'user-cinema-tati' not in store.get('user').content

def test_the_descriptions_of_the_themes_without_line_are_forgotten(store):
    _commit(store, [_write('nausicaa', '- Soeur. #nausicaa-travail', description = 'Nausicaä')], 'u1', 5.)
    state = store.state.copy()
    state.cards['nausicaa'] = state.cards['nausicaa'].copy(themes = {'nausicaa-travail' : 'Son travail'})
    store._state = state
    _commit(store, [_edit('nausicaa', '- Soeur. #nausicaa-travail', '- Soeur. #nausicaa')], 'u2', 6., grouping = _grouping(cap = 10))
    assert store.get('nausicaa').themes == {} and store.records()[-1]['op'] == 'group'

def test_a_card_receiving_lines_is_grouped_in_the_same_commit(store):
    """ The lines relayed to an existing card push it over its cap : it groups them into its own child at once """
    _commit(store, [_write('user-musique', '- Aime Satie. #user-musique', parent = 'user')], 'u1', 5.)
    piano = '\n'.join('- Piano {}. #user-musique-piano'.format(i) for i in range(3))
    grouping = Grouping(count = lambda text: len(text.split('\n')), cap = lambda card: 3, user_name = 'anna')
    _, grouped = _commit(store, [_edit('user', None, piano)], 'u2', 6., grouping = grouping)

    assert [(g['card'], g['target']) for g in grouped if not g.get('pointer')] == [
        ('user', 'user-musique'), ('user-musique', 'user-musique-piano')
    ]
    assert store.get('user-musique-piano').parent == 'user-musique' and len(store.get('user-musique-piano').lines) == 3
    assert not any('piano' in line.lower() for line in store.get('user').lines)

def test_without_grouping_nothing_moves(store):
    assert _commit(store, [_edit('user', None, '\n'.join(MUSIC))], 'u1', 5.) == ([], [])
    assert 'user-musique' not in store.state.cards

##############################
#           Index            #
##############################

def test_index_claims_search_and_link(store):
    _commit(store, [_write('pain-maison', '- Levain.', aliases = ['Levain'])], 'u', 1.)
    lines = store.claim_missing('m')
    assert sorted(text for _, _, text in lines) == ['pain maison: - Levain.', 'user: - Habite à Paris.']
    assert store.claim_missing('m') == []                               # claimed
    store.add_vectors(lines, np.eye(2, 4), 'm')
    assert store.claim_missing('m') == [] and store.claim_missing('other') != []

    best = store.search(np.eye(2, 4)[1 :], k = 2)
    assert best[0] == (lines[1][1], pytest.approx(1.))
    assert store.search(np.eye(2, 4), k = 2, exclude = ['user', 'pain-maison']) == []
    assert store.link('Mon pain maison au levain !') == ['pain-maison']
    assert store.link('Le levain') == ['pain-maison'] and store.link('pain') == []

def test_the_lines_of_a_card_are_hashed_once():
    """ `card_lines` is cached by the name and the content of a card (read-only) : a new content, new lines """
    card = Card('velo', content = '- Bleu.\n\n- Rapide.\n- Bleu.')
    lines = card_lines(card)
    assert card_lines(Card('velo', content = card.content, version = 3)) is lines
    assert [(i, line) for i, line in lines.values()] == [(0, '- Bleu.'), (1, '- Rapide.')]
    assert card_lines(card.copy(content = '- Rouge.')) is not lines
    with pytest.raises(TypeError): lines['x'] = (0, 'x')

def test_the_theme_of_a_line_is_not_embedded(store):
    _commit(store, [_edit('user', None, '- Aime le thé. #user-gouts')], 'u', 1.)
    assert 'user: - Aime le thé.' in [text for _, _, text in store.claim_missing('m')]

def test_index_of_the_lines_across_versions(store):
    store.add_vectors(store.claim_missing('m'), np.eye(1, 4), 'm')
    # a new line is missing, the unchanged one keeps its vector
    _commit(store, [_edit('user', None, '- Aime le thé.')], 'u1', 1.)
    new = store.claim_missing('m')
    assert [text for _, _, text in new] == ['user: - Aime le thé.']
    store.add_vectors(new, np.eye(2, 4)[1 :], 'm')
    scores = store.line_scores(np.eye(2, 4), [store.get('user')])
    assert [(i, line) for i, line, _ in scores['user']] == [(0, '- Habite à Paris.'), (1, '- Aime le thé.')]

    # a replaced line : its vector is dropped at the next claim, the line of the new version is missing
    _commit(store, [_edit('user', '- Habite à Paris.', '- Habite à Lyon.')], 'u2', 2.)
    assert len(store.index) == 2 and [text for _, _, text in store.claim_missing('m')] == ['user: - Habite à Lyon.']
    assert len(store.index) == 1
    assert [(i, line) for i, line, _ in store.line_scores(np.eye(1, 4), [store.get('user')])['user']] == [(1, '- Aime le thé.')]

def test_a_line_changed_meanwhile_is_not_indexed(store):
    lines = store.claim_missing('m')
    _commit(store, [_edit('user', '- Habite à Paris.', '- Habite à Lyon.')], 'u1', 1.)
    store.add_vectors(lines, np.eye(1, 4), 'm')
    assert len(store.index) == 0 and [text for _, _, text in store.claim_missing('m')] == ['user: - Habite à Lyon.']

def test_a_failed_job_releases_its_claim(store):
    lines = store.claim_missing('m')
    store.release_pending(lines)
    assert store.claim_missing('m') == lines

def test_nearest_card_by_embedding(store):
    _commit(store, [_write('velo', '- Vélo.'), _write('velo-rouge', '- Vélo rouge.', rank = 1), _write('ancien', '- Vieux.', rank = 2)], 'u1', 100.)
    assert store.nearest('velo') is None                                # no vector yet

    lines   = store.claim_missing('m')
    vectors = {'user' : [1., 0., 0.], 'velo' : [0., 1., 0.], 'velo-rouge' : [0., 0.96, 0.28], 'ancien' : [0., 1., 0.01]}
    store.add_vectors(lines, np.array([vectors[name] for _, name, _ in lines]), 'm')

    # a card is represented by the centroid of its lines
    name, score = store.nearest('velo-rouge')
    assert name == 'ancien' and score == pytest.approx(0.96 * 1 + 0.28 * 0.01, abs = 1e-2)
    others = [card for card in store.state.cards.values() if card.name != 'ancien']
    assert store.index.nearest(store.get('velo-rouge'), others)[0] == 'velo'
    assert store.nearest('inconnue') is None

##############################
#          Registry          #
##############################

def test_open_shares_a_store_per_directory(tmp_path):
    a = CardStore.open(str(tmp_path))
    try:
        assert CardStore.open(str(tmp_path)) is a and CardStore.open(None) is not CardStore.open(None)
    finally:
        CardStore.release(str(tmp_path))
    assert CardStore.open(str(tmp_path)) is not a
    CardStore.release(str(tmp_path))

def test_records_from_a_start(store):
    _commit(store, [_write('nausicaa', '- Soeur.'), _write('marc', '- Collègue.', rank = 1)], 'u1', 100.)
    assert [record['id'] for record in store.records()] == ['seed:user', 'u1#0', 'u1#1']
    assert [record['id'] for record in store.records(1)] == ['u1#0', 'u1#1'] and store.records(3) == []

    # copies : the journal is never modified through them
    record = store.records(1)[0]
    record['card'] = 'autre'
    assert store.records(1)[0]['card'] == 'nausicaa'


def test_a_reader_never_opens_the_index(tmp_path):
    """ `CardStore.read` of a store not open in the process : its journal read, its index never opened (an index read
        while another process saves it would look corrupted, and be removed) — the open instance itself otherwise """
    path  = str(tmp_path / 'cards')
    owner = CardStore(path)
    owner.seed([{'name' : 'user', 'kind' : 'user', 'description' : 'anna', 'content' : '- Habite à Paris.'}], t = 10.)
    owner.add_vectors([(key, 'user', text) for key, (_, text) in card_lines(owner.get('user')).items()], np.ones((1, 4)), 'm')
    owner.save(index = True)

    reader = CardStore.read(path)
    assert reader is not owner and reader.get('user').lines == ['- Habite à Paris.']
    assert len(reader.index) == 0 and reader.index.path is None

    opened = CardStore.at(path)
    try:
        assert CardStore.read(path) is opened
    finally:
        CardStore.release_path(path)

def test_a_line_keeps_its_id_when_its_theme_changes():
    """ Its id and its version, whatever else changes in the card ; a group moves it with them """
    store = CardStore(None, line_ids = True)
    store.seed([{'name' : 'totoro', 'content' : '- Aime la pluie. #totoro\n- Aime les glands. #totoro\n- Dort. #totoro'}], t = 1.)
    ids = lambda name = 'totoro': store.get(name).ids
    store.put([{'name' : 'totoro', 'content' : '- Aime la pluie. #totoro-pluie\n- Aime les glands. #totoro-foret\n- Dort. #totoro'}], unit = 'a', t = 2.)
    assert ids() == {'- Aime la pluie. #totoro-pluie' : ['S1', 1], '- Aime les glands. #totoro-foret' : ['S2', 1], '- Dort. #totoro' : ['S3', 1]}
    # with a line replaced in the same write : the replaced one only takes a new version
    store.put([{'name' : 'totoro', 'content' : '- Aime la pluie. #totoro\n- Aime les glands. #totoro-foret\n- Dort peu. #totoro'}], unit = 'b', t = 3.)
    assert ids() == {'- Aime la pluie. #totoro' : ['S1', 1], '- Aime les glands. #totoro-foret' : ['S2', 1], '- Dort peu. #totoro' : ['S3', 2]}
    # another text is another line
    store.put([{'name' : 'totoro', 'content' : '- Aime la neige. #totoro\n- Aime le vent. #totoro'}], unit = 'c', t = 4.)
    assert not {'S1', 'S2', 'S3'} & {line_id for line_id, _ in ids().values()}
