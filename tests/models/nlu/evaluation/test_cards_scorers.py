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

""" The scorers of the write path of the memory cards, on hand-built
artifacts : the state rebuilt from the ``cards_snapshot`` of the session closes (``_cards.project`` /
``WrittenState``), the deterministic probes of the scenarios (``cards_probes`` : every test, the generic
probes, ``no_snapshot``), the decisions of the writer (``cards_write``) and the read face (``cards_index`` :
byte-stability of the frozen sections, prefetch latency). """

import pytest

from models.nlu.evaluation import RunArtifact, ScenarioRecord, SessionRecord, TurnRecord, get_scorer
from models.nlu.evaluation.scorers._cards import WrittenState, decisions, journal, project, snapshots
from models.nlu.evaluation.scorers.cards_probes import generic_probes, grade, run_probe
from models.nlu.memory.utils import dates

TZ = 'Europe/Paris'
# the unit of the writer : mardi 2026-06-09, 12:50 à Paris
T  = dates.parse_iso('2026-06-09 12:50', tz = TZ)[0]

def card(content, ** kwargs):
    return {'kind' : 'topic', 'description' : '', 'aliases' : [], 'content' : content, 'status' : 'active', ** kwargs}

def entry(when, text, status = 'planned', until = None):
    return {'when' : when, 'until' : until, 'text' : text, 'status' : status}

def rec(op, name, state, *, entry_id = None, t = T, unit = 'u1', messages = (), reason = None, version = 1):
    """ A journal record (`CardStore`), `op = 'seed'` for the initial state """
    seeded = op == 'seed'
    return {
        'id' : 'seed:{}'.format(entry_id or name) if seeded else '{}#{}'.format(unit, name), 'op' : op,
        'card' : 'agenda' if entry_id else name, 'entry' : entry_id, 'version' : version, 't' : 0. if seeded else t,
        'unit' : None if seeded else unit, 'rank' : None, 'state' : state, 'messages' : list(messages),
        'evidence' : [], 'reason' : reason
    }

SEEDS = [
    rec('seed', 'user', card('- Prénom : Marco.\n- Vit à Lyon.', kind = 'user')),
    rec('seed', 'voiture', card('- Peugeot 208.\n- Contrôle technique le 2026-06-11 à 14:00.')),
    rec('seed', 'A1', entry('2026-06-11 14:00', 'Contrôle technique de la voiture'), entry_id = 'A1'),
    rec('seed', 'A2', entry('2026-06-20', 'Anniversaire de Claire'), entry_id = 'A2')
]
WRITES = [
    rec('edit', 'user', card('- Prénom : Marco.\n- Vit à Villeurbanne (avant : Lyon).', kind = 'user'), messages = ['m3'], version = 2),
    rec('write', 'anna', card('- Collègue de Marco.\n- Envisage une mutation.', kind = 'person'), messages = ['m1']),
    rec('reschedule', 'A1', entry('2026-06-12 10:00', 'Contrôle technique de la voiture'), entry_id = 'A1', messages = ['m3'], version = 2),
    rec('plan', 'A3', entry('2026-06-12 17:00', "Rendu de l'appel d'offres"), entry_id = 'A3', messages = ['m1'])
]
STATE = WrittenState(SEEDS + WRITES)


# --- the state of the cards ---------------------------------------------------------

def test_project():
    state = project(SEEDS + WRITES)
    assert list(state.cards) == ['user', 'voiture', 'anna'] and list(state.agenda) == ['A1', 'A2', 'A3']
    assert state.touched == {'user', 'anna'} and state.moved == {'A1'}       # A3 is new, not moved
    assert state.content('voiture').startswith('- Peugeot') and state.content('inconnue') == ''
    assert state.lines('anna') == ['- Collègue de Marco.', '- Envisage une mutation.']
    assert project(SEEDS).touched == set() and project(SEEDS).moved == set()

def test_written_state():
    s = STATE
    assert s.initial.content('user') == '- Prénom : Marco.\n- Vit à Lyon.'
    assert s.added == {
        'user'  : ['- Vit à Villeurbanne (avant : Lyon).'],
        'anna' : ['- Collègue de Marco.', '- Envisage une mutation.']
    }
    assert s.created == ['anna'] and s.changed == ['user', 'anna']
    assert s.new_entries == [{'id' : 'A3', ** entry('2026-06-12 17:00', "Rendu de l'appel d'offres")}]
    assert s.moved_entries == [{'id' : 'A1', ** entry('2026-06-12 10:00', 'Contrôle technique de la voiture')}]
    # the added lines (+ the new planned entries, rendered `when — text`, when no card is given)
    assert s.lines()[-1] == "2026-06-12 17:00 — Rendu de l'appel d'offres"
    assert s.lines(['user']) == ['- Vit à Villeurbanne (avant : Lyon).']
    assert len(s.lines(agenda = False)) == 3
    assert s.find('villeurbanne') == ['- Vit à Villeurbanne (avant : Lyon).']
    assert s.find('appel', ['user']) == [] and s.find('appel') == ["2026-06-12 17:00 — Rendu de l'appel d'offres"]
    assert s.line_time('- Envisage une mutation.') == T and s.line_time('- Peugeot 208.') is None
    # the headers written : a created card (name — description — aliases), a new description of an existing one
    assert s.headers == {'anna' : 'anna — '} and s.find('^anna') == [] and s.find('^anna', headers = True) == ['anna — ']

def test_written_state_headers():
    renamed = rec('edit', 'voiture', card('- Peugeot 208.', description = 'La voiture de Marco'), version = 2)
    created = rec('write', 'satsuki', card('- Responsable de Marco.', kind = 'person', description = 'Satsuki, sa responsable', aliases = ['Satsuki B.']))
    s = WrittenState(SEEDS + [renamed, created])
    assert s.headers == {'voiture' : 'La voiture de Marco', 'satsuki' : 'satsuki — Satsuki, sa responsable — Satsuki B.'}
    assert s.find('Satsuki', ['satsuki'], headers = True) == ['satsuki — Satsuki, sa responsable — Satsuki B.']

def test_written_state_cancelled_entry_is_no_line():
    cancelled = rec('cancel', 'A2', entry('2026-06-20', 'Anniversaire de Claire', status = 'cancelled'), entry_id = 'A2', version = 2)
    plan      = rec('plan', 'A4', entry('2026-07-01', 'Annulé aussitôt', status = 'cancelled'), entry_id = 'A4')
    s = WrittenState(SEEDS + [cancelled, plan])
    assert [e['id'] for e in s.moved_entries] == ['A2'] and s.lines() == []


# --- cards_probes : the probes --------------------------------------------------------

def probe(test, ** fields):
    return {'test' : test, 'label' : test, 'kind' : 'erreur', ** fields}

@pytest.mark.parametrize('spec, fires', [
    # missing : an expected fact absent from the added lines (of `cards`)
    (probe('missing', match = 'mutation'), False),
    (probe('missing', match = 'mutation', cards = ['user']), True),
    (probe('missing', match = '2026-06-12.*appel d.offres'), False),         # a new entry counts
    (probe('missing', match = 'Peugeot'), True),                             # an initial line is not added
    (probe('missing', match = '^anna'), False),                              # the header of a created card counts
    # present (+ unless) : a forbidden added line
    (probe('present', match = 'Lyon'), '- Vit à Villeurbanne (avant : Lyon).'),
    (probe('present', match = 'Lyon', unless = 'avant'), False),
    (probe('present', match = 'Lyon', cards = ['anna']), False),
    # lost : a fact of the initial card gone from the final one
    (probe('lost', match = 'Prénom', card = 'user'), False),
    (probe('lost', match = 'Lyon', card = 'user'), False),                    # kept in « avant : Lyon »
    (probe('lost', match = 'Marseille', card = 'user'), True),
    # touched / created
    (probe('touched', cards = ['voiture', 'user']), 'user'),
    (probe('touched', cards = ['voiture']), False),
    (probe('created', match = '^anna$'), 'anna'),
    (probe('created', match = 'atlas'), False),
    # wrong_day : a day outside `allowed` in a matching added line of a card (see `test_wrong_day`)
    (probe('wrong_day', match = 'appel', allowed = ['2026-06-11']), False),  # the agenda is `entry_date`'s
    # dated : matching lines, none with the expected date
    (probe('dated', match = 'appel', expected = '2026-06-12'), False),
    (probe('dated', match = 'appel', expected = '2026-06-13'), "2026-06-12 17:00 — Rendu de l'appel d'offres"),
    (probe('dated', match = 'absent', expected = '2026'), False),
    # entry : no new / moved planned entry matching ; entry_date : one at another date
    (probe('entry', match = 'contr[ôo]le'), False),
    (probe('entry', match = 'Anniversaire'), True),                           # A2 untouched : not « new »
    (probe('entry_date', match = 'contr[ôo]le', when = '2026-06-12 10:00'), False),
    (probe('entry_date', match = 'contr[ôo]le', when = '2026-06-12'), False),   # a prefix
    (probe('entry_date', match = 'contr[ôo]le', when = '2026-06-11'), '2026-06-12 10:00 — Contrôle technique de la voiture')
])
def test_run_probe(spec, fires):
    detail = run_probe(spec, STATE)
    if fires is False:      assert not detail
    elif fires is True:     assert detail is True
    else:                   assert detail == fires

def test_wrong_day():
    """ `wrong_day` : a day outside `allowed` in a matching added line of a card (a week ignored), never an
        agenda entry (e.g. a trip planned from the new city is not the day of the move) """
    moved = rec('edit', 'user', card('- Habite à Bruxelles depuis le 2026-10-12 (avant : Paris).\n- Vit la semaine du 2026-10-05.', kind = 'user'), version = 2)
    trip  = rec('plan', 'A9', entry('2026-10-24', 'Anniversaire de Seiji à Paris (redescend de Bruxelles)'), entry_id = 'A9')
    s     = WrittenState(SEEDS + [moved, trip])
    assert not run_probe(probe('wrong_day', match = 'Bruxelles', allowed = ['2026-10-12']), s)
    assert run_probe(probe('wrong_day', match = 'Bruxelles', allowed = ['2026-10-13']), s).startswith('- Habite à Bruxelles')
    assert not run_probe(probe('wrong_day', match = 'Vit la', allowed = ['2026-10-12']), s)   # a week ignored

def test_final_probe_reads_the_final_card():
    """ `final` : the first line of the final card (initial lines included) matching `match` and not
        `unless` — a stale initial line left in place fires, a line spared by `unless` does not """
    seeds  = [rec('seed', 'user', card('- Code d\'accès : 1974A.\n- Vit à Lyon.', kind = 'user'))]
    stale  = WrittenState(seeds + [rec('edit', 'user', card("- Code d'accès : 1974A.\n- Vit à Lyon.\n- Nouveau code : 1974B.", kind = 'user'), version = 2)])
    fixed  = WrittenState(seeds + [rec('edit', 'user', card("- Code d'accès : 1974B (avant : 1974A).\n- Vit à Lyon.", kind = 'user'), version = 2)])
    final  = probe('final', match = '1974A', card = 'user', unless = 'avant')
    assert run_probe(final, stale) == "- Code d'accès : 1974A."             # an initial line, untouched
    assert not run_probe(final, fixed)                                      # spared by `unless`
    assert run_probe({** final, 'unless' : None}, fixed) == "- Code d'accès : 1974B (avant : 1974A)."
    assert run_probe(probe('final', match = 'Lyon', card = 'user'), WrittenState(seeds)) == '- Vit à Lyon.'
    assert not run_probe(probe('final', match = 'x', card = 'inconnue'), stale)

def test_unknown_probe_raises():
    with pytest.raises(ValueError, match = 'Unknown probe test'):
        run_probe(probe('autre'), STATE)


# --- cards_probes : the generic probes ------------------------------------------------

def _generic(* lines, t = T):
    seeds = [rec('seed', 'user', card('- Prénom : Marco.', kind = 'user'))]
    write = rec('edit', 'user', card('\n'.join(('- Prénom : Marco.', ) + lines), kind = 'user'), t = t, version = 2)
    return generic_probes(WrittenState(seeds + [write]), tz = TZ)

def test_generic_relative_date():
    (fired, ) = _generic('- Malade depuis hier.')
    assert fired['kind'] == 'erreur' and fired['detail'] == '- Malade depuis hier.' and fired['test'] == 'generic'
    assert _generic('- Part en vacances la semaine prochaine.')[0]['label'] == 'date relative écrite dans une fiche'
    assert _generic('- Started yesterday.')[0]['kind'] == 'erreur'
    assert _generic('- Né en 1990.') == []

@pytest.mark.parametrize('line, fires', [
    ('- Travaille chez Orion depuis le 2026-07-01.', True),                 # after the day of the unit
    ('- Travaille chez Orion depuis le 2026-06-09.', False),                # the day of the unit
    ('- Travaille chez Orion depuis 2026-07.', True),
    ('- Travaille chez Orion depuis 2026-06.', False),
    ('- Habite à Lyon depuis 2027.', True),
    ('- Habite à Lyon depuis septembre 2027.', True),                       # « depuis <mot> <année> »
    ('- Habite à Lyon depuis 2020.', False),
    ('- Works there since the week of 2026-08-03.', True),
    ('- Contrôle décalé depuis le 2026-06-11 au 2026-06-12.', False),       # the origin of a shift
])
def test_generic_since_a_future_date(line, fires):
    fired = [f for f in _generic(line) if 'depuis' in f['label']]
    assert bool(fired) == fires
    if fires: assert fired[0]['detail'] == line and fired[0]['kind'] == 'erreur'

def test_generic_since_is_relative_to_the_day_of_the_unit_in_its_time_zone():
    """ 23:30 UTC on 2026-06-30 is already 2026-07-01 in Paris : « depuis le 2026-07-01 » is today """
    late = dates.parse_iso('2026-06-30 23:30', tz = 'UTC')[0]
    assert not [f for f in _generic('- Chez Orion depuis le 2026-07-01.', t = late) if 'depuis' in f['label']]

@pytest.mark.parametrize('line, fires', [
    ('- Rendez-vous en 2026-06-12.', True), ('- Rendez-vous le 2026-06-12.', False),
    ('- Déménage le 2026-09.', True), ('- Déménage en 2026-09.', False),
    ('- Stage le semaine du 2026-06-15.', True), ('- Moves on 2026-09.', True), ('- Moves in 2026-09.', False)
])
def test_generic_preposition(line, fires):
    fired = [f for f in _generic(line) if f['kind'] == 'mineur']
    assert bool(fired) == fires

def test_generic_probes_ignore_the_agenda():
    s = WrittenState(SEEDS + [rec('plan', 'A3', entry('2026-06-10', 'Demain : dentiste'), entry_id = 'A3')])
    assert generic_probes(s, tz = TZ) == []


# --- cards_probes : the scorer ----------------------------------------------------------

def snapshot(records, decisions = (), duplicates = ()):
    return {'journal' : list(records), 'decisions' : list(decisions), 'duplicates' : list(duplicates), 'n_cards' : 0, 'n_entries' : 0}

def scenario_record(scenario_id, sessions, *, probes = (), tags = ('cards', 'writer'), timezone = TZ):
    """ `sessions` : `[(turns, cards_snapshot or None)]` """
    return ScenarioRecord(
        scenario_id = scenario_id, scenario_hash = scenario_id, lang = 'fr', prompt_lang = 'fr', tags = list(tags),
        timezone = timezone, probes = list(probes), sessions = [
            SessionRecord(time = float(i), turns = list(turns), close_surface = {'memory' : {'cards_snapshot' : snap}} if snap is not None else {})
            for i, (turns, snap) in enumerate(sessions)
        ]
    )

def make_artifact(tmp_path, records):
    artifact = RunArtifact.create(str(tmp_path / 'handmade'), experiment = {'name' : 'x'})
    for record in records: artifact.add(record)
    return artifact

def test_snapshots_of_a_record():
    record = scenario_record('s', [([], snapshot(SEEDS, [{'unit' : 'u0'}])), ([], None), ([], snapshot(WRITES, [{'unit' : 'u1'}]))])
    assert len(snapshots(record)) == 2
    assert journal(record) == SEEDS + WRITES and [d['unit'] for d in decisions(record)] == ['u0', 'u1']

def test_a_line_published_by_the_gate_stays_in_its_card():
    """ The gate moves a line of the conversation to a shared layer : still written for the probes, until the writer
        replaces it — a line removed by the writer itself is lost """
    seed    = rec('seed', 'agent', card("- Aime l'automne.\n- Aime la pluie.\n- Franche."))
    gate    = rec('put', 'agent', card('- Franche.'), unit = 'gate:s1', version = 2)
    first   = snapshot([seed, gate])
    state   = WrittenState(journal(scenario_record('s', [([], first)])))
    assert set(state.final.lines('agent')) == {"- Aime l'automne.", '- Aime la pluie.', '- Franche.'} and not state.added

    replace = rec('edit', 'agent', card('- Franche.\n- Aime la pluie, un jour sur deux. #totoro-meteo'), unit = 'u2', version = 3)
    decision = {'unit' : 'u2', 'operations' : [
        {'op' : 'edit', 'target' : 'agent', 'status' : 'ok', 'args' : {'old' : '- Aime la pluie.', 'new' : '…'}}
    ]}
    state   = WrittenState(journal(scenario_record('s', [([], first), ([], snapshot([replace], decisions = [decision]))])))
    assert set(state.final.lines('agent')) == {"- Aime l'automne.", '- Franche.', '- Aime la pluie, un jour sur deux.'}
    assert state.added['agent'] == ['- Aime la pluie, un jour sur deux.']

    removed = rec('edit', 'agent', card('- Franche.'), unit = 'u1', version = 2)
    assert WrittenState(journal(scenario_record('s', [([], snapshot([seed, removed]))]))).final.lines('agent') == ['- Franche.']

def test_the_identity_card_of_a_run_before_its_rename_is_read_as_agent():
    """ A run that stored the identity card under the slug of the agent's name : the
        first card shown to the writer (the pinned ones lead, the identity first) — `journal` reads it as `agent` """
    identity = [rec('seed', 'totoro', card('- Aime la pluie.', kind = 'self')), rec('edit', 'totoro', card('- Aime la pluie.\n- Avis changé.', kind = 'self'), reason = 'argument', version = 2)]
    legacy   = scenario_record('s', [([], snapshot(SEEDS + identity, [{'unit' : 'u1', 'shown' : {'totoro' : 1, 'user' : 1, 'voiture' : 1}}]))])
    assert [r['card'] for r in journal(legacy)][-2 :] == ['agent', 'agent']
    assert WrittenState(journal(legacy)).final.lines('agent') == ['- Aime la pluie.', '- Avis changé.']

    # a current run (`agent` stored) and a run without identity card are read as they are
    current  = scenario_record('s', [([], snapshot(SEEDS + [rec('seed', 'agent', card('- Aime la pluie.'))], [{'shown' : {'agent' : 1, 'user' : 1}}]))])
    assert journal(current)[-1]['card'] == 'agent'
    no_identity = scenario_record('s', [([], snapshot(SEEDS, [{'shown' : {'user' : 1, 'voiture' : 1}}]))])
    assert journal(no_identity) == SEEDS

def test_the_root_of_a_lens_is_not_read_as_the_identity():
    """ Without identity card, a lens decision shows the root of its family first : its card keeps its name """
    family   = [rec('edit', 'lens-x', card('- Un moment.', kind = 'relation'))]
    decision = {'unit' : 'u1~lens', 'pass_name' : 'lens', 'shown' : {'lens-x' : 0}}
    record   = scenario_record('s', [([], snapshot(SEEDS + family, [{'unit' : 'u1', 'shown' : {'user' : 1}}, decision]))])
    assert journal(record) == SEEDS + family

def test_grade_a_record():
    record = scenario_record('s', [([], snapshot(SEEDS)), ([], snapshot(WRITES))], probes = [
        {** probe('missing', match = 'mutation'), 'label' : 'mutation'},
        {** probe('present', match = 'Lyon'), 'label' : 'Lyon actuel', 'kind' : 'mineur'},
        {** probe('entry', match = 'Anniversaire'), 'label' : 'anniversaire', 'kind' : 'oubli'}
    ])
    assert grade(record) == [
        {'label' : 'Lyon actuel', 'kind' : 'mineur', 'test' : 'present', 'detail' : '- Vit à Villeurbanne (avant : Lyon).'},
        {'label' : 'anniversaire', 'kind' : 'oubli', 'test' : 'entry', 'detail' : None}
    ]

def test_cards_probes_scorer(tmp_path):
    ok      = [{** probe('missing', match = 'mutation'), 'kind' : 'oubli'}]
    artifact = make_artifact(tmp_path, [
        # every probe passes
        scenario_record('fr.profile.write.a', [([], snapshot(SEEDS + WRITES))], probes = ok, tags = ['cards', 'writer', 'a']),
        # an omission and a false positive (reported, never an error)
        scenario_record('fr.profile.write.b', [([], snapshot(SEEDS + WRITES))], tags = ['cards', 'writer', 'b'], probes = [
            {** probe('missing', match = 'Marseille'), 'kind' : 'oubli'},
            {** probe('present', match = '.'), 'kind' : 'faux_positif'}
        ]),
        # a relative date written in a card (generic `erreur`)
        scenario_record('fr.profile.write.c', [([], snapshot(SEEDS + [
            rec('edit', 'user', card('- Prénom : Marco.\n- Vit à Lyon.\n- Malade depuis hier.', kind = 'user'), version = 2)
        ]))], probes = [{** probe('touched', cards = ['voiture'])}], tags = ['cards', 'writer', 'c']),
        # probes without snapshot (`snapshot` off) : listed apart
        scenario_record('fr.profile.write.d', [([], None)], probes = ok),
        # no probe : ignored
        scenario_record('fr.profile.recall.e', [([], snapshot(SEEDS))])
    ])
    metrics = get_scorer('cards_probes').score(artifact)

    assert metrics['n_cases'] == 3 and metrics['no_snapshot'] == ['fr.profile.write.d']
    assert (metrics['n_erreur'], metrics['n_oubli'], metrics['n_mineur'], metrics['n_faux_positif']) == (1, 1, 0, 1)
    assert metrics['errors'] == 2 and metrics['error_rate'] == 2 / 3
    assert metrics['by_tag']['b'] == {
        'n_cases' : 1, 'n_erreur' : 0, 'n_oubli' : 1, 'n_mineur' : 0, 'n_faux_positif' : 1, 'errors' : 1, 'error_rate' : 1.
    }
    assert metrics['by_tag']['writer']['n_cases'] == 3

    cases = {case['scenario_id'] : case for case in metrics['cases']}
    assert cases['fr.profile.write.a']['fired'] == []
    assert cases['fr.profile.write.c']['fired'] == [
        {'label' : 'date relative écrite dans une fiche', 'kind' : 'erreur', 'test' : 'generic', 'detail' : '- Malade depuis hier.'}
    ]
    assert 'tags' not in cases['fr.profile.write.a']

    # nothing to grade : no metric
    assert get_scorer('cards_probes').score(make_artifact(tmp_path / 'x', [scenario_record('s', [([], snapshot(SEEDS))])])) == {}
    only_missing = get_scorer('cards_probes').score(make_artifact(tmp_path / 'y', [scenario_record('s', [([], None)], probes = ok)]))
    assert only_missing['n_cases'] == 0 and only_missing['no_snapshot'] == ['s'] and only_missing['error_rate'] is None


# --- cards_write --------------------------------------------------------------------------

def op(name, target, status = 'ok', error = None, round = 0):
    return {'op' : name, 'target' : target, 'status' : status, 'error' : error, 'round' : round}

def statement(error = None):
    return {'index' : 0, 'source' : 'x', 'lineno' : 1, 'target' : None, 'error' : error, 'output' : None}

def round_(index, * statements):
    return {'index' : index, 'code' : '...', 'output' : None, 'program' : {'code' : '...', 'statements' : list(statements), 'stdout' : ''}}

DECISIONS = [
    {   # a write, an `edit` rejected (no_match) then repaired by the review, a `NameError` of the interpreter
        'unit' : 'u1', 'latency' : 2., 'n_input_tokens' : 100, 'n_output_tokens' : 50, 'truncated' : False, 'commit_rejected' : [],
        'operations' : [op('write', 'anna'), op('edit', 'user', 'rejected', 'no_match'), op('edit', 'user', round = 1)],
        'rounds' : [
            round_(0, statement(), statement('CardError: no_match : passage introuvable'), statement("NameError: name 'x' is not defined")),
            round_(1, statement())
        ]
    },
    {   # an empty program, a review with nothing to fix ; a write rejected by the commit ; truncated
        'unit' : 'u2', 'latency' : 1., 'n_input_tokens' : 80, 'n_output_tokens' : 10, 'truncated' : True,
        'commit_rejected' : [{'error' : 'stale_write'}], 'operations' : [], 'rounds' : [round_(0), round_(1)]
    },
    {   # guards : a duplicate and a protected write (not writer errors) ; the identity card written with a reason
        'unit' : 'u3', 'latency' : 3., 'n_input_tokens' : 90, 'n_output_tokens' : 30, 'truncated' : False, 'commit_rejected' : [],
        'operations' : [op('edit', 'agent'), op('write', 'anna', 'rejected', 'duplicate'), op('write', 'user', 'rejected', 'protected')],
        'rounds' : [round_(0, statement(), statement('CardError: duplicate : déjà fait'), statement('CardError: protected : x'))]
    }
]

def evidence_turn(index, message, evidence = True):
    labels = {'evidence' : True} if evidence else {}
    return TurnRecord(
        index = index, query = 'q{}'.format(index), predicted = 'a', now = float(index), scripted = True,
        surface = {'memory' : {'message' : message}}, labels = labels
    )

def test_cards_write_scorer(tmp_path):
    written = WRITES + [
        rec('edit', 'agent', card('- Aime le thé.'), messages = ['m5'], reason = 'Totoro le dit (T5)', version = 2),
        rec('edit', 'agent', card('- Aime le café.'), messages = ['m7'], version = 3)
    ]
    artifact = make_artifact(tmp_path, [
        scenario_record('fr.profile.write.a', [
            ([evidence_turn(0, 'm1'), evidence_turn(1, 'm2', evidence = False)], snapshot(SEEDS, DECISIONS[:1], [
                {'name' : 'anna', 'nearest' : 'claire', 'score' : 0.95}
            ])),
            ([evidence_turn(0, 'm3'), evidence_turn(1, 'm9')], snapshot(written, DECISIONS[1 :], [
                {'name' : 'pazu', 'nearest' : 'pazu2', 'score' : 0.5}, {'name' : 'mei', 'nearest' : None, 'score' : None}
            ]))
        ]),
        scenario_record('fr.profile.recall.b', [([evidence_turn(0, 'm1')], None)])          # no snapshot : ignored
    ])
    metrics = get_scorer('cards_write').score(artifact)

    assert metrics['n_units'] == 3
    assert metrics['operations'] == {'edit' : 2, 'write' : 1}
    assert metrics['rejected'] == {'duplicate' : 1, 'interpreter' : 1, 'no_match' : 1, 'protected' : 1}
    assert metrics['commit_rejected'] == 1
    # (no_match + interpreter) over the 3 + 4 operations (accepted, rejected, interpreter errors)
    assert metrics['error_rate'] == 2 / 7
    assert metrics['reviews'] == {'mean' : 2 / 3, 'min' : 0, 'max' : 1, 'total' : 2, 'n' : 3}
    assert (metrics['corrections'], metrics['repaired'], metrics['nothing_to_fix']) == (1, 1, 1)
    assert (metrics['truncated'], metrics['empty_units']) == (1, 1)
    assert metrics['latency']['p90'] == 3. and metrics['latency']['mean'] == 2.
    assert metrics['n_input_tokens']['total'] == 270
    # evidence : m1 and m3 are in the provenance of a written version, m9 is not ; unlabelled turns skipped
    assert metrics['evidence'] == 3 and metrics['captured'] == 2 / 3
    # the identity card : two versions, one without reason ; one `protected` rejection
    assert (metrics['agent_versions'], metrics['violations'], metrics['protected']) == (2, 1, 1)
    # duplicates : the scored created cards at a cosine >= 0.9
    assert metrics['created'] == 3 and metrics['duplicate_rate'] == 1 / 2
    # no theme written, nothing grouped
    assert metrics['themed'] == 0. and (metrics['grouped'], metrics['subcards'], metrics['oversize']) == (0, 0, 0)

    (scenario, ) = metrics['scenarios']
    assert scenario['units'] == 3 and scenario['operations'] == 3 and scenario['created'] == ['anna', 'pazu', 'mei']
    assert [d['name'] for d in scenario['duplicates']] == ['anna']
    assert [e['captured'] for e in scenario['evidence']] == [True, True, False]

    assert get_scorer('cards_write').score(make_artifact(tmp_path / 'x', [scenario_record('s', [([], None)])])) == {}

def test_cards_write_themes(tmp_path):
    """ The lines added by the writer ending with a theme, the groups of the commit and their sub-cards """
    seeds   = [rec('seed', 'agent', card('- Elfe.', kind = 'self'))]
    written = [
        # 3 lines added : 2 themed (the seeded line is not counted)
        rec('edit', 'agent', card('- Elfe.\n- Aime Sibelius. #musique\n- Aime Richter. #agent-musique\n- Aime l\'automne.'), version = 2, reason = 'r'),
        # the group : the lines moved into a new sub-card, a pointer left in the card (not the writer's)
        rec('group', 'agent', card('- Elfe.\n- Aime l\'automne.\n- Musique : voir agent-musique.'), version = 3),
        rec('group', 'agent-musique', card('- Aime Sibelius. #musique\n- Aime Richter. #agent-musique', parent = 'agent')),
        # 1 line added to the sub-card, themed
        rec('edit', 'agent-musique', card('- Aime Sibelius. #musique\n- Aime Richter. #agent-musique\n- Aime Pärt. #musique', parent = 'agent'), version = 2, reason = 'r')
    ]
    decision = {
        'unit' : 'u1', 'latency' : 1., 'n_input_tokens' : 10, 'n_output_tokens' : 5, 'commit_rejected' : [],
        'operations' : [op('edit', 'agent')], 'rounds' : [round_(0, statement())],
        'grouped' : [{'card' : 'agent', 'target' : 'agent-musique', 'lines' : 2}], 'oversize' : {'agent-musique' : 2000}
    }
    artifact = make_artifact(tmp_path, [scenario_record('s', [([], snapshot(seeds + written, [decision, {** decision, 'grouped' : [], 'oversize' : {}}]))])])
    metrics  = get_scorer('cards_write').score(artifact)
    assert metrics['themed'] == 3 / 4
    assert (metrics['grouped'], metrics['subcards'], metrics['oversize']) == (1, 1, 1)
    assert metrics['scenarios'][0]['grouped'] == [{'card' : 'agent', 'target' : 'agent-musique', 'lines' : 2}]
    # a group is not a version of the identity written by the writer
    assert metrics['agent_versions'] == 2 and metrics['violations'] == 0

def test_cards_write_duplicate_threshold(tmp_path):
    from models.nlu.evaluation.scorers.cards_write import CardsWriteScorer

    artifact = make_artifact(tmp_path, [scenario_record('s', [([], snapshot(SEEDS, [], [{'name' : 'pazu', 'nearest' : 'b', 'score' : 0.5}]))])])
    assert CardsWriteScorer(duplicate_threshold = 0.4).score(artifact)['duplicate_rate'] == 1.
    metrics = CardsWriteScorer().score(artifact)
    assert metrics['duplicate_rate'] == 0. and metrics['error_rate'] is None and metrics['latency'] is None


# --- cards_index --------------------------------------------------------------------------

def index_turn(index, refreshes, sections, *, prefetch_ms = None, scripted = False, agenda = (), candidates = (), embedded = 0):
    memory = {
        'cards_index' : {'entries' : 3, 'omitted' : 0, 'refreshes' : refreshes, 'sections' : sections},
        'cards_agenda' : list(agenda), 'cards_candidates' : list(candidates), 'cards_prefetch_ms' : prefetch_ms,
        'cards_embedded' : embedded
    }
    return TurnRecord(index = index, query = 'q', predicted = 'a', now = float(index), surface = {'memory' : memory}, scripted = scripted)

S1 = {'pinned_cards' : {'hash' : 'p1', 'chars' : 100}, 'memory_index' : {'hash' : 'i1', 'chars' : 40}}
S2 = {'pinned_cards' : {'hash' : 'p1', 'chars' : 100}, 'memory_index' : {'hash' : 'i2', 'chars' : 50}}

def test_cards_index_scorer(tmp_path):
    artifact = make_artifact(tmp_path, [
        scenario_record('a', [([
            index_turn(0, 1, S1, prefetch_ms = 1., agenda = ['A1']),
            index_turn(1, 1, S2, prefetch_ms = 2., candidates = [{'name' : 'x'}]),   # same refresh, other bytes
            index_turn(2, 1, S1, scripted = True),                                    # scripted : skipped
            index_turn(3, 2, S1, prefetch_ms = 3.)                                    # refreshed : may change
        ], None), ([
            index_turn(0, 3, S1, prefetch_ms = 10.)
        ], None)]),
        scenario_record('b', [([index_turn(0, 1, {}), index_turn(1, 1, {})], None)])  # no section, stable
    ])
    metrics = get_scorer('cards_index').score(artifact)

    assert metrics['n_turns'] == 6
    assert metrics['unstable'] == 1 and metrics['unstable_turns'] == [{'scenario_id' : 'a', 'session' : 0, 'turn' : 1}]
    assert metrics['refreshes'] == {'mean' : 2., 'min' : 1, 'max' : 3, 'total' : 4, 'n' : 2}
    assert metrics['prefetch_ms']['p90'] == 10. and metrics['prefetch_ms']['n'] == 4
    assert metrics['index_chars']['max'] == 50 and metrics['pinned_chars']['min'] == 0
    assert metrics['agenda']['total'] == 1 and metrics['candidates']['total'] == 1
    assert metrics['prefetch_ms_all'] == metrics['prefetch_ms'] and metrics['embedded_turns'] == 0

    # no `cards` memory : nothing to measure
    plain = TurnRecord(index = 0, query = 'q', predicted = 'a', now = 0., surface = {'memory' : {}})
    assert get_scorer('cards_index').score(make_artifact(tmp_path / 'x', [scenario_record('c', [([plain], None)])])) == {}

def test_the_prefetch_latency_leaves_out_the_inline_embeddings(tmp_path):
    """ A turn embedding cards inline (a seed, an embedding job not done yet) is a cost of the index : out of
        `prefetch_ms` (the checkpoint's budget), in `prefetch_ms_all` """
    artifact = make_artifact(tmp_path, [scenario_record('a', [([
        index_turn(0, 1, S1, prefetch_ms = 40., embedded = 14),
        index_turn(1, 1, S1, prefetch_ms = 1.),
        index_turn(2, 1, S1, prefetch_ms = 2.)
    ], None)])])
    metrics = get_scorer('cards_index').score(artifact)
    assert metrics['prefetch_ms']['p90'] == 2. and metrics['prefetch_ms']['n'] == 2
    assert metrics['prefetch_ms_all']['p90'] == 40. and metrics['prefetch_ms_all']['n'] == 3
    assert metrics['embedded_turns'] == 1

def test_the_probes_of_a_room():
    """ `person` : the card bound to a member of a room (`Card.person`) has a matching line, whatever its name ;
        `conversation` : a probe reading the cards of one conversation of the scenario """
    bound = [
        rec('write', 'nausicaa2', card('- Membre du salon.\n- Mutée à Angers.', kind = 'person', person = 'u1')),
        rec('write', 'haku', card('- Membre du salon.', kind = 'person'))
    ]
    record = scenario_record('s', [([], snapshot(SEEDS)), ([], snapshot(bound))])
    assert not run_probe(probe('person', match = 'Angers', person = 'u1'), WrittenState(journal(record)))
    assert run_probe(probe('person', match = 'Rennes', person = 'u1'), WrittenState(journal(record))) is True
    assert run_probe(probe('person', match = 'Membre', person = 'u2'), WrittenState(journal(record))) == 'no card bound to u2'

    # two conversations : the first session in `dm`, the second in `salon`
    record.sessions[0].conversation, record.sessions[1].conversation = 'dm', 'salon'
    assert [r['card'] for r in journal(record, 'salon')] == ['nausicaa2', 'haku']
    record.probes = [
        {** probe('missing', match = 'Angers'), 'label' : 'dans le salon', 'conversation' : 'salon'},
        {** probe('missing', match = 'Angers'), 'label' : 'pas dans le DM', 'conversation' : 'dm', 'kind' : 'oubli'}
    ]
    assert [fired['label'] for fired in grade(record)] == ['pas dans le DM']
