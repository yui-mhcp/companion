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

""" The write path of the memory cards in the harness : a ``fr.profile.write`` scenario
played end to end by ``run`` on the fake runtime (seeded state, scripted turns, the writer's program and its
review at the session close, ``cards_snapshot`` -> ``cards_write`` / ``cards_probes``). """

import pytest

from models.nlu.evaluation import run, score
from models.nlu.evaluation.scorers._cards import WrittenState, journal

from .._helpers import build_fake_tool_llm
from ._base import write_scenario


EXPERIMENT  = {
    'name'  : 'cards-writer-test',
    'roles' : {'conversation' : {'model' : 'fake-llm'}},
    'components'    : {'memory' : {'cards' : {'writer' : {}, 'snapshot' : True, 'prefetch' : False}, 'memory_workers' : 0}}
}
REVIEW  = '# rien a corriger\n```'

# the scenario (a port of `controle_technique_decale`, ASCII : the tokenizer of the fake runtime is)
SCENARIO = {
    'id'    : 'fr.profile.write.demo',
    'tags'  : ['cards', 'writer', 'demo'],
    'timezone'  : 'Europe/Paris',
    'state' : {
        'cards'  : [{'name' : 'user', 'kind' : 'user', 'description' : "Marco, l'utilisateur", 'content' : '- Prenom : Marco.'}],
        'agenda' : [
            {'id' : 'A1', 'when' : '2026-06-11T14:00', 'text' : 'Controle technique de la voiture'},
            {'id' : 'A2', 'when' : '2026-06-20', 'text' : 'Anniversaire de Claire'}
        ]
    },
    'sessions'  : [
        {'time' : '2026-06-09T12:45:00', 'turns' : [
            {'user' : "On doit rendre un appel d'offres vendredi a 17h.", 'assistant' : 'Courage !', 'evidence' : True},
            {'user' : 'Le garage a decale mon controle technique a vendredi 10h.', 'assistant' : "D'accord.", 'evidence' : True},
            {'user' : 'Je mange au bureau.', 'assistant' : 'Bon appetit.'}
        ]},
        {'time' : '2026-06-10T19:00:00', 'turns' : [
            {'user' : 'Il pleut.', 'assistant' : 'Dommage.', 'evidence' : False}
        ]}
    ],
    'probes'    : [
        {'test' : 'entry', 'label' : 'controle deplace', 'match' : 'contr[oô]le'},
        {'test' : 'entry_date', 'label' : 'controle a une autre date', 'match' : 'contr[oô]le', 'when' : '2026-06-12 10:00'},
        {'test' : 'entry_date', 'label' : 'A2 modifiee', 'match' : 'Anniversaire', 'when' : '2026-06-20'},
        {'test' : 'missing', 'label' : "rendu de l'appel d'offres", 'match' : "2026-06-12.*appel d.offres"},
        {'test' : 'present', 'label' : 'habitude inferee', 'match' : 'mange'}
    ]
}
# T1 = the first user message, T2 its answer, T3 the second user message
PROGRAM = (
    '# T3 : le controle technique est decale\n'
    'reschedule(A1, on="2026-06-12T10:00", evidence=[T3])\n'
    "plan(on=\"2026-06-12T17:00\", text=\"Rendu de l'appel d'offres de Marco\", evidence=[T1])\n"
    '```'
)

@pytest.fixture
def tool_llm(make_llm):
    return build_fake_tool_llm(lang = 'fr')

def test_writer_scenario_end_to_end(tool_llm, tmp_path):
    root = str(tmp_path / 'scenarios')
    write_scenario(root, SCENARIO)
    # session 0 : the program then a review with nothing to fix ; session 1 : nothing to retain (no review)
    tool_llm.model.reply_text = [PROGRAM, REVIEW, '# rien a retenir\n```']

    artifact = run(EXPERIMENT, 'fr.profile.write', root = root, model = tool_llm, directory = str(tmp_path / 'run'), warmup = False)
    assert len(tool_llm.model.calls) == 3                    # the writer only : every turn is scripted

    record = artifact.get('fr.profile.write.demo')
    assert [p['label'] for p in record.probes] == [p['label'] for p in SCENARIO['probes']]
    assert record.timezone == 'Europe/Paris'
    # one snapshot per close, incremental : the seeds and the operations, then nothing new
    first, second = [s.close_surface['memory']['cards_snapshot'] for s in record.sessions]
    assert [r['op'] for r in first['journal']] == ['seed', 'seed', 'seed', 'reschedule', 'plan']
    assert second['journal'] == [] and len(first['decisions']) == len(second['decisions']) == 1
    assert (second['n_cards'], second['n_entries']) == (0, 3)
    assert 'cards_snapshot' not in record.sessions[0].turns[-1].surface['memory']

    state = WrittenState(journal(record))
    assert state.final.agenda['A1']['when'] == '2026-06-12 10:00'
    assert state.final.agenda['A3'] == {
        'when' : '2026-06-12 17:00', 'until' : None, 'text' : "Rendu de l'appel d'offres de Marco", 'status' : 'planned'
    }

    card = score(artifact).mechanistic
    probes = card['cards_probes']
    assert probes['n_cases'] == 1 and probes['errors'] == 0 and probes['cases'][0]['fired'] == []

    write = card['cards_write']
    assert write['n_units'] == 2 and write['operations'] == {'plan' : 1, 'reschedule' : 1}
    assert write['rejected'] == {} and write['error_rate'] == 0.
    assert write['nothing_to_fix'] == 1 and write['empty_units'] == 1
    # the two `evidence` turns are in the provenance of the written entries ; `evidence: false` is no label
    assert write['evidence'] == 2 and write['captured'] == 1.
    assert write['agent_versions'] == 0 and write['created'] == 0 and write['duplicate_rate'] is None

def test_writer_scenario_with_a_wrong_program(tool_llm, tmp_path):
    """ A duplicate of A1 at the old date instead of the move : the probes fire """
    root = str(tmp_path / 'scenarios')
    write_scenario(root, SCENARIO)
    wrong = (
        'plan(on="2026-06-11T14:00", text="Controle technique", evidence=[T3])\n'
        'edit("user", old="- Prenom : Marco.", new="- Prenom : Marco.\\n- Mange au bureau.", evidence=[T5])\n```'
    )
    tool_llm.model.reply_text = [wrong, REVIEW, '# rien a retenir\n```']
    artifact = run(EXPERIMENT, 'fr.profile.write', root = root, model = tool_llm, directory = str(tmp_path / 'run'), warmup = False)

    fired = {f['label'] : f for f in score(artifact).mechanistic['cards_probes']['cases'][0]['fired']}
    assert set(fired) == {'controle a une autre date', "rendu de l'appel d'offres", 'habitude inferee'}
    assert fired["rendu de l'appel d'offres"]['kind'] == 'oubli' and fired['habitude inferee']['detail'] == '- Mange au bureau.'
