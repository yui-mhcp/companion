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

""" The use of the skills : the ``skills_use`` mechanistic scorer on hand-built artifacts (the labels ``expect_skill`` /
``allow_skill`` / ``expect_args`` against the calls of the turn, the prefetch, the listing and the text of the answer),
and the replay of the threshold of the prefetch (``simulate_threshold``). """

from models.nlu.evaluation import RunArtifact, ScenarioRecord, SessionRecord, TurnRecord, get_scorer
from models.nlu.evaluation.scorers.skills_use import simulate_threshold

OFFERED = {'weather' : 'v1', 'trains' : 'v2'}
CARDS   = {'weather' : 'skill-weather', 'trains' : 'skill-trains'}

def make_artifact(tmp_path, records):
    artifact = RunArtifact.create(
        str(tmp_path / 'handmade'), experiment = {'name' : 'x'},
        target = {'type' : 'llm', 'components' : {'memory' : {'cards' : {'writer' : False}}}}
    )
    for record in records: artifact.add(record)
    return artifact

def call(tool, error = None, alias = None, ** arguments):
    return {'name' : tool, 'arguments' : arguments, 'error' : error, ** ({'alias' : alias} if alias else {})}

def turn(index, calls = (), *, recorded = None, prefetched = (), listed = False, opened = (), scores = None,
         answer = 'Il fera beau.', scripted = False, skills = True, ** labels):
    memory  = {'message' : 'm{}'.format(index)}
    if skills:
        memory['cards_skills'] = {
            'offered' : OFFERED, 'cards' : CARDS, 'listed' : listed, 'opened' : list(opened), 'scores' : scores or {},
            'calls' : recorded if recorded is not None else [
                {'name' : c['name'], 'error' : None} for c in calls if c['name'] in OFFERED and c['error'] is None
            ]
        }
    surface = {
        'memory' : memory, 'tool_rounds' : [{'index' : 0, 'mode' : 'native', 'calls' : list(calls)}] if calls else [],
        'context_digest' : {'cards' : [{'title' : CARDS[name]} for name in prefetched]}
    }
    return TurnRecord(
        index = index, query = 'q', predicted = answer, now = float(index), surface = surface, labels = labels,
        scripted = scripted
    )

def record(scenario_id, turns, kind):
    return ScenarioRecord(
        scenario_id = scenario_id, scenario_hash = scenario_id, lang = 'fr', prompt_lang = 'fr',
        sessions = [SessionRecord(time = 0., turns = turns)], tags = ['skills', kind]
    )


def test_skills_use_scorer(tmp_path):
    artifact = make_artifact(tmp_path, [
        # prefetch : the expected skill prefetched, called with the right place (by the name of its card)
        record('fr.a', [turn(0, [call('weather', alias = 'skill-weather', place = 'Lyon')], prefetched = ['weather'],
                             expect_skill = ['weather'], expect_args = {'weather' : {'place' : 'lyon'}})], 'prefetch'),
        # catalog : listed then called, a wrong place ; the prefetch of the other skill (stray)
        record('fr.b', [turn(0, [call('read', name = 'skills'), call('weather', place = 'Paris')], listed = True,
                             prefetched = ['trains'], expect_skill = ['weather'],
                             expect_args = {'weather' : {'place' : 'Rennes'}})], 'catalog'),
        # negative : a spurious call, a call whose arguments do not match its signature (never reached the skill)
        record('fr.c', [turn(0, [call('trains', error = 'ToolError: invalid')], recorded = [], expect_skill = [])], 'negative'),
        # missed : nothing called, the call written in the answer ; a scripted turn is never observed
        record('fr.d', [
            turn(0, [call('weather')], scripted = True),
            turn(1, [], answer = 'Je regarde : weather(place="Lyon")', expect_skill = ['weather'])
        ], 'missed'),
        # an unknown tool, the skill opened although prefetched (redundant), allowed on top
        record('fr.e', [turn(0, [call('meteo', error = "NameError: unknown tool 'meteo'"), call('trains')],
                             opened = ['trains'], prefetched = ['trains'], expect_skill = [], allow_skill = ['trains'])], 'allowed'),
        # not labelled, or without skills : skipped
        record('fr.f', [turn(0, [call('weather')])], 'prefetch'),
        record('fr.g', [turn(0, [], skills = False, expect_skill = [])], 'none')
    ])
    metrics = get_scorer('skills_use').score(artifact)

    assert metrics['n_turns'] == 5 and metrics['n_expecting'] == 3
    assert metrics['called'] == 2 / 3 and metrics['prefetch_recall'] == 1 / 3
    assert metrics['spurious_call'] == 1 / 5 and metrics['unneeded_call'] == 2 / 2
    assert metrics['args_ok'] == 1 / 2 and metrics['leaked_call'] == 1 / 5 and metrics['unknown_tool'] == 1 / 5
    assert metrics['errors'] == {'binding' : 1} and metrics['stray_prefetch'] == 1 / 5 and metrics['aliased_call'] == 1 / 5
    assert metrics['paths'] == {'catalog' : 1, 'open' : 0, 'prefetch' : 1, 'memory' : 0}
    assert metrics['n_errors'] == 3 and metrics['n_minor'] == 2
    assert metrics['by_tag']['catalog']['args_ok'] == 0.

    turns = {t['scenario_id'] : t for t in metrics['turns']}
    assert turns['fr.a']['aliased'] == ['skill-weather'] and turns['fr.a']['severity'] == 'minor'
    assert turns['fr.b']['bad_args'] == ['weather'] and turns['fr.b']['stray_prefetch'] == ['trains']
    assert turns['fr.c']['spurious'] == ['trains'] and turns['fr.d']['missed'] == ['weather'] and turns['fr.d']['leaked']
    assert turns['fr.e']['redundant'] == ['trains'] and turns['fr.e']['severity'] == 'minor'

def test_simulate_threshold(tmp_path):
    artifact = make_artifact(tmp_path, [
        record('fr.a', [turn(0, scores = {'weather' : .7, 'trains' : .3}, expect_skill = ['weather'])], 'prefetch'),
        record('fr.b', [turn(0, scores = {'weather' : .5, 'trains' : .4}, expect_skill = [])], 'negative'),
        # a short message : no prefetch, no scores
        record('fr.c', [turn(0, scores = None, expect_skill = ['weather'])], 'catalog')
    ])
    result = simulate_threshold(artifact, [.45, .6])
    assert result[.45] == {'n_turns' : 2, 'n_expecting' : 1, 'prefetch_recall' : 1., 'stray_prefetch' : .5}
    assert result[.6]['stray_prefetch'] == 0. and result[.6]['prefetch_recall'] == 1.

def test_expected_days(tmp_path):
    received = lambda when: {'name' : 'weather', 'error' : None, 'arguments' : {'when' : 'x'}, 'resolved' : {'when' : when}}
    artifact = make_artifact(tmp_path, [
        # a period covering both days, two calls covering one each, a call missing a day, a failed call
        record('fr.a', [turn(0, [call('weather')], recorded = [received(['2026-12-12', '2026-12-13'])],
                             expect_skill = ['weather'], expect_days = {'weather' : {'when' : ['2026-12-12', '2026-12-13']}})], 'dates'),
        record('fr.b', [turn(0, [call('weather'), call('weather')], recorded = [received('2026-12-09'), received('2026-12-10')],
                             expect_skill = ['weather'], expect_days = {'weather' : {'when' : ['2026-12-09', '2026-12-10']}})], 'dates'),
        record('fr.c', [turn(0, [call('weather')], recorded = [received(['2026-12-10', '2026-12-12'])],
                             expect_skill = ['weather'], expect_days = {'weather' : {'when' : ['2026-12-13']}})], 'dates'),
        record('fr.d', [turn(0, [call('weather')], recorded = [{** received('2026-12-13'), 'error' : 'value'}],
                             expect_skill = ['weather'], expect_days = {'weather' : {'when' : ['2026-12-13']}})], 'dates')
    ])
    metrics = get_scorer('skills_use').score(artifact)
    turns = {t['scenario_id'] : t for t in metrics['turns']}
    assert [turns[k]['bad_days'] for k in ('fr.a', 'fr.b', 'fr.c', 'fr.d')] == [[], [], ['weather'], ['weather']]
    assert metrics['days_ok'] == 2 / 4 and turns['fr.c']['severity'] == 'error'
