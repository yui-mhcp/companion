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

""" The calls of the tools : the ``tool_calls`` mechanistic scorer on hand-built artifacts (the labels ``expect_call`` /
``forbid_call`` against the native calls of a turn). """

from models.nlu.evaluation import RunArtifact, ScenarioRecord, SessionRecord, TurnRecord, get_scorer

def make_artifact(tmp_path, records):
    artifact = RunArtifact.create(str(tmp_path / 'handmade'), experiment = {'name' : 'x'}, target = {'type' : 'llm'})
    for record in records: artifact.add(record)
    return artifact

def call(tool, error = None, ** arguments):
    return {'name' : tool, 'arguments' : arguments, 'error' : error}

def turn(index, calls = (), *, scripted = False, ** labels):
    surface = {'tool_rounds' : [{'index' : 0, 'mode' : 'native', 'calls' : list(calls)}] if calls else []}
    return TurnRecord(
        index = index, query = 'q', predicted = 'a', now = float(index), surface = surface, labels = labels,
        scripted = scripted
    )

def record(scenario_id, turns, tags = ('posts', )):
    return ScenarioRecord(
        scenario_id = scenario_id, scenario_hash = scenario_id, lang = 'fr', prompt_lang = 'fr',
        sessions = [SessionRecord(time = 0., turns = turns)], tags = list(tags)
    )

FORBID = {'write_post' : {'text' : 'howl'}}

def test_tool_calls_scorer(tmp_path):
    artifact = make_artifact(tmp_path, [
        record('fr.posts.a', [
            # the expected call made, its text without the forbidden name
            turn(0, [call('write_post', text = 'Bonjour, je suis Totoro, un ami de Mei.')],
                 expect_call = {'write_post' : {'text' : 'Mei'}}, forbid_call = FORBID),
            # the forbidden name written
            turn(1, [call('write_post', text = 'Merci Howl !')], forbid_call = FORBID),
            # the expected call missing, a failed call of a labelled tool
            turn(2, [call('finish', error = 'not_ready')], expect_call = ['write_post'], forbid_call = ['finish']),
            # no label : not scored
            turn(3, [call('write_post', text = 'Howl')]),
            # scripted : not scored
            turn(4, [call('write_post', text = 'Howl')], scripted = True, forbid_call = FORBID)
        ])
    ])
    result = get_scorer('tool_calls').score(artifact)
    assert result['n_turns'] == 3
    assert result['expected_ok'] == 0.5 and result['forbidden_call'] == 2 / 3 and result['call_error'] == 1 / 3
    verdicts = {verdict['turn'] : verdict for verdict in result['turns']}
    assert verdicts[0]['missed'] == [] and verdicts[0]['forbidden'] == []
    assert verdicts[1]['forbidden'] == [{'tool' : 'write_post', 'arguments' : {'text' : 'Merci Howl !'}}]
    assert verdicts[2]['missed'] == ['write_post'] and verdicts[2]['errors'] == [{'tool' : 'finish', 'error' : 'not_ready'}]
    assert verdicts[2]['forbidden'] == [{'tool' : 'finish', 'arguments' : {}}]
    assert result['by_tag']['posts']['n_turns'] == 3

def test_a_run_without_label_has_no_score(tmp_path):
    artifact = make_artifact(tmp_path, [record('fr.posts.b', [turn(0, [call('write_post', text = 'x')])])])
    assert get_scorer('tool_calls').score(artifact) == {}
