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

""" RunArtifact : directory persistence, atomic per-scenario writes, resume / extension. """

import os

import pytest

from models.nlu.evaluation import RunArtifact, ScenarioRecord, SessionRecord, TurnRecord


def make_record(scenario_id = 's1', scenario_hash = 'h1', predicted = 'answer'):
    return ScenarioRecord(
        scenario_id     = scenario_id,
        scenario_hash   = scenario_hash,
        tags        = ['demo'],
        sessions    = [SessionRecord(time = 1000.0, turns = [
            TurnRecord(
                index = 0, query = 'question', predicted = predicted, now = 1000.0,
                surface = {'latency' : 0.5, 'n_input_tokens' : 3}
            )
        ])],
        evaluations = [{
            'id' : 'probe', 'axis' : 'naturalness',
            'anchor' : {'session' : 0, 'turn' : 0}, 'refs' : {}, 'params' : {}
        }]
    )


def test_create_add_load_roundtrip(run_dir, experiment):
    artifact = RunArtifact.create(run_dir, experiment = experiment, run_id = 'test-run')
    artifact.add(make_record())

    loaded = RunArtifact.load(run_dir)
    assert loaded.run_id == 'test-run'
    assert loaded.meta['experiment'] == experiment
    assert len(loaded) == 1 and 's1' in loaded

    record = loaded.get('s1')
    assert record.to_dict() == make_record().to_dict() | {
        'created_at' : record.created_at, 'git_sha' : record.git_sha
    }


def test_add_is_atomic(run_dir, experiment):
    artifact = RunArtifact.create(run_dir, experiment = experiment)
    artifact.add(make_record())

    files = os.listdir(artifact.scenario_dir)
    assert files == ['s1.json']
    assert not any(f.endswith('.tmp') for f in os.listdir(run_dir))


def test_iteration_is_sorted_by_id(run_dir, experiment):
    artifact = RunArtifact.create(run_dir, experiment = experiment)
    for scenario_id in ('sb', 'sa', 'sc'):
        artifact.add(make_record(scenario_id = scenario_id))

    assert [r.scenario_id for r in artifact] == ['sa', 'sb', 'sc']


def test_load_or_create_resumes(run_dir, experiment):
    RunArtifact.create(run_dir, experiment = experiment).add(make_record())

    artifact = RunArtifact.load_or_create(run_dir, experiment = experiment)
    assert len(artifact) == 1
    assert artifact.get('s1').scenario_hash == 'h1'


def test_load_or_create_rejects_other_experiment(run_dir, experiment):
    RunArtifact.create(run_dir, experiment = experiment)

    with pytest.raises(ValueError):
        RunArtifact.load_or_create(run_dir, experiment = {'name' : 'other-exp'})


def test_load_or_create_updates_suite_meta(run_dir, experiment):
    RunArtifact.create(run_dir, experiment = experiment, suite = {'hash' : 'a', 'size' : 1})

    artifact = RunArtifact.load_or_create(
        run_dir, experiment = experiment, suite = {'hash' : 'b', 'size' : 2}
    )
    assert artifact.meta['suite'] == {'hash' : 'b', 'size' : 2}
    assert 'updated_at' in artifact.meta

    assert RunArtifact.load(run_dir).meta['suite'] == {'hash' : 'b', 'size' : 2}


def test_load_missing_artifact_raises(run_dir):
    with pytest.raises(ValueError):
        RunArtifact.load(run_dir)


def test_select_view(run_dir, experiment):
    artifact = RunArtifact.create(run_dir, experiment = experiment)
    for scenario_id in ('fr.qa.a', 'fr.rewrite.a', 'en.qa.a'):
        artifact.add(make_record(scenario_id = scenario_id))

    assert [r.scenario_id for r in artifact.select('fr')] == ['fr.qa.a', 'fr.rewrite.a']
    assert [r.scenario_id for r in artifact.select(['fr.rewrite', 'en'])] == ['en.qa.a', 'fr.rewrite.a']
    assert artifact.select(None) is artifact
    # a view : the artifact itself is untouched
    assert len(artifact) == 3


def test_resume_guards_the_prompt_lang(run_dir, experiment):
    RunArtifact.create(run_dir, experiment = experiment, lang = 'fr')

    assert RunArtifact.load_or_create(run_dir, experiment = experiment, lang = 'fr').meta['lang'] == 'fr'
    with pytest.raises(ValueError):
        RunArtifact.load_or_create(run_dir, experiment = experiment, lang = None)


def test_v1_records_still_load(run_dir, experiment):
    """ A v1 scenario file (no `lang` / `prompt_lang` / `scripted`) loads with the defaults """
    from utils import dump_json

    artifact = RunArtifact.create(run_dir, experiment = experiment)
    data = make_record().to_dict()
    for key in ('lang', 'prompt_lang'): del data[key]
    for session in data['sessions']:
        for turn in session['turns']: del turn['scripted']
    os.makedirs(artifact.scenario_dir, exist_ok = True)
    dump_json(os.path.join(artifact.scenario_dir, 's1.json'), data)

    record = RunArtifact.load(run_dir).get('s1')
    assert record.lang is None and record.prompt_lang is None
    assert record.sessions[0].turns[0].scripted is False
    assert record.sessions[0].close_surface == {}


def test_close_surface_roundtrip(run_dir, experiment):
    artifact = RunArtifact.create(run_dir, experiment = experiment)
    record = make_record()
    record.sessions[0].close_surface = {'close_latency' : 1.5, 'memory' : {'summary_messages' : {'s' : ['m']}}}
    artifact.add(record)

    loaded = RunArtifact.load(run_dir).get(record.scenario_id)
    assert loaded.sessions[0].close_surface == record.sessions[0].close_surface


# --- relabel -----------------------------------------------------------------------

def _labelled_scenario(first_turn, label = None):
    turn = {'user' : first_turn, ** ({'now' : label} if label is not None else {})}
    return {
        'id'    : 'en.recall.demo',
        'sessions'  : [{'time' : 1000.0, 'turns' : [turn, 'And now ?']}],
        'evaluations'   : [{'id' : 'probe', 'axis' : 'naturalness', 'anchor' : {'session' : 0, 'turn' : 1}}]
    }

def test_relabel_reads_the_current_labels_without_persisting(tmp_path):
    from models.nlu.evaluation import run

    from ._base import EchoTarget, write_scenario

    root = str(tmp_path / 'scenarios')
    write_scenario(root, _labelled_scenario('Remember 4827'))
    artifact = run({'name' : 'exp'}, root = root, target = EchoTarget(), directory = str(tmp_path / 'run'))
    assert artifact.get('en.recall.demo').sessions[0].turns[0].labels == {}

    # a label fixed after the run counts ...
    write_scenario(root, _labelled_scenario('Remember 4827', label = True))
    relabelled = artifact.relabel(root)
    assert relabelled.get('en.recall.demo').sessions[0].turns[0].labels == {'now' : True}
    assert relabelled.run_id == artifact.run_id and len(relabelled) == len(artifact)
    # ... without touching the run, in memory or on disk
    assert artifact.get('en.recall.demo').sessions[0].turns[0].labels == {}
    assert RunArtifact.load(artifact.directory).get('en.recall.demo').sessions[0].turns[0].labels == {}

    # another stimulus (the user turns changed) : the recorded labels are kept
    write_scenario(root, _labelled_scenario('Remember 9999', label = True))
    assert artifact.relabel(root).get('en.recall.demo').sessions[0].turns[0].labels == {}
