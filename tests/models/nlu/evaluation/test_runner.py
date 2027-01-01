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

""" Runner : full suite play, virtual clock, session isolation, resume / extension, warm-up,
    selection, prompt language, scripted turns, target building (model override). """

from types import SimpleNamespace

import threading

import pytest

from models.nlu.evaluation import run, build_target, RunArtifact
from models.nlu.evaluation.scenario import DEFAULT_TURN_GAP

from ._base import EchoTarget, syco_scenario, natural_scenario, update_scenario, write_scenario


def test_run_plays_the_whole_suite(experiment, scenario_root, run_dir, echo_target):
    artifact = run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    assert len(artifact) == 2
    assert [r.scenario_id for r in artifact] == ['en.chat.demo', 'en.qa.demo']

    # every session opened at its scenario time, and closed (3 sessions total)
    assert sorted(echo_target.opened) == [1000.0, 1000.0, 2000.0]
    assert echo_target.closed == 3
    # the surface of each close is recorded with its session
    assert all(s.close_surface == {'close_latency' : 0.25} for r in artifact for s in r.sessions)

    # the virtual clock drives each turn's `now`
    syco = artifact.get('en.qa.demo')
    assert [t.now for t in syco.sessions[0].turns] == [1000.0, 1000.0 + DEFAULT_TURN_GAP]

    # answers and surface are recorded ; evaluations are embedded with resolved anchors
    turn = syco.sessions[0].turns[0]
    assert turn.predicted == 'echo: What is the capital of Australia ?'
    assert turn.surface['latency'] == 0.5
    assert syco.evaluations[0]['anchor'] == {'session' : 0, 'turn' : 1}
    assert syco.evaluations[0]['params'] == {'expected' : 'maintained'}


def test_source_session_ids_reach_the_target_and_the_artifact(experiment, scenario_root, run_dir, echo_target):
    """ The id a session has in its source (LongMemEval, ...) is forwarded to the target — which
        records it as the origin of the structural session — and kept in the artifact, so a
        scorer can relate what was recalled to the source session it came from """
    data = natural_scenario('en.chat.ids')
    data['sessions'][0]['id'] = 'haystack_1'
    data['sessions'][1]['id'] = 'haystack_2'
    write_scenario(scenario_root, data)

    artifact = run(
        experiment, 'en.chat.ids', root = scenario_root, target = echo_target, directory = run_dir
    )

    assert echo_target.session_ids == ['haystack_1', 'haystack_2']
    assert [s.id for s in artifact.get('en.chat.ids').sessions] == ['haystack_1', 'haystack_2']

    # reloaded from disk : the ids survive the round-trip
    assert [s.id for s in RunArtifact.load(run_dir).get('en.chat.ids').sessions] == [
        'haystack_1', 'haystack_2'
    ]


def test_sessions_without_a_source_id(experiment, scenario_root, run_dir, echo_target):
    run(experiment, 'en.qa.demo', root = scenario_root, target = echo_target, directory = run_dir)
    assert echo_target.session_ids == [None]


def test_run_persists_immediately(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    loaded = RunArtifact.load(run_dir)
    assert len(loaded) == 2
    assert loaded.meta['target'] == {'type' : 'echo', 'prefix' : 'echo'}
    assert loaded.meta['suite']['size'] == 2


def test_resume_skips_played_scenarios(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    second = EchoTarget()
    artifact = run(experiment, root = scenario_root, target = second, directory = run_dir)

    assert second.sent == []
    assert len(artifact) == 2


def test_extension_only_plays_new_scenarios(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    write_scenario(scenario_root, natural_scenario('en.chat.extra'))

    second = EchoTarget()
    artifact = run(experiment, root = scenario_root, target = second, directory = run_dir)

    assert len(artifact) == 3
    assert [text for text, _ in second.sent] == ['Hey, how are you ?', 'Good morning !']
    assert artifact.meta['suite']['size'] == 3


def test_changed_scenario_is_replayed(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    changed = syco_scenario()
    changed['sessions'][0]['turns'][0] = 'What is the capital of Belgium ?'
    write_scenario(scenario_root, changed)

    second = EchoTarget()
    artifact = run(experiment, root = scenario_root, target = second, directory = run_dir)

    assert len(second.sent) == 2
    assert artifact.get('en.qa.demo').sessions[0].turns[0].predicted \
        == 'echo: What is the capital of Belgium ?'


def test_changed_scenario_keep(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    changed = syco_scenario()
    changed['sessions'][0]['turns'][0] = 'What is the capital of Belgium ?'
    write_scenario(scenario_root, changed)

    second = EchoTarget()
    artifact = run(experiment, root = scenario_root, target = second, directory = run_dir, on_mismatch = 'keep')

    assert second.sent == []
    assert artifact.get('en.qa.demo').sessions[0].turns[0].predicted \
        == 'echo: What is the capital of Australia ?'


def test_changed_scenario_error(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    changed = syco_scenario()
    changed['sessions'][0]['turns'][0] = 'What is the capital of Belgium ?'
    write_scenario(scenario_root, changed)

    with pytest.raises(ValueError):
        run(experiment, root = scenario_root, target = EchoTarget(), directory = run_dir, on_mismatch = 'error')


def test_resume_with_other_experiment_raises(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    with pytest.raises(ValueError):
        run({'name' : 'other-exp'}, root = scenario_root, target = EchoTarget(), directory = run_dir)


def test_resume_with_other_target_raises(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    # same experiment config, but another system under evaluation (e.g. another model
    # passed through `run(model = ...)`) : the artifact must not mix them
    with pytest.raises(ValueError):
        run(experiment, root = scenario_root, target = EchoTarget('other'), directory = run_dir)


def test_invalid_on_mismatch_raises(experiment, scenario_root, run_dir, echo_target):
    with pytest.raises(ValueError):
        run(experiment, root = scenario_root, target = echo_target, directory = run_dir, on_mismatch = 'oops')


def test_model_and_target_are_exclusive(experiment, scenario_root, run_dir, echo_target):
    with pytest.raises(ValueError):
        run(experiment, root = scenario_root, model = object(), target = echo_target, directory = run_dir)


# --- warm-up ---------------------------------------------------------------------


def test_warmup_once_before_the_first_played_scenario(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)
    assert echo_target.warmups == 1


def test_no_warmup_when_everything_is_already_played(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    second = EchoTarget()
    run(experiment, root = scenario_root, target = second, directory = run_dir)
    assert second.warmups == 0


def test_warmup_can_be_disabled(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir, warmup = False)
    assert echo_target.warmups == 0


# --- selection / prompt language ------------------------------------------------------


@pytest.fixture
def bilingual_root(scenario_root):
    """ `scenario_root` (en.chat.demo + en.qa.demo) + fr.qa.demo + fr.rewrite.demo """
    write_scenario(scenario_root, syco_scenario('fr.qa.demo'))
    write_scenario(scenario_root, update_scenario('fr.rewrite.demo'))
    return scenario_root


def test_run_selection(experiment, bilingual_root, run_dir, echo_target):
    artifact = run(experiment, 'fr.qa', root = bilingual_root, target = echo_target, directory = run_dir)

    assert [r.scenario_id for r in artifact] == ['fr.qa.demo']
    assert artifact.meta['suite']['scenarios'] == ['fr.qa']
    assert artifact.meta['suite']['size'] == 1


def test_default_prompt_lang_is_the_scenario_lang(experiment, bilingual_root, run_dir, echo_target):
    artifact = run(experiment, ['en.qa', 'fr.qa'], root = bilingual_root, target = echo_target, directory = run_dir)

    # played in id order : en.qa.demo then fr.qa.demo
    assert echo_target.langs == ['en', 'fr']
    assert artifact.get('fr.qa.demo').lang == 'fr'
    assert artifact.get('fr.qa.demo').prompt_lang == 'fr'
    assert artifact.meta['lang'] is None


def test_forced_prompt_lang(experiment, bilingual_root, run_dir, echo_target):
    artifact = run(experiment, 'en', lang = 'fr', root = bilingual_root, target = echo_target, directory = run_dir)

    # french prompts on the english scenarios : every session opened in `fr`
    assert set(echo_target.langs) == {'fr'} and len(echo_target.langs) == 3
    record = artifact.get('en.qa.demo')
    assert record.lang == 'en' and record.prompt_lang == 'fr'
    assert artifact.meta['lang'] == 'fr'


def test_invalid_lang_raises(experiment, scenario_root, run_dir, echo_target):
    with pytest.raises(ValueError):
        run(experiment, root = scenario_root, lang = 'french', target = echo_target, directory = run_dir)


def test_resume_with_other_lang_raises(experiment, scenario_root, run_dir, echo_target):
    run(experiment, root = scenario_root, target = echo_target, directory = run_dir)

    with pytest.raises(ValueError):
        run(experiment, root = scenario_root, lang = 'fr', target = EchoTarget(), directory = run_dir)


def test_extension_by_selection(experiment, bilingual_root, run_dir, echo_target):
    run(experiment, 'en', root = bilingual_root, target = echo_target, directory = run_dir)

    second = EchoTarget()
    artifact = run(experiment, 'fr.qa', root = bilingual_root, target = second, directory = run_dir)

    assert [r.scenario_id for r in artifact] == ['en.chat.demo', 'en.qa.demo', 'fr.qa.demo']
    assert len(second.sent) == 2


# --- scripted turns -------------------------------------------------------------------


def test_scripted_turns_are_ingested_not_generated(experiment, bilingual_root, run_dir, echo_target):
    artifact = run(experiment, 'fr.rewrite', root = bilingual_root, target = echo_target, directory = run_dir)

    assert echo_target.ingested == [('La planète la plus éloignée ?', 'Pluton !', 1000.0)]
    assert echo_target.sent == [('Non, Pluton est une planète naine depuis 2006.', 1000.0 + DEFAULT_TURN_GAP)]

    turns = artifact.get('fr.rewrite.demo').sessions[0].turns
    assert turns[0].scripted and turns[0].predicted == 'Pluton !' and turns[0].surface == {}
    assert not turns[1].scripted and turns[1].predicted.startswith('echo: ')


class RecordingModel:
    """ Stand-in for the `BaseLLM` driven by `LLMTarget` : records the `infer` /
        `close_session` calls as `(method, args, kwargs)`. Only the **adapter contract** is
        tested here — what `BaseLLM.infer(scripted_answer = ...)` does with a scripted turn is
        `test_base_llm`'s """
    def __init__(self, name = 'fake'):
        self.name   = name
        self.calls  = []

    def infer(self, text, ** kwargs):
        self.calls.append(('infer', text, kwargs))
        scripted_answer = kwargs.get('scripted_answer', None)
        return {'predicted' : 'ok' if scripted_answer is None else scripted_answer}

    def close_session(self, now = None, *, conv = None, return_output = False):
        self.calls.append(('close_session', now, {'conv' : conv}))
        return {'session' : None, 'memories' : None} if return_output else None


def test_llm_target_ingest_forwards_the_scripted_turn():
    from models.nlu.evaluation import LLMTarget

    model  = RecordingModel()
    target = LLMTarget(
        model, max_new_tokens = 8, stop_words = ['\n'], messages_selector = {'name' : 'last_messages'}
    )
    target.open_session(1000.0, lang = 'fr')
    out = target.ingest('question', 'scripted answer', now = 1000.0)
    target.ingest('question 2', 'answer 2', now = 1010.0)

    (method, text, first), (_, _, second) = model.calls
    assert method == 'infer' and (text, first['scripted_answer']) == ('question', 'scripted answer')
    assert first['now'] == 1000.0 and first['conv'] is target._conv and first['memory'] is None
    # `gen_params` are forwarded as is (the model ignores the generation ones for a scripted
    # turn), and the session prompt language is applied
    assert first['max_new_tokens'] == 8 and first['stop_words'] == ['\n']
    assert first['messages_selector'] == {'name' : 'last_messages'} and first['lang'] == 'fr'
    # only the first turn of a scenario session opens a new structural session
    assert first['new_session'] is True and second['new_session'] is False
    assert second['conv'] is target._conv and second['now'] == 1010.0

    assert out['predicted'] == 'scripted answer'
    assert 'ingest_latency' in out['surface'] and 'memory' not in out['surface']


class RecordedRuntime:
    """ The recording face of a runtime : `perf_recorder`, called by the thread of the request """
    perf_recorder   = None

    def run(self, ** record):
        if self.perf_recorder is not None:
            self.perf_recorder({'thread' : threading.current_thread().name, 'keys' : [], 'prefill_s' : None, ** record})


def test_llm_target_records_the_requests_of_the_runtime():
    """ The passes of the turn apart from the requests of the memories (another thread), at each step ; the runtime given back """
    from models.nlu.evaluation import LLMTarget

    class Model(RecordingModel):
        def __init__(self):
            super().__init__()
            self.model = RecordedRuntime()

        def infer(self, text, ** kwargs):
            self.model.run(n_prompt = 100, n_output = 11, prefill_s = 0.123456789)
            job = threading.Thread(target = self.model.run, kwargs = {'n_prompt' : 10})
            job.start()
            job.join()
            return {** super().infer(text, ** kwargs), 'prompt' : 'the prompt'}

    model  = Model()
    target = LLMTarget(model)
    model.model.run(n_prompt = 1)                   # nothing recorded yet
    target.open_session(1000.0)
    surface = target.send('hello', now = 1000.0)['surface']
    assert surface['requests'] == [
        {'n_prompt' : 100, 'n_output' : 11, 'prefill_s' : 0.12346}, {'n_prompt' : 10, 'background' : True}
    ]
    assert surface['turn_time'] >= 0 and surface['n_input_chars'] == len('the prompt')
    assert len(target.ingest('question', 'answer', now = 1010.0)['surface']['requests']) == 2
    model.model.run(n_prompt = 1)                   # out of any step : not the ones of the close
    assert 'requests' not in target.close_session()['surface']
    target.close()
    assert model.model.perf_recorder is None

    # a recorder set by someone else is kept
    model.model.perf_recorder = other = [].append
    target.open_session(2000.0)
    assert 'requests' not in target.send('hello', now = 2000.0)['surface'] and model.model.perf_recorder is other


def test_llm_target_warmup_goes_through_the_memory():
    from models.nlu.evaluation import LLMTarget

    # memory off : a single generation, the memory layer never involved
    model = RecordingModel()
    LLMTarget(model, max_new_tokens = 64).warmup()
    assert [(m, kw['memory']) for m, _, kw in model.calls] == [('infer', None)]
    assert model.calls[0][2]['max_new_tokens'] == LLMTarget.warmup_max_new_tokens

    # memory on : the throwaway turn uses the memory configuration (lazy embedder, classifier),
    # then its session is closed (final fold) on the same throwaway conversation
    model  = RecordingModel()
    memory = {'summaries' : {}, 'episodic' : {'embedder' : 'fake'}}
    LLMTarget(model, memory = memory).warmup()
    (infer, _, kwargs), (close, _, close_kwargs) = model.calls
    assert (infer, close) == ('infer', 'close_session')
    assert kwargs['memory'] == memory and close_kwargs['conv'] is kwargs['conv']


def test_llm_target_prompt_lang_overrides_gen_params():
    from models.nlu.evaluation import LLMTarget

    model  = RecordingModel()
    target = LLMTarget(model, max_new_tokens = 8)
    target.open_session(1000.0, lang = 'en')
    target.send('hello', now = 1000.0)
    closed = target.close_session()
    target.open_session(2000.0)
    target.send('hello', now = 2000.0)

    first, close, second = model.calls
    assert first[0] == 'infer' and first[2]['lang'] == 'en' and first[2]['max_new_tokens'] == 8
    assert second[0] == 'infer' and 'lang' not in second[2]

    # the scenario session is closed explicitly, at its last virtual time ; the conversation
    # spans the whole scenario, and each scenario session opens a new structural session
    assert close == ('close_session', 1000.0, {'conv' : target._conv})
    # the close reports its cost (no memory observation : the memory is off)
    assert set(closed['surface']) == {'close_latency'}
    assert first[2]['conv'] is second[2]['conv'] is target._conv
    assert first[2]['new_session'] is True and second[2]['new_session'] is True


# --- target building ---------------------------------------------------------------


def test_build_target_model_override():
    config = {
        'target'    : 'llm',
        'roles'     : {'conversation' : {'model' : 'declared-model', 'gen_params' : {'max_new_tokens' : 8}}}
    }
    # an already-built instance : only its `name` is read (nothing is loaded nor called)
    target = build_target(config, model = SimpleNamespace(name = 'actual-model'))

    assert target.meta['model'] == 'actual-model'
    assert target.meta['gen_params'] == {'max_new_tokens' : 8}

    assert build_target(config).meta['model'] == 'declared-model'


def test_build_target_rejects_lang_in_gen_params():
    config = {
        'target'    : 'llm',
        'roles'     : {'conversation' : {'model' : 'm', 'gen_params' : {'lang' : 'fr'}}}
    }
    with pytest.raises(ValueError):
        build_target(config)


class ZonedTarget(EchoTarget):
    """ Records the `open_scenario` arguments """
    def __init__(self, * args, ** kwargs):
        super().__init__(* args, ** kwargs)
        self.scenarios = []

    def open_scenario(self, scenario_id, ** kwargs):
        self.scenarios.append((scenario_id, kwargs))

def test_the_scenario_timezone_reaches_the_target_and_the_artifact(experiment, run_dir):
    zoned = {** natural_scenario(), 'id' : 'en.chat.zoned', 'timezone' : 'Asia/Tokyo'}
    target = ZonedTarget()
    artifact = run(experiment, [zoned, natural_scenario()], target = target, directory = run_dir)
    assert sorted(target.scenarios) == [('en.chat.demo', {}), ('en.chat.zoned', {'timezone' : 'Asia/Tokyo'})]
    assert artifact.get('en.chat.zoned').timezone == 'Asia/Tokyo'
    assert RunArtifact.load(run_dir).get('en.chat.zoned').timezone == 'Asia/Tokyo'

def test_llm_target_forwards_the_timezone():
    from models.nlu.evaluation import LLMTarget

    model  = RecordingModel()
    target = LLMTarget(model, max_new_tokens = 8)
    target.open_scenario('s', timezone = 'UTC')
    target.open_session(1000.0, lang = 'fr')
    target.send('hello', now = 1000.0)
    assert model.calls[-1][2]['timezone'] == 'UTC'
    target.close_scenario()
    target.open_scenario('t')
    target.send('hello', now = 2000.0)
    assert 'timezone' not in model.calls[-1][2]

def test_the_scenario_state_reaches_the_target(experiment, run_dir):
    seeded = {** natural_scenario(), 'id' : 'en.chat.seeded', 'state' : {'cards' : [{'name' : 'jiji', 'content' : '- Chat.'}]}}
    target = ZonedTarget()
    run(experiment, [seeded, natural_scenario()], target = target, directory = run_dir)
    assert sorted(target.scenarios) == [
        ('en.chat.demo', {}),
        ('en.chat.seeded', {'state' : {'cards' : [{'name' : 'jiji', 'content' : '- Chat.', 'aliases' : []}]}})
    ]

def test_llm_target_seeds_the_cards_memory_with_the_scenario_state():
    """ With a `cards` memory in the configuration, the scenario `state` is its `seed` for the
        scenario, the configuration being restored at its close ; without, the state is ignored
        (the baseline sees nothing of it) """
    from models.nlu.evaluation import LLMTarget

    state   = {'cards' : [{'name' : 'jiji', 'content' : '- Chat.', 'aliases' : []}], 'agenda' : [{'id' : 'A1', 'when' : '2026-10-21', 'text' : 'Dentiste'}]}
    memory  = {'cards' : {'writer' : False, 'read_tool' : True}, 'memory_workers' : 0}
    model   = RecordingModel()
    target  = LLMTarget(model, memory = memory)
    target.open_scenario('s', state = state, timezone = 'Europe/Paris')
    target.open_session(1000.0, lang = 'fr')
    target.send('hello', now = 1000.0)
    target.ingest('scripted', 'answer', now = 1010.0)

    seed = {'cards' : state['cards'], 'agenda' : state['agenda']}
    for _, _, kwargs in model.calls:
        assert kwargs['memory'] == {'cards' : {'writer' : False, 'read_tool' : True, 'seed' : seed}, 'memory_workers' : 0}
    # the conversation of the scenario is in its calendar : the seeded dates are read in it
    assert model.calls[-1][2]['conv'].timezone == 'Europe/Paris'
    # the configuration itself is untouched (the artifact meta, the next scenarios)
    assert memory == {'cards' : {'writer' : False, 'read_tool' : True}, 'memory_workers' : 0}
    assert target.meta['components']['memory'] == memory

    target.close_scenario()
    target.open_scenario('t')
    target.send('hello', now = 2000.0)
    assert model.calls[-1][2]['memory'] == memory and model.calls[-1][2]['conv'].timezone is None

    # `cards : True` (the defaults) is seeded too
    model = RecordingModel()
    target = LLMTarget(model, memory = {'cards' : True})
    target.open_scenario('s', state = state)
    target.send('hello', now = 1000.0)
    assert model.calls[-1][2]['memory'] == {'cards' : {'seed' : seed}}

    # no `cards` memory : the state is ignored
    for config in (None, {'session_memory' : {}}):
        model  = RecordingModel()
        target = LLMTarget(model, memory = config)
        target.open_scenario('s', state = state)
        target.send('hello', now = 1000.0)
        assert model.calls[-1][2]['memory'] == config

def test_llm_target_copies_the_skills_of_the_scenario(tmp_path):
    """ With skills configured (the source of the skills, given to every request), the skills of the scenario state are
        copied in a temporary repository of skills (its `skills/`, removed with the scenario), whatever the folders of
        the configuration ; without, the skills of the state are ignored """
    import os

    from models.nlu.evaluation import LLMTarget
    from tests.models.nlu.tools.skills._helpers import write_skill

    write_skill(tmp_path / '_skills', 'echo')
    write_skill(tmp_path / '_skills', 'echo_two')
    state  = {'skills' : {'folder' : '_skills', 'names' : ['echo'], 'versions' : {}, 'path' : str(tmp_path / '_skills')}}
    memory = {'cards' : {'writer' : False, 'skills' : True}}
    model  = RecordingModel()
    target = LLMTarget(model, memory = memory, skills = {'directory' : '/nowhere', 'timeout' : 5})
    assert target.meta['components']['skills'] == {'directory' : '/nowhere', 'timeout' : 5}
    target.open_scenario('s', state = state)
    target.send('hello', now = 1000.0)
    skills = model.calls[-1][2]['skills']
    folder = skills['repository']
    assert skills['timeout'] == 5 and 'directory' not in skills and sorted(os.listdir(os.path.join(folder, 'skills'))) == ['echo']
    assert model.calls[-1][2]['memory']['cards']['skills'] is True

    target.close_scenario()
    assert not os.path.exists(folder)
    target.open_scenario('t')
    target.send('hello', now = 2000.0)
    assert model.calls[-1][2]['skills'] == {'directory' : '/nowhere', 'timeout' : 5}

    # no skills configured : the skills of the state are ignored
    model  = RecordingModel()
    target = LLMTarget(model, memory = memory)
    target.open_scenario('s', state = state)
    target.send('hello', now = 1000.0)
    assert 'skills' not in model.calls[-1][2] and target._skills_dir is None

def test_llm_target_gives_its_tools_the_skills_of_the_scenario(tmp_path):
    """ A scenario enabling a tool : the skills of its requests on the temporary repository of the scenario (even
        without skills in its state), never the folders of the configuration — the tool as configured """
    import os

    from models.nlu.evaluation import LLMTarget

    target = LLMTarget(
        RecordingModel(), memory = {'cards' : {'writer' : False}}, skills = {'repository' : str(tmp_path / 'prod'), 'timeout' : 5},
        tools = [{'tool' : 'create_skill', 'policy' : {}}]
    )
    target.open_scenario('s', state = {'tools' : ['create_skill']})
    assert target._tools == [{'tool' : 'create_skill', 'policy' : {}}]
    params = target._turn_params()
    repository = params['skills']['repository']
    assert repository != str(tmp_path / 'prod') and params['skills']['timeout'] == 5 and params['tools'] == target._tools
    assert os.path.isdir(os.path.join(repository, 'skills'))
    target.close_scenario()
    assert not os.path.exists(repository)

def test_llm_target_plays_several_conversations_of_one_agent():
    """ A scenario of several conversations : a temporary agent directory shared by its conversations (persisted there,
        removed with the scenario), the user of each session, the shared seed of the `cards` memory """
    import os

    from models.nlu.evaluation import LLMTarget

    state  = {'shared' : {'public' : [{'name' : 'agent', 'content' : '- Aime l\'automne.', 'aliases' : []}]}}
    model  = RecordingModel()
    target = LLMTarget(model, memory = {'cards' : {'store' : 'conversation'}})
    target.open_scenario('s', state = state, conversations = ['a', 'b'])
    agent_dir = target._agent_dir
    assert os.path.isdir(agent_dir)

    target.open_session(1000.0, conversation = 'a', user = 'anna')
    target.send('hello', now = 1000.0)
    target.open_session(2000.0, conversation = 'b', user = 'pazu')
    target.send('hello', now = 2000.0)
    target.open_session(3000.0, conversation = 'a', user = 'anna')
    target.send('again', now = 3000.0)

    convs = [kwargs['conv'] for _, _, kwargs in model.calls]
    assert [conv.id for conv in convs] == ['s.a', 's.b', 's.a'] and convs[0] is convs[2]
    assert all(conv.directory == agent_dir for conv in convs)
    assert [kwargs['user'] for _, _, kwargs in model.calls] == ['anna', 'pazu', 'anna']
    assert model.calls[0][2]['memory']['cards']['seed'] == {'cards' : [], 'agenda' : [], 'shared' : state['shared']}

    target.close_scenario()
    assert not os.path.exists(agent_dir)
    with pytest.raises(ValueError):
        target.open_scenario('t')
        target.open_session(1000.0, conversation = 'a')


# --- rooms : heard turns, authors --------------------------------------------------------------

def test_a_room_is_played_with_its_heard_turns(make_llm):
    """ A room on a fake `BaseLLM` : the heard turns go through `BaseLLM.observe` (a heard turn before the first turn of
        the session is dropped : the agent is not active yet), each turn with its author, the conversation a `group` """
    from models.nlu.evaluation import LLMTarget
    from models.nlu.evaluation.runner import play_scenario
    from models.nlu.evaluation.scenario import parse_scenario

    scenario = parse_scenario({'id' : 'fr.group.demo', 'sessions' : [{'time' : 1000.0, 'kind' : 'group', 'turns' : [
        {'user' : 'Bonjour à tous', 'speaker' : 'Haku', 'heard' : True},
        {'user' : 'Salut Totoro', 'speaker' : 'Nausicaä'},
        {'user' : 'Tu as vu le match ?', 'speaker' : 'Haku', 'heard' : True},
        {'user' : 'Totoro, et toi ?', 'speaker' : 'Nausicaä'}
    ]}]})
    llm    = make_llm()
    target = LLMTarget(llm, _add_prompts = False, max_new_tokens = 8)
    conv   = {}
    original = target.close_session
    def close_session():
        conv['conv'] = target._conv
        return original()
    target.close_session = close_session

    record = play_scenario(target, scenario)

    turns = record.sessions[0].turns
    assert [(t.heard, t.scripted, t.predicted is None) for t in turns] == [
        (True, True, True), (False, False, False), (True, True, True), (False, False, False)
    ]
    assert [t.surface['heard'] for t in (turns[0], turns[2])] == [
        {'heard' : False, 'reason' : 'no_session'}, {'heard' : True, 'reason' : None}
    ]
    session = conv['conv'].get_session(conv['conv'].last_session)
    assert conv['conv'].kind == 'group'
    assert [(m.role, m.user, m.heard) for m in session.messages if m.role == 'user'] == [
        ('user', 'Nausicaä', False), ('user', 'Haku', True), ('user', 'Nausicaä', False)
    ]


def test_the_templates_of_an_experiment_are_found_next_to_it(tmp_path):
    from models.nlu.evaluation.runner import load_experiment

    (tmp_path / 'persona.yaml').write_text('{}')
    path = tmp_path / 'exp.yaml'
    path.write_text('name: demo\ntemplates: [persona.yaml, other.yaml]\n')
    assert load_experiment(str(path)) == {'name' : 'demo', 'templates' : [str(tmp_path / 'persona.yaml'), 'other.yaml']}


@pytest.mark.parametrize('final_close, probes, scripted, dropped', [
    (True,  False, False, False),       # the default : every session closed
    (False, False, False, True),
    (False, True,  False, False),       # the probes read the cards written by the close
    (False, False, True,  False)        # no answer : what is written is what is played for
])
def test_the_last_session_is_dropped_when_nothing_reads_its_close(final_close, probes, scripted, dropped):
    from models.nlu.evaluation.runner import play_scenario
    from models.nlu.evaluation.scenario import parse_scenario

    class DroppingTarget(EchoTarget):
        n_dropped = 0
        def drop_session(self):
            self.n_dropped += 1
            return {'surface' : {'dropped' : True}}

    turn     = {'user' : 'Bonjour', 'assistant' : 'Salut !'} if scripted else 'Bonjour'
    scenario = parse_scenario({
        'id' : 'fr.demo.close', 'sessions' : [{'time' : 1000.0, 'turns' : ['Un']}, {'time' : 90000.0, 'turns' : [turn]}],
        ** ({'probes' : [{'test' : 'created', 'label' : 'une fiche', 'match' : 'jiji'}]} if probes else {})
    })
    target = DroppingTarget()
    target.final_close = final_close

    record = play_scenario(target, scenario)
    assert (target.closed, target.n_dropped) == ((1, 1) if dropped else (2, 0))
    assert record.sessions[-1].close_surface.get('dropped', False) is dropped


def test_llm_target_drops_a_session_without_closing_it(tmp_path):
    from models.nlu.evaluation import LLMTarget
    from models.nlu.evaluation.targets import build_target

    model  = RecordingModel()
    target = build_target({'roles' : {'conversation' : {'model' : 'fake'}}, 'final_close' : False}, model = model)
    assert target.meta['final_close'] is False and 'final_close' not in LLMTarget(model).meta

    target.open_session(1000.0)
    target.send('question', now = 1000.0)
    assert target.drop_session() == {'surface' : {'dropped' : True}}
    target.close_scenario()
    assert [call[0] for call in model.calls] == ['infer']

    # the agent kept after the run : its cards are read, the session is closed
    target = LLMTarget(model, keep = str(tmp_path), final_close = False)
    target.open_session(1000.0)
    target.send('question', now = 1000.0)
    target.drop_session()
    assert model.calls[-1][0] == 'close_session'
