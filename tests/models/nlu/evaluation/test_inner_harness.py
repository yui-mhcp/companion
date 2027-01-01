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

""" The inner conversations in the evaluation harness : the turns of a scenario played in the inner conversation a call
opened (`inner`), its actions (an event, the files its agent writes, the resumption), the tools a scenario enables
(`state.tools`), the `roles` of a session, and what the artifact records of them (`TurnRecord.inner_id / action`, the
transcript of the judge). """

import os

import pytest

from models.nlu.conversations import InnerPolicy
from models.nlu.evaluation import RunArtifact, ScenarioRecord, SessionRecord, TurnRecord
from models.nlu.evaluation.axes.axis import render_transcript
from models.nlu.evaluation.runner import play_scenario
from models.nlu.evaluation.scenario import Anchor, parse_scenario
from models.nlu.evaluation.targets import LLMTarget
from models.nlu.tools import InnerTool

from .._helpers import build_fake_tool_llm


class Workshop(InnerTool):
    """ A workshop whose name is the folder its agent wrote in its workspace """
    name    = 'workshop'
    key     = 'name'
    place   = 'A workshop.'
    policy  = InnerPolicy(agents = ('agent:coder', ), approve_close = ('admin', ))

    def __init__(self, root, ** kwargs):
        super().__init__(** kwargs)
        self.root = root

    def call(self, name : str = None):
        return self.open_inner(name = name)

    def workspace(self, ctx):
        return os.path.join(self.root, ctx.inner.inner_id)

    def inner_name(self, ctx):
        folder = self.workspace(ctx)
        names  = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
        return super().inner_name(ctx) or (names[0] if names else None)

    def deliver(self, ctx):
        return {'made' : ctx.inner.name}

def call_xml(_function, ** arguments):
    parameters = ''.join('<parameter={}>\n{}\n</parameter>\n'.format(k, v) for k, v in arguments.items())
    return '<tool_call>\n<function={}>\n{}</function>\n</tool_call>'.format(_function, parameters)

SCENARIO = {
    'id' : 'fr.create.x', 'timezone' : 'Europe/Paris', 'state' : {'tools' : ['workshop']},
    'sessions' : [{
        'time' : '2026-12-15T10:00:00', 'kind' : 'dm', 'roles' : {'admin' : ['Howl']}, 'turns' : [
            'Apprends la météo.',
            {'user' : 'Plan : Open-Meteo.', 'speaker' : 'Coder', 'speaker_id' : 'agent:coder', 'heard' : True, 'inner' : True},
            {'files' : {'from' : '_made/weather', 'as' : 'weather'}},
            {'user' : 'Totoro, essaie.', 'inner' : True, 'speaker' : 'Howl'},
            {'event' : 'approve_close', 'by' : 'Howl', 'by_name' : 'Howl', 'reason' : 'parfait'},
            {'resume' : True}
        ]
    }],
    'evaluations' : [{'id' : 'back', 'axis' : 'answer_correctness', 'anchor' : {'session' : 0, 'turn' : 5}, 'gold_answer' : 'x'}]
}

def test_a_scenario_of_an_inner_conversation_is_parsed():
    scenario = parse_scenario(SCENARIO, filename = '/data/fr/create/x.yaml')
    sess = scenario.sessions[0]
    assert sess.inner_turns == [False, True, True, True, True, True] and sess.roles == {'admin' : ['Howl']}
    assert sess.action(2) == {'kind' : 'files', 'path' : os.path.normpath('/data/fr/create/_made/weather'), 'as' : 'weather'}
    assert sess.action(4)['event'] == 'approve_close' and sess.is_heard(4)
    assert sess.action(5) == {'kind' : 'resume'} and not sess.is_heard(5)
    assert scenario.state['tools'] == ['workshop']
    with pytest.raises(ValueError):
        parse_scenario({** SCENARIO, 'sessions' : [{'time' : '2026-12-15T10:00:00', 'turns' : [{'event' : 'x', 'files' : {}}]}]})
    with pytest.raises(ValueError):
        parse_scenario({** SCENARIO, 'sessions' : [{'time' : '2026-12-15T10:00:00', 'turns' : [{'resume' : True, 'by' : 'x'}]}]})
    with pytest.raises(ValueError):
        parse_scenario({** SCENARIO, 'state' : {'tools' : 'workshop'}})

def test_a_scenario_of_an_inner_conversation_is_played(tmp_path, make_llm):
    made = tmp_path / 'scenarios' / '_made' / 'weather'
    made.mkdir(parents = True)
    (made / 'SKILL.md').write_text('x')
    scenario = parse_scenario(SCENARIO, filename = str(tmp_path / 'scenarios' / 'x.yaml'))

    model = build_fake_tool_llm()
    model.model.reply_text = ['Je lance un atelier.' + call_xml('workshop'), 'Il fait beau.', 'Appris !']
    tool   = Workshop(str(tmp_path / 'work'))
    target = LLMTarget(model, tools = [tool], user = 'Howl')
    assert target.meta['tools'] == ['workshop']
    record = play_scenario(target, scenario)

    turns = record.sessions[0].turns
    assert turns[0].surface['inner']['inner_id'] == 'workshop-1' and turns[0].inner_id is None
    assert [turn.inner_id for turn in turns[1 : 5]] == ['workshop-1'] * 4
    assert turns[1].heard and turns[1].surface['heard']['heard'] and turns[1].speaker == 'Coder'
    assert (tmp_path / 'work' / 'workshop-1' / 'weather' / 'SKILL.md').is_file()
    assert turns[3].predicted == 'Il fait beau.' and turns[3].speaker == 'Howl'
    assert turns[4].surface['status'] == 'delivered' and turns[4].surface['name'] == 'weather'
    assert turns[4].action == {'kind' : 'event', 'event' : 'approve_close', 'by' : 'Howl', 'by_name' : 'Howl', 'reason' : 'parfait'}
    assert turns[5].predicted == 'Appris !' and turns[5].surface['resumed']['status'] == 'delivered'
    # the session is closed once resumed
    assert 'suspended' not in record.sessions[0].close_surface

def test_a_turn_without_inner_conversation_is_skipped(tmp_path, make_llm):
    data = {** SCENARIO, 'state' : {}, 'evaluations' : []}
    model = build_fake_tool_llm()
    model.model.reply_text = 'Non.'
    record = play_scenario(LLMTarget(model, user = 'Howl'), parse_scenario(data, filename = str(tmp_path / 'x.yaml')))
    turns = record.sessions[0].turns
    assert [turn.surface.get('skipped', None) for turn in turns[1 :]] == ['no_inner'] * 4 + ['not_suspended']

def test_the_transcript_of_a_inner_conversation():
    turns = [
        TurnRecord(index = 0, query = 'Apprends.', predicted = 'Atelier ouvert.', now = 0.),
        TurnRecord(index = 1, query = 'Plan.', predicted = None, now = 1., heard = True, scripted = True, speaker = 'Coder', inner_id = 'w-1'),
        TurnRecord(index = 2, query = '[approve_close : Howl]', predicted = None, now = 2., heard = True, scripted = True,
                   inner_id = 'w-1', action = {'kind' : 'event', 'event' : 'approve_close'}),
        TurnRecord(index = 3, query = '', predicted = 'Appris !', now = 3., action = {'kind' : 'resume'})
    ]
    record = ScenarioRecord(scenario_id = 'fr.x', scenario_hash = 'h', lang = 'fr', sessions = [SessionRecord(time = 0., turns = turns)])
    lines = render_transcript(record, Anchor(0, 3), include_answer = True).split('\n')
    assert '[in the thread] Coder [not addressed to the assistant]: Plan.' in lines
    assert '[In the thread : [approve_close : Howl]]' in lines
    assert '[The conversation resumes after the thread, with its outcome]' in lines and lines[-1] == 'Assistant: Appris !'

def test_the_inner_conversation_of_a_turn_survives_the_artifact(tmp_path):
    artifact = RunArtifact.create(str(tmp_path / 'run'), experiment = {'name' : 'x'}, target = {'type' : 'llm'})
    turn = TurnRecord(index = 0, query = 'x', predicted = None, now = 0., inner_id = 'w-1', action = {'kind' : 'files', 'as' : 'a'})
    artifact.add(ScenarioRecord(scenario_id = 'fr.x', scenario_hash = 'h', sessions = [SessionRecord(time = 0., turns = [turn])]))
    loaded = RunArtifact.load(str(tmp_path / 'run')).get('fr.x').sessions[0].turns[0]
    assert loaded.inner_id == 'w-1' and loaded.action == {'kind' : 'files', 'as' : 'a'}


def test_a_turn_of_a_suspended_conversation_is_skipped(tmp_path, make_llm):
    data = {** SCENARIO, 'evaluations' : [], 'sessions' : [{** SCENARIO['sessions'][0], 'turns' : [
        'Apprends la météo.', {'user' : 'Plan.', 'speaker' : 'Coder', 'speaker_id' : 'agent:coder', 'heard' : True, 'inner' : True},
        'Tu es là ?'
    ]}]}
    made = tmp_path / 'scenarios'
    made.mkdir()
    model = build_fake_tool_llm()
    model.model.reply_text = ['Je lance un atelier.' + call_xml('workshop'), 'Oui.']
    keep = tmp_path / 'kept'
    target = LLMTarget(model, tools = [Workshop(str(tmp_path / 'work'))], user = 'Howl', keep = str(keep))
    record = play_scenario(target, parse_scenario(data, filename = str(made / 'x.yaml')))
    turns = record.sessions[0].turns
    assert turns[2].surface['skipped'] == 'suspended' and turns[2].predicted is None
    assert record.sessions[0].close_surface['suspended'] == 'workshop-1'
    # the agent of the scenario is kept
    assert (keep / 'fr.create.x' / 'conversations' / 'fr.create.x' / 'inner' / 'workshop-1').is_dir()

def test_the_turns_of_an_inner_conversation_closed_by_the_agent_are_skipped(tmp_path, make_llm):
    """ The agent abandons the inner conversation : the next turns and messages of the inner conversation are skipped,
        the scenario goes on """
    data = {** SCENARIO, 'evaluations' : [], 'sessions' : [{** SCENARIO['sessions'][0], 'turns' : [
        'Apprends la météo.',
        {'user' : 'Totoro, essaie.', 'inner' : True, 'speaker' : 'Howl'},
        {'user' : 'Encore ?', 'inner' : True, 'speaker' : 'Howl'},
        {'user' : 'Plan.', 'speaker' : 'Coder', 'speaker_id' : 'agent:coder', 'heard' : True, 'inner' : True},
        {'resume' : True}
    ]}]}
    model = build_fake_tool_llm()
    model.model.reply_text = ['Je lance un atelier.' + call_xml('workshop'), 'Non.' + call_xml('abandon', reason = 'x'), 'Repris.']
    target = LLMTarget(model, tools = [Workshop(str(tmp_path / 'work'))], user = 'Howl')
    record = play_scenario(target, parse_scenario(data, filename = str(tmp_path / 'x.yaml')))
    turns = record.sessions[0].turns
    assert [turn.surface.get('skipped', None) for turn in turns[2 : 4]] == ['inner_closed'] * 2
    assert turns[4].surface['resumed']['status'] == 'abandoned'

def _image(path, color = (200, 30, 30)):
    from PIL import Image

    path.parent.mkdir(parents = True, exist_ok = True)
    Image.new('RGB', (64, 48), color).save(str(path))
    return path

def _with_image(image):
    turns = list(SCENARIO['sessions'][0]['turns'])
    turns[3] = {** turns[3], 'image' : image}
    return {** SCENARIO, 'sessions' : [{** SCENARIO['sessions'][0], 'turns' : turns}]}

def test_the_images_of_a_turn_are_parsed(tmp_path):
    """ An image is a path relative to the scenario (one or several), a generated turn only, hashed by its content """
    image = _image(tmp_path / 'scenarios' / '_images' / 'tenue.png')
    filename = str(tmp_path / 'scenarios' / 'x.yaml')
    scenario = parse_scenario(_with_image('_images/tenue.png'), filename = filename)
    sess = scenario.sessions[0]
    assert sess.images_of(3) == [str(image)] and sess.images_of(0) is None
    assert 'image' not in sess.labels[3]
    assert parse_scenario(_with_image(['_images/tenue.png'] * 2), filename = filename).sessions[0].images_of(3) == [str(image)] * 2
    assert parse_scenario(SCENARIO, filename = filename).sessions[0].images == []

    _image(image, color = (30, 30, 200))
    assert parse_scenario(_with_image('_images/tenue.png'), filename = filename).hash != scenario.hash

    with pytest.raises(ValueError):
        parse_scenario(_with_image('_images/absente.png'), filename = filename)
    heard = _with_image('_images/tenue.png')
    heard['sessions'][0]['turns'][1] = {** heard['sessions'][0]['turns'][1], 'image' : '_images/tenue.png'}
    with pytest.raises(ValueError):
        parse_scenario(heard, filename = filename)

def test_the_images_of_a_turn_are_sent_and_recorded(tmp_path, make_llm):
    """ The images of a turn are items of its message (as the bots give them), named in its record and in the
        transcript of the judge """
    image = _image(tmp_path / 'scenarios' / '_images' / 'tenue.png')
    data  = {** SCENARIO, 'state' : {}, 'evaluations' : [], 'sessions' : [{** SCENARIO['sessions'][0], 'turns' : [
        {'user' : 'Regarde ma tenue.', 'image' : '_images/tenue.png'}
    ]}]}
    model = build_fake_tool_llm()
    model.model.reply_text = 'Jolie !'
    messages, infer = [], model.infer
    def recording(* args, ** kwargs):
        output = infer(* args, ** kwargs)
        messages.extend(m for m in output['session'].messages if m.role == 'user')
        return output
    model.infer = recording
    record = play_scenario(LLMTarget(model, user = 'Howl'), parse_scenario(data, filename = str(tmp_path / 'scenarios' / 'x.yaml')))

    turn = record.sessions[0].turns[0]
    assert turn.images == ['tenue.png'] and turn.predicted == 'Jolie !'
    items = [item for m in messages for item in (m.content if isinstance(m.content, list) else []) if isinstance(item, dict)]
    assert [item.get('image', None) for item in items if item.get('type', None) == 'image'] == [str(image)]
    lines = render_transcript(record, Anchor(0, 0)).split('\n')
    assert 'User: Regarde ma tenue. [image : tenue.png]' in lines

def test_the_images_of_a_turn_survive_the_artifact(tmp_path):
    artifact = RunArtifact.create(str(tmp_path / 'run'), experiment = {'name' : 'x'}, target = {'type' : 'llm'})
    turn = TurnRecord(index = 0, query = 'x', predicted = 'y', now = 0., images = ['a.png'])
    artifact.add(ScenarioRecord(scenario_id = 'fr.x', scenario_hash = 'h', sessions = [SessionRecord(time = 0., turns = [turn])]))
    assert RunArtifact.load(str(tmp_path / 'run')).get('fr.x').sessions[0].turns[0].images == ['a.png']

def test_a_scenario_changes_the_spec_of_a_configured_tool(make_llm):
    """ `state.tools` : a name (the configured spec), or `{tool : name, ** kwargs}` (the configured spec with `kwargs`
        over it, e.g. targets without network) — never an instance """
    model = build_fake_tool_llm()
    spec  = {'tool' : 'post', 'targets' : [{'target' : 'bluesky', 'handle' : 'x'}], 'place' : 'p'}
    target = LLMTarget(model, tools = [spec, Workshop('/tmp')])
    assert target._scenario_tools({'tools' : ['post']}) == [spec]
    assert target._scenario_tools({'tools' : [{'tool' : 'post', 'targets' : ['manual']}]}) == [
        {'tool' : 'post', 'targets' : ['manual'], 'place' : 'p'}
    ]
    assert target._scenario_tools({'tools' : [{'tool' : 'post'}]}) == [spec]
    with pytest.raises(ValueError):
        target._scenario_tools({'tools' : [{'tool' : 'workshop', 'root' : '/x'}]})
    with pytest.raises(ValueError):
        target._scenario_tools({'tools' : [{'tool' : 'absent'}]})

    state = parse_scenario({** SCENARIO, 'state' : {'tools' : [{'tool' : 'post', 'targets' : ['manual']}]}}).state
    assert state['tools'] == [{'tool' : 'post', 'targets' : ['manual']}]
    with pytest.raises(ValueError):
        parse_scenario({** SCENARIO, 'state' : {'tools' : [{'targets' : ['manual']}]}})
