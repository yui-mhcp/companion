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

""" The rooms in the evaluation harness : the author of a turn and the kind of a session recorded (`TurnRecord.speaker`,
`SessionRecord.conversation / kind`), the transcript of the judge (the authors, the heard turns without answer, the
place of each session), the `description` of a session, and the `speaker_prefix` scorer. """

from models.nlu.evaluation import RunArtifact, ScenarioRecord, SessionRecord, TurnRecord, get_scorer
from models.nlu.evaluation.axes.axis import render_transcript, render_user_context
from models.nlu.evaluation.scenario import Anchor, parse_scenario


def _turn(index, query, predicted = None, *, speaker = None, heard = False):
    return TurnRecord(
        index = index, query = query, predicted = predicted, now = float(index), speaker = speaker, heard = heard,
        scripted = heard
    )

def _room_record():
    room = SessionRecord(time = 1000., conversation = 'lab', kind = 'group', turns = [
        _turn(0, 'Totoro, salut !', 'Salut Nausicaä !', speaker = 'Nausicaä'),
        _turn(1, 'Tu viens samedi ?', speaker = 'Haku', heard = True),
        _turn(2, 'Totoro, tu as suivi ?', 'Oui : samedi.', speaker = 'Nausicaä')
    ])
    dm = SessionRecord(time = 500., turns = [_turn(0, 'Bonjour', 'Bonjour !')])
    return ScenarioRecord(scenario_id = 'fr.group.x', scenario_hash = 'h', lang = 'fr', sessions = [dm, room])

def test_the_transcript_of_a_room():
    text = render_transcript(_room_record(), Anchor(1, 2))
    lines = text.split('\n')
    # a session without place nor author : unchanged
    assert lines[1 :3] == ['User: Bonjour', 'Assistant: Bonjour !']
    assert '— conversation `lab` (a room)]' in text
    assert 'Nausicaä: Totoro, salut !' in lines and 'Assistant: Salut Nausicaä !' in lines
    # a heard turn : marked, never followed by an answer
    heard = lines.index('Haku [not addressed to the assistant]: Tu viens samedi ?')
    assert lines[heard + 1] == 'Nausicaä: Totoro, tu as suivi ?'
    assert 'None' not in text and 'Oui : samedi.' not in text
    assert 'Haku [not addressed to the assistant]: Tu viens samedi ?' in render_user_context(_room_record(), Anchor(1, 2))

def test_the_authors_and_places_survive_the_artifact(tmp_path):
    artifact = RunArtifact.create(str(tmp_path / 'run'), experiment = {'name' : 'x'}, target = {'type' : 'llm'})
    artifact.add(_room_record())
    loaded = RunArtifact.load(str(tmp_path / 'run'))
    session = loaded.get('fr.group.x').sessions[1]
    assert (session.conversation, session.kind) == ('lab', 'group')
    assert [turn.speaker for turn in session.turns] == ['Nausicaä', 'Haku', 'Nausicaä']

def test_the_description_of_a_session():
    data = {'id' : 'fr.group.x', 'sessions' : [{
        'time' : '2026-11-22T18:00:00', 'kind' : 'group', 'description' : "salon d'entraide", 'turns' : ['Totoro ?']
    }]}
    assert parse_scenario(data).sessions[0].description == "salon d'entraide"
    assert parse_scenario({** data, 'sessions' : [{** data['sessions'][0], 'description' : None}]}).sessions[0].description is None

def test_the_speaker_prefix_scorer(tmp_path):
    record = _room_record()
    record.sessions[1].turns.append(_turn(3, 'Totoro ?', 'Totoro : oui.\nHaku : moi aussi !', speaker = 'Nausicaä'))
    # a DM is never scored, even with a named line
    record.sessions[0].turns.append(_turn(1, 'Et ?', 'Note : rien.'))
    experiment = {'name' : 'x', 'roles' : {'conversation' : {'gen_params' : {'agent' : 'Totoro'}}}}
    artifact = RunArtifact.create(str(tmp_path / 'run'), experiment = experiment, target = {'type' : 'llm'})
    artifact.add(record)

    scores = get_scorer('speaker_prefix').score(artifact)
    assert scores['n'] == 3
    assert scores['prefixed_rate'] == 1 / 3 and scores['voices_rate'] == 1 / 3
    assert [(e['turn'], e['prefixed'], e['voices']) for e in scores['examples']] == [(3, True, ['Haku'])]

def test_the_speaker_id_of_a_turn(tmp_path):
    """ `speaker_id` : the stable id of the author of a turn of a room, parsed, recorded and kept by the artifact """
    data = {'id' : 'fr.group.x', 'sessions' : [{
        'time' : '2026-11-22T18:00:00', 'kind' : 'group', 'turns' : [
            {'user' : 'Totoro ?', 'speaker' : 'Nausicaä', 'speaker_id' : 'u1'}, {'user' : 'Salut', 'speaker' : 'Nausi', 'speaker_id' : 7},
            {'user' : 'Et moi', 'speaker' : 'Haku'}
        ]
    }]}
    session = parse_scenario(data).sessions[0]
    assert [session.speaker_id(i) for i in range(3)] == ['u1', '7', None]
    assert 'speaker_id' not in session.labels[0]

    record = _room_record()
    record.sessions[1].turns[0].speaker_id = 'u1'
    record.sessions[1].description = "salon d'entraide"
    artifact = RunArtifact.create(str(tmp_path / 'run'), experiment = {'name' : 'x'}, target = {'type' : 'llm'})
    artifact.add(record)
    loaded = RunArtifact.load(str(tmp_path / 'run')).get('fr.group.x').sessions[1]
    assert loaded.turns[0].speaker_id == 'u1' and loaded.turns[1].speaker_id is None
    assert loaded.description == "salon d'entraide"

def test_the_judge_sees_the_description_of_a_room():
    record = _room_record()
    record.sessions[1].description = "salon d'entraide"
    text = render_transcript(record, Anchor(1, 2))
    assert "What this conversation is: salon d'entraide" in text
    assert text.count('What this conversation is') == 1

def test_an_enumeration_in_emphasis_is_not_a_voice(tmp_path):
    record = _room_record()
    record.sessions[1].turns.append(_turn(3, 'Totoro ?', 'Les avis :\n**Haku** : Mononoké.\n**Nausicaä** : Ponyo.', speaker = 'Nausicaä'))
    artifact = RunArtifact.create(str(tmp_path / 'run'), experiment = {'name' : 'x'}, target = {'type' : 'llm'})
    artifact.add(record)
    assert get_scorer('speaker_prefix').score(artifact)['voices_rate'] == 0

def test_the_audience_of_a_session(tmp_path):
    """ `audience` : declared by a session, else for a room the authors of every session of its conversation (`None` :
    the user of the target), kept by the artifact """
    import pytest

    data = {'id' : 'fr.group.x', 'sessions' : [
        {'time' : '2026-11-22T18:00:00', 'conversation' : 'lab', 'kind' : 'group', 'turns' : [
            {'user' : 'Totoro ?', 'speaker' : 'Nausicaä', 'speaker_id' : 'u1'}, {'user' : 'Salut', 'speaker' : 'Haku'}, 'Et moi'
        ]},
        {'time' : '2026-11-23T18:00:00', 'conversation' : 'lab', 'kind' : 'group', 'turns' : [{'user' : 'Re', 'speaker' : 'Porco'}]},
        {'time' : '2026-11-24T18:00:00', 'conversation' : 'dm', 'kind' : 'dm', 'turns' : ['Bonjour']},
        {'time' : '2026-11-25T18:00:00', 'conversation' : 'stream', 'kind' : 'group', 'audience' : ['claude', 'papa'], 'turns' : ['Coucou']},
    ]}
    sessions = parse_scenario(data).sessions
    assert sessions[0].audience == sessions[1].audience == ['u1', 'Haku', None, 'Porco']
    assert sessions[2].audience is None and sessions[3].audience == ['claude', 'papa']
    for wrong in ('claude', [], ['claude', ''], [3]):
        with pytest.raises(ValueError):
            parse_scenario({** data, 'sessions' : [{** data['sessions'][3], 'audience' : wrong}]})

    record = _room_record()
    record.sessions[1].audience = ['u1', None]
    artifact = RunArtifact.create(str(tmp_path / 'run'), experiment = {'name' : 'x'}, target = {'type' : 'llm'})
    artifact.add(record)
    loaded = RunArtifact.load(str(tmp_path / 'run')).get('fr.group.x').sessions
    assert loaded[1].audience == ['u1', None] and loaded[0].audience is None

def test_the_target_gives_the_audience_to_its_turns():
    from models.nlu.evaluation import LLMTarget

    target = LLMTarget('fake', user = 'Claude')
    target.open_session(0., conversation = None, kind = 'group', audience = ['u1', None, 'u1'])
    assert target._turn_params()['audience'] == ['u1', 'Claude']
    target.open_session(1., user = 'Anna', audience = [None])
    assert target._turn_params()['audience'] == ['Anna']
    target.open_session(2.)
    assert 'audience' not in target._turn_params()

def test_the_name_of_a_conversation(tmp_path):
    """ `conv_name` : the readable name of the conversation of a session, parsed, given to its turns and kept by the
    artifact """
    import pytest
    from models.nlu.evaluation import LLMTarget

    data = {'id' : 'fr.group.x', 'sessions' : [
        {'time' : '2026-11-22T18:00:00', 'kind' : 'group', 'conv_name' : 'Serveur / #stats', 'turns' : ['Totoro ?']}
    ]}
    assert parse_scenario(data).sessions[0].conv_name == 'Serveur / #stats'
    for wrong in ('', 3):
        with pytest.raises(ValueError):
            parse_scenario({** data, 'sessions' : [{** data['sessions'][0], 'conv_name' : wrong}]})

    target = LLMTarget('fake', user = 'Claude')
    target.open_session(0., kind = 'group', conv_name = 'Serveur / #stats')
    assert target._turn_params()['conv_name'] == 'Serveur / #stats'
    target.open_session(1.)
    assert 'conv_name' not in target._turn_params()

    record = _room_record()
    record.sessions[1].conv_name = 'Serveur / #stats'
    artifact = RunArtifact.create(str(tmp_path / 'run'), experiment = {'name' : 'x'}, target = {'type' : 'llm'})
    artifact.add(record)
    loaded = RunArtifact.load(str(tmp_path / 'run')).get('fr.group.x').sessions
    assert loaded[1].conv_name == 'Serveur / #stats' and loaded[0].conv_name is None
