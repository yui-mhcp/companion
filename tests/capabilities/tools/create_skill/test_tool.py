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

""" The atelier of the skills (``CreateSkill``) on the library the model gives it : its name (its argument, else the
``SKILL.md`` of its folder, never an active skill it was not opened on), its folder of ``beta`` (made, an active skill
copied into it), its preview (the difference with the active skill), its delivery (the name checked, its tests and those
of the active skills, the copy in place, its folder removed) and its refusals, its outcome and its output ; without
library, nothing to work in. Every hook receives the context of its inner conversation (``InnerContext``). """

import os
import sys

import pytest

from models.nlu.conversations import InnerConversation
from models.nlu.tools import Closing, DeliveryRefused, InnerContext, ToolError, capture_effects, register_packages, tool_from_spec
from models.nlu.tools.skills import SkillError, SkillLibrary, beta_key, check_name, content_version, types_note
from models.nlu.tools.inner import succeeded
from capabilities.tools.create_skill import CreateSkill
from capabilities.tools.create_skill.tool import _TEXTS

from tests.models.nlu.tools.skills._helpers import ECHO_TEST, runs_skills, write_skill


FAILING_TEST = '''
def test_fails():
    assert False
'''

def _tool(tmp_path, ** kwargs):
    library = SkillLibrary(str(tmp_path / 'skills'), python = sys.executable)
    return CreateSkill(test_timeout = 60, ** kwargs).provided(skills = library)

def _inner(inner_id = 'create_skill-1', name = None, arguments = None):
    return InnerConversation(
        parent = 'dm', inner_id = inner_id, name = name,
        opener = {'kind' : 'tool', 'tool' : 'create_skill', 'arguments' : dict(arguments or {})}
    )

class _Context(InnerContext):
    """ A context whose tools called since the opening are given (`called`) """
    called  = frozenset()

    @property
    def calls(self):
        return set(self.called)

def _ctx(inner, lang = 'en', calls = ()):
    ctx = _Context(inner, lang = lang)
    ctx.called = frozenset(calls)
    return ctx

def _output(tool, result, *, inner_id = None, lang = 'en', ** kwargs):
    return tool.output(_ctx(_inner(name = inner_id), lang), Closing(result = result, ** kwargs))

def _workspace(tmp_path, inner):
    return tmp_path / 'skills' / 'beta' / beta_key(inner.id)


def test_the_call_checks_the_name(tmp_path):
    tool = _tool(tmp_path)
    with capture_effects() as effects:
        tool(name = ' get_weather ')
    assert effects[0].arguments == {'name' : 'get_weather'}
    with capture_effects() as effects:
        tool(name = 'create_skill-3')
    assert effects[0].arguments == {'name' : 'create_skill-3'}
    for name in ('Get Weather', 'read', '1x'):
        with capture_effects():
            with pytest.raises(ToolError) as error:
                tool(name = name)
        assert error.value.code == 'invalid_name'

def test_a_configured_workshop(tmp_path):
    """ Found by its name once the package of the tools of the application is registered : a name no skill may take """
    register_packages('capabilities.tools')
    with pytest.raises(SkillError):
        check_name('create_skill')
    tool = tool_from_spec({
        'tool' : 'create_skill', 'policy' : {'agents' : ['agent:claude']}, 'place' : {'fr' : 'Un atelier.'}
    })
    assert isinstance(tool, CreateSkill) and tool.policy.agents == ('agent:claude', )
    assert tool.describe(_ctx(_inner(), 'fr')) == 'Un atelier.' and tool.key == 'name'

def test_a_workshop_without_library(tmp_path):
    """ The library is given by the model : without it, no folder, nothing for its agents, nothing to deliver — a copy
        holds it, the configured tool never does """
    tool  = CreateSkill()
    inner = _inner(name = 'echo')
    assert tool.requires == ('skills', ) and tool.provided(skills = None) is tool
    assert tool.workspace(_ctx(inner)) is None and tool.agent_resources(_ctx(inner)) is None and tool.preview(_ctx(inner)) is None
    assert 'echo' in _refusal(tool, inner, 'no_skill')
    provided = _tool(tmp_path)
    assert provided.skills is not None and CreateSkill.skills is None

def test_the_name_of_a_workshop(tmp_path):
    tool  = _tool(tmp_path)
    inner = _inner()
    assert tool.inner_name(_ctx(inner)) is None
    assert tool.inner_name(_ctx(_inner(arguments = {'name' : None}))) is None

    # the skill written in its folder names it
    write_skill(_workspace(tmp_path, inner), 'weather')
    assert tool.inner_name(_ctx(inner)) == 'weather'
    # never the name of an active skill it was not opened on
    write_skill(tmp_path / 'skills', 'weather')
    assert tool.inner_name(_ctx(inner)) is None
    # its argument when it is an active skill (an evolution), else a suggestion only
    assert tool.inner_name(_ctx(_inner(inner_id = 'create_skill-2', arguments = {'name' : 'weather'}))) == 'weather'
    suggested = _inner(inner_id = 'create_skill-3', arguments = {'name' : 'rain'})
    assert tool.inner_name(_ctx(suggested)) is None
    write_skill(_workspace(tmp_path, suggested), 'get_rain')
    assert tool.inner_name(_ctx(suggested)) == 'get_rain'

def test_a_workshop_closed_without_skill_takes_its_suggestion(tmp_path):
    tool  = _tool(tmp_path)
    inner = _inner(arguments = {'name' : 'train_times'})
    inner.status = 'interrupted'
    assert tool.inner_name(_ctx(inner)) == 'train_times'
    # a skill written prevails, no suggestion leaves it without name
    write_skill(_workspace(tmp_path, inner), 'trains')
    assert tool.inner_name(_ctx(inner)) == 'trains'
    unnamed = _inner(inner_id = 'create_skill-2')
    unnamed.status = 'abandoned'
    assert tool.inner_name(_ctx(unnamed)) is None

def test_the_workspace_of_a_workshop_and_an_active_skill_copied_into_it(tmp_path):
    tool  = _tool(tmp_path)
    write_skill(tmp_path / 'skills', 'echo')
    inner = _inner(name = 'echo')
    assert tool.workspace(_ctx(inner)) == str(_workspace(tmp_path, inner))
    tool.on_open(_ctx(inner))
    assert (_workspace(tmp_path, inner) / 'echo' / 'SKILL.md').is_file()
    # a new workshop : an empty folder
    other = _inner(inner_id = 'create_skill-2', name = 'rain')
    tool.on_open(_ctx(other))
    assert os.listdir(_workspace(tmp_path, other)) == []

def test_the_preview_of_a_workshop(tmp_path):
    tool  = _tool(tmp_path)
    inner = _inner()
    assert tool.preview(_ctx(inner)) is None
    write_skill(_workspace(tmp_path, inner), 'echo', metadata = {'dependencies' : ['requests>=2']})
    preview = tool.preview(_ctx(inner, 'fr')).to_dict()
    assert preview['title'] == _TEXTS['new_skill'].get('fr').format(skill = 'echo')
    facts, diff = preview['blocks']
    assert facts == {'type' : 'facts', 'facts' : [{'label' : _TEXTS['dependencies'].get('fr'), 'values' : ['requests>=2']}]}
    assert diff['type'] == 'diff' and '+++ b/SKILL.md' in diff['text'] and '--- /dev/null' in diff['text']

    # an evolution : the difference with the active skill only
    write_skill(tmp_path / 'skills', 'echo', metadata = {'dependencies' : ['requests>=2']})
    preview = tool.preview(_ctx(_inner(name = 'echo'), 'en')).to_dict()
    assert preview['title'] == _TEXTS['new_version'].get('en').format(skill = 'echo') and preview['blocks'][-1] == {'type' : 'diff', 'text' : ''}

def test_the_review_of_a_workshop(tmp_path):
    """ Its review : its preview, its ``SKILL.md`` as the editable text, and a version following both """
    tool  = _tool(tmp_path)
    inner = _inner()
    assert tool.review(_ctx(inner)) is None and not tool.reviewable(_ctx(inner)) and tool.editable(_ctx(inner)) == []
    folder = write_skill(_workspace(tmp_path, inner), 'echo', metadata = {'permissions' : {'network' : ['example.org']}})
    review = tool.review(_ctx(inner))
    assert tool.reviewable(_ctx(inner))
    assert [fact['warn'] for fact in review['preview']['blocks'][0]['facts']] == [True]
    assert [(field['key'], field['format']) for field in review['editable']] == [('SKILL.md', 'markdown')]
    assert review['editable'][0]['text'] == (folder / 'SKILL.md').read_text(encoding = 'utf-8')
    assert tool.review(_ctx(inner))['version'] == review['version']
    (folder / 'skill.py').write_text('def echo(text : str):\n    return text * 2\n', encoding = 'utf-8')
    assert tool.review(_ctx(inner))['version'] != review['version']

def test_the_edits_of_a_workshop(tmp_path):
    """ Its ``SKILL.md`` edited : checked as a manifest of the same name, then written in its folder """
    from models.nlu.conversations import TurnRefused

    tool  = _tool(tmp_path)
    inner = _inner()
    folder = write_skill(_workspace(tmp_path, inner), 'echo')
    text   = (folder / 'SKILL.md').read_text(encoding = 'utf-8')
    edited = text.replace('description:', 'description: Edited.', 1)
    assert tool.apply_edits(_ctx(inner), {'SKILL.md' : text}) == {}
    diffs  = tool.apply_edits(_ctx(inner), {'SKILL.md' : edited})
    assert list(diffs) == ['SKILL.md'] and '+description: Edited.' in diffs['SKILL.md']
    assert (folder / 'SKILL.md').read_text(encoding = 'utf-8') == edited

    for edits in ({'skill.py' : 'x'}, {'SKILL.md' : 'no front matter'}, {'SKILL.md' : edited.replace('name: echo', 'name: other')}):
        with pytest.raises(TurnRefused) as error:
            tool.apply_edits(_ctx(inner), edits)
        assert error.value.code == 'edits_invalid'
    assert (folder / 'SKILL.md').read_text(encoding = 'utf-8') == edited

@runs_skills
def test_a_delivery(tmp_path):
    tool  = _tool(tmp_path)
    write_skill(tmp_path / 'skills', 'other')
    inner = _inner(name = 'echo')
    folder = write_skill(_workspace(tmp_path, inner), 'echo')
    result = tool.deliver(_ctx(inner, 'en'))
    target = tmp_path / 'skills' / 'echo'
    assert result == {
        'skill' : 'echo', 'new' : True, 'version' : content_version(str(target)), 'call' : result['call'], 'dates' : [],
        'description' : 'Repeats a text.', 'description_fr' : 'Répète un texte.', 'tests' : 'passed'
    }
    # how the agent calls it
    assert result['call'].startswith('echo(text: str')
    # a new version of an active skill
    again = _inner(inner_id = 'create_skill-2', name = 'echo')
    tool.on_open(_ctx(again))
    assert tool.deliver(_ctx(again, 'en'))['new'] is False
    assert (target / 'SKILL.md').is_file() and not _workspace(tmp_path, inner).exists() and not folder.exists()
    assert not [name for name in os.listdir(tmp_path / 'skills') if name.startswith('.echo')]

def _refusal(tool, inner, key, ** kwargs):
    with pytest.raises(DeliveryRefused) as error:
        tool.deliver(_ctx(inner, 'en'))
    return error.value.reason

@runs_skills
def test_the_refusals_of_a_delivery(tmp_path):
    tool = _tool(tmp_path)
    assert _refusal(tool, _inner(), 'unnamed') == _TEXTS['unnamed'].get('en')
    inner = _inner(name = 'echo')
    assert 'echo' in _refusal(tool, inner, 'no_skill')

    # its tests fail : nothing is copied
    write_skill(_workspace(tmp_path, inner), 'echo', test = FAILING_TEST)
    assert 'echo' in _refusal(tool, inner, 'tests') and not (tmp_path / 'skills' / 'echo').exists()

    # an active skill broken by it
    write_skill(_workspace(tmp_path, inner), 'echo', test = ECHO_TEST)
    write_skill(tmp_path / 'skills', 'broken', test = FAILING_TEST)
    assert '`broken`' in _refusal(tool, inner, 'broken') and not (tmp_path / 'skills' / 'echo').exists()

def test_a_renamed_skill_is_refused(tmp_path):
    tool  = _tool(tmp_path)
    inner = _inner(name = 'echo')
    write_skill(_workspace(tmp_path, inner), 'shout')
    reason = _refusal(tool, inner, 'no_skill')
    assert 'echo' in reason

def test_a_new_skill_under_the_name_of_an_active_one(tmp_path):
    """ A workshop not opened on an active skill writes one of the same name : flagged in its preview (a new skill,
        the difference with the active one), refused at its delivery with the reason, the active skill untouched """
    tool  = _tool(tmp_path)
    write_skill(tmp_path / 'skills', 'echo')
    inner = _inner()
    write_skill(_workspace(tmp_path, inner), 'echo', test = ECHO_TEST + '\n# changed\n')
    assert tool.inner_name(_ctx(inner)) is None

    preview = tool.preview(_ctx(inner, 'en')).to_dict()
    note, diff = preview['blocks']
    assert preview['title'] == _TEXTS['new_skill'].get('en').format(skill = 'echo')
    assert note == {'type' : 'note', 'text' : _TEXTS['taken'].get('en').format(skill = 'echo'), 'warn' : True} and '# changed' in diff['text']
    assert _refusal(tool, inner, 'taken') == _TEXTS['taken'].get('en').format(skill = 'echo')
    assert '# changed' not in (tmp_path / 'skills' / 'echo' / 'tests' / 'test_skill.py').read_text()

DAY_CODE = '''
import datetime

def echo(day: datetime.date, today: datetime.date = None) -> str:
    return day
'''

def test_what_the_agent_hears_and_when_it_may_propose_the_delivery(tmp_path):
    """ `notices` : nothing before a skill can be called, then one per skill (keyed by its call, with how its dates are
        written) — `ready` : a skill that can be called and was never called since the opening """
    tool  = _tool(tmp_path)
    inner = _inner()
    assert tool.notices(_ctx(inner, 'fr')) == [] and tool.ready(_ctx(inner, 'fr', calls = set())) is None

    write_skill(_workspace(tmp_path, inner), 'echo', code = DAY_CODE, test = None)
    [notice] = tool.notices(_ctx(inner, 'fr'))
    key, text = notice.key, notice.text
    ready = _TEXTS['ready'].get('fr').format(skill = 'echo', call = 'echo(day: date)')
    assert key == 'skill:echo(day: date)' and text == '[{} {}]'.format(ready, types_note(['date'], 'fr'))
    assert tool.ready(_ctx(inner, 'fr', calls = {'read', 'open', 'skill'})) == _TEXTS['not_tried'].get('fr').format(
        skill = 'echo', call = 'echo(day: date)'
    )
    assert tool.ready(_ctx(inner, 'fr', calls = {'echo'})) is None
    # a delivery proposed without a word : the agent tells how its trial went
    assert tool.finish_prompt(_ctx(inner, 'fr')) == _TEXTS['proposed'].get('fr')

    # its call changes : another key
    write_skill(_workspace(tmp_path, inner), 'echo')
    assert tool.notices(_ctx(inner, 'en'))[0].key.startswith('skill:echo(text: str')
    # a skill that cannot be called is never required
    write_skill(_workspace(tmp_path, inner), 'echo', code = 'def echo(*args):\n    return 1\n')
    assert tool.notices(_ctx(inner, 'fr')) == [] and tool.ready(_ctx(inner, 'fr', calls = set())) is None

def test_the_outcome_and_the_output(tmp_path):
    tool  = _tool(tmp_path)
    inner = _inner()
    assert tool.outcome(_ctx(inner)) == {'skill' : None, 'delivered' : False}
    write_skill(_workspace(tmp_path, inner), 'echo')
    assert tool.outcome(_ctx(inner)) == {'skill' : 'echo', 'delivered' : False}

    result    = {
        'skill' : 'echo', 'new' : True, 'version' : 'abc123', 'call' : 'echo(text: str)', 'description' : 'Repeats.',
        'description_fr' : 'Répète.'
    }
    delivered = _output(tool, result, status = 'delivered', summaries = ['It was made.'], reason = 'thanks',
                                   inner_id = 'echo', lang = 'fr')
    lines     = delivered.split('\n')
    created   = _TEXTS['created'].get('fr').format(skill = 'echo', description = 'répète.')
    use       = _TEXTS['use'].get('fr').format(call = 'echo(text: str)')
    # the summaries, then the skill created and how to call it : the end of the output (no date : no note)
    assert lines[1] == '- It was made.' and lines[-1] == created + ' ' + use
    # never its version, its card, how to open it again, nor what its approver said
    assert 'abc123' not in delivered and 'skill-echo' not in delivered and 'create_skill(' not in delivered
    assert 'thanks' not in delivered
    # how long the session took opens it, with the summaries
    timed   = _output(tool, result, status = 'delivered', summaries = ['It was made.'], duration = 3900, lang = 'fr').split('\n')
    assert timed[0].startswith(succeeded(3900, 'fr') + ' ') and timed[1] == '- It was made.' and timed[-1] == created + ' ' + use
    assert _output(tool, result, status = 'delivered', duration = 3900, lang = 'fr').split('\n') == [succeeded(3900, 'fr'), created + ' ' + use]
    # a skill taking dates : how they are written, after its call
    dated   = _output(tool, {** result, 'call' : 'echo(day: date)', 'dates' : ['date']}, status = 'delivered',
                                 summaries = ['It was made.'], lang = 'fr').split('\n')
    assert dated[-2].endswith(_TEXTS['use'].get('fr').format(call = 'echo(day: date)')) and dated[-1] == types_note(['date'], 'fr')
    updated = _output(tool, {** result, 'new' : False}, status = 'delivered', lang = 'en')
    assert updated.startswith(_TEXTS['updated'].get('en').format(skill = 'echo', description = 'repeats.'))

    stopped = _output(tool, {'skill' : 'echo', 'delivered' : False}, status = 'interrupted', reason = 'Tomorrow.',
                                 lang = 'en')
    assert stopped == _TEXTS['not_created']['interrupted'].get('en').format(skill = '`echo`', reason = ': Tomorrow')
    unnamed = _output(tool, {'skill' : None, 'delivered' : False}, status = 'abandoned', lang = 'en')
    assert unnamed == _TEXTS['not_created']['abandoned'].get('en').format(
        skill = _TEXTS['unnamed_skill'].get('en'), reason = ''
    )


@runs_skills
def test_a_workshop_on_a_repository_of_skills(tmp_path):
    """ A repository : the workshops in its `beta/`, a delivery into its `skills/` (made if needed), the library of the
        agent (its descriptions cached in the agent), the repository and the python given to the agents """
    from models.nlu.tools.skills import CACHE_DIR

    repo  = tmp_path / 'repo'
    agent = tmp_path / 'agent'
    library = SkillLibrary.open({'repository' : str(repo), 'python' : sys.executable}, agent_dir = str(agent))
    tool  = CreateSkill(test_timeout = 60).provided(skills = library)
    inner = InnerConversation(
        parent = 'dm', inner_id = 'create_skill-1', name = 'echo', directory = str(agent),
        opener = {'kind' : 'tool', 'tool' : 'create_skill', 'arguments' : {}}
    )
    assert tool.workspace(_ctx(inner)) == str(repo / 'beta' / beta_key(inner.id))
    assert tool.agent_resources(_ctx(inner)) == {'repository' : str(repo), 'path' : [os.path.dirname(sys.executable)]}

    write_skill(repo / 'beta' / beta_key(inner.id), 'echo')
    assert tool.deliver(_ctx(inner, 'en'))['call'].startswith('echo(')
    assert (repo / 'skills' / 'echo' / 'SKILL.md').is_file() and not (repo / 'beta' / beta_key(inner.id)).exists()
    assert (agent / CACHE_DIR / 'describe.json').is_file()
    SkillLibrary.release(str(repo))

def test_the_folder_of_the_workshops_is_never_delivered_over(tmp_path):
    """ A skill named like the folder of the workshops (in the folder of the skills) is refused : it would replace them """
    library = SkillLibrary(str(tmp_path / 'skills'), beta = 'work', python = sys.executable)
    tool  = CreateSkill(test_timeout = 60).provided(skills = library)
    inner = _inner(name = 'work')
    workspace = tmp_path / 'skills' / 'work' / beta_key(inner.id)
    assert tool.workspace(_ctx(inner)) == str(workspace)
    write_skill(workspace, 'work')
    with pytest.raises(DeliveryRefused):
        tool.deliver(_ctx(inner, 'en'))
    assert (workspace / 'work' / 'SKILL.md').is_file() and tool.agent_resources(_ctx(inner))['repository'] == str(tmp_path / 'skills')
