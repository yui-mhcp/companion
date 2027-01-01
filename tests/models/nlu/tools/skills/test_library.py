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

""" The library of the skills of an agent : its source (a repository of skills, or a folder of skills, its runner), one
library per source and agent (its descriptions cached in the agent), released by folder ; the offer of a turn (the
active skills, those of the folder of a workshop in it only, the unusable ones apart), its tools declared until a memory
presents them (deferred, with their aliases), their dates read from the turn, their calls recorded ; the installation of
a skill (its tests and those of the active skills, then copied in place). """

import os
import sys
import datetime

from types import SimpleNamespace

import pytest

from models.nlu.tools.skills import CACHE_DIR, SkillError, SkillLibrary, beta_key, content_version, relocated_source, skills_folders, source_options

from ._helpers import runs_skills, write_skill

@pytest.fixture(autouse = True)
def _release():
    yield
    SkillLibrary.release()

def _inner(conv_id = 'dm~create_skill-1'):
    return SimpleNamespace(id = conv_id, is_inner = True)

def test_the_folders_of_a_repository_of_skills(tmp_path):
    """ A repository : its skills in `skills/`, its workshops in `beta/` beside them — or a folder of skills, its `beta/`
        in it ; a `beta` given relative to the repository (else to the folder), or anywhere """
    repo = str(tmp_path / 'repo')
    assert skills_folders(repository = repo) == (os.path.join(repo, 'skills'), os.path.join(repo, 'beta'))
    assert skills_folders('active', repository = repo, beta = 'work') == (os.path.join(repo, 'active'), os.path.join(repo, 'work'))
    assert skills_folders(repo) == (repo, os.path.join(repo, 'beta'))
    assert skills_folders(repo, beta = str(tmp_path / 'elsewhere')) == (repo, str(tmp_path / 'elsewhere'))
    assert skills_folders() == (None, None)

def test_the_options_of_a_source(tmp_path):
    repo    = str(tmp_path / 'repo')
    options = source_options({'repository' : repo, 'python' : '~/py', 'timeout' : 5})
    assert options['repository'] == repo and options['directory'] == os.path.join(repo, 'skills')
    assert options['beta'] == os.path.join(repo, 'beta') and options['python'] == os.path.abspath(os.path.expanduser('~/py'))
    assert options['timeout'] == 5 and options['soft_dates']
    assert source_options(str(tmp_path / 'skills'))['beta'] == str(tmp_path / 'skills' / 'beta')
    for value in (None, False, True, {'timeout' : 5}): assert source_options(value) is None
    with pytest.raises(ValueError): source_options({'repository' : repo, 'prefetch' : {}})

def test_one_library_per_source_and_agent(tmp_path):
    repo  = str(tmp_path / 'repo')
    first = SkillLibrary.open({'repository' : repo, 'python' : sys.executable}, agent_dir = str(tmp_path / 'agent'))
    assert SkillLibrary.open({'repository' : repo, 'python' : sys.executable}, agent_dir = str(tmp_path / 'agent')) is first
    assert SkillLibrary.open({'repository' : repo, 'python' : sys.executable, 'timeout' : 3}, agent_dir = str(tmp_path / 'agent')) is not first
    assert SkillLibrary.open({'repository' : repo}, agent_dir = str(tmp_path / 'other')) is not first
    assert first.catalog.cache_dir == str(tmp_path / 'agent' / CACHE_DIR) and first.root == repo
    assert first.runner.python == sys.executable and SkillLibrary.open(None) is None
    # released with the folder holding its skills
    SkillLibrary.release(repo)
    assert SkillLibrary.open({'repository' : repo, 'python' : sys.executable}, agent_dir = str(tmp_path / 'agent')) is not first

def test_the_names_and_the_calls_of_its_skills(tmp_path):
    write_skill(tmp_path / 'skills', 'echo')
    write_skill(tmp_path / 'skills', 'broken', code = 'def echo(*args):\n    return 1\n')
    write_skill(tmp_path / 'skills' / 'beta' / 'w1', 'shout')
    library = SkillLibrary(str(tmp_path / 'skills'), python = sys.executable)
    assert library.names() == {'echo', 'broken'} and library.root == str(tmp_path / 'skills')
    assert library.call_text('echo').startswith('echo(text: str') and library.call_text('broken') is None
    assert library.is_beta('beta') and not library.is_beta('echo')

FAILING_TEST = '''
def test_fails():
    assert False
'''

def test_a_source_relocated(tmp_path):
    """ Its folders replaced by a new repository holding the skills named, its other options kept """
    write_skill(tmp_path / 'source', 'echo')
    write_skill(tmp_path / 'source', 'other')
    repo = str(tmp_path / 'repo')
    options = relocated_source({'directory' : '/x', 'beta' : '/y', 'timeout' : 5}, repo, source = str(tmp_path / 'source'), names = ['echo'])
    assert options == {'timeout' : 5, 'repository' : repo} and os.listdir(os.path.join(repo, 'skills')) == ['echo']
    assert relocated_source('/x', str(tmp_path / 'empty')) == {'repository' : str(tmp_path / 'empty')}

@runs_skills
def test_the_installation_of_a_skill(tmp_path):
    """ Its tests, then those of the other active skills, then copied in place : a `SkillError` names what failed """
    library = SkillLibrary(str(tmp_path / 'skills'), python = sys.executable, timeout = 10)
    work    = tmp_path / 'skills' / 'beta' / 'w1'
    folder  = write_skill(work, 'echo', test = FAILING_TEST)
    with pytest.raises(SkillError) as error:
        library.install(str(folder))
    assert error.value.code == 'tests' and error.value.details['skill'] == 'echo' and 'assert False' in error.value.details['output']

    write_skill(work, 'echo')
    write_skill(tmp_path / 'skills', 'broken', test = FAILING_TEST)
    with pytest.raises(SkillError) as error:
        library.install(str(folder), timeout = 60)
    assert error.value.code == 'broken' and error.value.details['skill'] == 'broken'
    assert not (tmp_path / 'skills' / 'echo').exists()

    write_skill(tmp_path / 'skills', 'broken')
    result = library.install(str(folder), timeout = 60)
    target = tmp_path / 'skills' / 'echo'
    assert result == {
        'skill' : 'echo', 'new' : True, 'version' : content_version(str(target)), 'call' : result['call'], 'dates' : [],
        'description' : 'Repeats a text.', 'description_fr' : 'Répète un texte.'
    } and result['call'].startswith('echo(text: str')
    assert library.install(str(folder), timeout = 60)['new'] is False

    # never over the folder of the workshops
    write_skill(tmp_path / 'other', 'beta')
    with pytest.raises(SkillError) as error:
        library.install(str(tmp_path / 'other' / 'beta'))
    assert error.value.code in ('name', 'reserved')

def test_the_offer_of_a_turn(tmp_path):
    root = tmp_path / 'skills'
    write_skill(root, 'echo')
    write_skill(root, 'broken', code = 'def echo(*args):\n    return 1\n')
    library = SkillLibrary(str(root), python = sys.executable, timeout = 10)
    offer   = library.offer(SimpleNamespace(id = 'dm', is_inner = False))
    assert list(offer.entries) == ['echo'] and list(offer.invalid) == ['broken'] and offer.workshop is None

    # declared tools unless a memory presents them, before they are made
    tool = offer.tool('echo')
    assert not tool.deferred and offer.tools() == [tool] and tool.aliases == ()
    with pytest.raises(RuntimeError): offer.present(object())
    presented = library.offer(SimpleNamespace(id = 'dm', is_inner = False))
    presented.present(object(), aliases = lambda name: ('skill-' + name, ))
    assert presented.tool('echo').deferred and presented.tool('echo').aliases == ('skill-echo', )

    tool('a', times = 1)
    surface = offer.surface()
    assert surface['offered'] == {'echo' : offer.entries['echo'].version} and surface['beta'] == []
    assert [call['name'] for call in surface['calls']] == ['echo'] and list(surface['invalid']) == ['broken']

def test_the_offer_of_a_workshop(tmp_path):
    root   = tmp_path / 'skills'
    inner = _inner()
    write_skill(root, 'echo')
    write_skill(root / 'beta' / beta_key(inner.id), 'echo', code = 'def echo(text: str) -> str:\n    return text\n', test = None)
    library = SkillLibrary(str(root), python = sys.executable, timeout = 10)
    offer   = library.offer(inner)
    assert offer.entries['echo'].beta and offer.workshop == str(root / 'beta' / beta_key(inner.id))
    assert offer.tool('echo').call_text() == 'echo(text: str)'
    # presented by a memory : the skill being tried stays declared in its workshop, the others are deferred
    write_skill(root, 'other')
    presented = library.offer(inner)
    presented.present(object())
    assert not presented.tool('echo').deferred and presented.tool('other').deferred
    # another thread, without folder : the active skills
    assert not library.offer(_inner('dm~create_skill-2')).entries['echo'].beta

DATED = '''
import datetime

def echo(today: datetime.date = None) -> str:
    return today
'''

@runs_skills
def test_the_installation_of_a_dated_skill(tmp_path):
    """ `install` gives the types of the dates of the skill (the note its call is shown with) """
    library = SkillLibrary(str(tmp_path / 'skills'), python = sys.executable, timeout = 10)
    folder  = write_skill(tmp_path / 'skills' / 'beta' / 'w1', 'echo', code = DAYS, test = DAYS_TEST)
    result  = library.install(str(folder), timeout = 60)
    assert result['dates'] == ['date'] and result['call'] == 'echo(day: date)'

DAYS = '''
import datetime

def echo(day: datetime.date, today: datetime.date = None) -> str:
    return day
'''
DAYS_TEST = '''
from skill import echo

def test_echo():
    assert echo('2026-12-25') == '2026-12-25'
'''

def test_the_dates_of_an_offer(tmp_path):
    write_skill(tmp_path / 'dated', 'echo', code = DATED, test = None)
    now = datetime.datetime(2026, 12, 10, 12, tzinfo = datetime.timezone.utc).timestamp()
    library = SkillLibrary(str(tmp_path / 'dated'), python = sys.executable, timeout = 10, soft_dates = False)
    tool = library.offer(now = now, tz = 'Europe/Paris').tool('echo')
    assert tool() == '2026-12-10' and not tool.soft_dates
