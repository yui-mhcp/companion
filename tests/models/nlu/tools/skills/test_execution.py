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

""" The runner of the skills and its processes (``SkillRunner``) : the description of a function (its JSON schema, its
descriptions, its defaults), a call (its result, a wrong input, an exception, the arguments refused, the prints kept out
of the output), the tests of a skill, the timeout, the environment rebuilt with the declared secrets only, no bytecode
written in the folder of the skill. """

import os
import sys

import pytest

from models.nlu.tools.skills import RUNNER, SkillRunner
from models.nlu.tools.skills.execution import read_secrets

from ._helpers import runs_skills, write_skill

pytestmark  = runs_skills

SECRET_CODE = '''
import os

def echo(name: str) -> dict:
    return {'value' : os.environ.get(name, None), 'home' : os.environ.get('HOME')}
'''

UNSUPPORTED = '''
def echo(*args):
    return 1
'''

DATES_CODE = '''
import datetime
from typing import Annotated, Optional

def echo(day: datetime.date, when: Annotated[Optional[tuple[datetime.date, datetime.date]], "a period"] = None,
         today: datetime.date = None) -> dict:
    return {'day' : day, 'weekday' : day.weekday(), 'when' : list(when) if when else None, 'today' : today}
'''

@pytest.fixture
def runner():
    return SkillRunner(sys.executable, timeout = 10)

def test_the_runner_is_standalone():
    source = open(RUNNER, encoding = 'utf-8').read()
    assert 'from models' not in source and 'import models' not in source and 'from .' not in source

def test_describe(tmp_path, runner):
    result = runner.describe(write_skill(tmp_path), 'skill.py:echo')
    assert result.error is None
    description = result.output
    assert description['name'] == 'echo' and description['doc'] == 'Repeats `text`'
    params = {param['name'] : param for param in description['parameters']}
    assert list(params) == ['text', 'times', 'sep', 'tags']
    assert params['text'] == {'name' : 'text', 'schema' : {'type' : 'string'}, 'description' : 'the text to repeat', 'required' : True}
    assert params['times']['default'] == 2 and params['times']['schema'] == {'type' : 'integer'}
    assert params['sep']['schema'] == {'type' : 'string', 'enum' : ['-', ' ']} and params['sep']['description'] is None
    assert params['tags']['schema'] == {'anyOf' : [{'type' : 'array', 'items' : {'type' : 'string'}}, {'type' : 'null'}]}

def test_describe_refuses_what_a_schema_cannot_say(tmp_path, runner):
    result = runner.describe(write_skill(tmp_path, code = UNSUPPORTED), 'skill.py:echo')
    assert result.error['type'] == 'invalid'
    assert runner.describe(write_skill(tmp_path, 'other'), 'skill.py:missing').error['type'] == 'invalid'
    assert runner.describe(write_skill(tmp_path, 'third'), 'missing.py:echo').error['type'] == 'invalid'

def test_call(tmp_path, runner):
    folder = write_skill(tmp_path)
    result = runner.call(folder, 'skill.py:echo', {'text' : 'a', 'times' : 3, 'sep' : '-'})
    assert result.error is None and result.output == {'result' : {'text' : 'a-a-a', 'tags' : []}}
    assert 'noise on stdout' in result.stderr

def test_call_errors(tmp_path, runner):
    folder = write_skill(tmp_path)
    assert runner.call(folder, 'skill.py:echo', {'text' : 'a', 'times' : -1}).error == {
        'type' : 'value', 'message' : 'times is positive'
    }
    assert runner.call(folder, 'skill.py:echo', {'nope' : 1}).error['type'] == 'arguments'
    error = runner.call(folder, 'skill.py:echo', {'text' : None, 'times' : 'x'}).error
    assert error['type'] == 'exception' and 'TypeError' in error['message'] and 'skill.py:' in error['message']

def test_timeout(tmp_path):
    result = SkillRunner(sys.executable, timeout = 1).call(write_skill(tmp_path), 'skill.py:echo', {'text' : 'a', 'times' : 101})
    assert result.failure == 'timeout' and result.error['type'] == 'timeout'

def test_tests_of_a_skill(tmp_path, runner):
    folder = write_skill(tmp_path)
    result = runner.test(folder)
    assert result.output['passed'] and '1 passed' in result.output['output']
    failing = write_skill(tmp_path, 'failing', test = 'def test_no():\n    assert False\n')
    assert not runner.test(failing).output['passed']
    assert not runner.test(write_skill(tmp_path, 'untested', test = None)).output['passed']
    # no bytecode, no cache left in the folders of the skills
    assert not any(name in ('__pycache__', '.pytest_cache') for _, dirs, _ in os.walk(tmp_path) for name in dirs)

def test_tests_of_a_skill_in_a_project(tmp_path, runner):
    """ A skill in the folder of a project configuring pytest : its own folder is the root and the path of its tests """
    (tmp_path / 'pyproject.toml').write_text(
        '[tool.pytest.ini_options]\ntestpaths = ["elsewhere"]\naddopts = "--unknown-option"\n', encoding = 'utf-8'
    )
    result = runner.test(write_skill(tmp_path / 'project' / 'skills', 'echo'))
    assert result.output['passed'], result.output

def test_environment_and_secrets(tmp_path):
    secrets = tmp_path / 'skills.env'
    secrets.write_text('# the secrets\nKEY="the key"\nOTHER=no\n', encoding = 'utf-8')
    assert read_secrets(str(secrets)) == {'KEY' : 'the key', 'OTHER' : 'no'}
    os.environ['SKILL_TEST_LEAK'] = 'leak'
    try:
        runner = SkillRunner(sys.executable, timeout = 10, secrets = str(secrets))
        folder = write_skill(tmp_path, code = SECRET_CODE)
        assert runner.call(folder, 'skill.py:echo', {'name' : 'KEY'}, secrets = ['KEY']).output['result']['value'] == 'the key'
        assert runner.call(folder, 'skill.py:echo', {'name' : 'OTHER'}, secrets = ['KEY']).output['result']['value'] is None
        result = runner.call(folder, 'skill.py:echo', {'name' : 'SKILL_TEST_LEAK'}).output['result']
        assert result['value'] is None and result['home'] != os.environ.get('HOME')
    finally:
        os.environ.pop('SKILL_TEST_LEAK')

def test_dates(tmp_path, runner):
    folder = write_skill(tmp_path, code = DATES_CODE)
    params = {param['name'] : param for param in runner.describe(folder, 'skill.py:echo').output['parameters']}
    assert params['day']['schema'] == {'type' : 'string', 'format' : 'date'} and params['day']['required']
    assert params['when']['schema'] == {'anyOf' : [{'type' : 'string', 'format' : 'period'}, {'type' : 'null'}]}
    assert params['today']['injected'] and 'injected' not in params['day']

    # ISO days in, `date` objects for the function, ISO days out
    result = runner.call(folder, 'skill.py:echo', {'day' : '2026-12-12', 'when' : ['2026-12-12', '2026-12-13'], 'today' : '2026-12-10'})
    assert result.output == {'result' : {'day' : '2026-12-12', 'weekday' : 5, 'when' : ['2026-12-12', '2026-12-13'], 'today' : '2026-12-10'}}
    assert runner.call(folder, 'skill.py:echo', {'day' : 'samedi'}).error['type'] == 'arguments'
    assert runner.call(folder, 'skill.py:echo', {'day' : '2026-12-12', 'when' : '2026-12-12'}).error['type'] == 'arguments'

def test_today_is_a_date(tmp_path, runner):
    code = 'def echo(today: str = None) -> dict:\n    return {}\n'
    assert runner.describe(write_skill(tmp_path, code = code), 'skill.py:echo').error['type'] == 'invalid'

DISPLAY_CODE = '''
import time

loaded = []

def echo(text: str) -> dict:
    loaded.append(text)
    return {'text' : text, 'n' : len(loaded)}

def display(result, lang):
    print('noise on stdout')
    result['text'] = result['text'].upper()
    return {'title' : result['text'], 'blocks' : [lang, str(len(loaded))]}

def bare(result): return {'title' : result['text']}
def none(result): return None
def broken(result): raise KeyError('days')
def slow(result):
    try: time.sleep(30)
    except Exception: pass
def long(result): return {'title' : 'a' * 100000}
'''

def test_the_view_of_a_result(tmp_path, runner):
    folder = write_skill(tmp_path, code = DISPLAY_CODE)
    def output(display):
        result = runner.call(folder, 'skill.py:echo', {'text' : 'a'}, display = 'skill.py:' + display, lang = 'fr')
        # whatever the view, the result is the one of the skill
        assert result.error is None and result.output.pop('result') == {'text' : 'a', 'n' : 1}
        return result.output

    # its own copy of the result, in the module already loaded
    assert output('display') == {'display' : {'title' : 'A', 'blocks' : ['fr', '1']}}
    assert output('bare') == {'display' : {'title' : 'a'}}
    assert output('none') == {}
    assert output('broken')['display_error'].startswith('KeyError') and 'skill.py' in output('broken')['display_error']
    assert list(output('slow')) == ['display_error'] and list(output('long')) == ['display_error']
    assert list(output('missing')) == ['display_error']
    assert runner.call(folder, 'skill.py:echo', {'text' : 'a'}).output == {'result' : {'text' : 'a', 'n' : 1}}

def test_a_missing_view_is_told_by_the_description(tmp_path, runner):
    folder = write_skill(tmp_path, code = DISPLAY_CODE)
    assert runner.describe(folder, 'skill.py:echo', display = 'skill.py:display').output['name'] == 'echo'
    assert runner.describe(folder, 'skill.py:echo', display = 'skill.py:missing').error['type'] == 'invalid'

def test_the_time_of_a_view_is_the_same():
    from models.nlu.tools.skills import execution, runner
    assert execution.DISPLAY_SECONDS == runner.DISPLAY_SECONDS
