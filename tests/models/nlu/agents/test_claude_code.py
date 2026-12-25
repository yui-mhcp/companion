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

""" ``ClaudeCodeAgent`` on a fake CLI : a run starting its session (the mode of an opening, its role, its environment
rebuilt with its token only), the next ones resuming it, its record (the stream kept, the tools it called, its answer
and its cost), its journal and its totals, a failed run, a session forgotten when its run did not start it, its run
killed by its stop, what it does, its settings (its own, else those of the repository of its resources, required or
not). """

import os
import json
import asyncio

import pytest

from models.nlu.agents import AGENTS, RUNS_FILE, STATE_FILE, Agent, ClaudeCodeAgent, tool_activity

from ._helpers import argument, cli_calls, fake_cli

@pytest.fixture
def cli(tmp_path):
    return fake_cli(tmp_path / 'cli')

def _agent(tmp_path, cli, ** kwargs):
    return ClaudeCodeAgent(
        binary = str(cli / 'claude'), config_dir = str(tmp_path / 'config'), token_env = 'FAKE_TOKEN',
        directory = str(tmp_path / 'agent'), ** kwargs
    )

def test_a_run_starts_its_session_then_resumes_it(tmp_path, cli, monkeypatch):
    monkeypatch.setenv('FAKE_TOKEN', 'secret')
    monkeypatch.setenv('DISCORD_TOKEN', 'never')
    agent = _agent(tmp_path, cli)
    record = asyncio.run(agent.run('Bonjour.', opening = True, system = 'Ton rôle.', workdir = str(tmp_path / 'work')))
    call = cli_calls(cli)[0]
    args = call['args']
    assert argument(args, '-p') == 'Bonjour.' and argument(args, '--permission-mode') == 'plan'
    assert argument(args, '--append-system-prompt') == 'Ton rôle.' and '--resume' not in args
    assert argument(args, '--session-id') == agent.session_id == record['session_id']
    assert '--strict-mcp-config' in args and call['cwd'] == str(tmp_path / 'work')
    # its environment : rebuilt, its token only
    assert call['env']['FAKE_TOKEN'] == 'secret' and 'DISCORD_TOKEN' not in call['env']
    assert call['env']['CLAUDE_CONFIG_DIR'] == str(tmp_path / 'config') and call['env']['DISABLE_AUTOUPDATER'] == '1'

    assert record['first'] and record['init']['model'] == 'fake' and record['exit_code'] == 0
    assert record['tools'] == [{'name' : 'Write', 'target' : 'weather/skill.py'}]
    assert agent.answer(record) == 'Plan : Open-Meteo.' and agent.cost(record) == 0.5
    assert 'secret' not in json.dumps(record) and 'Bonjour.' not in record['options']
    state = json.loads((tmp_path / 'agent' / STATE_FILE).read_text())
    assert state['session_id'] == agent.session_id

    # the next run resumes it, in its mode
    agent.log(record)
    second = asyncio.run(agent.run('Vas-y.'))
    args = cli_calls(cli)[1]['args']
    assert argument(args, '--resume') == agent.session_id and argument(args, '--permission-mode') == 'acceptEdits'
    assert not second['first'] and '--session-id' not in args
    agent.log(second)
    assert len(agent.runs()) == 2 and (tmp_path / 'agent' / RUNS_FILE).is_file()
    assert agent.totals() == {'runs' : 2, 'duration' : pytest.approx(agent.totals()['duration']), 'cost' : 1.0}

    # its state read again by another instance
    other = _agent(tmp_path, cli)
    assert other.load_state()['session_id'] == agent.session_id and other.session_id == agent.session_id

def test_a_failed_run(tmp_path, cli):
    (cli / 'mode').write_text('fail')
    agent  = _agent(tmp_path, cli)
    record = asyncio.run(agent.run('Bonjour.'))
    assert record['exit_code'] == 1 and record['error'] == 'API error' and agent.session_id

def test_a_session_its_run_did_not_start_is_forgotten(tmp_path, cli):
    """ The CLI failed before its session started (no `system / init`) : its id is forgotten, the next run gives one
        again, never `--resume` """
    (cli / 'mode').write_text('noinit')
    agent  = _agent(tmp_path, cli)
    record = asyncio.run(agent.run('Bonjour.'))
    assert agent.session_id is None and 'not logged in' in record['error']
    assert 'session_id' not in json.loads((tmp_path / 'agent' / STATE_FILE).read_text())
    (cli / 'mode').write_text('ok')
    asyncio.run(agent.run('Bonjour ?'))
    first, second = [call['args'] for call in cli_calls(cli)]
    assert '--session-id' in second and '--resume' not in second
    assert argument(second, '--session-id') != argument(first, '--session-id')

def test_its_stop_kills_its_run(tmp_path, cli):
    (cli / 'mode').write_text('sleep')
    agent = _agent(tmp_path, cli)

    async def main():
        task = asyncio.ensure_future(agent.run('Bonjour.'))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if agent._process is not None and cli_calls(cli): break
        agent.stop()
        return await task

    record = asyncio.run(main())
    assert record['killed'] and agent.answer(record) is None

def test_a_run_tells_what_it_does(tmp_path, cli):
    agent, activities = _agent(tmp_path, cli), []

    async def on_activity(action, target = None):
        activities.append((action, target))

    asyncio.run(agent.run('Bonjour.', on_activity = on_activity))
    assert activities == [('edit', 'skill.py')]

def test_the_activity_of_its_tools():
    assert tool_activity('Read', {'file_path' : '/x/get_weather/SKILL.md'}) == ('read', 'SKILL.md')
    assert tool_activity('Grep', {'pattern' : 'def *'}) == ('read', 'def *')
    assert tool_activity('Bash', {'command' : 'python -m pytest -q tests'}) == ('test', 'python -m pytest -q tests')
    assert tool_activity('Bash', {'command' : 'python runner.py test x'}) == ('run', 'python runner.py test x')
    assert tool_activity('Bash', {'command' : 'python runner.py test x'}, ('runner.py test', ))[0] == 'test'
    assert tool_activity('Bash', {'command' : 'ls'}) == ('run', 'ls')
    assert tool_activity('TodoWrite', {'todos' : []}) == ('plan', None)
    assert tool_activity('Unknown', None) == ('work', None)

def test_its_settings_and_its_resources(tmp_path, cli):
    """ The settings of the repository of its resources (else its own), required or not, the folders of its resources
        first on its `PATH` """
    repository = tmp_path / 'repo'
    (repository / '.claude').mkdir(parents = True)
    (repository / '.claude' / 'settings.json').write_text('{}')
    resources = {'repository' : str(repository), 'path' : ['/env/bin']}
    agent = _agent(tmp_path, cli, require_settings = True, path = ['/mine'])
    assert agent.refusal({'repository' : str(tmp_path / 'empty')}) == 'no settings' and agent.refusal(resources) is None

    asyncio.run(agent.run('Bonjour.', resources = resources))
    call = cli_calls(cli)[0]
    assert argument(call['args'], '--settings') == str(repository / '.claude' / 'settings.json')
    assert call['env']['PATH'].split(os.pathsep)[: 2] == ['/env/bin', '/mine']
    # its own settings prevail
    own = _agent(tmp_path, cli, settings = '/own.json', require_settings = True)
    assert own.settings_file(resources) == '/own.json' and own.refusal() is None

def test_its_own_temporary_folder(tmp_path, cli):
    """ `tmp_dir` : its temporary folder, made private, given to the CLI — none : the default of the CLI """
    agent = _agent(tmp_path, cli, tmp_dir = str(tmp_path / 'tmp'))
    asyncio.run(agent.run('Bonjour.'))
    assert cli_calls(cli)[0]['env']['CLAUDE_CODE_TMPDIR'] == str(tmp_path / 'tmp')
    assert (tmp_path / 'tmp').is_dir() and (tmp_path / 'tmp').stat().st_mode & 0o777 == 0o700
    assert 'CLAUDE_CODE_TMPDIR' not in _agent(tmp_path, cli).environment()

def test_the_agents_by_their_adapter():
    assert AGENTS == {'claude' : ClaudeCodeAgent} and issubclass(ClaudeCodeAgent, Agent)
    agent = Agent()
    assert agent.answer({'text' : 'ok'}) == 'ok' and agent.cost({}) == 0. and agent.refusal() is None
    assert agent.runs() == [] and agent.totals() == {'runs' : 0, 'duration' : 0, 'cost' : 0}
