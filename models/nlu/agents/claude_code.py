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

"""
    `ClaudeCodeAgent` : a coding agent run by the Claude Code CLI — **one process per run** (`claude -p <prompt>`), its
    session given by the run that starts it (`--session-id`), resumed by the next ones (`--resume`) : forgotten when that
    run did not start it (no `system / init` event : its next run starts one again).

        - **its permission modes** : `first_mode` for the run of an opening (e.g. `plan` : it proposes, it writes nothing
          yet), `mode` for the others ;
        - **its role** (`system`, `--append-system-prompt`) is the same at every run : the prefix of its session stays
          the same (its cache) ;
        - **its environment** is rebuilt from scratch : the folders first on its `PATH` (those of the resources of its
          owner, then `path`), its own configuration folder (`config_dir`, `CLAUDE_CONFIG_DIR`), its own temporary
          folder (`tmp_dir`, `CLAUDE_CODE_TMPDIR`, made private : its commands never share the one of other sessions of
          the CLI), its token read from the environment of the process (`token_env`), no update, no MCP server ;
        - **its settings** (permissions, sandbox) : `settings`, else the `.claude/settings.json` of the repository of its
          resources — with `require_settings`, a run without settings is refused (fail-closed : `refusal`) ;
        - **what it does** during a run (`on_activity`, from the tools of its stream, `tool_activity` : `read`, `edit`,
          `test` — a command naming one of `test_markers` —, `run`, `web`, `plan`, `work`, with the file or the command) ;
        - **its record** : its start and end, its exit code, the options of its command (never its prompt nor its token),
          the events `system / init` and `result` of the stream as they are, the tools it called, its `error`, `killed`
          when it was stopped — its answer and its cost read from its `result`.
"""

import os
import json
import time
import uuid
import asyncio
import logging

from .base import Agent

logger = logging.getLogger(__name__)

# its settings in the repository of its resources
REPOSITORY_SETTINGS = os.path.join('.claude', 'settings.json')

# the defaults : the CLI, the turns of a run, its seconds, the permission modes, the commands running tests
BINARY      = '~/.local/bin/claude'
MAX_TURNS   = 40
RUN_TIMEOUT = 1800
MODE        = 'acceptEdits'
FIRST_MODE  = 'plan'
TEST_MARKERS    = ('pytest', )
# the activities of its tools (the names of Claude Code), `work` for the others
TOOL_ACTIVITIES = {
    'Read' : 'read', 'Glob' : 'read', 'Grep' : 'read', 'LS' : 'read', 'Edit' : 'edit', 'MultiEdit' : 'edit',
    'Write' : 'edit', 'NotebookEdit' : 'edit', 'Bash' : 'run', 'WebFetch' : 'web', 'WebSearch' : 'web',
    'ExitPlanMode' : 'plan', 'TodoWrite' : 'plan'
}

class ClaudeCodeAgent(Agent):
    """
        Arguments :
            - binary / config_dir / token_env : the CLI, its configuration folder, the variable of the environment holding
              its token
            - tmp_dir   : its temporary folder (`None` : the default of the CLI, shared with its other sessions)
            - settings  : its settings file (`None` : the `.claude/settings.json` of the repository of its resources)
            - require_settings  : whether a run needs settings (fail-closed)
            - path      : the folders put on its `PATH` after those of its resources
            - max_turns / timeout / mode / first_mode : the turns and seconds of a run, its permission modes
            - model     : the model of its runs (`None` : the default of the CLI)
            - test_markers  : the texts of a command running tests (its activity `test`)
            - directory : see `Agent`
    """
    def __init__(self,
                 *,
                 binary = BINARY,
                 config_dir = None,
                 tmp_dir    = None,
                 settings   = None,
                 require_settings   = False,
                 token_env  = 'CLAUDE_CODE_OAUTH_TOKEN',
                 path   = (),
                 max_turns  = MAX_TURNS,
                 timeout    = RUN_TIMEOUT,
                 mode   = MODE,
                 first_mode = FIRST_MODE,
                 model  = None,
                 test_markers   = TEST_MARKERS,
                 directory  = None
                ):
        super().__init__(directory = directory)
        self.binary     = os.path.expanduser(binary)
        self.config_dir = os.path.expanduser(config_dir) if config_dir else None
        self.tmp_dir    = os.path.expanduser(tmp_dir) if tmp_dir else None
        self.settings   = os.path.expanduser(settings) if settings else None
        self.require_settings   = require_settings
        self.token_env  = token_env
        self.path       = [os.path.expanduser(p) for p in ([path] if isinstance(path, str) else path or ())]
        self.max_turns  = max_turns
        self.timeout    = timeout
        self.mode       = mode
        self.first_mode = first_mode
        self.model      = model
        self.test_markers   = tuple(test_markers or ())

        self._process   = None
        self._stopped   = False

    def settings_file(self, resources = None):
        """ Its settings : `settings`, else those of the repository of `resources` (`None` : none) """
        if self.settings: return self.settings
        repository = (resources or {}).get('repository', None)
        path = os.path.join(repository, REPOSITORY_SETTINGS) if repository else None
        return path if path and os.path.isfile(path) else None

    def refusal(self, resources = None):
        if self.require_settings and not self.settings_file(resources): return 'no settings'
        return None

    def answer(self, record):
        text = (record.get('result', None) or {}).get('result', None)
        return text if isinstance(text, str) else None

    def cost(self, record):
        return float((record.get('result', None) or {}).get('total_cost_usd', None) or 0.)

    def command(self, prompt, *, opening = False, system = None, resources = None):
        """ The command of a run on `prompt` : its session given (a new one) or resumed, the permission mode
            `first_mode` for the run of an opening """
        mode = self.first_mode if opening and self.first_mode else self.mode
        args = [
            self.binary, '-p', prompt, '--output-format', 'stream-json', '--verbose', '--strict-mcp-config',
            '--max-turns', str(self.max_turns), '--permission-mode', mode
        ]
        settings = self.settings_file(resources)
        if system:      args += ['--append-system-prompt', system]
        if settings:    args += ['--settings', settings]
        if self.model:  args += ['--model', self.model]
        if self.session_id:
            args += ['--resume', self.session_id]
        else:
            self.state['session_id'] = str(uuid.uuid4())
            args += ['--session-id', self.state['session_id']]
        return args

    def environment(self, resources = None):
        """ The environment of a run, rebuilt : its `PATH`, `HOME`, its configuration, its temporary folder (made,
            private), its token, no update """
        home = os.path.expanduser('~')
        env  = {
            'PATH'  : os.pathsep.join(
                [os.path.expanduser(p) for p in (resources or {}).get('path', None) or ()] + self.path
                + [os.path.join(home, '.local', 'bin'), '/usr/local/bin', '/usr/bin', '/bin']
            ),
            'HOME'  : home,
            'LANG'  : os.environ.get('LANG', 'C.UTF-8'),
            'DISABLE_AUTOUPDATER'   : '1',
            'PIP_NO_CACHE_DIR'  : '1'
        }
        if self.config_dir: env['CLAUDE_CONFIG_DIR'] = self.config_dir
        if self.tmp_dir:
            os.makedirs(self.tmp_dir, mode = 0o700, exist_ok = True)
            env['CLAUDE_CODE_TMPDIR'] = self.tmp_dir
        token = os.environ.get(self.token_env, None) if self.token_env else None
        if token: env[self.token_env] = token
        return env

    async def run(self, prompt, *, opening = False, system = None, workdir = None, resources = None, on_activity = None):
        started = not self.session_id
        args    = self.command(prompt, opening = opening, system = system, resources = resources)
        record  = {
            'start' : time.time(), 'first' : started, 'session_id' : self.session_id,
            'options' : [arg for arg in args[3 :] if arg != prompt], 'tools' : []
        }
        self.save_state()
        workdir = workdir or self.directory or os.getcwd()
        os.makedirs(workdir, exist_ok = True)
        try:
            self._process = await asyncio.create_subprocess_exec(
                * args, cwd = workdir, env = self.environment(resources), stdin = asyncio.subprocess.DEVNULL,
                stdout = asyncio.subprocess.PIPE, stderr = asyncio.subprocess.PIPE, limit = 1 << 24
            )
        except OSError as e:
            record.update({'end' : time.time(), 'error' : 'cannot start : {}'.format(e)})
            return self._forget_unstarted(record, started)

        try:
            await asyncio.wait_for(self._read(self._process, record, on_activity), self.timeout)
        except asyncio.TimeoutError:
            record['error'] = 'timeout ({} s)'.format(self.timeout)
            self._process.kill()
        stderr = await self._process.stderr.read()
        await self._process.wait()
        record.update({'end' : time.time(), 'exit_code' : self._process.returncode})
        if self._stopped: record['killed'] = True
        if self._process.returncode and not record.get('error', None):
            result = record.get('result', None) or {}
            record['error'] = result.get('result', None) if result.get('is_error', False) else (
                stderr.decode('utf-8', 'replace').strip()[-500 :] or 'exit code {}'.format(self._process.returncode)
            )
        self._process = None
        return self._forget_unstarted(record, started)

    def stop(self):
        self._stopped = True
        process = self._process
        if process is not None and process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass

    def _forget_unstarted(self, record, started):
        """ A session given by a run that did not start it (no `system / init`) is forgotten : its next run gives one
            again """
        if started and not record.get('init', None):
            self.state.pop('session_id', None)
            self.save_state()
        return record

    async def _read(self, process, record, on_activity):
        """ The events of the stream : `system / init` and `result` kept as they are, the tools called collected """
        while True:
            line = await process.stdout.readline()
            if not line: return
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get('type', None)
            if kind == 'system' and event.get('subtype', None) == 'init':
                record['init'] = event
            elif kind == 'result':
                record['result'] = event
            elif kind == 'assistant':
                for item in (event.get('message', None) or {}).get('content', None) or ():
                    if isinstance(item, dict) and item.get('type', None) == 'tool_use':
                        tool = {'name' : item.get('name', None), 'target' : _target(item.get('input', None))}
                        record['tools'].append(tool)
                        if on_activity is not None:
                            await on_activity(* tool_activity(tool['name'], item.get('input', None), self.test_markers))

def tool_activity(name, arguments, test_markers = TEST_MARKERS):
    """ `(action, target)` of a call of its tool `name` with `arguments` : the name of the file it reads or edits, the
        command it runs (`test` when it names one of `test_markers`), the page it reads """
    action = TOOL_ACTIVITIES.get(name, 'work')
    target = _target(arguments)
    if action in ('read', 'edit') and target and '/' in target and not any(c in target for c in '*?'):
        target = os.path.basename(target.rstrip('/'))
    elif action == 'run' and target:
        if any(marker in target for marker in test_markers): action = 'test'
        target = ' '.join(target.split())[: 80]
    if action in ('plan', 'work'): target = None
    return action, target

def _target(arguments):
    """ What a tool call acts on : its file, its command, its pattern (shortened) """
    if not isinstance(arguments, dict): return None
    for key in ('file_path', 'path', 'command', 'pattern', 'url', 'query'):
        value = arguments.get(key, None)
        if isinstance(value, str) and value: return value[: 200]
    return None
