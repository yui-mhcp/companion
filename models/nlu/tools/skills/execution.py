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
    `SkillRunner` : runs the commands of the runner (`runner.py`) in the environment of the skills — never in the
    process of the model : a skill is code its author may still be writing, a crash or an endless loop must not reach
    the agent.

    Each command is a process of its own : the python of the skills in isolated mode, writing no bytecode (`-I -B` :
    no user site, no `PYTHON*` variable, not even the folder of the runner on its path), in its own session (the whole
    group killed at its timeout), a temporary folder as working directory and home, an environment rebuilt from scratch
    holding the secrets the skill declares only (read in the file of the secrets, `NAME=value` lines), its memory and
    CPU time limited by the runner itself. Its output is bounded.
"""

import os
import json
import time
import signal
import logging
import tempfile
import subprocess

from dataclasses import dataclass

logger = logging.getLogger(__name__)

RUNNER      = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runner.py')

# the defaults of a runner : the seconds of a call (`timeout`), of a description, of the tests, the memory of a process
# (MB), the largest output read (bytes)
TIMEOUT     = 20
DESCRIBE_TIMEOUT    = 30
TEST_TIMEOUT    = 300
# the time the runner gives to the view of a result, beyond the one of its call (`DISPLAY_SECONDS` of `runner.py`, the same)
DISPLAY_SECONDS = 2
MEMORY_MB   = 2048
MAX_OUTPUT  = 1 << 20

@dataclass
class RunResult:
    """ The outcome of a command : its JSON `output` (`None` : none), or why there is none (`failure` : `timeout`,
        `crash`, `output`), its `duration` (seconds) and the end of its stderr """
    output  : dict  = None
    failure : str   = None
    duration    : float = 0.
    stderr  : str   = ''

    @property
    def error(self):
        """ The error of the skill (`{type, message}`), the failure of the process included — `None` : none """
        if self.failure is not None:
            return {'type' : self.failure, 'message' : self.stderr[-500 :].strip() or self.failure}
        return (self.output or {}).get('error', None)

    @property
    def passed(self):
        """ Whether the tests it ran passed (`test`) """
        return self.failure is None and bool((self.output or {}).get('passed', False))

    @property
    def report(self):
        """ The output of the tests it ran, else its error (`''` : none) """
        return (self.output or {}).get('output', None) or (self.error or {}).get('message', '') or ''

class SkillRunner:
    """
        Arguments :
            - python    : the python of the environment of the skills (default : the one of this process)
            - timeout   : the seconds of a call
            - secrets   : the file of the secrets of the skills (`NAME=value` lines, `None` : none)
            - memory_mb : the address space of a process, in MB (`None` : no limit)
    """
    def __init__(self, python = None, *, timeout = TIMEOUT, secrets = None, memory_mb = MEMORY_MB):
        import sys

        self.python     = os.path.expanduser(python) if python else sys.executable
        self.timeout    = timeout
        self.secrets    = os.path.expanduser(secrets) if secrets else None
        self.memory_mb  = memory_mb

    def __repr__(self):
        return '<SkillRunner python={} timeout={}>'.format(self.python, self.timeout)

    def describe(self, folder, entry, *, display = None):
        """ The description of the function of the skill, its function `display` checked (see `runner.py`) """
        return self.run('describe', folder, entry, display, timeout = DESCRIBE_TIMEOUT)

    def call(self, folder, entry, arguments, *, secrets = (), display = None, lang = None):
        """ Calls the skill with `arguments`, the `secrets` it declares in its environment — then its function `display`
            (`None` : none), its texts in `lang`, on a time of its own """
        return self.run(
            'call', folder, entry, display, input = {'arguments' : arguments, 'lang' : lang}, secrets = secrets,
            timeout = self.timeout + DISPLAY_SECONDS if display else None
        )

    def test(self, folder, *, timeout = None):
        """ Runs the tests of the skill (`timeout` : `TEST_TIMEOUT` by default) """
        return self.run('test', folder, timeout = timeout or TEST_TIMEOUT)

    def run(self, command, folder, entry = None, display = None, *, input = None, secrets = (), timeout = None):
        """ Runs the `command` of the runner on the skill in `folder` : a `RunResult` """
        timeout = timeout or self.timeout
        args    = [self.python, '-I', '-B', RUNNER, command, os.path.abspath(folder)] + [arg for arg in (entry, display) if arg]
        start   = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix = 'skill-') as workdir:
            try:
                process = subprocess.Popen(
                    args, cwd = workdir, env = self.environment(workdir, secrets, cpu = timeout),
                    stdin = subprocess.PIPE, stdout = subprocess.PIPE, stderr = subprocess.PIPE, start_new_session = True
                )
            except OSError as e:
                return RunResult(failure = 'crash', stderr = str(e))
            try:
                stdout, stderr = process.communicate(
                    json.dumps(input or {}, ensure_ascii = False).encode('utf-8'), timeout = timeout
                )
            except subprocess.TimeoutExpired:
                _kill(process)
                stdout, stderr = process.communicate()
                return RunResult(failure = 'timeout', duration = time.perf_counter() - start, stderr = _decode(stderr))
        duration = time.perf_counter() - start
        stderr   = _decode(stderr)
        if len(stdout) > MAX_OUTPUT:
            return RunResult(failure = 'output', duration = duration, stderr = 'the output exceeds {} bytes'.format(MAX_OUTPUT))
        lines = [line for line in _decode(stdout).split('\n') if line.strip()]
        try:
            output = json.loads(lines[-1]) if lines else None
        except ValueError:
            output = None
        if not isinstance(output, dict):
            return RunResult(failure = 'crash', duration = duration, stderr = stderr or 'exit code {}'.format(process.returncode))
        return RunResult(output = output, duration = duration, stderr = stderr[-2000 :])

    def environment(self, workdir, secrets = (), *, cpu = None):
        """ The environment of a process : rebuilt from scratch, with the declared `secrets` only """
        env = {
            'PATH'  : os.pathsep.join([os.path.dirname(self.python), '/usr/local/bin', '/usr/bin', '/bin']),
            'HOME'  : workdir,
            'TMPDIR'    : workdir,
            'LANG'  : 'C.UTF-8',
            'PYTHONDONTWRITEBYTECODE'   : '1',
            'PYTHONIOENCODING'  : 'utf-8'
        }
        if self.memory_mb: env['SKILL_MEMORY_MB'] = str(self.memory_mb)
        if cpu: env['SKILL_CPU_SECONDS'] = str(int(cpu) + 5)
        if secrets:
            values = read_secrets(self.secrets)
            missing = [name for name in secrets if name not in values]
            if missing: logger.warning('[skills] Secret(s) declared but not set : {}'.format(missing))
            env.update({name : values[name] for name in secrets if name in values})
        return env

def read_secrets(path):
    """ `{name : value}` of a file of `NAME=value` lines (`#` comments, quotes stripped), `{}` without file """
    if not path or not os.path.isfile(path): return {}
    values = {}
    with open(path, encoding = 'utf-8') as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line: continue
            name, value = line.split('=', 1)
            name, value = name.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'': value = value[1 : -1]
            if name.isidentifier(): values[name] = value
    return values

def _kill(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()

def _decode(data):
    return (data or b'').decode('utf-8', errors = 'replace')
