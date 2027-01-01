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

""" A fake Claude Code CLI (``fake_cli``) : a script emitting the events of ``stream-json``, never Claude Code — each
call recorded (``cli_calls`` : its arguments, its folder, its environment), its behaviour set by a file ``mode`` beside
it (``ok``, ``fail``, ``noinit``, ``sleep``). """

import os
import sys
import json

import pytest

FAKE_CLI = '''#!{python}
import os, sys, json, time
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, 'calls.jsonl'), 'a') as file:
    file.write(json.dumps({{'args' : sys.argv[1 :], 'cwd' : os.getcwd(), 'env' : dict(os.environ)}}) + '\\n')
mode = open(os.path.join(here, 'mode')).read().strip() if os.path.exists(os.path.join(here, 'mode')) else 'ok'
if mode == 'sleep':
    time.sleep(30)
if mode == 'noinit':
    print('not logged in', file = sys.stderr)
    sys.exit(1)
print(json.dumps({{'type' : 'system', 'subtype' : 'init', 'session_id' : 's1', 'model' : 'fake'}}))
print(json.dumps({{'type' : 'assistant', 'message' : {{'content' : [
    {{'type' : 'tool_use', 'name' : 'Write', 'input' : {{'file_path' : 'weather/skill.py'}}}}
]}}}}))
if mode == 'fail':
    print(json.dumps({{'type' : 'result', 'is_error' : True, 'result' : 'API error'}}))
    sys.exit(1)
print(json.dumps({{'type' : 'result', 'subtype' : 'success', 'is_error' : False, 'result' : 'Plan : Open-Meteo.',
                  'total_cost_usd' : 0.5, 'usage' : {{'input_tokens' : 10}}}}))
'''

def fake_cli(folder):
    """ The folder of a fake CLI (its script : `{folder}/claude`) """
    if sys.platform == 'win32': pytest.skip('needs an executable script')
    folder.mkdir(parents = True, exist_ok = True)
    path = folder / 'claude'
    path.write_text(FAKE_CLI.format(python = sys.executable))
    path.chmod(0o755)
    return folder

def cli_calls(cli):
    """ The calls of the fake CLI `cli` : `[{args, cwd, env}]` """
    path = cli / 'calls.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

def argument(args, name):
    """ The value of the option `name` in `args` """
    return args[args.index(name) + 1]
