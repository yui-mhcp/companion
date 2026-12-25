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

import asyncio

from bots.core.bot import Bot
from bots.platforms import jupyter
from bots.platforms.jupyter import JupyterPlatform

def test_a_line_becomes_a_message_of_the_platform():
    message = JupyterPlatform()._to_message('hello')
    assert (message.platform, message.text, message.user_id, message.is_dm) == ('jupyter', 'hello', 'jupyter', True)

def test_the_lines_are_answered_until_quit(monkeypatch, capsys):
    lines = iter(['.hello', 'quit'])
    monkeypatch.setattr('builtins.input', lambda: next(lines))
    bot = Bot(name = 'Totoro', directory = '/tmp/unused', platforms = [JupyterPlatform()])
    asyncio.run(asyncio.wait_for(bot.serve(), timeout = 5))
    assert 'jupyter' in capsys.readouterr().out and jupyter.QUIT
