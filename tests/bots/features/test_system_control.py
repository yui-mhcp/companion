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

""" Tests for :class:`bots.features.system_control.SystemControl` : the conversations are closed
before the machine powers off, and a failing `shutdown` leaves the bot serving again. """

import asyncio

from bots.features.system_control import FAILED_MESSAGE, GOODBYE_MESSAGE, REBOOT_MESSAGE, SystemControl
from tests.bots._helpers import RecordingBot


def _control(command):
    """ A `SystemControl` on a recording bot """
    feature = SystemControl(command = command)
    bot = RecordingBot()
    feature.set_bot(bot)

    calls = []
    async def close_sessions():
        calls.append(bot.closing)
        bot.closing = True
        return []
    bot.close_sessions = close_sessions
    return feature, bot, calls

def test_the_sessions_are_closed_before_the_shutdown():
    feature, bot, calls = _control(('true', ))
    assert asyncio.run(feature.shutdown(None)) is GOODBYE_MESSAGE
    assert calls == [False] and bot.closing

def test_reboot():
    feature, _, _ = _control(('true', ))
    assert asyncio.run(feature.reboot(None)) is REBOOT_MESSAGE

def test_a_failing_shutdown_serves_again():
    feature, bot, _ = _control(('false', ))
    result = asyncio.run(feature.shutdown(None))

    assert result['en'] == FAILED_MESSAGE.format(code = 1)['en']
    assert not bot.closing
