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

import pytest

from bots.core.commands import (
    ADMIN_ONLY, Commands, command, command_name, parse_command, refusal, runs_on
)

@command
def hello(message): pass

@command(admin = True)
def secret(message): pass

@command(everyone = True)
def pause(message): pass

@command(platform = 'discord')
def room(message): pass

def _commands():
    commands = Commands()
    commands.register([hello, secret, pause, room])
    return commands

def test_a_command_is_parsed_with_its_arguments():
    assert parse_command('.ask 3 "x" --lang fr --stream') == ('ask', [3, 'x'], {'lang' : 'fr', 'stream' : True})
    assert parse_command('just a text') == (None, None, None)
    assert command_name('  /shrug hey') == 'shrug' and command_name('hey') is None

def test_a_plain_callable_is_registered_as_a_command():
    commands = Commands()
    commands.register({'ping' : lambda message: 'pong'})
    assert commands['ping'].is_command and commands['ping'].name == 'ping'
    with pytest.raises(ValueError): commands.register(42)

def test_a_command_in_a_room_is_an_admin_one_unless_for_everyone():
    commands = _commands()
    assert commands.runs_in_chat('hello', is_dm = True, is_admin = False)
    assert not commands.runs_in_chat('hello', is_dm = False, is_admin = False)
    assert commands.runs_in_chat('hello', is_dm = False, is_admin = True)
    assert commands.runs_in_chat('pause', is_dm = False, is_admin = False)
    assert not commands.runs_in_chat('unknown', is_dm = True, is_admin = True)

def test_the_refusal_of_a_command():
    assert refusal(secret, is_admin = False) == ADMIN_ONLY
    assert refusal(secret, is_admin = True) is None and refusal(hello, is_admin = False) is None
    # in a room, a guest runs the commands for everyone only
    assert refusal(hello, is_admin = False, is_dm = False) == ADMIN_ONLY
    assert refusal(hello, is_admin = True, is_dm = False) is None
    assert refusal(_commands()['pause'], is_admin = False, is_dm = False) is None

def test_the_available_commands_of_a_platform():
    commands = _commands()
    assert runs_on(room, 'discord') and not runs_on(room, 'web') and runs_on(hello, 'web')
    assert sorted(commands.available('web', is_admin = False)) == ['hello', 'pause']
    assert sorted(commands.available('discord', is_admin = True)) == ['hello', 'pause', 'room', 'secret']
