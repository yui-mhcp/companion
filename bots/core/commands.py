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
    The commands of a bot : the `@command` decorator, the parsing of a command (`.name arg --key value`), and the
    registry `Commands` deciding whether a command runs for a message.
"""

import re
import json
import inspect
import logging

from .translation import get_translation

logger  = logging.getLogger(__name__)

_cmd_re = r'[\./](\S+)((?: -?[^-\s]\S*)*)((?: --\S+(?: [^-]\S*)*)*)'

# why a command is refused to its author (see `refusal`)
ADMIN_ONLY  = 'admin'

def command(fn      = None,
            *,

            name    = None,
            admin   = False,
            everyone    = False,
            description = None,
            ** kwargs
           ):
    """
        Decorator making `fn` a command of a bot, with the attributes :
            - name  : the name of the command (default : the name of `fn`)
            - description   : `str`, `{lang : str}` or `Translation` (`get_doc(lang)`)
            - is_command    : always `True`
            - is_admin  : reserved to the admins
            - is_for_everyone   : run for anyone on a chat platform, even in a room where the commands of the other
                                  users are free texts (e.g. `pause`)
            - kwargs    : other attributes (e.g. `platform` : a command of this platform only)
    """
    def wrapper(fn):
        def get_doc(lang):
            return get_translation(description, lang)

        fn.name = name or fn.__name__
        fn.description  = description or getattr(fn, '__doc__', '')

        fn.is_admin = admin
        fn.is_for_everyone  = everyone
        fn.is_command   = True

        for k, v in kwargs.items(): setattr(fn, k, v)

        fn.get_doc = get_doc

        return fn

    return wrapper if fn is None else wrapper(fn)

def get_commands(obj):
    """ The commands of `obj` (its methods decorated by `@command`, bound to it), read on its class : a property is
        never evaluated, and an attribute of the instance never hides a command of the same name """
    return [
        fn.__get__(obj, type(obj)) for _, fn in inspect.getmembers(type(obj), predicate = inspect.isfunction)
        if getattr(fn, 'is_command', False)
    ]

def parse_command(text):
    """ `(name, args, kwargs)` of a command `text` (`.name a b --key value`), `(None, None, None)` when it is not one.
        Raises a `RuntimeError` when its arguments cannot be read """
    match = re.match(_cmd_re, text)
    if match is None: return None, None, None

    cmd, args, _kwargs = match.groups()
    if not args and not _kwargs and ' ' in text:
        raise RuntimeError('The arguments have not been properly parsed : {}'.format(text))

    args = [_var_from_str(arg.strip()) for arg in args.split()]

    kwargs, key, val = {}, None, []
    for txt in _kwargs[1:].split():
        if txt.startswith('--'):
            if key: kwargs[key] = _flatten(val)
            key, val = txt[2:], []
        else:
            val.append(_var_from_str(txt))

    if key: kwargs[key] = _flatten(val)

    return cmd, args, kwargs

def command_name(text):
    """ The name of the command `text` opens with (`.name` / `/name`), `None` : none """
    match = re.match(r'^\s*[\./](\S+)', text or '')
    return match.group(1) if match else None

class Commands(dict):
    """ The registered commands of a bot, `{name : command}` """
    def register(self, command, ** kwargs):
        """ Register a command (a callable, decorated by `@command` if it is not), a list or a dict of them """
        if isinstance(command, list):
            for cmd in command: self.register(cmd)
        elif isinstance(command, dict):
            for name, fn in command.items(): self.register(fn, name = name)
        elif callable(command):
            if not getattr(command, 'is_command', False): command = globals()['command'](command, ** kwargs)
            self[command.name] = command
        else:
            raise ValueError('Unsupported command : {}'.format(command))

    def runs_in_chat(self, name, *, is_dm, is_admin):
        """ Whether the text of a command `name` is run on a chat platform : a registered command, in a room an admin's
            only — or a command for everyone """
        if name not in self: return False
        if getattr(self[name], 'is_for_everyone', False): return True
        return bool(is_dm) or bool(is_admin)

    def available(self, platform, *, is_admin):
        """ `{name : command}` of the commands a user may run on `platform` """
        return {
            name : cmd for name, cmd in self.items() if runs_on(cmd, platform) and refusal(cmd, is_admin = is_admin) is None
        }

def runs_on(command, platform):
    """ Whether `command` runs on `platform` : a command of a platform (`@command(platform = …)`) runs there only """
    target = getattr(command, 'platform', None)
    return target is None or target == platform

def refusal(command, *, is_admin, is_dm = True):
    """ Why `command` is refused to its author (`ADMIN_ONLY`), `None` : allowed. In a room (`is_dm = False`), a user
        who is not an admin runs the commands for everyone only (e.g. `pause`), as on a chat (see `runs_in_chat`) """
    if is_admin or command is None: return None
    if command.is_admin: return ADMIN_ONLY
    if not is_dm and not getattr(command, 'is_for_everyone', False): return ADMIN_ONLY
    return None

def _flatten(values):
    """ The value of a `--key` : `True` without value, the value alone, else the list """
    if len(values) == 0: return True
    return values[0] if len(values) == 1 else values

def _var_from_str(val):
    try:
        return json.loads(val)
    except Exception:
        return val
