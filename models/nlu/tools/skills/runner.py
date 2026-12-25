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
    The **runner** of a skill : the only code run in the environment of the skills, never imported by the model. It is
    launched by its path (`python -I -B runner.py <command> <skill folder> [entry]`), reads its input on stdin and
    writes a single JSON object on stdout — what the skill prints goes to stderr. It uses the standard library only.

    Commands :
        - `describe <folder> <entry> [display]` : the function of the skill (`skill.py:get_weather`) : `{name, doc, parameters}`,
          each parameter `{name, schema, description, required, default}` (its JSON schema from its annotation, its
          description from `Annotated[type, "description"]`), `injected` for the parameter the caller fills (`today`). The function
          `display`, when given, must exist
        - `call <folder> <entry> [display]`     : calls it with the arguments read on stdin (`{"arguments" : {...}}`) :
          `{result}` — then, when given, the function `display` with a copy of the result (and `lang`, read on stdin, when it
          takes it) : the view of the result, `{result, display}`, or why there is none, `{result, display_error}`. It has
          `DISPLAY_SECONDS`, and its failure never fails the call
        - `test <folder>`               : runs its tests (`tests/`, pytest from its folder, the configuration of a
          project holding the folder ignored) : `{passed, returncode, output}`
    A failure is `{error : {type, message}}` : `arguments` (the call does not match the signature), `value` (a
    `ValueError` of the skill : a wrong input), `exception` (any other exception), `invalid` (the skill cannot be loaded
    or described).

    **Dates** : a parameter `datetime.date` is a day (schema `{"type" : "string", "format" : "date"}`), `tuple[date, date]`
    a period, its first and last days (`"format" : "period"`) — the caller gives them as ISO days (a period : a list of
    two), the function receives `date` objects. `today : datetime.date` is the day of the call, filled by the caller
    (the day of the turn, never the clock of this process), never shown to the model.

    Limits read from the environment (set by the caller) : `SKILL_MEMORY_MB` (the address space), `SKILL_CPU_SECONDS`.
"""

import os
import sys
import json
import signal
import types
import datetime
import typing
import inspect
import traceback
import contextlib
import subprocess
import importlib.util

_JSON_TYPES = {str : 'string', int : 'integer', float : 'number', bool : 'boolean', list : 'array', tuple : 'array',
               set : 'array', dict : 'object'}
_TEST_OUTPUT    = 4000
# the parameter the caller fills with the day of the call
TODAY       = 'today'
DATE_FORMAT, PERIOD_FORMAT  = 'date', 'period'
# the function of the view of a result : its time, the characters of its JSON (a guard of the output of the process)
DISPLAY_SECONDS = 2
MAX_DISPLAY     = 64 * 1024

class InvalidSkill(Exception):
    """ The skill cannot be loaded or described """

class _DisplayTimeout(BaseException):
    """ The view took too long (never caught by the `except Exception` of a skill) """

def main(argv = None):
    argv = list(sys.argv[1 :] if argv is None else argv)
    if len(argv) < 2 or argv[0] not in COMMANDS:
        _write({'error' : {'type' : 'invalid', 'message' : 'usage : runner.py describe|call|test <folder> [entry]'}})
        return 2
    _limit()
    command, folder, rest = argv[0], os.path.abspath(argv[1]), argv[2 :]
    try:
        output = COMMANDS[command](folder, * rest)
    except InvalidSkill as e:
        output = {'error' : {'type' : 'invalid', 'message' : str(e)}}
    _write(output)
    return 0

def describe(folder, entry, display = None):
    """ The description of the function `entry` of the skill in `folder` (its function `display` checked) """
    function = load_function(folder, entry)
    if display: load_function(folder, display)
    return describe_function(function)

def call(folder, entry, display = None):
    """ Calls the function `entry` with the arguments read on stdin, then `display` with its result """
    try:
        data = json.loads(sys.stdin.read() or '{}')
    except ValueError as e:
        raise InvalidSkill('the input is not JSON : {}'.format(e))
    arguments = data.get('arguments', None) or {}
    if not isinstance(arguments, dict): raise InvalidSkill('the arguments are an object')

    function = load_function(folder, entry)
    try:
        arguments = convert_dates(function, arguments)
        bound = inspect.signature(function).bind(** arguments)
    except (TypeError, ValueError) as e:
        return {'error' : {'type' : 'arguments', 'message' : str(e)}}
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = function(* bound.args, ** bound.kwargs)
    except ValueError as e:
        return {'error' : {'type' : 'value', 'message' : str(e) or type(e).__name__}}
    except Exception as e:
        return {'error' : {'type' : 'exception', 'message' : _exception_text(e, folder)}}
    result = _jsonable(result)
    return {'result' : result, ** (_display(folder, display, result, data.get('lang', None)) if display else {})}

def _display(folder, entry, result, lang = None):
    """ `{display}` : the view of `result` by the function `entry` (`{}` : it gives none), `{display_error}` when it fails """
    try:
        function = load_function(folder, entry)
        kwargs   = {'lang' : lang} if 'lang' in inspect.signature(function).parameters else {}
        with _deadline(DISPLAY_SECONDS), contextlib.redirect_stdout(sys.stderr):
            view = function(json.loads(json.dumps(result)), ** kwargs)
        if view is None: return {}
        view = _jsonable(view)
        length = len(json.dumps(view, ensure_ascii = False))
    except _DisplayTimeout:
        return {'display_error' : 'the view was not ready in {} s'.format(DISPLAY_SECONDS)}
    except Exception as e:
        return {'display_error' : str(e) if isinstance(e, InvalidSkill) else _exception_text(e, folder)}
    if length > MAX_DISPLAY: return {'display_error' : 'the view is too long ({} characters)'.format(length)}
    return {'display' : view}

@contextlib.contextmanager
def _deadline(seconds):
    """ Raises a `_DisplayTimeout` in the block after `seconds` (where the system has timers) """
    if not hasattr(signal, 'setitimer'):
        yield
        return

    def expire(* _):
        raise _DisplayTimeout()

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)

def test(folder):
    """ Runs the tests of the skill (`tests/`) with pytest, from its folder """
    tests = os.path.join(folder, 'tests')
    if not os.path.isdir(tests):
        return {'passed' : False, 'returncode' : None, 'output' : 'no tests : the folder `tests/` is missing'}
    # the folder of the skill is its root and its path, the configuration of a project above it ignored (`-c`)
    process = subprocess.run(
        [sys.executable, '-I', '-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-c', os.devnull, '--rootdir', folder,
         '-o', 'pythonpath={}'.format(folder), 'tests'],
        cwd = folder, capture_output = True, text = True
    )
    output = (process.stdout + process.stderr).strip()
    return {'passed' : process.returncode == 0, 'returncode' : process.returncode, 'output' : output[-_TEST_OUTPUT :]}

COMMANDS    = {'describe' : describe, 'call' : call, 'test' : test}

##############################
#          Loading           #
##############################

def load_function(folder, entry):
    """ The function `entry` (`file.py:function`) of the skill in `folder`, its folder first on the path (its helpers) """
    if not entry or ':' not in entry: raise InvalidSkill('the entry is `file.py:function`, got {!r}'.format(entry))
    filename, name = entry.rsplit(':', 1)
    path = os.path.abspath(os.path.join(folder, filename))
    if os.path.dirname(path) != folder or not filename.endswith('.py'):
        raise InvalidSkill('the entry file is a `.py` file of the folder of the skill, got {!r}'.format(filename))
    if not os.path.isfile(path): raise InvalidSkill('the entry file {!r} is missing'.format(filename))

    if folder not in sys.path: sys.path.insert(0, folder)
    module_name = filename[: -3]
    module = sys.modules.get(module_name, None)
    # a file loaded already (its other function, or a helper of the first one) is not run twice
    if getattr(module, '__file__', None) != path:
        try:
            spec   = importlib.util.spec_from_file_location(module_name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            with contextlib.redirect_stdout(sys.stderr):
                spec.loader.exec_module(module)
        except Exception as e:
            raise InvalidSkill('the skill cannot be imported : {}'.format(_exception_text(e, folder)))
    function = getattr(module, name, None)
    if not callable(function): raise InvalidSkill('{!r} has no function {!r}'.format(filename, name))
    return function

##############################
#         Description        #
##############################

def describe_function(function):
    """ `{name, doc, parameters}` (see the module docstring) """
    try:
        hints = typing.get_type_hints(function, include_extras = True)
    except Exception as e:
        raise InvalidSkill('the annotations of {} cannot be read : {}'.format(function.__name__, e))
    parameters = []
    for param in inspect.signature(function).parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD, param.POSITIONAL_ONLY):
            raise InvalidSkill('the parameter {!r} : a skill takes named parameters only'.format(param.name))
        annotation  = hints.get(param.name, param.annotation)
        description = _description(annotation)
        entry = {'name' : param.name, 'schema' : json_schema(annotation), 'description' : description}
        if param.name == TODAY:
            if date_kind(annotation) != DATE_FORMAT:
                raise InvalidSkill('`{}` is the day of the call : annotate it `datetime.date`'.format(TODAY))
            entry['injected'] = True
        if param.default is param.empty:
            entry['required'] = True
        else:
            try:
                json.dumps(param.default)
            except (TypeError, ValueError):
                raise InvalidSkill('the default of {!r} is not a JSON value'.format(param.name))
            entry.update(required = False, default = param.default)
        parameters.append(entry)
    return {'name' : function.__name__, 'doc' : inspect.cleandoc(function.__doc__ or '').strip(), 'parameters' : parameters}

def json_schema(annotation):
    """ The JSON schema of an annotation : the builtin types, `list[...]`, `dict[str, ...]`, `Literal`, `Optional`,
        `Annotated` — anything else refused (`InvalidSkill`) """
    if annotation is inspect.Parameter.empty: return {'type' : 'string'}
    if annotation is typing.Any: return {}
    if annotation is None or annotation is type(None): return {'type' : 'null'}

    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is typing.Annotated: return json_schema(args[0])
    kind = date_kind(annotation)
    if kind is not None: return {'type' : 'string', 'format' : kind}
    if origin is typing.Literal:
        kinds  = {_JSON_TYPES.get(type(arg), 'string') for arg in args}
        schema = {'type' : kinds.pop()} if len(kinds) == 1 else {}
        schema['enum'] = list(args)
        return schema
    if origin is typing.Union or origin is types.UnionType:
        values = [arg for arg in args if arg is not type(None)]
        if len(values) != 1:
            raise InvalidSkill('a union is `Optional[type]` only, got {!r}'.format(annotation))
        schema = json_schema(values[0])
        return {'anyOf' : [schema, {'type' : 'null'}]} if len(values) < len(args) else schema
    if origin in (list, tuple, set):
        schema = {'type' : 'array'}
        if args and args[0] is not Ellipsis: schema['items'] = json_schema(args[0])
        return schema
    if origin is dict:
        schema = {'type' : 'object'}
        if len(args) == 2: schema['additionalProperties'] = json_schema(args[1])
        return schema
    if annotation in _JSON_TYPES: return {'type' : _JSON_TYPES[annotation]}
    raise InvalidSkill('unsupported annotation {!r}'.format(annotation))

def date_kind(annotation):
    """ `'date'` (a `datetime.date`), `'period'` (a `tuple[date, date]`) or `None`, through `Annotated` """
    while typing.get_origin(annotation) is typing.Annotated: annotation = typing.get_args(annotation)[0]
    if annotation is datetime.date: return DATE_FORMAT
    if typing.get_origin(annotation) is tuple and typing.get_args(annotation) == (datetime.date, datetime.date):
        return PERIOD_FORMAT
    return None

def convert_dates(function, arguments):
    """ `arguments` with their days (ISO, see the module docstring) as `date` objects, according to the annotations of
        `function` (through `Optional` and `Annotated`) — a `ValueError` for an invalid day """
    hints = typing.get_type_hints(function, include_extras = True)
    out = dict(arguments)
    for name, value in arguments.items():
        if value is None or name not in hints: continue
        annotation = hints[name]
        while typing.get_origin(annotation) is typing.Annotated: annotation = typing.get_args(annotation)[0]
        if typing.get_origin(annotation) in (typing.Union, types.UnionType):
            values = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
            annotation = values[0] if len(values) == 1 else annotation
        kind = date_kind(annotation)
        if kind == DATE_FORMAT:
            out[name] = _day(value, name)
        elif kind == PERIOD_FORMAT:
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError('{} is a period : two ISO days, got {!r}'.format(name, value))
            out[name] = (_day(value[0], name), _day(value[1], name))
    return out

def _day(value, name):
    if isinstance(value, datetime.date): return value
    try:
        return datetime.date.fromisoformat(str(value))
    except ValueError:
        raise ValueError('{} is an ISO day (YYYY-MM-DD), got {!r}'.format(name, value)) from None

def _description(annotation):
    """ The description of an `Annotated[type, "description"]` (`None` : none) """
    if typing.get_origin(annotation) is not typing.Annotated: return None
    texts = [arg for arg in typing.get_args(annotation)[1 :] if isinstance(arg, str) and arg.strip()]
    return ' '.join(texts[0].split()) if texts else None

##############################
#           Utils            #
##############################

def _jsonable(value):
    """ `value` as a JSON value (a date : its ISO day, anything else : its text) """
    if isinstance(value, datetime.date): return value.isoformat()
    try:
        json.dumps(value, ensure_ascii = False)
        return value
    except (TypeError, ValueError):
        if isinstance(value, dict): return {str(k) : _jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)): return [_jsonable(v) for v in value]
        return str(value)

def _exception_text(error, folder):
    """ `Type: message (file:line)` : the last frame of the skill's own files """
    frames = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename.startswith(folder)]
    where  = ' ({}:{})'.format(os.path.relpath(frames[-1].filename, folder), frames[-1].lineno) if frames else ''
    return '{}: {}{}'.format(type(error).__name__, error, where)

def _limit():
    """ The limits of the process, from the environment (see the module docstring) """
    try:
        import resource
    except ImportError:
        return
    for key, limit, factor in (('SKILL_MEMORY_MB', 'RLIMIT_AS', 1024 * 1024), ('SKILL_CPU_SECONDS', 'RLIMIT_CPU', 1)):
        value = os.environ.get(key, None)
        if not value: continue
        try:
            amount = int(float(value) * factor)
            resource.setrlimit(getattr(resource, limit), (amount, amount))
        except (ValueError, OSError):
            pass

def _write(output):
    sys.__stdout__.write(json.dumps(output, ensure_ascii = False) + '\n')
    sys.__stdout__.flush()

if __name__ == '__main__':
    sys.exit(main())
