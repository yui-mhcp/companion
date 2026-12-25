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
    `Tool` : a function offered to the model, **self-contained** — its name, its signature, its
    (multilingual) description and the descriptions of its parameters, its messages (what it logs
    and the errors it raises), and the optional hooks of the tool-calling loop. A `Toolkit` (see
    `toolkit.py`) is a `Tool` grouping other tools, the hooks being dispatched to its tools — and
    the one defining the protocol of the loop (its `profile`, `lead`, `tools_format`).

    Two forms, giving the same object :
        - a function, decorated by `@tool` (its docstring, or the `fr` / `en` texts, being the
          description) :
            ```python
            @tool(en = 'Multiplies `a` and `b`', fr = 'Multiplie `a` et `b`')
            def multiply(a: int, b: int):
                return a * b
            ```
        - a subclass, implementing `call` (a tool with messages, or a state) :
            ```python
            class Greet(Tool):
                name        = 'greet'
                description = Translation(en = 'Greets `name`', fr = 'Salue `name`')
                messages    = {'greeted' : Translation(en = '{name} greeted', fr = '{name} salué')}

                def call(self, name: str):
                    self.log('greeted', name = name)
            ```

    **Injected parameters** (`injected` : `model`, `toolkit`) : filled by the caller (`bind`), never
    shown to the model — e.g. a tool taking a `model` parameter receives the LLM running the loop,
    and a tool of a `Toolkit` taking a `toolkit` parameter receives its toolkit.

    **Logs and errors** : what a tool tells the model about its call is `log`ged (`self.log(key,
    ** kwargs)` with a key of `messages`, or `logs.log(message)`), collected per statement / call by
    the executor ; a refused call raises a `ToolError` (`self.error(key, ** kwargs)`) — its message is
    the error the model reads. Both are `Translation`s, resolved in the language of the turn : a tool
    never needs to know it. The returned value stays free (the value of the expression in a program).

    **Views** : what a call shows beside the conversation, where the clients show it (`self.show(View(...))`, see
    `views.py`) : the model reads the result, the people see the view — it never fails the call.

    **Pure tools** (`pure = True`) : no side effect — callable in the fields of a plain string read
    as an f-string (the `implicit_fstrings` of a `Toolkit`).

    **Deferred tools** (`deferred = True`) : callable without being declared — part of the toolkit of the turn (the
    executor finds it by its name) but never rendered in the tools of the prompt, whose prefix stays the same whatever
    such tools come and go. The model learns its signature elsewhere (a listing, a result of another tool), and a wrong
    call tells it the signature in its error.

    **Aliases** (`aliases`) : other names a native call may give the tool (e.g. the name the model read it under
    elsewhere) : the call runs the tool and is recorded under its name, the name used kept as its `alias` — an alias
    never takes the name of another tool (`tool_calls.tools_index`).

    **Tools ending the turn** (`ends_turn = True`, e.g. `finish` in an inner conversation) : a call of the tool is the
    last thing of the turn (no pass follows its result) — it stays callable in the last pass of a turn whose rounds are
    spent (native mode), the other calls of that pass dropped.

    **Versions** (`version`, `None` : unversioned) : what identifies the implementation of a tool whose code may change
    between two turns (e.g. a skill loaded from a folder), recorded with the turn.

    **Resources** (`requires`) : what the model gives the tool besides its arguments, set as its attributes on a copy
    of it (`provided`) — e.g. `skills`, the `SkillLibrary` of the request (the atelier writing the skills). The model
    gathers the resources of a request once (`BaseLLM._resources`) : each tool takes those it requires.

    **Hooks of the loop** (optional, see `BaseLLM.infer`) :
        - bindings()    : the read-only names pre-bound in the programs (python mode), asked again
                          before each round
        - finalize(tool_round)  : called after each executed round : it may set `tool_round.output`
                          (the text shown to the model, default : what a console would show) and
                          `tool_round.stop = True` (the turn ends after this round)
"""

import copy
import inspect

from functools import cached_property, partial

from utils.translation import Translation, get_translation
from .logs import log as _log
from .schema import format_signature, json_schema
from .views import show_view

class ToolError(Exception):
    """
        A call refused by a tool : `code` (e.g. `no_match`) and an actionable `message` (a `str` or
        a `Translation`) — the error the model reads, `'{code} : {message}'`. `details` : extra
        json-able data about the refusal (recorded by the tool, never shown)
    """
    def __init__(self, code, message = '', ** details):
        super().__init__(code, message)
        self.code       = code
        self.message    = message
        self.details    = details

    def get_message(self, lang = 'en'):
        """ The message in `lang` (without the code) """
        return get_translation(self.message, lang)

    def format(self, lang = 'en'):
        """ `'{code} : {message}'` in `lang` (the code alone without message) """
        message = self.get_message(lang)
        return '{} : {}'.format(self.code, message) if message else self.code

    def __str__(self):
        return self.format()

class Tool:
    """
        Arguments (all optional for a subclass defining them as class attributes) :
            - function  : the callable (default : the `call` method of a subclass)
            - name      : default : the `__name__` of the function
            - description   : a `str` / `Translation` / `{lang : text}` (default : its docstring)
            - parameters    : `{name : description}` of its parameters (native schema)
            - messages      : `{key : Translation}`, its logs and errors (`log` / `error`)
            - ignore    : parameters never exposed (filled by their default)
            - pure      : see the module docstring
            - deferred  : see the module docstring
            - version   : see the module docstring

        `signature` is the signature **exposed to the model** : `self`, the injected parameters,
        the `ignore` ones and the private ones (starting with `_`, e.g. a catch-all `** _`)
        excluded. It is what `to_signature` / `to_json` render, and what the `Interpreter` binds
        the model's arguments against.
    """
    name        = None
    description = ''
    parameters  = {}
    messages    = {}
    ignore      = ()
    pure        = False
    deferred    = False
    ends_turn   = False
    version     = None
    aliases     = ()
    # the parameters filled by the caller (`bind`), never exposed to the model
    injected    = ('model', 'toolkit')
    # the resources the model provides to the tool (`provided`), as its attributes
    requires    = ()

    def __init__(self,
                 function   = None,
                 *,

                 name   = None,
                 description    = None,
                 parameters = None,
                 messages   = None,
                 ignore = None,
                 pure   = None,
                 deferred   = None,
                 version    = None,
                 aliases    = None
                ):
        derived = function is None
        if derived and type(self).call is not Tool.call: function = self.call
        self.function   = function

        if name is not None: self.name = name
        elif self.name is None: self.name = getattr(function, '__name__', None) or type(self).__name__
        if description is not None:
            self.description = description
        elif not self.description and not derived:
            self.description = inspect.cleandoc(getattr(function, '__doc__', None) or '').strip()

        for key, value in (
            ('parameters', parameters), ('messages', messages), ('ignore', ignore), ('pure', pure),
            ('deferred', deferred), ('version', version)
        ):
            if value is not None: setattr(self, key, value)
        if aliases is not None: self.aliases = tuple(aliases)
        # the injected parameters already bound (never bound again by an outer caller)
        self._bound     = frozenset()

    def __repr__(self):
        return '<{} name={}>'.format(type(self).__name__, self.name)

    def call(self, * args, ** kwargs):
        """ The implementation of a subclass (default `function`) """
        raise NotImplementedError()

    ##############################
    #         Signature          #
    ##############################

    @cached_property
    def full_signature(self):
        """ The signature of the function, injected parameters included """
        return inspect.signature(self.function)

    @cached_property
    def signature(self):
        signature = self.full_signature
        return inspect.Signature([
            p for name, p in signature.parameters.items()
            if name != 'self' and name not in self.injected and name not in self.ignore and not name.startswith('_')
        ], return_annotation = signature.return_annotation)

    ##############################
    #        Execution           #
    ##############################

    def bind(self, ** injected):
        """
            The tool with its **injected** parameters (e.g. `model`) : a copy whose function receives
            them, or `self` when the function takes none of them (or already received them : a tool
            bound by its toolkit is never re-bound by an outer one)
        """
        parameters  = self.full_signature.parameters
        injected    = {
            k : v for k, v in injected.items()
            if k in parameters and k not in self._bound and parameters[k].kind not in (
                inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD
            )
        }
        if not injected: return self

        # the exposed signature stays the original one (the partial turns the injected
        # parameters into keyword defaults, which `signature` already excludes)
        signature, full_signature = self.signature, self.full_signature
        tool = copy.copy(self)
        tool.function   = partial(self.function, ** injected)
        tool._bound     = self._bound | set(injected)
        tool.__dict__.update(signature = signature, full_signature = full_signature)
        return tool

    def provided(self, ** resources):
        """ The tool holding the `resources` it requires (`requires`, the others and `None` ignored) : a copy, its own `call`
            included, or `self` when it requires none of them """
        resources = {k : v for k, v in resources.items() if k in self.requires and v is not None}
        if not resources: return self

        tool = copy.copy(self)
        tool.__dict__.update(resources)
        if getattr(self.function, '__self__', None) is self: tool.function = getattr(tool, self.function.__name__)
        return tool

    def __call__(self, * args, ** kwargs):
        parameters = self.full_signature.parameters
        if not any(p.kind == p.VAR_KEYWORD for p in parameters.values()):
            kwargs = {k : v for k, v in kwargs.items() if k in parameters}
        return self.function(* args, ** kwargs)

    def message(self, key, ** kwargs):
        """ The message `key` of `messages` (a `Translation`), formatted with `kwargs` (lazy) """
        message = self.messages[key]
        if not isinstance(message, Translation): message = Translation({'en' : message})
        return message.format(** kwargs)

    def log(self, message, ** kwargs):
        """ Logs `message` for the model : a key of `messages` (formatted with `kwargs`), or a text """
        if isinstance(message, str) and message in self.messages: message = self.message(message, ** kwargs)
        _log(message)

    def show(self, view):
        """ Shows `view` (a `View`) beside the conversation, for the current call : whether it is shown (see `show_view`) """
        return show_view(view, tool = self.name)

    def binding_error(self, error):
        """ The error of a call whose arguments do not match `signature` (`error` : the `TypeError` of the binding) :
            e.g. a `ToolError` telling the signature — `None` : the `TypeError` itself """
        return None

    def error(self, code, error_cls = ToolError, ** kwargs):
        """ The `ToolError` `code`, its message being `messages[code]` formatted with `kwargs` """
        return error_cls(code, self.message(code, ** kwargs) if code in self.messages else '')

    ##############################
    #       Loop hooks           #
    ##############################

    def leaves(self):
        """ The callable tools (a tool is its own leaf, a `Toolkit` yields those of its tools) """
        yield self

    def bindings(self):
        """ The read-only names pre-bound in the programs (python mode), asked before each round """
        return {}

    def finalize(self, tool_round):
        """ Called after each executed round : may set `tool_round.output` / `tool_round.stop` """

    ##############################
    #         Rendering          #
    ##############################

    def get_description(self, lang = 'en'):
        return get_translation(self.description, lang).strip()

    def to_signature(self, lang = 'en'):
        """
            The tool rendered as a Python stub : its signature, then its description (in `lang`)
            as the docstring

            Example :
            ```python
            def ask(question: str):
                \"\"\"Use a LLM to answer a question\"\"\"
            ```
        """
        header      = 'def {}{}:'.format(self.name, format_signature(self.signature))
        description = self.get_description(lang).replace('"""', r'\"\"\"')
        if not description:
            return header + '\n    ...'
        elif '\n' not in description:
            return '{}\n    """{}"""'.format(header, description)

        lines = [('    ' + line).rstrip() for line in description.split('\n')]
        return '{}\n    """\n{}\n    """'.format(header, '\n'.join(lines))

    def to_json(self, lang = 'en'):
        """
            The function schema of the tool (OpenAI / `transformers` format, rendered by the chat
            templates through their `tools` variable) : its `name`, its `description` (in `lang`)
            and the JSON schema of its exposed parameters (`signature` : types from the
            annotations, descriptions from `parameters`, `required` = the parameters without
            default)

            Example :
            ```python
            {'type' : 'function', 'function' : {
                'name' : 'read', 'description' : 'Reads a card',
                'parameters' : {'type' : 'object', 'properties' : {'name' : {'type' : 'string'}}, 'required' : ['name']}
            }}
            ```
        """
        properties, required = {}, []
        for name, param in self.signature.parameters.items():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD): continue

            schema = json_schema(param.annotation)
            if self.parameters.get(name, None):
                schema['description'] = get_translation(self.parameters[name], lang).strip()
            properties[name] = schema
            if param.default is param.empty: required.append(name)

        return {
            'type'      : 'function',
            'function'  : {
                'name'  : self.name,
                'description'   : self.get_description(lang),
                'parameters'    : {'type' : 'object', 'properties' : properties, 'required' : required}
            }
        }

    def to_record(self):
        """ What defines the tool for the model (json-able, e.g. for a prompt digest) """
        def _texts(value):
            return value.to_dict() if isinstance(value, Translation) else value
        return {
            'signature'     : format_signature(self.signature),
            'description'   : _texts(self.description),
            'parameters'    : {k : _texts(v) for k, v in self.parameters.items()},
            'messages'      : {k : _texts(v) for k, v in self.messages.items()}
        }

def tool(function = None, /, *, fr = None, en = None, ** kwargs):
    """
        Turns `function` into a `Tool` (see the module docstring) : its description is the given
        `fr` / `en` texts (or any `description`), else its docstring ; `kwargs` : see `Tool`

        ```python
        @tool(en = 'Multiplies `a` and `b`', fr = 'Multiplie `a` et `b`', pure = True)
        def multiply(a: int, b: int):
            return a * b
        ```
    """
    texts = {lang : text for lang, text in (('fr', fr), ('en', en)) if text is not None}
    if texts: kwargs['description'] = Translation(texts)

    def wrapper(fn):
        return Tool(fn, ** kwargs)
    return wrapper(function) if function is not None else wrapper

def normalize_tools(tools):
    """ The `Tool`s of `tools` : a `Tool` (a `Toolkit` included), a callable, a tool of a configuration (its name, or
        `{tool : name, ** kwargs}`, see `tool_from_spec`), or a (nested) list of them """
    if tools is None: return []
    elif not isinstance(tools, (list, tuple)): tools = [tools]

    normalized = []
    for item in tools:
        if isinstance(item, Tool):
            normalized.append(item)
        elif isinstance(item, (list, tuple)):
            normalized.extend(normalize_tools(item))
        elif isinstance(item, (str, dict)):
            normalized.append(tool_from_spec(item))
        elif callable(item):
            normalized.append(Tool(item))
        else:
            raise ValueError('Unsupported tool (type {}) : {}'.format(type(item), item))
    return normalized

# the tools built from a configuration, once per configuration (`tool_from_spec`)
_configured = {}

def tool_from_spec(spec):
    """
        The tool of a configuration (e.g. the `tools` of an experiment config, plain data a process may receive) : the
        name of a registered tool (see `registry.py` : the tools of the mechanism, of the registered packages, of the
        entry points, or a dotted path `package.module:Name`), or `{tool : name, ** kwargs}` — a class built with
        `kwargs`. Built once per configuration : the same configuration gives the same instance (its caches kept across
        the turns). An unknown name raises a `ValueError`
    """
    import json

    from .registry import resolve

    if isinstance(spec, str): spec = {'tool' : spec}
    if not isinstance(spec.get('tool', None), str):
        raise ValueError('A configured tool is `{{tool : name, ...}}`, got {!r}'.format(spec))
    key = json.dumps(spec, sort_keys = True, default = str)
    if key in _configured: return _configured[key]

    name, kwargs = spec['tool'], {k : v for k, v in spec.items() if k != 'tool'}
    found = resolve(name)
    if isinstance(found, Tool):
        if kwargs: raise ValueError('The tool {!r} is an instance : it takes no argument, got {}'.format(name, sorted(kwargs)))
    else:
        found = found(** kwargs)
    _configured[key] = found
    return found
