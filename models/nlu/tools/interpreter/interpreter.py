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

""" `Interpreter` : the configuration (tools, bindings, profile, budget, implicit f-strings) and the
    statement-by-statement `run` of a program (see the package docstring) """

import inspect

from ..tool import Tool
from ..logs import capture_logs
from .errors import StepLimitError, format_error
from .program import StatementResult, Program
from .parsing import _parse_statements, _target_of
from .profiles import CALLS, EXPRESSIONS, CONTROL, PROFILES
from .evaluator import _Evaluator

def _normalize_tools(tools):
    """ `[(name, callable)]` from a list (possibly nested) of `Tool` / callables, or a `{name : callable}`
        (a `Toolkit` gives its leaves) """
    if tools is None: return []
    elif isinstance(tools, dict): return list(tools.items())
    elif not isinstance(tools, (list, tuple)): tools = [tools]

    normalized = []
    for tool in tools:
        if isinstance(tool, (list, tuple)):
            normalized.extend(_normalize_tools(tool))
        elif isinstance(tool, Tool):
            normalized.extend((leaf.name, leaf) for leaf in tool.leaves())
        elif callable(tool):
            name = getattr(tool, '__name__', None)
            if not name:
                raise ValueError('The callable {} has no `__name__` : give the tools as a `dict`'.format(tool))
            normalized.append((name, tool))
        else:
            raise ValueError('Unsupported tool (type {}) : {}'.format(type(tool), tool))
    return normalized

def _signature_of(tool):
    """ The signature the arguments are bound against (`Tool.signature` : injected parameters excluded) """
    try:
        return tool.signature if isinstance(tool, Tool) else inspect.signature(tool)
    except (TypeError, ValueError):
        return None

class Interpreter:
    """
        Arguments :
            - tools     : the **only** callables of the programs (plus the builtins of the richer
                          profiles) : a list of `Tool` / named callables, or `{name : callable}`.
                          The arguments are bound against `Tool.signature` (injected parameters
                          such as `model` excluded) or `inspect.signature`
            - bindings  : `{name : value}`, the names pre-bound for the programs
            - readonly  : the names that cannot be (re)assigned (default : every binding). The
                          tool names are always read-only
            - profile   : `calls`, `expressions` or `control` (see the package docstring)
            - max_steps : budget of evaluated nodes for a whole `run` (see `guards.py`)
            - implicit_fstrings : whether a plain string literal is read as an f-string (see
                          `fstrings.py`) : `False`, `True` (its fields may call the **pure** tools :
                          those whose `pure` attribute is truthy — a plain function has none), or
                          the names of the tools its fields may call (e.g. the date functions of
                          the card writer) — not with the profile `calls`
            - lang      : the language of the messages of the `ToolError`s raised by the tools

        An interpreter holds no state between runs : `run` can be called many times (each run
        has its own variables, budget and output). A **session** of successive programs (the
        rounds of a tool-calling loop) chains them explicitly : `run(code, variables =
        previous.variables)`.
    """
    def __init__(self,
                 tools,
                 *,

                 bindings   = None,
                 readonly   = None,
                 profile    = CALLS,
                 max_steps  = 10_000,
                 implicit_fstrings  = False,
                 lang       = 'en'
                ):
        if profile not in PROFILES:
            raise ValueError('Unknown profile {!r}, expected one of {}'.format(profile, PROFILES))
        elif implicit_fstrings and profile == CALLS:
            raise ValueError('`implicit_fstrings` needs the f-strings of the profile {!r} or {!r}'.format(EXPRESSIONS, CONTROL))

        self.profile    = profile
        self.max_steps  = max_steps
        self.lang       = lang

        self.tools      = {}
        self.signatures = {}
        for name, tool in _normalize_tools(tools):
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError('Invalid tool name : {!r}'.format(name))
            elif name in self.tools:
                raise ValueError('Duplicated tool name : {!r}'.format(name))
            self.tools[name]    = tool
            self.signatures[name]   = _signature_of(tool)

        self.bindings   = dict(bindings or {})
        readonly    = set(self.bindings) if readonly is None else set(readonly)
        self.readonly   = frozenset(readonly | set(self.tools))

        # `None` : no implicit f-string ; else the tools callable in their fields
        if not implicit_fstrings:
            self.implicit_fstrings = None
        elif implicit_fstrings is True:
            # the tools declared pure (e.g. `Tool(pure = True)`)
            self.implicit_fstrings = frozenset(
                name for name, tool in self.tools.items() if getattr(tool, 'pure', False)
            )
        else:
            self.implicit_fstrings = frozenset([implicit_fstrings] if isinstance(implicit_fstrings, str) else implicit_fstrings)
            unknown = self.implicit_fstrings - set(self.tools)
            if unknown: raise ValueError('`implicit_fstrings` : unknown tool(s) {}'.format(sorted(unknown)))

    def __repr__(self):
        return '<Interpreter profile={} tools={} bindings={}>'.format(
            self.profile, list(self.tools), len(self.bindings)
        )

    def run(self, code, *, variables = None):
        """
            Runs `code` statement by statement, returns a `Program` ; never raises because of the
            program. `variables` : the initial variables (e.g. those of the previous program of a
            session), copied — the given `dict` is never mutated. The `log`s of the tools are
            captured per statement (`StatementResult.logs`)
        """
        code = '' if code is None else str(code)

        evaluator   = _Evaluator(self)
        if variables:
            for name in variables:
                if name in self.readonly:
                    raise ValueError('The variable {!r} shadows a read-only name'.format(name))
            evaluator.variables.update(variables)
        statements  = []
        exhausted   = None
        normalized  = code.replace('\r\n', '\n').replace('\r', '\n')
        for index, (node, source, lineno, error) in enumerate(_parse_statements(normalized)):
            value   = None
            logs    = []
            printed = evaluator.stdout.tell()
            if error is None and exhausted is not None:
                error = exhausted
            elif error is None:
                # the logs made before a failure are kept : their calls did happen
                with capture_logs() as logs:
                    try:
                        value = evaluator.execute(node)
                    except StepLimitError as e:
                        error = exhausted = format_error(e, self.lang)
                    except Exception as e:
                        error = format_error(e, self.lang)

            statements.append(StatementResult(
                index   = index,
                source  = source,
                lineno  = lineno,
                target  = _target_of(node),
                value   = value if error is None else None,
                error   = error,
                output  = evaluator.stdout.getvalue()[printed :],
                logs    = logs
            ))

        return Program(
            code    = code,
            statements  = statements,
            variables   = evaluator.variables,
            stdout  = evaluator.stdout.getvalue()
        )
