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
    `Toolkit` : a `Tool` grouping other tools (the keras `CallbackList` of the tools, like
    `MemoryList` for the memories) — the tools sharing a state (e.g. the working copy of the card
    writer) and the protocol of a tool-calling loop. It is never called itself : the model calls its
    **leaves** (`leaves`), its hooks being dispatched to its tools :

        leaves()            the callable tools (nested toolkits flattened), in order
        bindings()          the merged bindings of its tools and its own (a name bound twice is an error)
        finalize(round)     calls the `finalize` of each tool, in order

    and it defines the **protocol** of the loop — its own value, else the one of its nested toolkits :
        profile             the `Interpreter` profile (`calls` / `expressions` / `control`) : the most
                            restrictive one declared (default : `control`)
        lead                the forced start of each pass following a round (e.g. the opening of the
                            next code block)
        tools_format        the template of the `python_tools` section of the system prompt (a jinja
                            template receiving `python_signatures`), for a toolkit owning its protocol
        implicit_fstrings   whether the plain strings of the programs are read as f-strings whose
                            fields may call the `pure` tools (see `Interpreter`)
        continue_truncated  whether a python block cut by the generation budget (left open by its
                            pass) is executed as a round (`ToolRound.truncated`) — the toolkit's
                            `finalize` then decides of the rest (e.g. the output asking to continue
                            it, the `lead` of the next pass) ; default : the turn ends with it
    (two different `lead` / `tools_format` / `implicit_fstrings` / `continue_truncated` are an error).
    A toolkit with its own `tools_format` or `continue_truncated` **owns its protocol** (`owns_protocol`) :
    the result of its turn is its rounds, not the text of the answer (e.g. the card writer).

    Two leaves of a toolkit never share a name.

    `BaseLLM.infer(tools = [...])` gathers the given tools and those of the memories into a root
    `Toolkit` : a turn talks to a single tool. A subclass owning the loop (e.g. `CardToolkit`)
    overrides `finalize` (its output, its stop rule) and defines its protocol.

    A tool of the toolkit taking a `toolkit` parameter receives it (`Tool.bind(toolkit = ...)`).

    ```python
    toolkit = Toolkit([search, read], profile = 'expressions', bindings = {'T1' : turn})
    [tool.name for tool in toolkit.leaves()]    # ['search', 'read']
    ```
"""

from .tool import Tool, normalize_tools

# the `Interpreter` profiles, from the most restrictive (see `interpreter.PROFILES`)
_PROFILES   = ('calls', 'expressions', 'control')

class Toolkit(Tool):
    """
        Arguments :
            - tools     : its tools (`Tool`s, callables, nested `Toolkit`s)
            - bindings  : its own bindings (a `dict`, or a callable returning it)
            - profile / lead / tools_format / implicit_fstrings / continue_truncated : its protocol (see
              the module docstring)
            - kwargs    : see `Tool` (`name`, `description`, ...)
    """
    profile = None
    lead    = None
    tools_format    = None
    implicit_fstrings   = None
    continue_truncated  = None

    def __init__(self,
                 tools  = (),
                 *,

                 bindings   = None,
                 profile    = None,
                 lead       = None,
                 tools_format   = None,
                 implicit_fstrings  = None,
                 continue_truncated = None,

                 ** kwargs
                ):
        kwargs.setdefault('name', self.name or type(self).__name__)
        super().__init__(** kwargs)
        for key, value in (
            ('profile', profile), ('lead', lead), ('tools_format', tools_format), ('implicit_fstrings', implicit_fstrings),
            ('continue_truncated', continue_truncated)
        ):
            if value is not None: setattr(self, key, value)
        self.tools  = [tool.bind(toolkit = self) for tool in normalize_tools(list(tools))]
        self._bindings  = bindings

        names = [tool.name for tool in self.leaves()]
        if len(set(names)) != len(names):
            raise ValueError('Duplicated tool names : {}'.format(sorted({n for n in names if names.count(n) > 1})))

    def __repr__(self):
        return '<{} name={} tools={}>'.format(type(self).__name__, self.name, [tool.name for tool in self.tools])

    def __len__(self):
        return len(self.tools)

    def __iter__(self):
        return iter(self.tools)

    def __call__(self, * args, ** kwargs):
        raise TypeError('A `Toolkit` is not callable : its tools are (`leaves`)')

    @property
    def tools_by_name(self):
        return {tool.name : tool for tool in self.leaves()}

    def bind(self, ** injected):
        """ A toolkit receives nothing : `bind` its leaves """
        return self

    ##############################
    #       Loop hooks           #
    ##############################

    def leaves(self):
        for tool in self.tools: yield from tool.leaves()

    def bindings(self):
        own = self._bindings() if callable(self._bindings) else self._bindings
        bindings = dict(own or {})
        for tool in self.tools:
            for name, value in tool.bindings().items():
                if name in bindings and bindings[name] is not value:
                    raise ValueError('The name {!r} is bound twice (by {})'.format(name, tool.name))
                bindings[name] = value
        return bindings

    def finalize(self, tool_round):
        for tool in self.tools: tool.finalize(tool_round)

    def _toolkits(self):
        return [tool for tool in self.tools if isinstance(tool, Toolkit)]

    def _unique(self, attr):
        """ The `attr` of the toolkit, else the one of its nested toolkits (two different ones are an error) """
        own = getattr(self, attr, None)
        if own is not None: return own

        values = []
        for toolkit in self._toolkits():
            value = toolkit._unique(attr)
            if value is not None and value not in values: values.append(value)
        if len(values) > 1:
            raise ValueError('The tools of {} define {} different `{}`'.format(self.name, len(values), attr))
        return values[0] if values else None

    def get_lead(self):
        return self._unique('lead')

    def get_tools_format(self):
        return self._unique('tools_format')

    def get_implicit_fstrings(self):
        return self._unique('implicit_fstrings')

    def get_continue_truncated(self):
        return self._unique('continue_truncated')

    def owns_protocol(self):
        """ Whether the toolkit owns the protocol of its loop : its own `python_tools` format, or the continuation of a
            cut block """
        return self.get_tools_format() is not None or bool(self.get_continue_truncated())

    def get_profile(self, default = 'control'):
        """ The most restrictive profile declared (by the toolkit or a nested one), else `default` """
        declared = [self.profile] + [toolkit.get_profile(None) for toolkit in self._toolkits()]
        declared = [profile for profile in declared if profile is not None]
        if not declared: return default
        return min(declared, key = _PROFILES.index)

    ##############################
    #         Rendering          #
    ##############################

    def to_signature(self, lang = 'en'):
        """ The stubs of its leaves, separated by a blank line """
        return '\n\n'.join(tool.to_signature(lang) for tool in self.leaves())

    def to_json(self, lang = 'en'):
        """ The function schemas of its leaves (a `list`) """
        return [tool.to_json(lang) for tool in self.leaves()]
