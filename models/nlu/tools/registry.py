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
    The **registry of the tools** : how the name of a configured tool (`tools: [{tool : name, ...}]`, see
    `tool.tool_from_spec`) finds its implementation, wherever it is defined. In order :
        1. the tools of the mechanism (`models.nlu.tools`, auto-registered) ;
        2. the tools of the **registered packages** (`register_packages`, e.g. the `tool_packages` of a configuration :
           a tree of tools in development, without installation) — each package auto-registers its tools (the `Tool`
           classes and instances of its namespace) ;
        3. the **entry points** of the group `ENTRY_POINTS` (`yui_companion.tools`) : an installed package registers its
           tools without changing this one ;
        4. a **dotted path** `package.module:Name` (a `Tool` class or instance).

    A name is found by its tool's `name` (a class by the `name` it defines itself). The first source holding it wins.
    The names of the registry are the names no skill may take (`skills.manifest.reserved_names`).
"""

import logging
import importlib
import threading

from importlib.metadata import entry_points

logger = logging.getLogger(__name__)

# the group of the entry points of the tools of an installed package
ENTRY_POINTS    = 'yui_companion.tools'

_lock       = threading.Lock()
# the names of the registered packages, in the order of their registration
_packages   = []
# the tools of the entry points (`{name : tool or class}`), loaded once
_entry_tools    = None

def register_packages(packages):
    """ Registers the packages of tools `packages` (a name, or a list of names of importable packages) : imported now (a
        missing package raises its `ImportError`), their tools found from then on """
    if not packages: return
    if isinstance(packages, str): packages = [packages]
    for name in packages:
        importlib.import_module(name)
        with _lock:
            if name not in _packages:
                _packages.append(name)
                logger.info('[tools] The package of tools {} is registered'.format(name))

def registered_packages():
    """ The names of the registered packages (see `register_packages`) """
    with _lock:
        return list(_packages)

def registered_tools():
    """ `{name : tool or class}` : the tools of the sources of the registry (the mechanism, the registered packages, the
        entry points), the first source holding a name winning """
    from .. import tools as mechanism

    found = {}
    sources = [vars(mechanism)] + [vars(importlib.import_module(name)) for name in registered_packages()]
    for namespace in sources:
        for name, value in _tools_of(namespace).items(): found.setdefault(name, value)
    for name, value in _entry_point_tools().items(): found.setdefault(name, value)
    return found

def registered_names():
    """ The names of the registered tools """
    return set(registered_tools())

def resolve(name):
    """ The tool (a `Tool` instance) or the class of tools registered as `name`, else the object a dotted path
        `package.module:Name` names — a `ValueError` when none """
    found = registered_tools().get(name, None)
    if found is not None: return found
    if ':' in name:
        module, _, attribute = name.partition(':')
        try:
            value = getattr(importlib.import_module(module), attribute)
        except (ImportError, AttributeError) as e:
            raise ValueError('No tool at {!r} : {}'.format(name, e)) from None
        if _is_tool(value): return value
        raise ValueError('{!r} is not a tool'.format(name))
    raise ValueError('No registered tool named {!r}'.format(name))

def _tools_of(namespace):
    """ `{name : tool or class}` : the `Tool` instances and the `Tool` classes defining their own `name` of `namespace` """
    found = {}
    for value in namespace.values():
        if not _is_tool(value): continue
        name = value.__dict__.get('name', None) if isinstance(value, type) else value.name
        if isinstance(name, str) and name: found.setdefault(name, value)
    return found

def _entry_point_tools():
    """ The tools of the entry points of `ENTRY_POINTS` (loaded once, a failing one logged and skipped) """
    global _entry_tools
    with _lock:
        if _entry_tools is not None: return _entry_tools
        tools = {}
        for entry in entry_points(group = ENTRY_POINTS):
            try:
                value = entry.load()
            except Exception as e:
                logger.error('[tools] The entry point {} failed : {!r}'.format(entry.name, e))
                continue
            namespace = vars(value) if not _is_tool(value) else {entry.name : value}
            for name, tool in _tools_of(namespace).items(): tools.setdefault(name, tool)
        _entry_tools = tools
        return tools

def _is_tool(value):
    from .tool import Tool
    return isinstance(value, Tool) or (isinstance(value, type) and issubclass(value, Tool))
