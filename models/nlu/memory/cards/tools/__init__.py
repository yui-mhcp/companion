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
    The **tools of the card writer**, one module per operation, each one self-contained (see `base.py`) :
        - `write.py`    : `write` (creates / replaces a card)
        - `edit.py`     : `edit` (replaces a passage, appends)
        - `agenda.py`   : `plan` / `reschedule` / `cancel` (the entries of the agenda)
        - `dates.py`    : `before` / `after` (pure : the relative dates)

    Every `CardTool` subclass with a `name` defined in a module of this package (not starting with
    `_`) is registered here : adding a tool to the writer = dropping a module in this package. The
    tools are offered in their `order` (the stubs of the prompt).
"""

from utils.generic_utils import import_submodules

from .base import CardTool, has_apply

_tools  = {}

for _module in import_submodules(__package__, filter_fn = lambda name: name.endswith('.py')):
    for _value in vars(_module).values():
        if not (isinstance(_value, type) and issubclass(_value, CardTool) and _value.name): continue
        if _value.name not in _tools:
            _tools[_value.name] = _value
        elif _tools[_value.name] is not _value:
            raise ValueError('Two card tools are named `{}`'.format(_value.name))

_tools  = dict(sorted(_tools.items(), key = lambda item: (item[1].order, item[0])))

def card_tool_classes():
    """ The `CardTool` classes, in prompt order """
    return list(_tools.values())

def get_card_tool(op):
    """ The `CardTool` class applying the operation `op` (`write`, `plan`, ...), `None` if unknown """
    tool = _tools.get(op, None)
    return tool if tool is not None and has_apply(tool) else None

def operation_card(op):
    """ The name (of the store) of the card the operation `op` writes (`CardTool.card_of`) """
    tool = get_card_tool(op.op)
    if tool is None: raise ValueError('Unknown operation : {!r}'.format(op.op))
    return tool.card_of(op)

def apply_operation(state, op, *, t, unit, base = None, ids = None):
    """
        Applies the accepted `op` to `state` with the `apply` of its tool : `(changed object,
        details | None)` (the `text.Edit` of an `edit`). Raises a `CardError` when it cannot apply.
            - unit  : the id of the unit (the provenance of the new version : `{unit, messages}`)
            - base  : the state the writer worked on (its default special cards, see `CardTool.apply`)
            - ids   : `{writer id : id}` of the agenda entries created by the unit (commit only)
    """
    tool = get_card_tool(op.op)
    if tool is None: raise ValueError('Unknown operation : {!r}'.format(op.op))
    source = {'unit' : unit, 'messages' : list(op.messages)}
    return tool.apply(state, op, t = t, source = source, base = base, ids = ids)
