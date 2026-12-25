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

from utils.generic_utils import import_submodules
from utils.translation import Translation
from .schema import format_annotation, format_signature, json_schema, coerce_argument
from .tool import Tool, ToolError, tool, normalize_tools, tool_from_spec
from .toolkit import Toolkit
from .logs import log, capture_logs
from .interpreter import (
    CALLS, EXPRESSIONS, CONTROL, PROFILES,
    Interpreter, Program, StatementResult, extract_program,
    InterpreterError, UnsupportedSyntax, ReadOnlyError, StepLimitError, SizeLimitError
)
from .tool_calls import NATIVE, PYTHON, TOOL_MODES, TOOL_CALL, TOOL_RESULT, ToolCall, ToolRound, new_call_id
from .effects import emit_effect, capture_effects, capturing, current_effects
from .views import Display, View, show_view
from .registry import ENTRY_POINTS, register_packages, registered_names, registered_packages, registered_tools
from .inner import (
    InnerTool, DeliveryRefused, EditRefused, Suspension, InnerDecision, StateUpdate, FinishTool, AbandonTool,
    InnerContext, InnerState, Notice, Fact, EditableText, EditableChoice, Closing, agent_tools,
    tool_families, review_version, text_diff
)

# auto-registration : the `Tool` subclasses and instances of every (non-`_`) module
for module in import_submodules(__package__):
    globals().update({
        k : v for k, v in vars(module).items()
        if isinstance(v, Tool) or (isinstance(v, type) and issubclass(v, Tool))
    })
