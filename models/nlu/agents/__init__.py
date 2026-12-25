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
    The **agents** the model works with : other models or programs answering prompts in a session of their own (e.g. a
    coding agent in the workshop of the skills), run on demand by their owner — e.g. a member of an inner conversation
    of a bot, which prompts it with the messages addressing it and says its answers.

        - `base.py`         : `Agent`, one run per prompt, its session, its state and its journal
        - `claude_code.py`  : `ClaudeCodeAgent`, the Claude Code CLI (`claude -p`)
"""

from .base import RUNS_FILE, STATE_FILE, Agent
from .claude_code import ClaudeCodeAgent, tool_activity

# the classes of the agents by the name of their adapter (the `adapter` of the spec of an agent of a bot)
AGENTS  = {'claude' : ClaudeCodeAgent}
