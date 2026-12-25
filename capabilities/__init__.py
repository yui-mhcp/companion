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
    **What the companion knows how to do**, beside the mechanism (`models/`) and the host (`bots/`) :

        - `tools/`      : the tools of the application, run in the process of the model and named by a configuration
                          (`tools: [{tool : create_skill, ...}]`) — one folder per tool, its code and its texts. They see
                          the state of the engine (the inner conversation, the memory, the turn), and act in the name of
                          the agent only through an inner conversation its policy approves (an atelier : `create_skill`,
                          `create_post`)
        - `connectors/` : the clients of the external services (one folder per service) : libraries, never tools of the
                          model — used by the tools (outgoing) and the platforms of the bots (incoming)
        - `skills/`     : a source of skills (`SKILL.md`), launched by the runner of the skills in a process of their own,
                          never imported (no `__init__.py`)

    The layers, without cycle (checked by `tests/test_layers.py`) : `models/` imports neither `capabilities` nor `bots` ;
    `capabilities/tools/` imports `models` and `utils`, never `bots`, and reaches a connector at run time only ;
    `capabilities/connectors/` imports `utils` only. A configuration registers the tools (`components.tool_packages :
    [capabilities.tools]`, see `models.nlu.tools.registry`).
"""
