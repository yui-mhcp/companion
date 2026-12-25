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
    The agents taking part in the inner conversations (`AgentMember`, see `inner.py`), built from the configuration of
    a bot : `{agent id : spec}`, each `spec` a `dict` (its `adapter`, the kwargs of its member and of its agent) or the
    path of a YAML file holding one (e.g. `config/agents/claude.yaml`).

        - `member.py`   : `PromptedMember`, an agent of the model (`models.nlu.agents`, its class by its `adapter` :
                          `AGENTS`) prompted by the bot, one run per message addressing it
"""

import os
import inspect

from .member import PromptedMember

def agent_factories(agents):
    """ `{agent id : factory(agent id) -> AgentMember}` from `agents` : a factory kept as it is, a spec (a `dict`, or
        the path of a YAML file holding one) built by `member_factory` (`None` : none) """
    if not agents: return None
    factories = {}
    for agent_id, spec in agents.items():
        factories[agent_id] = spec if callable(spec) else member_factory(load_spec(spec))
    return factories

def load_spec(spec):
    """ The spec of an agent : `spec`, or the YAML file it names (relative to the working directory) """
    if isinstance(spec, dict): return dict(spec)
    if not isinstance(spec, str): raise ValueError('The spec of an agent is a dict or a path, got {!r}'.format(spec))
    from utils import load_yaml

    loaded = load_yaml(os.path.expanduser(spec))
    if not isinstance(loaded, dict): raise ValueError('The agent spec {} is empty or not a mapping'.format(spec))
    return loaded

def member_factory(spec):
    """ The factory of the members of `spec` : a `PromptedMember` (the keys of its arguments) of a new agent of the class
        of its `adapter` (`models.nlu.agents.AGENTS`, the other keys) """
    from models.nlu.agents import AGENTS

    spec    = dict(spec)
    adapter = spec.pop('adapter', None)
    if adapter not in AGENTS:
        raise ValueError('Unknown agent adapter {!r} (one of {})'.format(adapter, sorted(AGENTS)))
    keys    = set(inspect.signature(PromptedMember).parameters) - {'id', 'agent'}
    member  = {key : value for key, value in spec.items() if key in keys}
    agent   = {key : value for key, value in spec.items() if key not in keys}
    cls     = AGENTS[adapter]
    return lambda agent_id: PromptedMember(agent_id, cls(** agent), ** member)
