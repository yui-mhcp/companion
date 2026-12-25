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
    `InnerContext` : what every hook of an `InnerTool` receives — the inner conversation, the language of its texts, the
    time, the resources of the request, the turn it is asked in (`None` : out of a turn), the tools called in the inner
    conversation since its opening (`calls`) and its **state** (`state`). Adding an information here changes no
    signature.

    **The state of an inner conversation** (`InnerState`) : json-able values kept by the engine with the inner
    conversation (`InnerConversation.state`, saved with it), e.g. a draft, the board of a game. A tool reads it as a
    mapping and changes it with `update` :
        - in a call of a tool, during a turn : the change is an **effect** (`StateUpdate`), applied when the turn is
          committed (an aborted turn changes nothing) — the context of the turn sees it at once ;
        - out of a turn (an opening, an event, an edit of an approver) : written in the inner conversation at once,
          saved by the engine with it — or at once when the state is given a `save` (e.g. during a delivery, each
          publication persisted before the next one).
    A value `None` removes its key.
"""

import json

from typing import Any, Dict
from dataclasses import dataclass, field
from collections.abc import Mapping

from ...conversations.message import TOOL_CALL
from ..effects import capturing, emit_effect

@dataclass
class StateUpdate:
    """ The change of the state of the inner conversation of the turn asked by a call (`values`, `None` : a key
        removed), applied when the turn is committed """
    values  : Dict[str, Any]
    call_id : str   = None

class InnerState(Mapping):
    """ The state of the inner conversation `inner` (see the module docstring), with the changes of the current turn not
        committed yet (`pending`). `save` : called after each change written out of a turn (`None` : the engine saves
        the inner conversation later) """
    def __init__(self, inner, save = None):
        self.inner      = inner
        self.pending    = {}
        self.save       = save

    def __getitem__(self, key):
        return self._values()[key]

    def __iter__(self):
        return iter(self._values())

    def __len__(self):
        return len(self._values())

    def __repr__(self):
        return '<InnerState {}>'.format(self._values())

    def update(self, values = None, ** kwargs):
        """ Changes the state : `values` and `kwargs` (`None` : the key removed), json-able (a `ValueError` otherwise) """
        values = {** (values or {}), ** kwargs}
        if not values: return
        try:
            json.dumps(values)
        except (TypeError, ValueError) as e:
            raise ValueError('The state of an inner conversation is json-able : {}'.format(e)) from None
        if capturing():
            emit_effect(StateUpdate(dict(values)))
            self.pending.update(values)
        else:
            apply_state(self.inner, values)
            if self.save is not None: self.save()

    def to_dict(self):
        return dict(self._values())

    def _values(self):
        values = {** (getattr(self.inner, 'state', None) or {}), ** self.pending}
        return {key : value for key, value in values.items() if value is not None}

@dataclass
class InnerContext:
    """
        The context of a hook (see the module docstring) :
            - inner     : the inner conversation (`InnerConversation`)
            - lang      : the language of the texts the hook returns
            - now       : the time of what the hook serves (a timestamp, `None` : unknown)
            - resources : what the model gives the tools besides their arguments (`{name : resource}`, e.g. `skills`)
            - turn      : the turn of the inner conversation the hook is asked in (`None` : out of a turn)
            - timezone  : the calendar of its dates (an IANA name, `None` : the local time of the machine)
    """
    inner   : Any
    lang    : str   = 'en'
    now     : float = None
    resources   : Dict[str, Any]    = field(default_factory = dict)
    turn    : Any   = field(default = None, repr = False)
    timezone    : str   = None

    def __post_init__(self):
        self.state = InnerState(self.inner)

    @property
    def calls(self):
        """ The names of the tools the agent called in the inner conversation since its opening (see `agent_calls`) """
        return agent_calls(self.inner, self.turn)

def apply_state(inner, values):
    """ Writes `values` in the state of the inner conversation `inner` (`None` : the key removed) — the caller saves the
        inner conversation """
    state = dict(getattr(inner, 'state', None) or {})
    for key, value in values.items():
        if value is None: state.pop(key, None)
        else: state[key] = value
    inner.state = state

def agent_calls(inner, turn = None):
    """ The names of the tools the agent called in the inner conversation `inner` since its opening : the calls of its
        active session and, during a `turn`, those of its rounds so far and the skills it called (its current round
        included) """
    names   = set()
    session = turn.session if turn is not None else getattr(inner, 'active_session', None)
    for message in (session.messages if session is not None else ()):
        if message.role != 'assistant' or not isinstance(message.content, list): continue
        names.update(
            item['name'] for item in message.content
            if isinstance(item, dict) and item.get('type', None) == TOOL_CALL and item.get('name', None)
        )
    if turn is not None:
        names.update(call.name for tool_round in turn.tool_rounds for call in tool_round.calls if call.name)
        if getattr(turn, 'skills', None) is not None: names.update(call.get('name', None) for call in turn.skills.calls)
    names.discard(None)
    return names
