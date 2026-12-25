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
    The **effects** of a tool call : what a call asks of its turn beyond its result, applied by the turn when it is
    committed (never by the tool itself : an aborted turn has no effect), e.g. the opening of an inner conversation
    (`inner.Suspension`), an event of the inner conversation the turn is in (`inner.InnerDecision`) or a change of its
    state (`inner.StateUpdate`). The view a call shows (`views.Display`) is an effect too, told as soon as its round is
    executed and recorded when the turn is committed.

    A tool calls `emit_effect(effect)` ; the executor of the calls collects them per call (native mode) or per round
    (python mode) with `capture_effects`, and records them on the round (`ToolRound.effects`), each with the id of its
    call (`call_id`). Outside a capture, `emit_effect` raises : an effect is only meaningful within a turn.

    The capture is a `ContextVar`, like the logs (see `logs.py`).
"""

from contextlib import contextmanager
from contextvars import ContextVar

_effects    = ContextVar('tool_effects', default = None)

def emit_effect(effect):
    """ Adds `effect` to the effects of the current call — raises a `RuntimeError` outside a `capture_effects` """
    effects = _effects.get()
    if effects is None: raise RuntimeError('An effect is only emitted by a tool called in a turn')
    effects.append(effect)

def capturing():
    """ Whether the effects are captured here (a tool called in a turn) """
    return _effects.get() is not None

def current_effects():
    """ The effects emitted so far by the current capture (`[]` : none, or no capture) """
    return list(_effects.get() or [])

@contextmanager
def capture_effects():
    """ Collects the effects emitted inside the block into the yielded list """
    effects = []
    token   = _effects.set(effects)
    try:
        yield effects
    finally:
        _effects.reset(token)
