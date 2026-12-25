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

""" The context of the hooks of an inner conversation (`models.nlu.tools.inner.context`) : the state of an inner
conversation — written at once out of a turn, an effect applied at the commit in a call (seen at once by the context of
the turn) —, and the tools called in the inner conversation since its opening. """

import pytest

from models.nlu.conversations import InnerConversation
from models.nlu.tools import StateUpdate, InnerContext, capture_effects
from models.nlu.tools.inner import apply_state, agent_calls


def _inner():
    return InnerConversation(parent = 'dm', inner_id = 'game-1', opener = {'kind' : 'tool', 'tool' : 'game'})

def test_the_state_out_of_a_turn_is_written_at_once():
    inner = _inner()
    ctx   = InnerContext(inner)
    assert dict(ctx.state) == {} and len(ctx.state) == 0
    ctx.state.update({'word' : 'kayak'}, tries = 3)
    assert inner.state == {'word' : 'kayak', 'tries' : 3} and ctx.state['tries'] == 3
    # `None` removes a key
    ctx.state.update(tries = None)
    assert inner.state == {'word' : 'kayak'} and 'tries' not in ctx.state

def test_the_state_out_of_a_turn_may_be_saved_at_each_change():
    inner, saved = _inner(), []
    ctx   = InnerContext(inner)
    ctx.state.save = lambda: saved.append(dict(inner.state))
    ctx.state.update(step = 1)
    ctx.state.update(step = 2)
    assert saved == [{'step' : 1}, {'step' : 2}]
    # never in a call : the effect is applied at the commit, saved with the turn
    with capture_effects():
        ctx.state.update(step = 3)
    assert saved == [{'step' : 1}, {'step' : 2}]

def test_the_state_in_a_call_is_an_effect():
    """ Seen at once by its context, written in the inner conversation at the commit only (an aborted turn changes
        nothing) """
    inner = _inner()
    inner.state = {'word' : 'kayak'}
    ctx   = InnerContext(inner)
    with capture_effects() as effects:
        ctx.state.update(guessed = ['k'], word = None)
    assert effects == [StateUpdate({'guessed' : ['k'], 'word' : None})]
    assert inner.state == {'word' : 'kayak'} and ctx.state.to_dict() == {'guessed' : ['k']}
    for effect in effects: apply_state(inner, effect.values)
    assert inner.state == {'guessed' : ['k']}

def test_the_state_is_json():
    with pytest.raises(ValueError):
        InnerContext(_inner()).state.update(board = object())

def test_the_calls_of_a_inner_conversation():
    """ The calls of its active session (out of a turn) """
    inner = _inner()
    session, _ = inner.resolve_session(1.)
    session.add_message(content = [
        {'type' : 'tool_call', 'name' : 'guess', 'id' : 'call_1'}, {'type' : 'text', 'text' : 'E ?'}
    ], role = 'assistant', time = 1.)
    session.add_message(text = 'yes', role = 'user', time = 2.)
    assert agent_calls(inner) == {'guess'} and InnerContext(inner).calls == {'guess'}
    assert agent_calls(_inner()) == set()
