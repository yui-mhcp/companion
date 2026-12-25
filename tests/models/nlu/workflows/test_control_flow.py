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

""" Tests for the control-flow nodes : :class:`ConditionNode`, :class:`BranchingNode`,
:class:`LoopNode`.
"""

from models.nlu.workflows import ConditionNode, BranchingNode, LoopNode, ValueNode, FunctionNode


# --- ConditionNode -----------------------------------------------------------------

def test_condition_true_branch(asserts):
    graph = ConditionNode(
        lambda ctx: ctx['number'] > 0,
        ValueNode(True, output_key = 'positive'),
        ValueNode(False, output_key = 'positive')
    )
    ctx, res = graph.start({'number' : 5})

    asserts.assert_equal({'number' : 5, 'positive' : True}, ctx)
    assert res is True

def test_condition_false_branch(asserts):
    graph = ConditionNode(
        lambda ctx: ctx['number'] > 0,
        ValueNode(True, output_key = 'positive'),
        ValueNode(False, output_key = 'positive')
    )
    ctx, res = graph.start({'number' : -5})

    asserts.assert_equal({'number' : -5, 'positive' : False}, ctx)
    assert res is False

def test_condition_without_false_branch_returns_none(asserts):
    graph = ConditionNode(lambda ctx: False, ValueNode('yes'))
    ctx, res = graph.start({})
    assert res is None


# --- BranchingNode -----------------------------------------------------------------

def test_branching_dispatches_on_value(asserts):
    graph = BranchingNode(
        lambda ctx: ctx['lang'],
        {'fr' : ValueNode('bonjour'), 'en' : ValueNode('hello')}
    )
    asserts.assert_equal('bonjour', graph.start({'lang' : 'fr'})[1])
    asserts.assert_equal('hello', graph.start({'lang' : 'en'})[1])

def test_branching_falls_back_to_default(asserts):
    graph = BranchingNode(
        lambda ctx: ctx['lang'],
        {'fr' : ValueNode('bonjour'), 'default' : ValueNode('?')}
    )
    asserts.assert_equal('?', graph.start({'lang' : 'de'})[1])

def test_branching_no_match_no_default_returns_none():
    graph = BranchingNode(lambda ctx: ctx['lang'], {'fr' : ValueNode('bonjour')})
    assert graph.start({'lang' : 'de'})[1] is None

def test_branching_accepts_list_of_pairs(asserts):
    graph = BranchingNode(
        lambda ctx: ctx['key'],
        [['a', ValueNode(1)], ['b', ValueNode(2)]]
    )
    asserts.assert_equal(2, graph.start({'key' : 'b'})[1])


# --- LoopNode ----------------------------------------------------------------------

def _double(ctx):
    ctx['counter'] *= 2
    return ctx['counter']

def test_loop_stops_on_condition(asserts):
    graph = LoopNode(_double, lambda ctx: ctx['counter'] < 10)
    ctx, res = graph.start({'counter' : 1})

    asserts.assert_equal({'counter' : 16}, ctx)
    asserts.assert_equal(16, res)

def test_loop_stops_on_max_iter(asserts):
    # cond=None -> build wraps a bare `ValueNode(True)` (regression : must not crash)
    graph = LoopNode(_double, max_iter = 10)
    ctx, res = graph.start({'counter' : 1})

    asserts.assert_equal({'counter' : 1024}, ctx)
    asserts.assert_equal(1024, res)

def test_loop_condition_and_max_iter_both_bound(asserts):
    # max_iter caps the loop before the (never-false here) condition would
    graph = LoopNode(_double, lambda ctx: True, max_iter = 3)
    ctx, res = graph.start({'counter' : 1})
    asserts.assert_equal(8, res)
