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

""" Tests for the iterator nodes : :class:`SequentialIteratorNode`,
:class:`ParallelIteratorNode`, the :class:`IteratorNode` dispatcher and :class:`AnyNode`.

The iterable may be given as a literal (wrapped in a ``ValueNode``) or as a context key
(wrapped in a ``ContextValueNode``).
"""

import pytest

from models.nlu.workflows import (
    IteratorNode, SequentialIteratorNode, ParallelIteratorNode, AnyNode, FunctionNode
)


# --- SequentialIteratorNode --------------------------------------------------------

def test_sequential_iterator_processes_every_item(asserts):
    graph = SequentialIteratorNode(
        FunctionNode(lambda ctx: ctx['seen'].append(ctx['x'])),
        [1, 2, 3],
        item_key = 'x',
    )
    ctx, res = graph.start({'seen' : []})

    asserts.assert_equal([1, 2, 3], ctx['seen'])
    # the shared context keeps the last bound item
    asserts.assert_equal(3, ctx['x'])

def test_sequential_iterator_returns_last_body_result(asserts):
    graph = SequentialIteratorNode(
        FunctionNode(lambda ctx: ctx['x'] * 10), [1, 2, 3], item_key = 'x'
    )
    asserts.assert_equal(30, graph.start({})[1])

def test_iterator_reads_iterable_from_context_key(asserts):
    graph = SequentialIteratorNode(
        FunctionNode(lambda ctx: ctx['x'] * 10), 'items', item_key = 'x'
    )
    asserts.assert_equal(30, graph.start({'items' : [1, 2, 3]})[1])


# --- ParallelIteratorNode ----------------------------------------------------------

def test_parallel_iterator_maps_and_preserves_order(asserts):
    graph = ParallelIteratorNode(
        FunctionNode(lambda ctx: ctx['x'] * 2), [1, 2, 3], item_key = 'x'
    )
    ctx, res = graph.start({})

    asserts.assert_equal([2, 4, 6], res)
    # each item runs on an isolated copy -> the bound item never leaks to the parent
    assert 'x' not in ctx

def test_parallel_iterator_empty(asserts):
    graph = ParallelIteratorNode(FunctionNode(lambda ctx: ctx['x']), [], item_key = 'x')
    asserts.assert_equal([], graph.start({})[1])

def test_parallel_iterator_single(asserts):
    graph = ParallelIteratorNode(FunctionNode(lambda ctx: ctx['x'] * 2), [5], item_key = 'x')
    asserts.assert_equal([10], graph.start({})[1])


# --- IteratorNode dispatcher -------------------------------------------------------

def test_iterator_dispatch_parallel():
    node = IteratorNode(FunctionNode(lambda ctx: ctx['x']), [1], 'x', parallel = True)
    assert isinstance(node, ParallelIteratorNode)

def test_iterator_dispatch_sequential():
    node = IteratorNode(FunctionNode(lambda ctx: ctx['x']), [1], 'x', parallel = False)
    assert isinstance(node, SequentialIteratorNode)
    assert not isinstance(node, ParallelIteratorNode)

def test_iterator_dispatch_requires_parallel_flag():
    with pytest.raises(RuntimeError):
        IteratorNode(FunctionNode(lambda ctx: ctx['x']), [1], 'x')


# --- AnyNode -----------------------------------------------------------------------

def test_any_node_true_when_some_item_matches():
    graph = AnyNode(FunctionNode(lambda ctx: ctx['x']), [0, 0, 1], item_key = 'x')
    assert graph.start({})[1] is True

def test_any_node_false_when_no_item_matches():
    graph = AnyNode(FunctionNode(lambda ctx: ctx['x']), [0, 0, 0], item_key = 'x')
    assert graph.start({})[1] is False

def test_any_node_empty_is_false():
    graph = AnyNode(FunctionNode(lambda ctx: ctx['x']), [], item_key = 'x')
    assert graph.start({})[1] is False

def test_any_node_single_item():
    graph = AnyNode(FunctionNode(lambda ctx: ctx['x']), [1], item_key = 'x')
    assert graph.start({})[1] is True
