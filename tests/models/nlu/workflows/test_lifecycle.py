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

""" Tests for the shared :class:`Node` lifecycle : root-context handling, ``__graph__`` cleanup,
abortion, the singleton registry (:class:`NodeManager`) and (de)serialization.
"""

import pytest

from models.nlu.workflows import FunctionNode, ValueNode
from models.nlu.workflows.nodes.node import NodeManager
from models.nlu.workflows.nodes import deserialize


# --- start() contract --------------------------------------------------------------

def test_start_uses_kwargs_as_root_context(asserts):
    # with no positional context, the root node treats its kwargs as the initial context
    node = FunctionNode(lambda ctx: ctx['a'] + ctx['b'])
    ctx, res = node.start(a = 5, b = 7)

    asserts.assert_equal(12, res)
    asserts.assert_equal({'a' : 5, 'b' : 7}, ctx)

def test_start_cleans_up_graph_marker():
    # the internal `__graph__` root marker must not leak into the returned context
    node = FunctionNode(lambda ctx: None)
    ctx, _ = node.start({'a' : 1})
    assert '__graph__' not in ctx


# --- abortion ----------------------------------------------------------------------

def test_abort_skips_execution():
    # regression : `abort()` must actually flip `is_aborted()` (it used to set a dead attribute),
    # so a following `start()` skips `run` entirely
    calls = []
    node = FunctionNode(lambda ctx: calls.append('ran'))

    node.abort()
    assert node.is_aborted()

    ctx, res = node.start({})
    assert res is None
    assert calls == [], 'An aborted node must not execute its body'

def test_context_abort_flag_skips_execution():
    calls = []
    node = FunctionNode(lambda ctx: calls.append('ran'))

    ctx, res = node.start({'__abort__' : True})
    assert res is None
    assert calls == []


# --- singleton registry (NodeManager) ----------------------------------------------

def test_nodes_are_singletons_by_name(asserts):
    # a name already in the registry returns the *existing* instance ; the second
    # construction (and its args) is ignored — hence the per-test registry reset
    a = ValueNode(1, name = 'shared')
    b = ValueNode(2, name = 'shared')
    assert a is b
    asserts.assert_equal(1, a.start({})[1])

def test_get_wraps_callable():
    assert isinstance(NodeManager.get(lambda ctx: 1), FunctionNode)

def test_get_returns_node_as_is():
    node = ValueNode(1)
    assert NodeManager.get(node) is node

def test_get_resolves_registered_name():
    node = ValueNode(1, name = 'foo')
    assert NodeManager.get('foo') is node

def test_get_unknown_name_raises():
    with pytest.raises(KeyError):
        NodeManager.get('does-not-exist')

def test_get_maps_over_list(asserts):
    nodes = NodeManager.get([ValueNode(1, name = 'n1'), ValueNode(2, name = 'n2')])
    asserts.assert_equal(2, len(nodes))
    assert all(isinstance(n, ValueNode) for n in nodes)


# --- (de)serialization -------------------------------------------------------------

def test_get_config_exposes_class_and_fields(asserts):
    config = ValueNode(42, output_key = 'out', name = 'const').get_config()
    asserts.assert_equal('ValueNode', config['class_name'])
    asserts.assert_equal(42, config['value'])
    asserts.assert_equal('out', config['output_key'])

def test_deserialize_rebuilds_node(asserts):
    node = deserialize({'class_name' : 'ValueNode', 'value' : 7, 'output_key' : 'r'})
    assert isinstance(node, ValueNode)

    ctx, res = node.start({})
    asserts.assert_equal(7, res)
    asserts.assert_equal(7, ctx['r'])

def test_clone_produces_independent_instance(asserts):
    original = ValueNode(42, output_key = 'out', name = 'const')
    clone    = original.clone()

    assert clone is not original
    assert clone.name != original.name
    asserts.assert_equal(42, clone.start({})[1])
