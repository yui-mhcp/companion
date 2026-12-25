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

""" Tests for the atomic "leaf" nodes : :class:`FunctionNode`, :class:`ValueNode`,
:class:`ContextValueNode`.

These carry the fundamental ``run`` contract (context passthrough, ``source_key`` redirection,
``output_key`` write-back, extra-kwargs forwarding) that every other node relies on.
"""

from models.nlu.workflows import FunctionNode, ValueNode, ContextValueNode


# --- FunctionNode ------------------------------------------------------------------

def test_function_receives_full_context(asserts):
    node = FunctionNode(lambda ctx: ctx['a'] + ctx['b'])
    ctx, res = node.start({'a' : 10, 'b' : 32})
    asserts.assert_equal(42, res)

def test_function_output_key_writes_back(asserts):
    node = FunctionNode(lambda ctx: 42, output_key = 'result')
    ctx, res = node.start({})
    asserts.assert_equal(42, res)
    asserts.assert_equal(42, ctx['result'])

def test_function_source_key_redirects_input(asserts):
    # with a `source_key`, the function receives `context[source_key]`, not the whole context
    node = FunctionNode(lambda numbers: sum(numbers), source_key = 'numbers')
    ctx, res = node.start({'numbers' : [10, 42, 100]})
    asserts.assert_equal(152, res)

def test_function_forwards_extra_kwargs(asserts):
    # constructor kwargs that are not consumed by `Node` are forwarded to the wrapped function
    node = FunctionNode(lambda ctx, factor = 1: ctx['x'] * factor, factor = 3)
    ctx, res = node.start({'x' : 4})
    asserts.assert_equal(12, res)

def test_call_returns_result_only(asserts):
    # `node(context)` is sugar for `node.start(context)[1]`
    node = FunctionNode(lambda ctx: ctx['a'] * 2)
    asserts.assert_equal(20, node({'a' : 10}))


# --- ValueNode ---------------------------------------------------------------------

def test_value_node_returns_constant(asserts):
    asserts.assert_equal(42, ValueNode(42).start({})[1])

def test_value_node_output_key_optional(asserts):
    # regression : `output_key` must default to `None` (else `LoopNode` / `IteratorNode`
    # building a bare `ValueNode(True)` would crash)
    node = ValueNode(True)
    asserts.assert_equal(True, node.start({})[1])

def test_value_node_writes_output_key(asserts):
    ctx, res = ValueNode('hello', output_key = 'greeting').start({})
    asserts.assert_equal('hello', ctx['greeting'])


# --- ContextValueNode --------------------------------------------------------------

def test_context_value_reads_key(asserts):
    node = ContextValueNode('user_name')
    asserts.assert_equal('Anna', node.start({'user_name' : 'Anna'})[1])
