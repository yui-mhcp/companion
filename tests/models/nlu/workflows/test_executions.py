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

""" Tests for the execution wrappers : :class:`SequentialExecution` (aka ``Graph``) and
:class:`ParallelExecution`.

``ParallelExecution`` semantics (confirmed design) : each branch runs on an **isolated copy**
of the context, so branch ``output_key`` writes do **not** propagate back to the parent context ;
results are collected only through the returned list.
"""

import time

from models.nlu.workflows import Graph, SequentialExecution, ParallelExecution, FunctionNode


# --- SequentialExecution / Graph ---------------------------------------------------

def test_sequential_runs_in_order_and_shares_context(asserts):
    graph = Graph(
        FunctionNode(lambda ctx: ctx.setdefault('numbers', [10, 42, 100])),
        FunctionNode(lambda ctx: ctx.setdefault('result', sum(ctx['numbers'])))
    )
    ctx, res = graph.start()

    asserts.assert_equal({'numbers' : [10, 42, 100], 'result' : 152}, ctx)
    asserts.assert_equal(152, res)

def test_sequential_returns_last_result(asserts):
    graph = SequentialExecution(
        FunctionNode(lambda ctx: 1),
        FunctionNode(lambda ctx: 2),
        FunctionNode(lambda ctx: 3),
    )
    asserts.assert_equal(3, graph.start({})[1])

def test_sequential_with_output_keys(asserts):
    graph = Graph(
        FunctionNode(lambda ctx: [10, 42, 100], output_key = 'numbers'),
        FunctionNode(lambda ctx: sum(ctx['numbers']), output_key = 'result')
    )
    ctx, res = graph.start()

    asserts.assert_equal({'numbers' : [10, 42, 100], 'result' : 152}, ctx)
    asserts.assert_equal(152, res)


# --- ParallelExecution -------------------------------------------------------------

def test_parallel_runs_concurrently(asserts):
    def slow(ctx):
        time.sleep(0.1)
        return sum(ctx['numbers'])

    graph = Graph(
        FunctionNode(lambda ctx: ctx.setdefault('numbers', [10, 42, 100])),
        ParallelExecution(FunctionNode(slow), FunctionNode(slow))
    )

    t0 = time.time()
    ctx, res = graph.start()
    elapsed = time.time() - t0

    asserts.assert_equal([152, 152], res)
    assert elapsed < 0.2, 'Parallel branches should overlap, took {:.3f}s'.format(elapsed)

def test_parallel_branches_are_isolated(asserts):
    # branch `output_key` writes happen on a discarded copy -> they must NOT reach the parent
    graph = ParallelExecution(
        FunctionNode(lambda ctx: 1, output_key = 'a'),
        FunctionNode(lambda ctx: 2, output_key = 'b'),
    )
    ctx, res = graph.start({})

    asserts.assert_equal([1, 2], res)
    assert 'a' not in ctx and 'b' not in ctx, 'Parallel branches must not mutate the parent context'

def test_parallel_single_branch_returns_singleton_list(asserts):
    graph = ParallelExecution(FunctionNode(lambda ctx: 7))
    asserts.assert_equal([7], graph.start({})[1])
