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

""" Fixtures for the ``models.nlu.workflows.nodes`` test-suite.

The suite is deliberately **keras-free and I/O-free** : only the "pure" nodes are exercised
(``Function`` / ``Value`` / executions / control-flow / iterators / extractors). The nodes that
pull heavy deps or side effects — ``LLMNode`` (a model), ``WebNode`` (network), ``DocumentNode``
(text parsers), ``CLINode`` (``input()``) — are out of scope.

The single most important piece here is :func:`_reset_node_registry`. Every ``Node`` is a
**process-wide singleton keyed by its ``name``** (see :class:`NodeManager`), and both the instance
cache and the thread-pool cache live on the metaclass. Without a reset between tests, a node built
in one test would be silently returned (with its stale config) to the next test that reuses a
name, and auto-generated names (``FunctionNode-1``, ``-2`` …) would accumulate across the run.
Clearing the caches around each test restores strict isolation.
"""

import pytest

from models.nlu.workflows.nodes.node import NodeManager


@pytest.fixture(autouse = True)
def _reset_node_registry():
    """ Wipe the global node / pool caches so each test starts from a clean registry. """
    NodeManager._instances.clear()
    NodeManager._pools.clear()
    yield
    NodeManager._instances.clear()
    NodeManager._pools.clear()
