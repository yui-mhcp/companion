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

""" Fixtures for the ``models.nlu.memory`` test-suite (keras-free : numpy only, unmarked).

The ``_isolate_db_cache`` autouse fixture neutralizes the ``DatabaseLoader`` per-path
singleton cache : a store opening its logs by path (without ``cache = False``) would otherwise
share (stale) instances between two tests on the same directory (the logs of the memories are
private instances, ``cache = False``).
"""

import pytest

from utils.databases import Database

from .._helpers import build_fake_tool_llm


@pytest.fixture(autouse = True)
def _isolate_db_cache():
    saved = dict(Database._instances)
    Database._instances.clear()
    yield
    Database._instances.clear()
    Database._instances.update(saved)


@pytest.fixture
def tool_llm(make_llm):
    """ A French `FakeToolLLM` (lossless ASCII tokenizer) : the agent of the memories, the model of their tasks """
    return build_fake_tool_llm(lang = 'fr')
