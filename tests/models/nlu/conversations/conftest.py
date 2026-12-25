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

""" Fixtures for the ``models.nlu.conversations`` test-suite.

Kept dependency-light (no keras / tensorflow), so the whole suite stays unmarked. On-disk tests
use pytest's per-test ``tmp_path`` as the **agent** directory (the conversations live in
``{agent_dir}/conversations/{conv_id}/``), so no test can see another test's files.

The ``session_loads`` spy (lazy loading of the sessions) is shared with the ``context`` suite :
it lives in the parent ``tests/models/nlu/conftest.py``.
"""

import pytest

from models.nlu.conversations import ConversationManager

from ._base import make_conv


@pytest.fixture
def manager():
    """ A fresh, empty :class:`ConversationManager` (per-test isolated registry). """
    return ConversationManager()


@pytest.fixture
def agent_dir(tmp_path):
    """ A fresh agent directory (``str``), unique to the test. """
    return str(tmp_path)


@pytest.fixture
def sample_conv():
    """ An in-memory conversation : 2 sessions of 2 turns (the first closed, the second active). """
    return make_conv(n_sessions = 2, turns = 2)


