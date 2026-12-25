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

""" Fixtures for the ``models.nlu.context`` test-suite.

Kept dependency-light (no keras / tensorflow), so the whole suite stays unmarked. The
``register_selector`` fixture temporarily injects a spy into the selector registry so
``get_context``'s *named*-selector path (``{'name' : ...}``, the only form carrying a per-key
``max_length`` / ``conv_attr`` / ``scope`` / ``items``) can be exercised without shipping a
throw-away selector module.
"""

import pytest

import models.nlu.context.selectors as _selectors_pkg

from ._base import FakeTokenizer, make_conv


@pytest.fixture
def fake_tokenizer():
    """ Whitespace tokenizer : a message's token length is its number of words. """
    return FakeTokenizer()


@pytest.fixture
def conv():
    """ An in-memory conversation : 2 sessions of 2 turns (the first closed, the second active). """
    return make_conv(n_sessions = 2, turns = 2)


@pytest.fixture
def session(conv):
    """ The active session of ``conv``. """
    return conv.active_session


@pytest.fixture
def register_selector():
    """ Register (and clean up) a selector under a given name in the shared registry.

        Returns a ``register(name, fn)`` callable ; every name added is removed at teardown so
        no test leaks a selector into the global ``models.nlu.context.selectors`` registry.
    """
    added = []

    def _register(name, fn):
        _selectors_pkg._selectors[name.lower()] = fn
        added.append(name.lower())
        return fn

    yield _register

    for name in added:
        _selectors_pkg._selectors.pop(name, None)
