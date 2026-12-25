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

""" Fixtures for the top-level ``models.nlu`` tests (``test_base_llm.py``).

Mirrors the ``models.core`` suite's isolation (redirected saving dir, cleared singleton cache,
a registered fake runtime) but keeps every fixture **non-autouse** : they are pulled in only
through :func:`make_llm`, so the sibling keras-free sub-suites (``conversations`` / ``prompts``
/ ``workflows``) — which never build a model — are left completely untouched.
"""

import pytest

from models.core.base_model import ModelInstances
from models.core.utils.saving import set_saving_dir
from runtimes import _runtimes

from ._helpers import FakeLLMRuntime, build_fake_llm


@pytest.fixture
def _nlu_saving_dir(tmp_path):
    """ Redirect the model root to an isolated temp dir (no test writes to ``pretrained_models/``). """
    previous = set_saving_dir(str(tmp_path))
    try:
        yield str(tmp_path)
    finally:
        set_saving_dir(previous)


@pytest.fixture
def _clean_model_registry():
    """ Clear the shared ``ModelInstances`` singleton cache around the test (a reused ``name``
        would otherwise return a stale instance). """
    ModelInstances._instances.clear()
    try:
        yield
    finally:
        ModelInstances._instances.clear()


@pytest.fixture
def _register_fake_llm_runtime():
    """ Expose :class:`FakeLLMRuntime` under the ``'fake_llm'`` runtime key. """
    _runtimes['fake_llm'] = FakeLLMRuntime
    try:
        yield
    finally:
        _runtimes.pop('fake_llm', None)


@pytest.fixture
def make_llm(_nlu_saving_dir, _clean_model_registry, _register_fake_llm_runtime):
    """ Factory building keras-free ``BaseLLM`` instances (see :func:`build_fake_llm`). """
    return build_fake_llm


@pytest.fixture
def llm(make_llm):
    """ A default keras-free ``BaseLLM`` backed by a ``FakeLLMRuntime``. """
    return make_llm()


@pytest.fixture
def session_loads(monkeypatch):
    """ Spy on ``Session.load`` : returns the list of the session ids loaded from disk.

        ``Conversation`` resolves ``Session.load`` on the class at call time, so patching the
        classmethod observes every lazy load (active session, conversation-wide history, ...).
        Shared by the ``conversations`` and ``context`` sub-suites.
    """
    from models.nlu.conversations import Session

    loads    = []
    original = Session.load.__func__

    def _load(cls, directory):
        session = original(cls, directory)
        if session is not None: loads.append(session.id)
        return session

    monkeypatch.setattr(Session, 'load', classmethod(_load))
    return loads
