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

""" Tests for the entry point of a LLM sub-process (`models.nlu.stream`). """

import pytest

import models

from models import nlu
from runtimes import Runtime

class FakeModel:
    def stream(self, stream, ** kwargs):
        assert 'on_progress' not in kwargs
        return stream

@pytest.mark.parametrize('preload, expected', (
    (None, [('llm', 1, 1)]),
    ('embedder', [('embedder', 1, 2), ('llm', 2, 2)]),
    (['embedder', 'other'], [('embedder', 1, 3), ('other', 2, 3), ('llm', 3, 3)])
))
@pytest.mark.parametrize('listened', (True, False))
def test_each_model_loaded_is_a_step_of_the_progress(monkeypatch, preload, expected, listened):
    loaded, told = [], []
    def get_pretrained(name):
        loaded.append(name)
        if Runtime.on_progress is not None: Runtime.on_progress('load', 0.5, 1)
        return FakeModel()

    def on_progress(stage, done, total, *, step, steps):
        assert (stage, done, total) == ('load', 0.5, 1)
        told.append((loaded[-1], step, steps))

    monkeypatch.setattr(Runtime, 'on_progress', None)
    monkeypatch.setattr(nlu, 'setup_environment', lambda ** _: None)
    monkeypatch.setattr(models, 'get_pretrained', get_pretrained)

    kwargs = {'on_progress' : on_progress} if listened else {}
    assert nlu.stream('requests', model = 'llm', preload = preload, ** kwargs) == 'requests'
    assert loaded == [name for name, * _ in expected]
    assert told == (expected if listened else [])
