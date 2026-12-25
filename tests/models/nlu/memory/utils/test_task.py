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

""" Tests for ``models.nlu.memory.utils.task`` : ``MemoryTask``, the base of the background LLM calls
of the memories (``Classifier``, ``Summarizer``) — the model / language resolution, the
``prompt_version`` digest and the common, greedy ``infer`` call on a fresh, never-persisted
``Conversation`` with ``memory = None``.
"""

import hashlib
import json

from models.nlu.conversations import Conversation
from models.nlu.memory import Classifier, Summarizer
from models.nlu.memory.utils import DEFAULT_AGENT, GREEDY, MemoryTask


class FakeModel:
    """ `BaseLLM` stand-in : `infer` records its call """
    def __init__(self, *, name = 'fake-llm', lang = 'fr'):
        self.name   = name
        self.lang   = lang
        self.calls  = []

    def infer(self, text, ** kwargs):
        self.calls.append((text, kwargs))
        return {'predicted' : 'ok'}

def test_the_tasks_are_memory_tasks():
    assert issubclass(Classifier, MemoryTask) and issubclass(Summarizer, MemoryTask)

def test_agent_and_config():
    task = MemoryTask(max_new_tokens = 4)
    assert task.agent == DEFAULT_AGENT
    assert task.get_config() == {'max_new_tokens' : 4, 'model' : None, 'lang' : None, 'agent_name' : None}

    named = MemoryTask(max_new_tokens = 4, model = FakeModel(name = 'small'), agent_name = 'Calcifer')
    assert named.agent == 'Calcifer' and named.get_config()['model'] == 'small'
    # the agent of the turn, overridden by the task's
    assert task.get_agent('Totoro') == 'Totoro' and named.get_agent('Totoro') == 'Calcifer' and task.get_agent(None) == DEFAULT_AGENT

def test_model_and_lang_resolution():
    default, own = FakeModel(lang = 'fr'), FakeModel(lang = 'en')

    task = MemoryTask(max_new_tokens = 1)
    assert task.get_model(default) is default
    assert task.get_lang(default) == 'fr' and task.get_lang(default, 'en') == 'en'
    assert task.get_lang(object()) == 'en'                              # a model without language

    task = MemoryTask(max_new_tokens = 1, model = own, lang = 'de')
    assert task.get_model(default) is own
    assert task.get_lang(own) == 'de' and task.get_lang(own, 'fr') == 'fr'

def test_digest_is_the_short_sha1_of_the_sorted_json():
    """ The exact former `prompt_version` formula : the recorded versions stay comparable """
    parts = {'system' : 's', 'format' : 'f', 'agent_name' : None}
    expected = hashlib.sha1(json.dumps(parts, sort_keys = True).encode('utf-8')).hexdigest()[:12]
    assert MemoryTask(max_new_tokens = 1).digest(parts) == expected
    assert MemoryTask(max_new_tokens = 1).digest({** parts, 'format' : 'g'}) != expected

def test_infer_is_a_greedy_isolated_call():
    model = FakeModel()
    task  = MemoryTask(max_new_tokens = 7)

    assert task.infer(model, 'query', lang = 'fr', now = 12., system = 'sys') == {'predicted' : 'ok'}
    [(text, kwargs)] = model.calls
    conv = kwargs.pop('conv')

    assert text == 'query' and isinstance(conv, Conversation)
    assert kwargs == {
        'lang' : 'fr', 'now' : 12., 'save' : False, 'memory' : None, 'max_new_tokens' : 7, 'min_new_tokens' : None,
        'add_answer_start' : False, 'reasoning' : False, 'return_output' : True, ** GREEDY,
        'system' : 'sys'
    }

    # a fresh conversation per call
    task.infer(model, 'query', lang = 'fr', now = 12.)
    assert model.calls[-1][1]['conv'] is not conv
