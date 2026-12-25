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

""" `BaseLLM` and `TextEncoder` on the llama.cpp runtime (a fake server), created from their configuration """

import sys
import json
import subprocess
import numpy as np
import pytest

from models import get_pretrained
from models.core.base_model import ModelInstances
from utils.text import default_english_tokenizer
from runtimes import Runtime
from tests.runtimes.llama_cpp._fake_llama_server import FakeLlamaServer

from ._helpers import CHAT_TEMPLATE

@pytest.fixture
def tokenizer_file(tmp_path):
    path = str(tmp_path / 'tokenizer.json')
    default_english_tokenizer(template = CHAT_TEMPLATE).save(path)
    return path

@pytest.fixture
def server():
    tokenizer = default_english_tokenizer(template = CHAT_TEMPLATE)
    # `EOS` (0) is not a token of this answer : it ends on its length
    reply   = [(int(t), tokenizer.decode_ids([int(t)]).encode()) for t in tokenizer.encode('hello', add_sos_and_eos = False)]
    with FakeLlamaServer([reply], n_ctx = 2048) as server: yield server

@pytest.fixture(autouse = True)
def _isolation(_nlu_saving_dir, _clean_model_registry):
    engines = dict(Runtime._engines)
    yield
    Runtime._engines.clear()
    Runtime._engines.update(engines)

def llm_config(server, tokenizer_file):
    return {
        'name' : 'demo', 'class' : 'models.nlu.base_llm:BaseLLM', 'runtime' : 'llama_cpp', 'path' : server.url,
        'lang' : 'en', 'tokenizer' : tokenizer_file
    }

def test_a_model_is_created_from_its_config_then_restored(server, tokenizer_file):
    config  = llm_config(server, tokenizer_file)
    saved   = dict(config)
    model   = get_pretrained(config)
    assert config == saved              # the config of the caller is unchanged
    assert get_pretrained('demo') is model

    ModelInstances._instances.clear()   # another process : restored from its saved configuration
    again = get_pretrained(config)
    assert again is not model and again.model.path == server.url

    ModelInstances._instances.clear()
    assert get_pretrained('demo').name == 'demo'

def test_conversation(server, tokenizer_file):
    model   = get_pretrained(llm_config(server, tokenizer_file))
    first   = model.infer('hi there', conv_id = 'c', user = 'Anna')
    texts   = []
    second  = model.infer('and again', conv_id = 'c', user = 'Anna', stream_callback = lambda x: texts.append(x))

    assert first['predicted'] == second['predicted'] == 'hello'
    assert 'hello' in [text for text in texts if isinstance(text, str)]
    # the ids of the prompt reach the server as they are, the history included
    prompt = model.tokenizer.decode_ids(server.bodies[-1]['prompt'])
    assert 'hi there' in prompt and 'hello' in prompt and 'and again' in prompt

@pytest.mark.parametrize('to_numpy', [True, False])
def test_text_encoder(server, tokenizer_file, to_numpy):
    server.embed = lambda tokens: [float(len(tokens)), 1.]
    model   = get_pretrained({
        'name' : 'embedder', 'class' : 'models.encoder.text_encoder:TextEncoder', 'runtime' : 'llama_cpp',
        'path' : server.url, 'encode_only' : True, 'tokenizer' : tokenizer_file
    })
    texts   = ['a' * n for n in (5, 1, 9, 3, 7)]
    out     = model.embed(texts, batch_size = 2, sort_by_length = True, to_numpy = to_numpy)
    assert isinstance(out, np.ndarray) and out.shape == (5, 2)
    assert (out[:, 0] - out[1, 0]).tolist() == [4., 0., 8., 2., 6.]
    assert all(len(body['input']) <= 2 for body in server.bodies)

def test_no_deep_learning_framework_is_needed(server, tokenizer_file, tmp_path):
    """ The models are created, then restored, in processes without any heavy dependency """
    code = '''
import sys, json
BLOCKED = ('torch', 'tensorflow', 'keras', 'tensorrt', 'tensorrt_llm', 'librosa', 'transformers')
class Blocker:
    def find_spec(self, name, path = None, target = None):
        if name.split('.')[0] in BLOCKED: raise ImportError('blocked : ' + name)
sys.meta_path.insert(0, Blocker())

from models.core.utils.saving import set_saving_dir
set_saving_dir(sys.argv[1])
from models import get_pretrained
llm, encoder = [get_pretrained(config) for config in json.loads(sys.argv[2])]
assert get_pretrained('embedder') is encoder
assert llm.infer('hi')['predicted'] == 'hello'
assert encoder.embed(['a', 'bc']).shape == (2, 2)
'''
    configs = [llm_config(server, tokenizer_file), {
        'name' : 'embedder', 'class' : 'models.encoder.text_encoder:TextEncoder', 'runtime' : 'llama_cpp',
        'path' : server.url, 'encode_only' : True, 'tokenizer' : tokenizer_file
    }]
    for _ in range(2):
        out = subprocess.run(
            [sys.executable, '-c', code, str(tmp_path / 'models'), json.dumps(configs)],
            capture_output = True, text = True, timeout = 90
        )
        assert out.returncode == 0, out.stderr[-2000 :]
