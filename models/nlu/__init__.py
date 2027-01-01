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

from functools import partial

from runtimes import Runtime
from utils import setup_environment
from utils.generic_utils import import_submodules
from ..core import BaseModel

_models = {}
for module in import_submodules(__package__):
    _models.update({
        k : v for k, v in vars(module).items() if isinstance(v, type) and issubclass(v, BaseModel)
    })
globals().update(_models)

def get_model(model):
    if isinstance(model, (str, dict)):
        from models import get_pretrained
        
        model = get_pretrained(model)
    
    return model

def stream(stream, *, model, templates = None, preload = None, tool_packages = None, on_progress = None, ** kwargs):
    """
        The entry point of a LLM sub-process :
            - `templates` (a path or a list of paths of prompt templates, e.g. the persona of an
              agent) are registered before the model is built ;
            - `tool_packages` (a name or a list of names of packages of tools) are registered : the
              configured tools of the requests are found there too (see `tools.registry`) ;
            - `preload` (a name or a list of names of registered models, e.g. the embedders of
              the memory layer) are loaded before it as well : a runtime that sizes its cache on
              the free GPU memory (TRT-LLM) leaves them their room, and the memories reuse these
              instances (`get_pretrained` keeps one per name) ;
            - `on_progress(stage, done, total, step = …, steps = …)` is called while the models are loaded (see
              `Runtime.on_progress`) : each of them, the preloaded ones first, is a step (from 1)

        The process is dedicated to the model : it exits when the engine of the model dies
        (`BaseLLM.stream(exit_on_engine_failure = True)`), so that its owner loads it again
    """
    setup_environment(** kwargs)
    if templates:
        from .prompts import load_templates

        for path in [templates] if isinstance(templates, str) else templates: load_templates(path)

    if tool_packages:
        from .tools import register_packages

        register_packages(tool_packages)

    names = [* ([preload] if isinstance(preload, str) else preload or ()), model]
    for step, name in enumerate(names, start = 1):
        if on_progress is not None: Runtime.on_progress = partial(on_progress, step = step, steps = len(names))
        model = get_model(name)

    kwargs.setdefault('exit_on_engine_failure', True)
    return model.stream(stream, ** kwargs)