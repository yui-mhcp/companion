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

"""
    The configuration of the LLM of a bot : its defaults, the agent of an experiment config, and the naming of its model.
"""

LLM_MODEL   = 'mistralai/Mistral-Small-3.1-24B-Instruct-2503'
USE_TRTLLM  = True
QUANTIZATION    = '_int4'

LLM_CONFIG  = {
    'model' : LLM_MODEL.split('/')[1].replace('-', '_').lower(),
    'num_beams' : 1,
    'max_new_tokens'    : 1024
}

# the RAG of the documents of a channel (`LLMFeature(use_documents = True)`)
EMBEDDING_MODEL = 'hf_bge_m3'
EMBEDDING_TEXT_FORMAT   = """
{%- if filename -%}
    {{- "Fichier: " + basename(filename) + "\n\nParagraphe :\n" + text -}}
{%- elif url -%}
    {{- "URL: " + url + "\n\nParagraphe :\n" + text -}}
{%- else -%}
    {{- text -}}
{%- endif -%}
"""

def load_experiment_config(path):
    """
        The `LLMFeature` kwargs of an experiment config : the `model` and `gen_params` of its `roles.conversation`, its
        `components.memory`, `components.skills` (the source of the skills of the agent, see
        `models.nlu.tools.skills.SkillLibrary`) and `components.tool_packages` (the packages of the configured tools,
        registered by the sub-process : `models.nlu.tools.registry`), its `templates` (as a list of paths, found next
        to the config, else from the working directory : `resolve_near`), the embedders of the memory layer
        (`preload`, loaded by the sub-process before the model), `components.models` (the `get_pretrained` configs of the
        models used by name in the other sections, e.g. an embedder created at the first start : preloaded too), and
        what only a bot uses (its section `bot`, ignored by the evaluations) : the `tools` of its requests (configured tools, see `models.nlu.tools.tool_from_spec`, e.g. a
        tool opening an inner conversation) and the `agents` of its inner conversations (`{agent id : spec}`, see
        `agents.agent_factories`). Its `avatar` is for the entry point (`companion.py`)
    """
    from utils import load_yaml, resolve_near

    experiment = load_yaml(path)
    if not experiment:
        raise ValueError('Empty or missing experiment config : {}'.format(path))

    role = (experiment.get('roles', None) or {}).get('conversation', None) or {}
    if 'model' not in role:
        raise ValueError('The experiment {} has no `roles.conversation.model`'.format(path))

    config = {** (role.get('gen_params', None) or {}), 'model' : role['model']}

    components = experiment.get('components', None) or {}
    memory = components.get('memory', None)
    if memory:
        config['memory'] = memory
        embedders = memory_embedders(memory)
        if embedders: config['preload'] = embedders

    models = components.get('models', None)
    if models:
        names = [model['name'] for model in models]
        config['preload'] = list(models) + [name for name in config.get('preload', []) if name not in names]

    if components.get('skills', None): config['skills'] = components['skills']
    if components.get('tool_packages', None): config['tool_packages'] = list(components['tool_packages'])

    templates = experiment.get('templates', None) or []
    if templates:
        config['templates'] = resolve_near([templates] if isinstance(templates, str) else list(templates), path)

    bot = experiment.get('bot', None) or {}
    if bot.get('tools', None): config['tools'] = list(bot['tools'])
    if bot.get('agents', None): config['agents'] = dict(bot['agents'])

    return config

def memory_embedders(memory):
    """ The names of the embedders of a memory configuration (its `embedder` entries), in order """
    names = []
    def collect(config):
        if isinstance(config, dict):
            for key, value in config.items():
                if key == 'embedder' and isinstance(value, str):
                    if value not in names: names.append(value)
                else:
                    collect(value)
        elif isinstance(config, (list, tuple)):
            for value in config: collect(value)

    collect(memory)
    return names

def resolve_model_config(model, *, use_trtllm, quantization = '', trtllm_version = None):
    """
        The model entries of the sub-process configuration :
            - `use_trtllm` : `model` is a HF-derived name (e.g. `mistral_small_3.1_24b_instruct_2503`), the engine being
              registered as `trtllm-{trtllm_version}_{model}{quantization}` (+ its KV cache budget)
            - otherwise : `model` (a registered model name, or a `get_pretrained` config `dict`) is used as is
    """
    if not use_trtllm: return {'model' : model}

    return {
        'model' : {
            'name'  : 'trtllm-{}_{}{}'.format(trtllm_version, model, quantization),
            'kv_cache_free_gpu_memory'  : 1024
        },
        'gpu_memory'    : 256
    }
