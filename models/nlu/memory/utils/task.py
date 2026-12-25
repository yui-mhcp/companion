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
    `MemoryTask` : the base of the **background LLM calls** of the memories (`Classifier`,
    `Summarizer`, `cards.CardWriter`) — what they share :
        - the model answering (`model`, `None` = the conversational model passed at call time,
          i.e. no model tiering yet ; a name is resolved by `get_pretrained` on first use), the
          prompt language (`lang`, default : the turn's, then the model's) and the agent's name (the
          task's `agent_name`, else the `agent` of the turn — `get_agent` —, else `DEFAULT_AGENT`) ;
        - the `prompt_version` : a digest of what defines the prompt (`digest`), recorded with each
          result so that a run is replayable from the logs without calling the LLM ;
        - the call itself (`infer`) : a separate `infer` on a fresh, never-persisted
          `Conversation`, with `memory = None` (a memory call must never trigger a memory),
          without reasoning nor answer start, and **greedy** (`GREEDY`).

    A task **produces, it never writes** : the memory owning it applies its result. A subclass
    defines its prompt (the frame, its `prompt_version`), the snapshot it runs on (`job`, called
    by the memory out of the workers, returning the function a worker runs) and the parsing of the answer.
"""

import json
import hashlib

from ...conversations import Conversation
from .turns import DEFAULT_AGENT

# The decoding of every memory call (classifier, summarizer, writer) : **greedy**, explicitly.
# A memory decision must be reproducible (replay, evaluation) : it must not depend on the
# runtime's defaults — e.g. TRT-LLM with `generation_config = 'auto'` applies the checkpoint's
# sampling defaults (`temperature = 1.0`, `top_k = 20` on Qwen) to any request that sets none
# (its default, `'trtllm'`, is greedy). `temperature = 0` is the explicit greedy control of the
# runtimes that sample (it wins over those defaults), and is ignored by the others
GREEDY  = {'temperature' : 0.}

class MemoryTask:
    """
        Arguments :
            - max_new_tokens    : generation budget of one call
            - model : the model answering (a `BaseLLM` name or instance). `None` = the
              conversational model itself (passed at call time)
            - lang  : prompt language, used when the call has none (`None` = the model's language)
            - agent_name    : the name of the agent in the prompt, overriding the `agent` of the turn
              (`None` : the turn's, else `DEFAULT_AGENT`)
    """
    def __init__(self, *, max_new_tokens, model = None, lang = None, agent_name = None):
        self.max_new_tokens = max_new_tokens
        self.lang   = lang
        self.agent_name = agent_name
        self._model = model

    @property
    def agent(self):
        """ The agent's name rendered in the prompt without a turn (see `get_agent`) """
        return self.get_agent()

    def get_agent(self, agent = None):
        """ The agent's name rendered in the prompt : the task's `agent_name`, else `agent` (the
            `agent` of the turn), else `DEFAULT_AGENT` """
        return self.agent_name or agent or DEFAULT_AGENT

    def get_model(self, default):
        """ The model answering : the task's own (resolved on first use), else `default` """
        if self._model is None: return default
        if isinstance(self._model, str):
            from models import get_pretrained

            self._model = get_pretrained(self._model)
        return self._model

    def get_lang(self, model, lang = None):
        """ The prompt language : `lang` (the call's), else the task's, else the model's """
        return lang or self.lang or getattr(model, 'lang', 'en')

    def digest(self, parts):
        """ The `prompt_version` : a short digest of `parts` (a JSON-serializable `dict` of what
            defines the prompt) """
        return hashlib.sha1(json.dumps(parts, sort_keys = True).encode('utf-8')).hexdigest()[:12]

    def infer(self, model, text, *, lang, now, ** kwargs):
        """ One memory call of `model` on `text` (the query) : the `infer` output (`dict`).
            `kwargs` : the prompt kwargs of the task (`system`, `format`, its variables, ...), which
            may also override the defaults of the call (e.g. `add_answer_start`, `max_new_tokens`) —
            never its isolation (`conv`, `save`, `memory`) """
        defaults = {
            'max_new_tokens'    : self.max_new_tokens,
            # the outputs of a task are exactly what it generates (a classification may end at once)
            'min_new_tokens'    : None,
            'add_answer_start'  : False,
            'reasoning'         : False,
            ** GREEDY
        }
        return model.infer(
            text,
            lang    = lang,
            now     = now,
            conv    = Conversation(),
            save    = False,
            memory  = None,
            return_output   = True,
            ** {** defaults, ** kwargs}
        )

    def get_config(self):
        return {
            'max_new_tokens'    : self.max_new_tokens,
            'model' : getattr(self._model, 'name', self._model),
            'lang'  : self.lang,
            'agent_name'    : self.agent_name
        }
