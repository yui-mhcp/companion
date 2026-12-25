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
    `RemoteLLM` : a minimal client for an OpenAI-compatible chat-completions endpoint
    (`/chat/completions`), exposing the subset of the `BaseLLM.infer` signature the harness
    relies on — so that a remote model (GPT-4o, or a local `trtllm-serve` / vLLM server) can be
    the **judge** of the evaluation harness (`Judge(model = RemoteLLM(...))`), or any other
    role taking "an instance exposing `infer`" (a gate model, ...).

    Standard library only (`urllib`) : no SDK, no new dependency, nothing loaded at import.

    It is *not* a `BaseModel` : no conversation, no prompt templates, no persistence. Every
    `infer` call is a single self-contained request (the `conv` / `save` / `memory` / template
    kwargs of `BaseLLM.infer` are accepted and ignored, so the callers need no special case).
"""

import os
import json
import time
import logging
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL    = 'https://api.openai.com/v1'
DEFAULT_API_KEY_ENV = 'OPENAI_API_KEY'

# HTTP statuses worth a retry (rate limit, transient server errors)
_RETRY_STATUSES = (408, 409, 429, 500, 502, 503, 504)


class RemoteLLM:
    """
        Arguments :
            - model : the remote model id (e.g. `gpt-4o-2024-08-06`)
            - base_url  : the API root (`.../v1`) ; any OpenAI-compatible server works
            - api_key / api_key_env : the bearer token, or the environment variable holding
              it (read at call time). No header is sent when neither is set (local servers)
            - name  : identifier recorded by the harness (`judge_id`, self-judge guard) —
              defaults to `model`
            - temperature / seed / max_new_tokens   : default generation parameters,
              overridable per call
            - timeout / max_retries / backoff   : request robustness (exponential backoff on
              rate limits and transient errors)
            - extra_headers / extra_body    : forwarded as is (provider-specific options)
    """
    def __init__(self,
                 model,
                 *,

                 base_url   = DEFAULT_BASE_URL,
                 api_key    = None,
                 api_key_env    = DEFAULT_API_KEY_ENV,
                 name   = None,

                 temperature    = 0.,
                 seed   = None,
                 max_new_tokens = None,

                 timeout    = 120.,
                 max_retries    = 5,
                 backoff    = 2.,

                 extra_headers  = None,
                 extra_body = None
                ):
        self.model      = model
        self.base_url   = base_url.rstrip('/')
        self.api_key    = api_key
        self.api_key_env    = api_key_env
        self.name       = name or model

        self.temperature    = temperature
        self.seed   = seed
        self.max_new_tokens = max_new_tokens

        self.timeout    = timeout
        self.max_retries    = max_retries
        self.backoff    = backoff

        self.extra_headers  = dict(extra_headers or {})
        self.extra_body     = dict(extra_body or {})

    def __repr__(self):
        return '<RemoteLLM {} @ {}>'.format(self.model, self.base_url)

    @classmethod
    def from_config(cls, config):
        """ Builds the client from a config `dict` (a `type: api` entry is dropped) """
        config = {k : v for k, v in config.items() if k != 'type'}
        return cls(** config)

    @property
    def url(self):
        return self.base_url + '/chat/completions'

    def get_config(self):
        return {
            'type'  : 'api',
            'model' : self.model,
            'base_url'  : self.base_url,
            'name'  : self.name,
            'temperature'   : self.temperature,
            'seed'  : self.seed,
            'max_new_tokens'    : self.max_new_tokens
        }

    def _headers(self):
        headers = {'Content-Type' : 'application/json', ** self.extra_headers}
        key = self.api_key or (os.environ.get(self.api_key_env, None) if self.api_key_env else None)
        if key: headers['Authorization'] = 'Bearer {}'.format(key)
        return headers

    def infer(self,
              text,
              *,

              system    = None,
              messages  = None,

              max_new_tokens    = None,
              temperature   = None,
              seed  = None,
              stop_words    = None,

              scripted_answer   = None,

              return_output = True,

              ** _
             ):
        """
            Single chat-completion request.

            Arguments :
                - text  : the user message (the judge prompt)
                - system    : optional system message
                - messages  : optional prior messages (`[{'role', 'content'}, ...]`), inserted
                  between `system` and `text`
                - max_new_tokens / temperature / seed / stop_words : generation parameters
                  (defaults : the client's)
                - scripted_answer   : **not supported** (there is no history to inject the
                  scripted turn in) : raises rather than being ignored like the other `BaseLLM`
                  kwargs, which would silently generate an answer instead of the scripted one
                - _ : the `BaseLLM.infer` kwargs a caller may pass (`conv`, `save`, `now`,
                  `memory`, `lang`, `_add_prompts`, ...) — ignored
            Return :
                - output    : `{'predicted' : text, 'latency' : seconds, 'n_input_tokens',
                  'n_output_tokens', 'model', 'raw'}`
        """
        if scripted_answer is not None:
            raise NotImplementedError(
                '{} does not support scripted turns (`scripted_answer`)'.format(self.__class__.__name__)
            )

        chat = []
        if system:      chat.append({'role' : 'system', 'content' : system})
        if messages:    chat.extend(messages)
        chat.append({'role' : 'user', 'content' : text})

        body = {'model' : self.model, 'messages' : chat, ** self.extra_body}

        temperature = self.temperature if temperature is None else temperature
        if temperature is not None: body['temperature'] = temperature

        max_new_tokens = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        if max_new_tokens is not None: body['max_tokens'] = int(max_new_tokens)

        seed = self.seed if seed is None else seed
        if seed is not None: body['seed'] = seed

        if stop_words:
            body['stop'] = [stop_words] if isinstance(stop_words, str) else list(stop_words)

        t0   = time.time()
        data = self._request(body)
        latency = time.time() - t0

        try:
            predicted = data['choices'][0]['message']['content']
        except (KeyError, IndexError, TypeError):
            logger.error('Unexpected response from {} : {}'.format(self.url, data))
            predicted = None

        usage = data.get('usage', None) or {}
        return {
            'predicted' : predicted,
            'latency'   : latency,
            'n_input_tokens'    : usage.get('prompt_tokens', None),
            'n_output_tokens'   : usage.get('completion_tokens', None),
            'model' : data.get('model', self.model),
            'raw'   : data
        }

    def _request(self, body):
        """ POSTs `body`, retrying on rate limits / transient errors with exponential backoff """
        payload = json.dumps(body).encode('utf-8')

        last_error = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                self.url, data = payload, headers = self._headers(), method = 'POST'
            )
            try:
                with urllib.request.urlopen(request, timeout = self.timeout) as response:
                    return json.loads(response.read().decode('utf-8'))
            except urllib.error.HTTPError as e:
                detail = ''
                try:
                    detail = e.read().decode('utf-8', errors = 'replace')[:500]
                except Exception:
                    pass
                last_error = RuntimeError('HTTP {} from {} : {}'.format(e.code, self.url, detail))
                if e.code not in _RETRY_STATUSES:
                    raise last_error
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_error = e

            if attempt < self.max_retries:
                delay = self.backoff ** attempt
                logger.warning('Request to {} failed ({}), retrying in {:.1f}s'.format(
                    self.url, last_error, delay
                ))
                time.sleep(delay)

        raise RuntimeError('Request to {} failed after {} attempts : {}'.format(
            self.url, self.max_retries + 1, last_error
        ))
