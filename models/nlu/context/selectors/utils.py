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

import os

def estimate_token_budget(item, tokenizer, measure = None):
    """
        Returns the length (in tokens) of `item`, caching it **in plain `dict` items only**.

        `measure` (`callable(item) -> int`) replaces the default measure of the text : the selection of
        the history measures a message as it is rendered (its tool items, its images, see
        `BaseLLM.count_message`). Its result is never cached (it depends on the rendering of the turn).

        A `Message` routes unknown keys to its `metadata`, which is flattened into the durable
        append-log : caching the length there would persist a tokenizer-specific value, later
        re-used as-is by a model with a different tokenizer. Messages are therefore re-measured
        (a handful of short messages per turn).
    """
    if measure is not None:
        return measure(item)

    is_dict = isinstance(item, dict)
    if is_dict and 'length' in item:
        return item['length']
    elif 'text' in item:
        length = len(tokenizer.tokenize(item['text']))
    elif 'content' in item:
        length = sum(len(tokenizer.tokenize(c['text'])) for c in item['content'] if c['type'] == 'text')
    else:
        return 0

    if is_dict: item['length'] = length
    return length

def parse_documents(documents, *, directory = None, cache_dir = None, ** kwargs):
    from utils.text import parse_document
    
    if directory and not cache_dir: cache_dir = os.path.join(directory, '.cache')
    return parse_document(documents, cache_dir = cache_dir, ** kwargs)