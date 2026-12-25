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
    The **retrieval query** of a turn, shared by the memories searching by embedding (the `episodic`
    and `cards` memories) : the same text gives the same vector, which the `MemoryList` computes once
    per turn (`MemoryList.embed_query`, see `embedding.py`).

    The raw turn is a poor search key (pronouns, ellipses) : the query is a window made of the
    last `query_turns` user messages of the session, then the query of the turn. Its vector
    (`query_vector`) is either the embedding of its text (the messages joined), or a **mix** of the
    embeddings of its messages, the query of the turn weighing `weight` : the joined text weighs the
    previous message as much as the current one (a change of topic retrieves the previous topic), the
    query alone loses the context of an elliptic follow-up (« Et Kant, il est d'accord ? »).

    A message too short to say anything (« Super ! », « Merci ») retrieves whatever is closest to the
    window : `is_short_query` lets a memory skip its search below `min_words` words of the message itself.
"""

import re

import numpy as np

_WORD   = re.compile(r'\w+')

def query_text(turn, query_turns = 1):
    """ The last `query_turns` user messages of the session, then the query of the turn """
    return '\n'.join(query_messages(turn, query_turns))

def query_messages(turn, query_turns = 1):
    """ The texts of the window : the last `query_turns` user messages of the session, then the
        query of the turn (last) — for a memory searching each message on its own """
    texts = []
    if query_turns:
        for message in reversed(turn.session.messages):
            if message.role != 'user': continue
            texts.append(message.text)
            if len(texts) == query_turns: break
        texts = texts[::-1]

    query = getattr(turn, 'query', None)
    if query: texts.append(query)
    return [text for text in texts if text]

def query_vector(turn, embed, query_turns = 1, weight = None):
    """
        The `(1, dim)` vector of the window of `turn` (`None` : no message), `embed` : `text -> (1, dim)`
        vector (e.g. a `Memory.embed_query`, shared by the memories for the turn) :
            - `weight = None` : the embedding of its text (`query_text`) ;
            - else each message embedded on its own (normalized), the query of the turn weighing `weight`
              and the mean of the previous messages the rest, renormalized — the embedding of the query
              alone when the window has no other message
    """
    texts = query_messages(turn, query_turns)
    if not texts: return None
    if weight is None or len(texts) == 1 or not getattr(turn, 'query', None): return embed('\n'.join(texts))

    vectors = []
    for text in texts:
        vector = np.asarray(embed(text), dtype = 'float32').reshape(-1)
        norm   = np.linalg.norm(vector)
        vectors.append(vector / norm if norm > 0 else vector)
    mixed = weight * vectors[-1] + (1. - weight) * np.mean(vectors[:-1], axis = 0)
    norm  = np.linalg.norm(mixed)
    return (mixed / norm if norm > 0 else mixed)[None].astype('float32')

def query_words(turn):
    """ The number of words of the query of the turn (its message alone, the window excluded) """
    return len(_WORD.findall(getattr(turn, 'query', None) or ''))

def is_short_query(turn, min_words):
    """ Whether the query of the turn has fewer than `min_words` words (`None` : never) """
    return min_words is not None and query_words(turn) < min_words
