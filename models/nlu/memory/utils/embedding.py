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
    The embeddings of the memories searching by embedding (the `episodic` memory, the `cards` memory) :
        - `resolve_embedder` / `embedder_key`   : an embedder given by its name (resolved by
          `get_pretrained` on first use : never in a job) or as an object, and the name
          keying its vectors in an index (a vector computed by another model is computed again)
        - `embed_query` / `embed_texts` : the `(1, dim)` embedding of a retrieval query (see `query.py`,
          shared by the memories of a turn through `MemoryList.embed_query`), the `(n, dim)` embeddings
          of a batch (the background jobs indexing them)
        - `open_vector_index` / `text_hash` : the **derived** vector index of a memory (a
          `VectorDatabase`, re-created when its entries and its vectors are not aligned), and the
          digest of an embedded text (a vector computed from another text is computed again)

    The embedder is called concurrently by the jobs (workers) and the queries (inference thread),
    without lock : the `TextEncoder` is thread-safe — a runtime that is not would have to serialize
    its own calls.
"""

import shutil
import logging

import numpy as np

from utils.keras import ops
from utils.databases import VectorDatabase

logger = logging.getLogger(__name__)

# the precision of the scores exposed by the surfaces of the memories (deterministic across runs)
SCORE_DECIMALS  = 4

def resolve_embedder(embedder):
    """ The embedder object of `embedder` (a model name is resolved by `get_pretrained`) """
    if isinstance(embedder, str):
        from models import get_pretrained

        return get_pretrained(embedder)
    return embedder

def embedder_key(embedder):
    """ The name keying the vectors of `embedder` in an index : its name, `default` for an anonymous
        object, `None` without embedder """
    if embedder is None or isinstance(embedder, str): return embedder
    return getattr(embedder, 'name', None) or 'default'

def embed_query(embedder, text):
    """ The `(1, dim)` float32 embedding of `text` by `embedder` (an object with an `embed(texts)`
        method, e.g. a `TextEncoder`, or a `callable`) """
    fn = embedder.embed if hasattr(embedder, 'embed') else embedder
    vector = np.asarray(ops.convert_to_numpy(fn([text])), dtype = 'float32')
    return vector[None] if vector.ndim == 1 else vector[:1]

def embed_texts(embedder, texts):
    """ The `(n, dim)` float32 embeddings of `texts` (a worker : only the embedder is called). A
        failure raises : the callback of the job then receives `None` (see `MemoryList.submit`) """
    vectors = np.asarray(embedder.embed(texts, sort_by_length = True, to_numpy = True), dtype = 'float32')
    if vectors.ndim == 1: vectors = vectors[None]
    if vectors.shape[0] != len(texts):
        raise RuntimeError('The embedder returned {} vectors for {} texts'.format(vectors.shape[0], len(texts)))
    return vectors

def open_vector_index(path, key, *, label = 'memory'):
    """ The vector index of `path` (`None` = in memory), keyed by `key` (a private instance, like the
        logs : `cache = False`), re-created if its entries and its vectors are not aligned (a derived
        artefact : its texts are embedded again) ; `label` : the prefix of the warning """
    open_index = lambda: VectorDatabase(path, key, index = 'numpy', metric = 'cosine', cache = False)

    index = open_index()
    if len(index) != len(index.vectors):
        logger.warning('[{}] The index of {} is corrupted : rebuilt'.format(label, path))
        shutil.rmtree(path, ignore_errors = True)
        index = open_index()
    return index

def text_hash(text):
    """ The digest of an embedded text (that of the RAG databases) """
    from utils import hash_text

    return hash_text(text)
