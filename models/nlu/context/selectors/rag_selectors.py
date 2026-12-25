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
import logging

from functools import partial

from .naive_selectors import select_all

logger = logging.getLogger(__name__)

# the kwargs of the selection stage (`_select_retrieved`) : never forwarded to the indexing (the
# chunks are measured with the encoder's own tokenizer, not the LLM's)
_SELECTION_KEYS = (
    'tokenizer', 'selected', 'dedup', 'threshold', 'alpha', 'max_items', 'quotas', 'max_length', 'order', 'reverse'
)

def _base_rag_selector(embedding_model,
                       query,
                       *,

                       texts    = None,
                       documents    = None,

                       k    = 10,

                       ** kwargs
                      ):
    selection = {key : kwargs.pop(key) for key in _SELECTION_KEYS if key in kwargs}

    if isinstance(embedding_model, str):
        from models import get_pretrained
        embedding_model = get_pretrained(embedding_model)

    from models.encoder.rag import index_data, search

    # persistent database : already-indexed data is skipped at each call (`hash` deduplication)
    database = os.path.join(embedding_model.pred_dir, 'rag_database')
    database = index_data(
        embedding_model, database, texts = texts, documents = documents, ** kwargs
    )
    items   = search(embedding_model, database, query, k = k)

    if items and logger.isEnabledFor(logging.DEBUG):
        logger.debug('{} items retrieved with scores in [{:.3f}, {:.3f}] range'.format(
            len(items), items[-1]['score'], items[0]['score']
        ))

    return _select_retrieved(query, items, ** selection)

def _select_retrieved(query,
                      items,
                      *,

                      tokenizer,
                      selected  = None,

                      dedup     = False,
                      threshold = 0.,
                      alpha     = None,
                      max_items = None,
                      quotas    = None,
                      max_length    = None,

                      order     = 'score',
                      reverse   = True,

                      ** _
                     ):
    """
        Selects among retrieved `items` (`dict` with a `score` entry) — the stage shared by every
        RAG selector, after the search :
            1) de-duplication against the context already `selected` (if `dedup`, see
               `_drop_selected`)
            2) ranking by decreasing score, then the absolute `threshold` (`0` / `None` = none),
               the relative threshold `alpha` (a unit is kept if its score is at least `alpha`
               times the best one — the best one only if no score is positive) and `max_items`.
               With `quotas` (`{kind : n}`), the items of each of these `kind`s form their own
               pool (`threshold`, `alpha` relative to the best item **of that kind**, at most
               `n` items), ahead of the others in the budget ; `max_items` / `alpha` then apply
               to the other items only — e.g. the summaries of the `episodic` memory, whose
               scores do not compete with the ones of the raw turns
            3) the token budget (`max_length`, see `select_all`), applied in **score** order
               (the quotas first) : the most relevant items are the ones kept
            4) the rendering order : `order = 'score'` (decreasing, reversed if `reverse` : the
               most relevant item last, the closest to the query) or `'time'` (chronological,
               by `t_start`, or `time`)
    """
    if order not in ('score', 'time'):
        raise ValueError('Unknown RAG `order` : {} (expected `score` or `time`)'.format(order))
    if dedup: items = _drop_selected(items, selected)
    if not items: return [], 0

    rank = partial(_rank, threshold = threshold, alpha = alpha)
    if quotas:
        reserved = [it for kind, n in quotas.items() for it in rank([it for it in items if it.get('kind', None) == kind], n)]
        items    = reserved + rank([it for it in items if it.get('kind', None) not in quotas], max_items)
    else:
        items    = rank(items, max_items)
    if not items: return [], 0

    items, length = select_all(query, items, max_length = max_length, tokenizer = tokenizer)

    if order == 'time':
        items = sorted(items, key = lambda item: item.get('t_start', item.get('time', None)) or 0)
    else:
        items = sorted(items, key = lambda item: item['score'], reverse = not reverse)

    return items, length

def _rank(items, max_items, *, threshold = None, alpha = None):
    """ `items` by decreasing score, filtered by the absolute `threshold`, the relative `alpha`
        (to the best of `items`) and `max_items` """
    items = sorted(items, key = lambda item: item['score'], reverse = True)
    if threshold: items = [it for it in items if it['score'] >= threshold]
    if items and alpha is not None:
        best  = items[0]['score']
        items = [it for it in items if it['score'] >= alpha * best] if best > 0 else items[:1]
    return items[:max_items] if max_items is not None else items

def _drop_selected(items, selected):
    """
        Drops the `items` the prompt already shows (by message id, never by session) : an item is
        dropped when its `id` is the id (or the original, `copied_from`) of an item of `selected`
        — whatever its key —, or when all its `messages` are.

        E.g. for the units of the `episodic` memory : a turn whose user message is in the raw
        history or pinned, a displayed summary (or a copy of it), a summary whose messages are
        all in the raw history (a resumed session holding their copies). A turn covered by a
        displayed summary is **kept** (a summary only shows its own id) : it holds the details
        the summary may have lost. An item without id (a document chunk) is never dropped
    """
    shown = _shown_ids(selected)
    if not shown: return list(items)

    kept = []
    for item in items:
        if str(item.get('id', None)) in shown: continue
        messages = [str(i) for i in item.get('messages', None) or ()]
        if messages and all(i in shown for i in messages): continue
        kept.append(item)
    return kept

def _shown_ids(selected):
    """ The ids (and their originals, `copied_from`) of the items of `selected` (`Message` or
        `dict`) """
    ids = set()
    for items in (selected or {}).values():
        if not isinstance(items, (list, tuple)): continue
        for item in items:
            for key in ('id', 'copied_from'):
                value = item.get(key, None) if isinstance(item, dict) else getattr(item, key, None)
                if value is not None: ids.add(str(value))
    return ids

def select_rag(query, items, *, embedding_model = None, documents = None, ** kwargs):
    """
        RAG selector : `embedding_model` indexes `items` (or the `documents`) then retrieves the
        nearest ones (see `_base_rag_selector`). Without `embedding_model`, `items` are already
        **retrieved** candidates (with a `score`, e.g. the units of the `episodic` memory) : only
        the selection stage runs (see `_select_retrieved`)
    """
    if embedding_model is None:
        return _select_retrieved(query, items, ** kwargs)

    if not documents: kwargs['texts'] = items
    return _base_rag_selector(embedding_model, query, documents = documents, ** kwargs)
