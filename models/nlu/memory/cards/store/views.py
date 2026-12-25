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
    The **views** of a card : the lines of a card longer than a budget that a reader is shown (pure code) — the
    shared helper of the writing passes (the cards they show, see `writer/writer.py`, `documents/writer.py`) and of the
    `read` tool of the agent (`reader.read_card`), never « the whole card or nothing » :
        - `line_scores(store, card, queries)` : `{line index : score}`, the score of each line of `card` for the
          `(n, dim)` `queries` (its best one), read from the index of the store (`CardStore.line_scores`, the score
          of the prefetch) ; a line without vector (written since the last embedding) has none ;
        - `card_view(lines, budget, count, ...)` : the indices of the lines kept within `budget` tokens, in card
          order — all of them when they fit. Without `scores` : the first and the last ones (`cap_lines`). With
          them : the `keep` lines first (the pointers of the card to the other cards of its tree, `pointer_lines`), then the
          `recent` most recent ones, then the lines without score (the newest ones), then the best scored ones —
          a line that does not fit is skipped, a shorter one after it may still enter ;
        - `cap_lines` : the first and the last lines within a budget (the pinned cards of the reader, a view
          without query).
    A view is rendered with a marker telling how many lines are not shown (the renderings of the writer and of the
    reader).
"""

from .grouping import pointer_lines

# the default budget of the view of a card shown to a writing pass, in tokens
VIEW_TOKENS = 600

# the default quota of the most recent lines in a view (the similarity alone : the lines the writer modifies are
# found by their score, the most recent ones are not)
RECENT      = 0

def line_scores(store, card, queries):
    """ `{line index : score}` : the lines of `card` with a vector, scored by their best query of `queries` """
    if store is None or queries is None or not len(queries): return {}
    return {i : score for i, _, score in store.line_scores(queries, [card]).get(card.name, [])}

def card_view(lines, budget, count, *, scores = None, recent = RECENT, keep = (), skip = ()):
    """ The indices of `lines` kept within `budget` tokens (`count` : `text -> int`), in order (see the module
        docstring) ; `scores` : `{index : score}` (`None` : no query) ; `skip` : the indices never kept (e.g. the
        lines already in the context of the reader) ; `budget = None` : every line """
    lines = list(lines)
    skip  = set(skip)
    if skip:
        kept = [i for i in range(len(lines)) if i not in skip]
        view = card_view(
            [lines[i] for i in kept], budget, count, recent = recent, keep = [kept.index(i) for i in keep if i in kept],
            scores = {kept.index(i) : s for i, s in scores.items() if i in kept} if scores is not None else None
        )
        return [kept[i] for i in view]
    if budget is None or count('\n'.join(lines)) <= budget: return list(range(len(lines)))
    if scores is None:
        head, tail, _ = cap_lines(lines, budget, count)
        return list(range(len(head))) + list(range(len(lines) - len(tail), len(lines)))

    n       = len(lines)
    order   = list(dict.fromkeys(i for i in keep if 0 <= i < n))
    order  += [i for i in range(n - 1, n - 1 - min(recent or 0, n), -1) if i not in order]
    order  += [i for i in range(n - 1, -1, -1) if i not in scores and i not in order]
    order  += sorted((i for i in scores if 0 <= i < n and i not in order), key = lambda i: (-scores[i], i))

    kept, used = [], 0
    for i in order:
        cost = count(lines[i])
        if used + cost > budget: continue
        kept.append(i)
        used += cost
    return sorted(kept)

def cap_lines(lines, cap, count):
    """ `(head, tail, n_hidden)` : `lines` within `cap` tokens (`count` : `text -> int`) — all of them
        when they fit, else the first ones within `cap / 2` (at least one) and the last ones within
        `cap / 2` """
    if count('\n'.join(lines)) <= cap: return list(lines), [], 0
    half = cap / 2.
    head, used = [], 0
    for line in lines:
        cost = count(line)
        if head and used + cost > half: break
        head.append(line)
        used += cost
    tail, used = [], 0
    for line in reversed(lines[len(head) :]):
        cost = count(line)
        if used + cost > half: break
        tail.insert(0, line)
        used += cost
    return head, tail, len(lines) - len(head) - len(tail)
