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
    The **prefetch** of the read face (pure code over the scored lines) : the lines of the cards nearest to the query
    window of a turn, put in its last message as the `cards` block.
        - `select_lines`    : the lines kept among the candidates (threshold, margin per card, caps, quotas)
        - `announce`        : the cards of announced lines (a shared layer the view never holds) named in the block
        - `extracts`        : the items of the `cards` block, one extract per card
        - `prefetched`      : what the prefetch of a turn put in its context (read by `read`)
"""

from ..themes import normalize
from . import render

# the defaults of the prefetch (the option `prefetch`) :
#   - query_turns   : the previous user messages of the query window (one embedding of the window per turn, shared
#                     with the `episodic` memory)
#   - threshold     : the score from which a line is injected (`None` : none)
#   - margin        : a card is injected only if its best line is within `margin` of the best line of the turn
#                     (`None` : none) — relative per card, never per line
#   - max_lines / per_card  : the lines injected, in all / per card (`None` : no limit)
#   - name_bonus    : added to the score of the lines of a card named in the window (`None` : no lexical link)
#   - max_length    : the token budget of the block (tokens, or a `float` ratio of the turn budget)
#   - min_query_words   : no prefetch for a message of fewer words (`None` : always)
#   - query_weight  : the vector of the query window (see `utils.query.query_vector`) — `None` : the embedding of its
#                     text, a weight in `]0, 1]` : the embeddings of its messages mixed, the message of the turn
#                     weighing `query_weight`
PREFETCH    = {
    'query_turns' : 1, 'threshold' : 0.45, 'margin' : 0.08, 'max_lines' : 10, 'per_card' : 4, 'name_bonus' : 0.1,
    'max_length' : 400, 'min_query_words' : None, 'query_weight' : None
}

def select_lines(candidates, *, threshold = None, max_lines = None, per_card = None, margin = None, quota = None):
    """
        The lines of the prefetch among `candidates` (`[(score, card name, line index, line)]`), best first : from
        `threshold`, a copy of a kept line skipped, at most `per_card` lines per card and `max_lines` in all (`quota` :
        `name -> (group, max_lines) | None`, at most `max_lines` lines of the cards of a group). `margin` is relative
        **per card** : a card enters only if its best line is within `margin` of the best candidate, its other lines
        only need `threshold`.
    """
    candidates = sorted(candidates, key = lambda c: (-c[0], c[1], c[2]))
    floor = candidates[0][0] - margin if candidates and margin is not None else None

    kept, forms, per_card_count, per_group = [], set(), {}, {}
    for score, name, index, line in candidates:
        if (threshold is not None and score < threshold) or (max_lines is not None and len(kept) >= max_lines): break
        if floor is not None and name not in per_card_count and score < floor: continue
        form = normalize(line)
        if form in forms or (per_card is not None and per_card_count.get(name, 0) >= per_card): continue
        group = quota(name) if quota is not None else None
        if group is not None and per_group.get(group[0], 0) >= group[1]: continue
        kept.append((score, name, index, line))
        forms.add(form)
        per_card_count[name] = per_card_count.get(name, 0) + 1
        if group is not None: per_group[group[0]] = per_group.get(group[0], 0) + 1
    return kept

def announce(scores, best = None, *, threshold = None, margin = None, limit = None):
    """ `[(score, name)]` : the cards of announced lines to announce, best first — their best line (`scores` : `{name :
        score}`) from `threshold`, within `margin` of the best line of the turn (`best`, `None` : none), `limit` at most """
    top    = max([best] + list(scores.values()), key = lambda score: -1. if score is None else score)
    chosen = [
        (score, name) for name, score in scores.items()
        if (threshold is None or score >= threshold) and (margin is None or score >= top - margin)
    ]
    return sorted(chosen, key = lambda item: (-item[0], item[1]))[: limit]

def extracts(cards, selected, linked, texts, *, names, read = True, lang = 'en', tz = None):
    """ The items of the `cards` block : one extract per card of the `selected` lines (`render.render_read`), scored by
        its best line — `lexical` : linked by its name, `complete` : every line of the card is in the extract """
    lines = {}
    for score, name, i, _ in selected:
        lines.setdefault(name, {'score' : score, 'lines' : []})['lines'].append(i)
    return [{
        'title' : name, 'version' : cards[name].version, 'score' : value['score'], 'lexical' : name in linked,
        'complete' : len(value['lines']) == len(cards[name].lines), 'lines' : sorted(value['lines']),
        'text'  : render.render_read(
            cards[name], texts, lines = value['lines'], name = names.get(name, None), read = read, lang = lang, tz = tz
        )
    } for name, value in lines.items()]

def prefetched(turn):
    """ `{name : item}` of the cards prefetched in the context of `turn` (its `cards` block : `version`, `lines`,
        `complete`) """
    items = ((getattr(turn, 'context', None) or {}).get('cards', None)) or []
    return {item['title'] : item for item in items if isinstance(item, dict) and item.get('title', None)}
