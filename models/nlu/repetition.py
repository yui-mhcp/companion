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
    The **repetition** of an answer : how much of it repeats, word for word, the earlier answers of the agent that its
    prompt shows. Pure code, language agnostic : the words are the `\\w+` of the lowercased text, a repeated span is a
    run of `n` words (`N`) found in a source.

    `repeats(text, sources)` is recorded in the metadata of each answer (`Turn.answer_metadata`, key `repeats`) : its
    sources are the answers of the raw history of the turn (`context['messages']`) and the answers of the recalled turns
    (`context['episodic']`, their `answer_text`). An answer repeating nothing records nothing.
"""

import re

# the length (in words) of a repeated span
N   = 8

_WORD_RE        = re.compile(r'\w+')
_PARAGRAPH_RE   = re.compile(r'\n\s*\n')

def words(text):
    """ The words of `text`, lowercased """
    return _WORD_RE.findall((text or '').lower())

def ngrams(tokens, n = N):
    """ The set of the runs of `n` words of `tokens` """
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}

def coverage(tokens, source, n = N):
    """ The share of the runs of `n` words of `tokens` found in the set `source` (`0.` for fewer than `n` words) """
    total = len(tokens) - n + 1
    if total <= 0 or not source: return 0.
    return sum(1 for i in range(total) if tuple(tokens[i : i + n]) in source) / total

def paragraphs(text):
    """ The paragraphs of `text` (separated by a blank line) that have words """
    return [part for part in _PARAGRAPH_RE.split(text or '') if words(part)]

def repeats(text, sources, *, n = N, digits = 3):
    """
        `None` when `text` repeats no run of `n` words of `sources` (`[(id, text)]`), else :
            - ratio     : the share of its runs of `n` words found in a source
            - tail      : the same share for its last paragraph (an answer that ends the same way)
            - paragraphs    : the indices of its paragraphs at least half repeated
            - source    : the id of the source it repeats the most, `source_ratio` the share of its runs found there
    """
    tokens = words(text)
    if len(tokens) < n: return None

    grams   = [(id_, ngrams(words(source), n)) for id_, source in sources if source]
    union   = set().union(* (g for _, g in grams)) if grams else set()
    ratio   = coverage(tokens, union, n)
    if not ratio: return None

    parts   = [words(part) for part in paragraphs(text)]
    source, best = max(((id_, coverage(tokens, g, n)) for id_, g in grams), key = lambda item: item[1])
    return {
        'ratio'     : round(ratio, digits),
        'tail'      : round(coverage(parts[-1], union, n), digits) if parts else 0.,
        'paragraphs'    : [i for i, part in enumerate(parts) if len(part) >= n and coverage(part, union, n) >= 0.5],
        'source'    : source,
        'source_ratio'  : round(best, digits)
    }
