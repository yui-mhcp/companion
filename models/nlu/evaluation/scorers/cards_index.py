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

from .scorer import Scorer, summarize


class CardsIndexScorer(Scorer):
    """
        Mechanistic check of the read face of the memory cards, on the generated turns whose memory
        surface has `cards_index` (a `cards` memory on) :
            - **sizes** : the entries of the index (`entries`, `omitted` beyond `max_index_tokens`), the
              length in characters of the frozen sections (`pinned_chars`, `index_chars`), the
              entries of the `agenda` block (`agenda`) and the candidate lines of the prefetch observed
              (`candidates`, at most the 20 best ones) ;
              the hidden lines of the capped pinned cards (`pinned_hidden`, per turn ; `pinned_truncated` :
              the turns with a capped card, `CardMemory(pinned_max_tokens = ...)`) ;
            - **byte-stability** (`unstable` : 0 expected, a bug otherwise) : two consecutive generated
              turns of a scenario without refresh between them (same `refreshes`) must render the
              same sections (same digests) ; `refreshes` : the renderings per scenario ;
            - **read path latency** : the duration of the prefetch (`prefetch_ms`, with its `p90` — its
              30 ms budget, the embedding of the query included when it is not shared) on the turns that embedded no line inline (`cards_embedded` : a seed, a commit whose embedding
              job is not done yet — a cost of the index, not of the read path) ; `prefetch_ms_all` :
              every turn, `embedded_turns` : the turns that embedded lines inline.
    """

    name    = 'cards_index'

    def score(self, artifact):
        turns, unstable, refreshes = [], [], []
        for record in artifact:
            previous, count = None, None
            for s, session in enumerate(record.sessions):
                for turn in session.turns:
                    memory = (turn.surface or {}).get('memory', None) or {}
                    index  = memory.get('cards_index', None)
                    if turn.scripted or index is None: continue

                    sections = index.get('sections', None) or {}
                    turns.append({
                        'entries'   : index.get('entries', None),
                        'omitted'   : index.get('omitted', None),
                        'pinned_chars'  : (sections.get('pinned_cards', None) or {}).get('chars', 0),
                        'index_chars'   : (sections.get('memory_index', None) or {}).get('chars', 0),
                        'agenda'    : len(memory.get('cards_agenda', None) or []),
                        'candidates'    : len(memory.get('cards_candidates', None) or []),
                        'pinned_hidden' : sum((index.get('pinned_truncated', None) or {}).values()),
                        'prefetch_ms'   : memory.get('cards_prefetch_ms', None),
                        'embedded'  : memory.get('cards_embedded', None) or 0
                    })
                    if previous is not None and previous['refreshes'] == index.get('refreshes', None) and previous['sections'] != sections:
                        unstable.append({'scenario_id' : record.scenario_id, 'session' : s, 'turn' : turn.index})
                    previous = {'refreshes' : index.get('refreshes', None), 'sections' : sections}
                    count = index.get('refreshes', None)
            if count is not None: refreshes.append(count)
        if not turns: return {}

        timed   = [turn for turn in turns if turn['prefetch_ms'] is not None]
        latency = [turn['prefetch_ms'] for turn in timed if not turn['embedded']]
        every   = [turn['prefetch_ms'] for turn in timed]
        return {
            'n_turns'   : len(turns),
            ** {key : summarize([turn[key] for turn in turns]) for key in (
                'entries', 'omitted', 'pinned_chars', 'index_chars', 'agenda', 'candidates', 'pinned_hidden'
            )},
            'pinned_truncated'  : sum(turn['pinned_hidden'] > 0 for turn in turns),
            'refreshes' : summarize(refreshes),
            'unstable'  : len(unstable),
            'unstable_turns'    : unstable,
            'prefetch_ms'   : {** summarize(latency), 'p90' : _quantile(latency, 0.9)} if latency else None,
            'prefetch_ms_all'   : {** summarize(every), 'p90' : _quantile(every, 0.9)} if every else None,
            'embedded_turns'    : sum(bool(turn['embedded']) for turn in turns)
        }


def _quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None
