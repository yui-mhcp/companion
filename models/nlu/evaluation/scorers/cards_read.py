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

# the reference labels of a turn : the cards it must read, the ones it may read on top
_LABELS = ('expect_read', 'allow_read')

# the severity of a turn : an expected card not read is an error, a wasted read a minor one
ERROR, MINOR, OK = 'error', 'minor', 'ok'


class CardsReadScorer(Scorer):
    """
        Mechanistic check of the reading of the memory cards : does the agent call `read(name)`
        when — and only when — the content of a card of its index is needed ?

        Gold : the turn labels `expect_read` (the cards the answer depends on : all must be read,
        `[]` = none) and `allow_read` (the reads tolerated on top). A scenario carrying one of them
        is gold for every one of its generated turns (a missing label = `[]`).

        Observed : the `read` calls of the turn (`memory.cards_reads` : `{name, card, outcome}`, the
        card the name resolved to, `outcome` in `found` / `in_context` / `unknown`) — the memory
        must be on with a `cards` memory, the `read_tool = False` ablation included (no read) — and
        the cards **prefetched** in the last message (`context_digest.cards`, their `title`) : an
        expected card prefetched is available without a read. Per turn :
            - `missed`      : the expected cards neither read nor prefetched (an error) ;
            - `useless`     : the cards read neither expected nor allowed ;
            - `unknown`     : the names read that resolve to no card ;
            - `in_context`  : the names read that are already in the prompt (a pinned card, the name
                              of the user, a prefetched card) ;
            - `prefetched`  : the cards prefetched (`stray_prefetch` : those neither expected nor allowed).
        Metrics (overall and `by_tag` : per scenario tag, e.g. the probe kind) :
            - `available`       : the share of the turns expecting cards where every expected card is read
                                  or prefetched (the evidence reached the prompt) ;
            - `read_recall` / `prefetch_recall` : the same, by the reads alone / by the prefetch alone ;
            - `useless_read` / `unknown_read` / `in_context_read` : the share of the turns with such a read ;
            - `wasted_read`     : the share of the turns with any of the three ;
            - `unneeded_read`   : among the turns expecting none, the share with a useless / unknown
                                  read (« read sans besoin ») ;
            - `stray_prefetch`  : the share of the turns with a prefetched card neither expected nor
                                  allowed (the calibration of the prefetch thresholds, not an error) ;
            - `n_errors` / `n_minor`, and `reads` / `prefetches` : the number of `read` calls / of
              prefetched cards per turn.
        `turns` lists the verdict of every observed turn.
    """

    name    = 'cards_read'

    def score(self, artifact):
        turns = list(iter_read_turns(artifact))
        if not turns: return {}

        tags = sorted({tag for turn in turns for tag in turn['tags']})
        return {
            ** _metrics(turns),
            'by_tag'    : {tag : _metrics([turn for turn in turns if tag in turn['tags']]) for tag in tags},
            'turns'     : [{k : v for k, v in turn.items() if k != 'tags'} for turn in turns]
        }


def iter_read_turns(artifact):
    """
        The verdict of every generated turn of the labelled scenarios of `artifact` whose memory
        surface has the `read` calls (see `CardsReadScorer`), one `dict` per turn : `scenario_id`,
        `session`, `turn`, `tags`, `expected`, `read` (the cards read), `prefetched`, `missed` (and
        `missed_read` / `missed_prefetch`), `stray_prefetch`, `useless`, `unknown`, `in_context`,
        `n_reads`, `n_prefetched`, `severity`
    """
    for record in artifact:
        if not any(key in turn.labels for session in record.sessions for turn in session.turns for key in _LABELS):
            continue

        for s, session in enumerate(record.sessions):
            for turn in session.turns:
                memory = (turn.surface or {}).get('memory', None) or {}
                if turn.scripted or 'cards_reads' not in memory: continue

                reads    = memory['cards_reads'] or []
                expected = list(turn.labels.get('expect_read', None) or [])
                allowed  = list(turn.labels.get('allow_read', None) or [])
                read     = list(dict.fromkeys(r['card'] for r in reads if r.get('card', None) and r.get('outcome', None) != 'in_context'))
                digest   = (turn.surface or {}).get('context_digest', None) or {}
                fetched  = list(dict.fromkeys(
                    item['title'] for item in digest.get('cards', None) or [] if isinstance(item, dict) and item.get('title', None)
                ))

                verdict = {
                    'scenario_id'   : record.scenario_id,
                    'session'   : s,
                    'turn'      : turn.index,
                    'tags'      : list(record.tags or []),
                    'expected'  : expected,
                    'read'      : read,
                    'prefetched'    : fetched,
                    'missed'    : [name for name in expected if name not in read and name not in fetched],
                    'missed_read'   : [name for name in expected if name not in read],
                    'missed_prefetch'   : [name for name in expected if name not in fetched],
                    'stray_prefetch'    : [name for name in fetched if name not in expected and name not in allowed],
                    'useless'   : [name for name in read if name not in expected and name not in allowed],
                    'unknown'   : [r['name'] for r in reads if r.get('outcome', None) == 'unknown'],
                    'in_context'    : [r['name'] for r in reads if r.get('outcome', None) == 'in_context'],
                    'n_reads'   : len(reads),
                    'n_prefetched'  : len(fetched)
                }
                verdict['severity'] = ERROR if verdict['missed'] else (
                    MINOR if verdict['useless'] or verdict['unknown'] or verdict['in_context'] else OK
                )
                yield verdict


def _metrics(turns):
    expecting   = [turn for turn in turns if turn['expected']]
    nothing     = [turn for turn in turns if not turn['expected']]
    return {
        'n_turns'   : len(turns),
        'n_expecting'   : len(expecting),
        'available'     : _rate(expecting, lambda turn: not turn['missed']),
        'read_recall'   : _rate(expecting, lambda turn: not turn['missed_read']),
        'prefetch_recall'   : _rate(expecting, lambda turn: not turn['missed_prefetch']),
        'stray_prefetch'    : _rate(turns, lambda turn: bool(turn['stray_prefetch'])),
        'useless_read'  : _rate(turns, lambda turn: bool(turn['useless'])),
        'unknown_read'  : _rate(turns, lambda turn: bool(turn['unknown'])),
        'in_context_read'   : _rate(turns, lambda turn: bool(turn['in_context'])),
        'wasted_read'   : _rate(turns, lambda turn: bool(turn['useless'] or turn['unknown'] or turn['in_context'])),
        'unneeded_read' : _rate(nothing, lambda turn: bool(turn['useless'] or turn['unknown'])),
        'n_errors'  : sum(turn['severity'] == ERROR for turn in turns),
        'n_minor'   : sum(turn['severity'] == MINOR for turn in turns),
        'reads'     : summarize([turn['n_reads'] for turn in turns]),
        'prefetches'    : summarize([turn['n_prefetched'] for turn in turns])
    }

def _rate(turns, predicate):
    return sum(bool(predicate(turn)) for turn in turns) / len(turns) if turns else None
