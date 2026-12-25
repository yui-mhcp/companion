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


class SummaryCoverageScorer(Scorer):
    """
        Mechanistic check of the `summaries` memory : the history of a session is **bounded and
        without gap** — every previous message of the session reaches the prompt, either raw or
        covered by a summary — and a closed session is **entirely covered** by summaries.

        Observed, per generated turn of a session whose memory surface carries `summary_messages`
        (the `summaries` memory is on) :
            - the raw window shown : `context_digest.messages` (the current user message excluded) ;
            - the summaries at prompt time : `summary_messages` of the **previous** turn of the
              session (the target waits for the memories after every turn : the state at the
              prompt of a turn is the state at the end of the previous one) ;
            - the previous turns : their user message ids (`memory.message`, scripted turns
              included).
        A previous turn that is neither shown raw nor covered by a summary is a **gap** (e.g. a
        raw window truncated by the token budget) ; one shown raw *and* covered is a
        **duplicate**. A summary out of the prompt still covers its messages when it is one of the
        oldest (beyond `max_summaries` : retrievable by the episodic memory) ; one of the
        `max_summaries` most recent missing from the prompt is a **dropped summary** (its messages
        are then gaps). The bounds : more than `max_messages + slack` raw turns shown is an
        **overflow**, more than `max_summaries` summaries shown a **summary overflow** (the
        values of the experiment config, `meta.target.components.memory.summaries`, else the
        memory defaults).

        A **fold** is a turn at the end of which the session has more summaries than before : the
        target's `gate_wait` is reported separately for the generated turns with / without a fold
        (the classifiers' latency vs the summary's).

        At the close (`SessionRecord.close_surface`) : `closed_covered` is the share of the
        closed sessions whose user messages are all covered (the final fold), `close_latency` the
        time the close took (what the first turn after an implicit close waits for).
    """

    name    = 'summary_coverage'

    def score(self, artifact):
        bounds = _bounds(artifact.meta)

        n_turns, gaps, duplicates, overflows, summary_overflows, dropped = 0, [], 0, 0, 0, 0
        max_raw, n_folds, wait_fold, wait_no_fold = 0, 0, [], []
        n_closed, uncovered, close_latency = 0, [], []

        for record in artifact:
            for session_idx, session in enumerate(record.sessions):
                users, previous = [], None
                for turn in session.turns:
                    memory  = (turn.surface or {}).get('memory', None) or {}
                    covered = memory.get('summary_messages', None)
                    if covered is None:
                        previous = None
                        if memory.get('message', None) is not None: users.append(str(memory['message']))
                        continue

                    folded = previous is not None and len(covered) > len(previous)
                    n_folds += int(folded)

                    digest = (turn.surface or {}).get('context_digest', None)
                    if not turn.scripted and digest is not None:
                        n_turns += 1
                        raw   = set(str(i) for i in digest.get('messages', None) or [])
                        shown = set(str(i) for i in digest.get('summaries', None) or [])
                        # the summaries out of the prompt by `max_summaries` (the oldest ones) still
                        # cover their messages ; one expected in the prompt but missing does not
                        expected  = _expected(previous, bounds['max_summaries'])
                        dropped  += sum(1 for sid in expected if sid not in shown)
                        at_prompt = _covered({
                            sid : ids for sid, ids in (previous or {}).items() if sid in shown or sid not in expected
                        })

                        missing = [u for u in users if u not in raw and u not in at_prompt]
                        if missing:
                            gaps.append({
                                'scenario_id'   : record.scenario_id,
                                'session'   : session_idx,
                                'turn'      : turn.index,
                                'missing'   : missing
                            })
                        duplicates += sum(1 for u in users if u in raw and u in at_prompt)

                        n_raw = sum(1 for u in users if u in raw)
                        max_raw = max(max_raw, n_raw)
                        if bounds['max_messages'] is not None and n_raw > bounds['max_messages'] + bounds['slack']:
                            overflows += 1
                        if bounds['max_summaries'] is not None and len(digest.get('summaries', None) or []) > bounds['max_summaries']:
                            summary_overflows += 1

                        wait = (turn.surface or {}).get('gate_wait', None)
                        if wait is not None: (wait_fold if folded else wait_no_fold).append(wait)

                    if memory.get('message', None) is not None: users.append(str(memory['message']))
                    previous = covered

                close = session.close_surface or {}
                if close.get('close_latency', None) is not None: close_latency.append(close['close_latency'])

                final = (close.get('memory', None) or {}).get('summary_messages', None)
                if final is not None and users:
                    n_closed += 1
                    missing = [u for u in users if u not in _covered(final)]
                    if missing:
                        uncovered.append({
                            'scenario_id' : record.scenario_id, 'session' : session_idx, 'missing' : missing
                        })

        if not n_turns and not n_closed: return {}
        return {
            'n_turns'   : n_turns,
            'n_gaps'    : len(gaps),
            'gap_rate'  : len(gaps) / n_turns if n_turns else None,
            'gaps'      : gaps,
            'n_duplicates'  : duplicates,
            'n_overflows'   : overflows,
            'n_summary_overflows'   : summary_overflows,
            'n_dropped_summaries'   : dropped,
            'max_raw_turns' : max_raw,
            'n_folds'   : n_folds,
            'gate_wait_fold'    : summarize(wait_fold),
            'gate_wait_no_fold' : summarize(wait_no_fold),
            'n_closed'  : n_closed,
            'closed_covered'    : (n_closed - len(uncovered)) / n_closed if n_closed else None,
            'uncovered_sessions'    : uncovered,
            'close_latency'     : summarize(close_latency),
            'bounds'    : bounds
        }


def _expected(summary_messages, max_summaries):
    """ The ids of the summaries a prompt must show : the `max_summaries` most recent ones """
    ids = list(summary_messages or {})
    if max_summaries is None: return ids
    return ids[max(0, len(ids) - max_summaries) :] if max_summaries else []

def _covered(summary_messages):
    """ The message ids covered by the summaries of a `summary_messages` surface """
    return set(str(i) for ids in (summary_messages or {}).values() for i in ids)

def _bounds(meta):
    """ `max_messages` / `slack` / `max_summaries` of the `summaries` memory of the run : the
        experiment values, else the memory defaults """
    import inspect

    from models.nlu.memory.summary_memory import SummaryMemory

    defaults = {
        name : param.default for name, param in inspect.signature(SummaryMemory.__init__).parameters.items()
        if name in ('max_messages', 'slack', 'max_summaries')
    }
    memory = (((meta or {}).get('target', None) or {}).get('components', None) or {}).get('memory', None)
    config = memory.get('summaries', None) if isinstance(memory, dict) else None
    if isinstance(config, dict):
        defaults.update({k : config[k] for k in defaults if k in config})
    return defaults
