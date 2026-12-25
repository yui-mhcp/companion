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

# the probe metrics : `{metric : [per evidence booleans]}` -> `metric` (all) / `metric_any`
_METRICS    = ('retrieved', 'injected', 'exact', 'in_context')


class EpisodicRecallScorer(Scorer):
    """
        Mechanistic check of the episodic recall : at a recall **probe**, did the evidence of the
        past reach the prompt — and through which channel ?

        Gold : the turns labelled `evidence` (the deposits) and the evaluations bound to them
        (the probes, anchored on the generated turn that asks for the deposit) :
            - an evaluation with an `evidence` param is a probe : `true` binds it to the turns
              labelled `evidence: true`, a string `key` to the turns labelled `evidence: key`,
              `false` makes it an **abstention** probe (nothing to recall) ;
            - without any `evidence` param in the scenario (external benchmarks, e.g. LongMemEval :
              one question), every evaluation of a scenario carrying `evidence: true` labels is a
              probe bound to all of them.
        An evidence turn is known by its user message id (`memory.message` : the memory must be
        on, in any configuration) ; a summary covers it when its `messages` contain it.

        Observed at the probe : the candidates of the episodic search (`memory.episodic_candidates`,
        summaries with their covered ids), the injected units (`context_digest.episodic`) and the
        rest of the prompt (`context_digest.messages` / `working_memory` / `summaries`, the
        coverage of a shown summary in `memory.summary_messages`). Per evidence turn :
            - `retrieved`   : the turn, or a summary covering it, is a candidate (retrieval) ;
            - `injected`    : the turn, or a summary covering it, is injected (selection) ;
            - `exact`       : the **raw** turn is in the prompt (raw window, pinned or injected) :
                              the exact details, that a summary may have lost ;
            - `in_context`  : the evidence is in the prompt through any channel.
        A probe succeeds on a metric when **all** its evidence turns do (`{metric}`), or at least
        one (`{metric}_any`). `retrieved` / `injected` are measured only when the episodic memory
        is on (candidates observed), `exact` / `in_context` on every run with a context digest :
        a baseline then reports what reached its prompt without the episodic memory.

        Calibration : the score of the best evidence candidate and its ratio to the best candidate
        (`alpha`), and, at the abstention probes, the best score and the number of injected units — the separation of the two tells whether an absolute floor
        (`threshold`) can make the memory abstain. `simulate_selection` replays the selection
        with other `alpha` / `threshold` / `max_items` on the recorded candidates.
    """

    name    = 'episodic_recall'

    def score(self, artifact):
        probes = [probe for probe in iter_probes(artifact) if probe['observed']]
        if not probes: return {}

        recall      = [p for p in probes if not p['abstention']]
        abstention  = [p for p in probes if p['abstention']]
        with_search = [p for p in recall if p['candidates'] is not None]

        metrics = {'n_probes' : len(recall), 'n_abstention' : len(abstention), 'n_searched' : len(with_search)}
        for metric in _METRICS:
            pool = with_search if metric in ('retrieved', 'injected') else recall
            for suffix, agg in (('', all), ('_any', any)):
                values = [agg(p['evidence'][metric]) for p in pool]
                metrics[metric + suffix] = sum(values) / len(values) if values else None

        ranks = [p['rank'] for p in with_search if p['rank'] is not None]
        metrics.update({
            'mrr'   : sum(1. / (1 + rank) for rank in ranks) / len(with_search) if with_search else None,
            'evidence_score'    : summarize([p['score'] for p in with_search]),
            'evidence_ratio'    : summarize([p['ratio'] for p in with_search]),
            'abstention_best_score' : summarize([p['best'] for p in abstention if p['candidates'] is not None]),
            'abstention_injected'   : summarize([p['n_injected'] for p in abstention if p['candidates'] is not None]),
            'probes'    : [_public(p) for p in probes]
        })
        return metrics


def iter_probes(artifact):
    """
        The recall / abstention probes of `artifact` (see `EpisodicRecallScorer`), one `dict` per
        probe : `scenario_id`, `evaluation_id`, `tags`, `abstention`, `observed` (the probe turn
        has a context digest and every evidence turn a message id), `candidates` (`None` without
        episodic memory), `evidence` (`{metric : [bool per evidence turn]}`), `rank` / `score` /
        `ratio` of the best evidence candidate, `best` (the best candidate score), `n_injected`,
        `digest` and `summary_messages` (what `simulate_selection` needs)
    """
    for record in artifact:
        bindings = _bindings(record)
        if not bindings: continue

        for evaluation, key in bindings:
            anchor  = evaluation.get('anchor', None) or {}
            session = record.sessions[anchor.get('session', 0)] if anchor.get('session', 0) < len(record.sessions) else None
            turn    = next((t for t in session.turns if t.index == anchor.get('turn', None)), None) if session else None

            evidence = [] if key is False else [
                _message(t) for s in record.sessions for t in s.turns if _matches(t.labels.get('evidence', None), key)
            ]
            surface = (turn.surface or {}) if turn is not None else {}
            digest  = surface.get('context_digest', None)
            memory  = surface.get('memory', None) or {}

            probe = {
                'scenario_id'   : record.scenario_id,
                'evaluation_id' : evaluation.get('id', None),
                'tags'      : list(record.tags or []),
                'abstention'    : key is False,
                'observed'  : turn is not None and digest is not None and None not in evidence and (key is False or bool(evidence)),
                'candidates'    : memory.get('episodic_candidates', None),
                'digest'    : digest or {},
                'summary_messages'  : memory.get('summary_messages', None) or {}
            }
            if probe['observed']: probe.update(_observe(probe, evidence))
            yield probe


def simulate_selection(artifact, *, alpha = None, threshold = None, max_items = None):
    """
        Replays the selection of the `rag` selector (de-duplication against the rest of the
        recorded prompt, absolute `threshold`, relative `alpha`, `max_items` ; no token budget) on
        the candidates recorded at the probes, with other parameters — the offline calibration of
        the read path (no run). Returns `{'injected', 'injected_any', 'n_probes',
        'abstention_injected', 'n_abstention'}` : the recall of the evidence among the simulated
        selections, and the mean number of units injected at the abstention probes
    """
    from models.nlu.context.selectors.rag_selectors import _select_retrieved

    recall, any_recall, injected_at_abstention = [], [], []
    for probe in iter_probes(artifact):
        if not probe['observed'] or probe['candidates'] is None: continue

        # the context selected before the episodic one, as ids (what the de-duplication reads)
        selected = {
            key : [{'id' : str(i)} for i in ids] for key, ids in probe['digest'].items()
            if key != 'episodic' and isinstance(ids, list)
        }
        items, _ = _select_retrieved(
            None, [dict(c) for c in probe['candidates']], tokenizer = None, selected = selected,
            dedup = True, threshold = threshold, alpha = alpha, max_items = max_items
        )
        if probe['abstention']:
            injected_at_abstention.append(len(items))
            continue

        reached = [any(_covers(item, e) for item in items) for e in probe['_evidence']]
        recall.append(all(reached))
        any_recall.append(any(reached))

    return {
        'n_probes'  : len(recall),
        'injected'  : sum(recall) / len(recall) if recall else None,
        'injected_any'  : sum(any_recall) / len(any_recall) if any_recall else None,
        'n_abstention'  : len(injected_at_abstention),
        'abstention_injected'   : sum(injected_at_abstention) / len(injected_at_abstention) if injected_at_abstention else None
    }


def _bindings(record):
    """ The probes of a record : `[(evaluation, key)]`, `key` being `True`, a label key, or
        `False` (abstention) """
    explicit = [ev for ev in record.evaluations if 'evidence' in (ev.get('params', None) or {})]
    if explicit:
        return [(ev, ev['params']['evidence']) for ev in explicit]

    labelled = any(t.labels.get('evidence', None) is True for s in record.sessions for t in s.turns)
    return [(ev, True) for ev in record.evaluations] if labelled else []

def _matches(label, key):
    if label is None or label is False: return False
    return label is True if key is True else str(label) == str(key)

def _message(turn):
    """ The user message id of `turn` (`None` without memory surface) """
    message = ((turn.surface or {}).get('memory', None) or {}).get('message', None)
    return str(message) if message is not None else None

def _covers(unit, message):
    """ Whether the candidate / injected `unit` is the turn of `message` or a summary covering it """
    if str(unit.get('id', None)) == message: return True
    return unit.get('kind', None) == 'summary' and message in [str(i) for i in unit.get('messages', None) or ()]

def _observe(probe, evidence):
    digest      = probe['digest']
    candidates  = probe['candidates']
    ids_of      = lambda key: set(str(i) for i in digest.get(key, None) or [] if not isinstance(i, dict))

    raw, pinned, injected = ids_of('messages'), ids_of('working_memory'), ids_of('episodic')
    shown_summaries = [
        {'id' : sid, 'kind' : 'summary', 'messages' : probe['summary_messages'].get(sid, [])}
        for sid in ids_of('summaries')
    ]
    by_id = {str(c['id']) : c for c in candidates or []}
    injected_units = [by_id.get(i, {'id' : i}) for i in injected]

    result = {metric : [] for metric in _METRICS}
    best_rank, best_score = None, None
    for e in evidence:
        exact = e in raw or e in pinned or e in injected
        via_injection = any(_covers(unit, e) for unit in injected_units)
        result['exact'].append(exact)
        result['injected'].append(via_injection)
        result['in_context'].append(exact or via_injection or any(_covers(s, e) for s in shown_summaries))

        rank = next((r for r, c in enumerate(candidates or []) if _covers(c, e)), None)
        result['retrieved'].append(rank is not None)
        if rank is not None and (best_rank is None or rank < best_rank):
            best_rank, best_score = rank, candidates[rank]['score']

    best = candidates[0]['score'] if candidates else None
    return {
        'evidence'  : result,
        '_evidence' : evidence,
        'rank'      : best_rank,
        'score'     : best_score,
        'ratio'     : best_score / best if best_score is not None and best else None,
        'best'      : best,
        'n_injected'    : len(injected)
    }

def _public(probe):
    """ The per-probe record of the scorecard (without the raw digest) """
    return {
        key : probe.get(key, None)
        for key in ('scenario_id', 'evaluation_id', 'tags', 'abstention', 'evidence', 'rank', 'score', 'ratio', 'best', 'n_injected')
    }
