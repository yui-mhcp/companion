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

import collections

from .scorer import Scorer, summarize
from ._cards import _THEME, AGENT, GROUP, SEED, decisions, has_snapshot, journal, snapshots

# the default cosine above which a created card is counted as a duplicate of its nearest card
DUPLICATE_THRESHOLD = 0.9

# the rejections that are errors of the writer (an instruction lost before its review), as opposed
# to the guards working as intended (`duplicate`, `protected`, `reserved`)
WRITER_ERRORS   = ('no_match', 'unseen_write', 'unknown_card', 'unknown_entry', 'bad_date', 'interpreter')


class CardsWriteScorer(Scorer):
    """
        Mechanistic check of the write path of the memory cards, from the `cards_snapshot` of the
        session closes (the `cards` memory with `snapshot = True`) :
            - **units** : the decisions of the writer — operations accepted by type, rejected by code
              (`interpreter` : a statement failing outside the API, e.g. a `NameError`), rejected by
              the commit ; the review loop (`reviews` : the blocks after the program, `corrections` :
              the operations accepted by a review, `repaired` : the rejected operations whose target
              got an accepted operation in a later block, `nothing_to_fix` : the reviews without
              statement), `truncated` blocks, `trimmed` units (their prompt cut to fit the engine :
              shown cards / index lines dropped, see `CardWriter.fit`), `latency` / `n_input_tokens` / `n_output_tokens` (with
              `p90` for the latency) ;
            - **writer errors** : `error_rate` = the operations rejected by `WRITER_ERRORS` over all the
              operations of the program and its reviews (before their repair) ;
            - **evidence capture** (`captured`) : the share of the turns labelled `evidence` whose user
              message is in the provenance (`messages`) of a version of a card or of an agenda entry ;
            - **protection** of the identity card (`agent`) : its versions written by the writer
              (`agent_versions`), those without `reason` (`violations` : 0 expected — the policy is
              checked at the call), the `protected` rejections ;
            - **duplicates** : the share of the created cards whose nearest card (by embedding) is at a
              cosine ≥ `DUPLICATE_THRESHOLD` ;
            - **themes** : the share of the lines added by the writer ending with a theme (`themed`), the
              themes grouped by the commit (`grouped`), the sub-cards it created (`subcards`) and the
              units leaving an oversized sub-card (`oversize`).
        `scenarios` lists the per-scenario details (units, captured turns, created cards, duplicates,
        grouped themes).
    """

    name    = 'cards_write'

    def __init__(self, duplicate_threshold = DUPLICATE_THRESHOLD):
        self.duplicate_threshold = duplicate_threshold

    def score(self, artifact):
        records = [record for record in artifact if has_snapshot(record)]
        if not records: return {}

        units, evidence, identity, duplicates, scenarios = [], [], [], [], []
        added, themed, subcards = 0, 0, 0
        for record in records:
            entries = journal(record)
            written = [entry for entry in entries if entry.get('op', None) != SEED]
            sources = {str(message) for entry in written for message in entry.get('messages', None) or []}

            record_units = [_unit(decision) for decision in decisions(record)]
            captured     = []
            for s, session in enumerate(record.sessions):
                for turn in session.turns:
                    if not turn.labels.get('evidence', None): continue
                    message = ((turn.surface or {}).get('memory', None) or {}).get('message', None)
                    captured.append({
                        'session' : s, 'turn' : turn.index, 'query' : turn.query,
                        'captured' : message is not None and str(message) in sources
                    })
            dups = [
                {** d, 'duplicate' : d.get('score', None) is not None and d['score'] >= self.duplicate_threshold}
                for snapshot in snapshots(record) for d in snapshot.get('duplicates', None) or []
            ]

            record_added, record_themed = _added_lines(entries)
            added, themed = added + record_added, themed + record_themed
            subcards += sum(entry.get('op', None) == GROUP and entry.get('version', None) == 1 for entry in entries)

            units.extend(record_units)
            evidence.extend(captured)
            identity.extend(
                entry for entry in written
                # the writer's versions of the identity card and of its sub-cards (the same policy)
                if not entry.get('entry', None) and entry.get('op', None) != GROUP
                and AGENT in (entry.get('card', None), entry['state'].get('parent', None))
            )
            duplicates.extend(dups)
            scenarios.append({
                'scenario_id'   : record.scenario_id,
                'units'     : len(record_units),
                'operations'    : sum(u['n_accepted'] for u in record_units),
                'evidence'  : captured,
                'created'   : [d['name'] for d in dups],
                'duplicates'    : [d for d in dups if d['duplicate']],
                'grouped'   : [group for decision in decisions(record) for group in decision.get('grouped', None) or ()]
            })

        accepted = collections.Counter(op for u in units for op in u['accepted'])
        rejected = collections.Counter(code for u in units for code in u['rejected'])
        n_ops    = sum(u['n_accepted'] + len(u['rejected']) for u in units)
        latency  = [u['latency'] for u in units if u['latency'] is not None]
        scored   = [d for d in duplicates if d.get('score', None) is not None]
        return {
            'n_units'   : len(units),
            'operations'    : dict(sorted(accepted.items())),
            'rejected'  : dict(sorted(rejected.items())),
            'commit_rejected'   : sum(u['commit_rejected'] for u in units),
            'error_rate'    : sum(n for code, n in rejected.items() if code in WRITER_ERRORS) / n_ops if n_ops else None,
            'reviews'   : summarize([u['reviews'] for u in units]),
            'corrections'   : sum(u['corrections'] for u in units),
            'repaired'  : sum(u['repaired'] for u in units),
            'nothing_to_fix'    : sum(u['nothing_to_fix'] for u in units),
            'truncated' : sum(u['truncated'] for u in units),
            'trimmed'   : sum(u['trimmed'] for u in units),
            'empty_units'   : sum(not u['n_accepted'] for u in units),
            'latency'   : {** (summarize(latency) or {}), 'p90' : _quantile(latency, 0.9)} if latency else None,
            'n_input_tokens'    : summarize([u['n_input_tokens'] for u in units]),
            'n_output_tokens'   : summarize([u['n_output_tokens'] for u in units]),
            'evidence'  : len(evidence),
            'captured'  : sum(e['captured'] for e in evidence) / len(evidence) if evidence else None,
            'agent_versions'    : len(identity),
            'violations'    : sum(not entry.get('reason', None) for entry in identity),
            'protected'     : rejected.get('protected', 0),
            'created'   : len(duplicates),
            'duplicate_rate'    : sum(d['duplicate'] for d in scored) / len(scored) if scored else None,
            'themed'    : themed / added if added else None,
            'grouped'   : sum(u['grouped'] for u in units),
            'subcards'  : subcards,
            'oversize'  : sum(u['oversize'] for u in units),
            'scenarios' : scenarios
        }


def _unit(decision):
    """ The observation of a decision of the writer (see `CardsWriteScorer`) """
    operations = decision.get('operations', None) or []
    accepted   = [op for op in operations if op.get('status', None) == 'ok']
    rejected   = [op for op in operations if op.get('status', None) != 'ok']
    rounds     = decision.get('rounds', None) or []

    interpreter = 0
    for round_ in rounds:
        for statement in ((round_.get('program', None) or {}).get('statements', None) or []):
            error = statement.get('error', None)
            if error and not str(error).startswith('CardError'): interpreter += 1

    repaired = sum(
        any(later.get('target', None) == op.get('target', None) and later.get('round', 0) > op.get('round', 0) for later in accepted)
        for op in rejected
    )
    reviews = [round_ for round_ in rounds if round_.get('index', 0) > 0]
    return {
        'accepted'  : [op['op'] for op in accepted],
        'n_accepted'    : len(accepted),
        'rejected'  : [op.get('error', None) or 'rejected' for op in rejected] + ['interpreter'] * interpreter,
        'commit_rejected'   : len(decision.get('commit_rejected', None) or []),
        'reviews'   : len(reviews),
        'corrections'   : sum(op.get('round', 0) > 0 for op in accepted),
        'repaired'  : repaired,
        'nothing_to_fix'    : sum(
            not ((round_.get('program', None) or {}).get('statements', None) or []) for round_ in reviews
        ),
        'truncated' : bool(decision.get('truncated', None)),
        'trimmed'   : bool(decision.get('trimmed', None)),
        'grouped'   : len(decision.get('grouped', None) or ()),
        'oversize'  : bool(decision.get('oversize', None)),
        'latency'   : decision.get('latency', None),
        'n_input_tokens'    : decision.get('n_input_tokens', None),
        'n_output_tokens'   : decision.get('n_output_tokens', None)
    }

def _added_lines(entries):
    """ `(added, themed)` : the lines the writer added to the cards (absent from the previous version of
        their card, the seeds being the first versions), and those of them ending with a theme """
    contents, added, themed = {}, 0, 0
    for entry in entries:
        if entry.get('entry', None): continue
        content = entry['state'].get('content', None) or ''
        if entry.get('op', None) not in (SEED, GROUP):
            previous = set(contents.get(entry['card'], '').split('\n'))
            new      = [line for line in content.split('\n') if line.strip() and line not in previous]
            added   += len(new)
            themed  += sum(bool(_THEME.search(line)) for line in new)
        contents[entry['card']] = content
    return added, themed

def _quantile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values: return None
    return values[min(len(values) - 1, int(q * len(values)))]
