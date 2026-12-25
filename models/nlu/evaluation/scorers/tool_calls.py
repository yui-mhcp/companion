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

import re

from .scorer import Scorer

# the reference labels of a turn : the calls it must make, the calls it must not make
_LABELS = ('expect_call', 'forbid_call')


class ToolCallsScorer(Scorer):
    """
        Mechanistic check of the **calls of the tools** of a turn (its native calls, `tool_rounds`), whatever the tools
        (e.g. the tools of an inner conversation : the text the agent writes in a draft). Gold : the turn labels
            - `expect_call` : `{tool : {argument : regex}}` (or a list of tools : any arguments) — each tool must be
              called with at least one call whose arguments match every pattern ;
            - `forbid_call` : `{tool : {argument : regex}}` (or a list of tools : any call) — no call of the tool may
              have arguments matching every pattern (e.g. a name that must never be written).
        The patterns are matched case-insensitively against the text of the value of the argument. Only the generated
        turns carrying a label are scored (the resumption of a conversation included). Per turn :
            - `missed`      : the expected tools no call matched ;
            - `forbidden`   : the forbidden calls made, with the arguments that matched ;
            - `errors`      : the calls of the labelled tools that failed (their error).
        Metrics (overall and `by_tag`) : `n_turns`, `expected_ok` (among the turns with `expect_call`, the share where
        every expected call is made), `forbidden_call` (among the turns with `forbid_call`, the share with a forbidden
        call), `call_error` (the share of the turns with a failed call of a labelled tool). `turns` lists every verdict.
    """

    name    = 'tool_calls'

    def score(self, artifact):
        turns = list(iter_call_turns(artifact))
        if not turns: return {}

        tags = sorted({tag for turn in turns for tag in turn['tags']})
        return {
            ** _metrics(turns),
            'by_tag'    : {tag : _metrics([turn for turn in turns if tag in turn['tags']]) for tag in tags},
            'turns'     : [{k : v for k, v in turn.items() if k != 'tags'} for turn in turns]
        }


def iter_call_turns(artifact):
    """ The verdict of every generated turn of `artifact` carrying `expect_call` or `forbid_call` (see
        `ToolCallsScorer`) : `{scenario_id, session, turn, tags, expected, missed, forbidden, errors, called}` """
    for record in artifact:
        for s, session in enumerate(record.sessions):
            for turn in session.turns:
                labels = turn.labels or {}
                if turn.scripted or not any(key in labels for key in _LABELS): continue
                yield _verdict(record, s, turn, labels)


def _verdict(record, s, turn, labels):
    expected  = _patterns(labels.get('expect_call', None))
    forbidden = _patterns(labels.get('forbid_call', None))
    rounds    = (turn.surface or {}).get('tool_rounds', None) or []
    calls     = [call for tool_round in rounds for call in tool_round.get('calls', None) or []]
    labelled  = set(expected) | set(forbidden)
    return {
        'scenario_id'   : record.scenario_id,
        'session'   : s,
        'turn'      : turn.index,
        'tags'      : list(record.tags or []),
        'expected'  : sorted(expected),
        'checked_forbidden' : sorted(forbidden),
        'called'    : list(dict.fromkeys(call.get('name', None) for call in calls)),
        'missed'    : [name for name, patterns in expected.items() if not any(_matches(call, name, patterns) for call in calls)],
        'forbidden' : [
            {'tool' : name, 'arguments' : call.get('arguments', None)}
            for name, patterns in forbidden.items() for call in calls if _matches(call, name, patterns)
        ],
        'errors'    : [
            {'tool' : call.get('name', None), 'error' : str(call['error'])}
            for call in calls if call.get('name', None) in labelled and call.get('error', None)
        ]
    }

def _patterns(label):
    """ `{tool : {argument : regex}}` of a label (a list of tools : no pattern) """
    if not label: return {}
    if isinstance(label, (list, tuple)): return {str(name) : {} for name in label}
    return {str(name) : dict(patterns or {}) for name, patterns in label.items()}

def _matches(call, name, patterns):
    """ Whether `call` is a call of `name` whose arguments match every pattern of `patterns` """
    if call.get('name', None) != name: return False
    arguments = call.get('arguments', None) or {}
    return all(
        key in arguments and re.search(str(pattern), str(arguments[key]), flags = re.IGNORECASE)
        for key, pattern in patterns.items()
    )

def _metrics(turns):
    expecting = [turn for turn in turns if turn['expected']]
    checking  = [turn for turn in turns if turn['checked_forbidden']]
    return {
        'n_turns'   : len(turns),
        'expected_ok'   : _rate(expecting, lambda turn: not turn['missed']),
        'forbidden_call'    : _rate(checking, lambda turn: bool(turn['forbidden'])),
        'call_error'    : _rate(turns, lambda turn: bool(turn['errors']))
    }

def _rate(turns, predicate):
    return sum(bool(predicate(turn)) for turn in turns) / len(turns) if turns else None
