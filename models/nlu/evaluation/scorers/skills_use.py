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

from collections import Counter

from .scorer import Scorer, summarize

# the reference labels of a turn : the skills it must call, the ones it may call on top, the arguments expected, the
# days a call must cover
_LABELS = ('expect_skill', 'allow_skill', 'expect_args', 'expect_days')

# the severity of a turn : a skill expected and not called, a skill called without need, wrong arguments or a call
# written in the answer are errors ; a lookup the prefetch made useless, a prefetched skill neither expected nor allowed,
# a skill called by an alias (`Tool.aliases`) are minor
ERROR, MINOR, OK = 'error', 'minor', 'ok'

# how the agent knew how to call a skill : `catalog` (it read the listing), `open` (it opened the skill), `prefetch`
# (its line was prefetched), `memory` (none of them : the history, its index, a guess)
PATHS   = ('catalog', 'open', 'prefetch', 'memory')

# a call written in the text of the answer : the tokens of a native call
_NATIVE_CALL_RE = re.compile(r'<tool_call>|<function=|</tool_call>')
# the error of a call of an unknown tool (`tool_calls.execute_tool_calls`)
_UNKNOWN_TOOL   = 'unknown tool'


class SkillsUseScorer(Scorer):
    """
        Mechanistic check of the use of the **skills** of the agent (deferred tools, never declared in the prompt :
        their call is known from the prefetch, the listing `read('skills')`, `open` or the history) : does the agent
        call a skill when — and only when — the answer needs it, with the right arguments, in the native format ?

        Gold : the turn labels `expect_skill` (the skills that must be called, `[]` = none), `allow_skill` (the calls
        tolerated on top) and `expect_args` (`{skill : {argument : regex}}`, matched case-insensitively against the
        text of the value of at least one call of the skill) and `expect_days` (`{skill : {argument : [ISO days]}}`, the
        days the value a call of the skill **received** must cover : a day, or a period `[start, end]` — the dates the
        model wrote as it speaks, read by the engine, see `tools/skills/dates.py`). A scenario carrying one of them is
        gold for every one of its generated turns (a missing label = `[]`).

        Observed : the memory surface `cards_skills` (the skills offered and their cards, the calls recorded by the
        skills with their error, `listed`, `opened`, the prefetch `scores`), the cards prefetched in the last message
        (`context_digest.cards`), the native calls of the turn (`tool_rounds` : a call a skill never received — its
        arguments not matching its signature — is a `binding` error, a call of an unknown tool `unknown_tool`) and the
        text of the answer (`leaked` : a native call or the call of a skill written in the text). Per turn :
            - `missed`      : the expected skills not called (an error) ;
            - `spurious`    : the skills called neither expected nor allowed (an error : the « and not otherwise ») ;
            - `bad_args`    : the expected arguments of a skill no call matched (an error) ;
            - `bad_days`    : the skills with `expect_days` no successful call covered (an error) ;
            - `errors`      : the errors of the calls of the skills, by type (`binding`, and those of the runner :
                              `arguments`, `value`, `exception`, `timeout`, …) ;
            - `path`        : how each skill called was known (`PATHS`) ;
            - `redundant`   : a skill prefetched, yet listed or opened in the turn (minor) ;
            - `aliased`     : the other names the calls of the skills gave them (an alias of the tool, minor) ;
            - `stray_prefetch`  : the skills prefetched neither expected nor allowed (minor : the calibration of the
                                  threshold, see `simulate_threshold`).
        Metrics (overall and `by_tag`) :
            - `called`          : among the turns expecting skills, the share where every one is called ;
            - `prefetch_recall` : the same, every expected skill prefetched ;
            - `spurious_call`   : the share of the turns with a spurious call ; `unneeded_call` : among the turns
                                  expecting none, the share with any call of a skill ;
            - `args_ok`         : among the turns with `expect_args`, the share whose arguments all matched ;
            - `days_ok`         : among the turns with `expect_days`, the share whose days were all covered ;
            - `call_error` / `leaked_call` / `unknown_tool` / `aliased_call` / `stray_prefetch` / `listed` / `opened` :
              the share of the turns with such an event ;
            - `paths`           : the number of calls of an expected skill per path, `errors` : per error type ;
            - `n_errors` / `n_minor`, `calls` / `rounds` (per turn).
        `turns` lists the verdict of every observed turn.
    """

    name    = 'skills_use'

    def score(self, artifact):
        turns = list(iter_skill_turns(artifact))
        if not turns: return {}

        tags = sorted({tag for turn in turns for tag in turn['tags']})
        return {
            ** _metrics(turns),
            'by_tag'    : {tag : _metrics([turn for turn in turns if tag in turn['tags']]) for tag in tags},
            'turns'     : [{k : v for k, v in turn.items() if k not in ('tags', 'scores')} for turn in turns]
        }


def iter_skill_turns(artifact):
    """
        The verdict of every generated turn of the labelled scenarios of `artifact` whose memory surface has the skills
        (see `SkillsUseScorer`), one `dict` per turn : `scenario_id`, `session`, `turn`, `tags`, `expected`, `allowed`,
        `offered`, `called`, `prefetched`, `listed`, `opened`, `missed`, `spurious`, `checked_args`, `bad_args`,
        `checked_days`, `bad_days`, `errors`,
        `unknown_tool`, `aliased`, `leaked`, `paths`, `redundant`, `stray_prefetch`, `n_calls`, `n_rounds`, `scores` (the prefetch
        score of each skill, `None` : no prefetch), `severity`
    """
    for record in artifact:
        if not any(key in turn.labels for session in record.sessions for turn in session.turns for key in _LABELS):
            continue

        for s, session in enumerate(record.sessions):
            for turn in session.turns:
                surface = turn.surface or {}
                skills  = (surface.get('memory', None) or {}).get('cards_skills', None)
                if turn.scripted or skills is None: continue
                yield _verdict(record, s, turn, surface, skills)


def simulate_threshold(artifact, thresholds, *, max_lines = 1):
    """
        Replays the prefetch of the skills with other `thresholds` on the recorded scores (`cards_skills.scores`) : at
        each threshold, the `max_lines` best skills at or above it are prefetched. The margin of the prefetch (relative
        to the best line of every card) and its other cards are not replayed : an upper bound of what a threshold
        shows. `{threshold : {prefetch_recall, stray_prefetch, n_turns, n_expecting}}`, on the observed turns whose
        prefetch ran (a short message has no scores)
    """
    turns = [turn for turn in iter_skill_turns(artifact) if turn['scores'] is not None]
    result = {}
    for threshold in thresholds:
        verdicts = []
        for turn in turns:
            ranked  = sorted(turn['scores'].items(), key = lambda item: (-item[1], item[0]))
            fetched = [name for name, score in ranked if score >= threshold][: max_lines]
            verdicts.append({
                'expected'  : turn['expected'],
                'missed'    : [name for name in turn['expected'] if name not in fetched],
                'stray'     : [name for name in fetched if name not in turn['expected'] and name not in turn['allowed']]
            })
        expecting = [v for v in verdicts if v['expected']]
        result[threshold] = {
            'n_turns'   : len(verdicts),
            'n_expecting'   : len(expecting),
            'prefetch_recall'   : _rate(expecting, lambda v: not v['missed']),
            'stray_prefetch'    : _rate(verdicts, lambda v: bool(v['stray']))
        }
    return result


def _verdict(record, s, turn, surface, skills):
    expected = list(turn.labels.get('expect_skill', None) or [])
    allowed  = list(turn.labels.get('allow_skill', None) or [])
    args     = dict(turn.labels.get('expect_args', None) or {})
    days     = dict(turn.labels.get('expect_days', None) or {})
    offered  = list(skills.get('offered', None) or {})
    cards    = dict(skills.get('cards', None) or {})
    recorded = list(skills.get('calls', None) or [])

    # the native calls of the turn, else the calls the skills recorded
    rounds = surface.get('tool_rounds', None)
    if rounds is not None:
        calls = [call for record_ in rounds for call in record_.get('calls', None) or []]
    else:
        calls = [{'name' : call['name'], 'arguments' : call.get('arguments', None), 'error' : None} for call in recorded]
    skill_calls = [call for call in calls if call.get('name', None) in offered]
    called      = list(dict.fromkeys(call['name'] for call in skill_calls))

    errors = Counter(call['error'] for call in recorded if call.get('error', None))
    # a call whose arguments do not match the signature of the skill never reaches it
    binding = sum(1 for call in skill_calls if call.get('error', None)) - sum(errors.values())
    if rounds is not None and binding > 0: errors['binding'] += binding

    digest   = surface.get('context_digest', None) or {}
    titles   = {item['title'] for item in digest.get('cards', None) or [] if isinstance(item, dict) and item.get('title', None)}
    fetched  = [name for name in offered if cards.get(name, None) in titles]
    listed   = bool(skills.get('listed', False))
    opened   = list(dict.fromkeys(skills.get('opened', None) or []))

    paths = Counter(_path(name, listed, opened, fetched) for name in called if name in expected)
    text  = turn.predicted or ''
    leaked = bool(_NATIVE_CALL_RE.search(text)) or any(
        re.search(r'\b{}\s*\('.format(re.escape(name)), text) for name in offered
    )

    verdict = {
        'scenario_id'   : record.scenario_id,
        'session'   : s,
        'turn'      : turn.index,
        'tags'      : list(record.tags or []),
        'expected'  : expected,
        'allowed'   : allowed,
        'offered'   : offered,
        'called'    : called,
        'prefetched'    : fetched,
        'listed'    : listed,
        'opened'    : opened,
        'missed'    : [name for name in expected if name not in called],
        'spurious'  : [name for name in called if name not in expected and name not in allowed],
        'checked_args'  : list(args),
        'bad_args'  : [name for name, patterns in args.items() if not _args_match(skill_calls, name, patterns)],
        'checked_days'  : list(days),
        'bad_days'  : [name for name, expected in days.items() if not _days_covered(recorded, name, expected)],
        'errors'    : dict(errors),
        'unknown_tool'  : [call.get('name', None) for call in calls if _UNKNOWN_TOOL in str(call.get('error', None) or '')],
        'aliased'   : [call['alias'] for call in skill_calls if call.get('alias', None)],
        'leaked'    : leaked,
        'paths'     : dict(paths),
        'redundant' : [name for name in called if name in fetched and (listed or name in opened)],
        'stray_prefetch'    : [name for name in fetched if name not in expected and name not in allowed],
        'n_calls'   : len(skill_calls),
        'n_rounds'  : len(rounds) if rounds is not None else None,
        'scores'    : dict(skills['scores']) if skills.get('scores', None) else None
    }
    verdict['severity'] = ERROR if (
        verdict['missed'] or verdict['spurious'] or verdict['bad_args'] or verdict['bad_days'] or verdict['leaked']
    ) else (MINOR if verdict['redundant'] or verdict['stray_prefetch'] or verdict['aliased'] else OK)
    return verdict

def _path(name, listed, opened, fetched):
    if listed:          return 'catalog'
    if name in opened:  return 'open'
    if name in fetched: return 'prefetch'
    return 'memory'

def _args_match(calls, name, patterns):
    """ Whether a call of the skill `name` has arguments matching every pattern of `patterns` (`{argument : regex}`) """
    for call in calls:
        if call.get('name', None) != name: continue
        arguments = call.get('arguments', None) or {}
        if all(
            key in arguments and re.search(str(pattern), str(arguments[key]), flags = re.IGNORECASE)
            for key, pattern in (patterns or {}).items()
        ):
            return True
    return False

def _days_covered(recorded, name, expected):
    """ Whether each day of `expected` (`{argument : [ISO days]}`) is covered by a successful call of the skill `name`
        (the value it received : a day equal to it, a period `[start, end]` holding it) — one call or several """
    received = [
        call.get('resolved', None) or call.get('arguments', None) or {} for call in recorded
        if call.get('name', None) == name and not call.get('error', None)
    ]
    return bool(received) and all(
        any(_covers(values.get(key, None), day) for values in received) for key, days in expected.items() for day in days
    )

def _covers(value, day):
    if isinstance(value, (list, tuple)) and len(value) == 2: return str(value[0]) <= str(day) <= str(value[1])
    return value is not None and str(value) == str(day)

def _metrics(turns):
    expecting = [turn for turn in turns if turn['expected']]
    nothing   = [turn for turn in turns if not turn['expected']]
    paths, errors = Counter(), Counter()
    for turn in turns:
        paths.update(turn['paths'])
        errors.update(turn['errors'])
    return {
        'n_turns'   : len(turns),
        'n_expecting'   : len(expecting),
        'called'    : _rate(expecting, lambda turn: not turn['missed']),
        'prefetch_recall'   : _rate(expecting, lambda turn: all(name in turn['prefetched'] for name in turn['expected'])),
        'spurious_call' : _rate(turns, lambda turn: bool(turn['spurious'])),
        'unneeded_call' : _rate(nothing, lambda turn: bool(turn['called'])),
        'args_ok'   : _rate([turn for turn in turns if turn['checked_args']], lambda turn: not turn['bad_args']),
        'days_ok'   : _rate([turn for turn in turns if turn['checked_days']], lambda turn: not turn['bad_days']),
        'call_error'    : _rate(turns, lambda turn: bool(turn['errors'])),
        'leaked_call'   : _rate(turns, lambda turn: turn['leaked']),
        'unknown_tool'  : _rate(turns, lambda turn: bool(turn['unknown_tool'])),
        'aliased_call'  : _rate(turns, lambda turn: bool(turn['aliased'])),
        'stray_prefetch'    : _rate(turns, lambda turn: bool(turn['stray_prefetch'])),
        'listed'    : _rate(turns, lambda turn: turn['listed']),
        'opened'    : _rate(turns, lambda turn: bool(turn['opened'])),
        'paths'     : {path : paths.get(path, 0) for path in PATHS},
        'errors'    : dict(errors),
        'n_errors'  : sum(turn['severity'] == ERROR for turn in turns),
        'n_minor'   : sum(turn['severity'] == MINOR for turn in turns),
        'calls'     : summarize([turn['n_calls'] for turn in turns]),
        'rounds'    : summarize([turn['n_rounds'] for turn in turns])
    }

def _rate(turns, predicate):
    return sum(bool(predicate(turn)) for turn in turns) / len(turns) if turns else None
