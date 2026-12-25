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
    LongMemEval (Wu et al., 2024) as a scenario source — the first external memory benchmark
    of the harness.

    Each question of the dataset becomes one scenario :
        - its `haystack_sessions` (timestamped user / assistant chat sessions) become
          **scripted** sessions, sorted by date : every exchange is injected through
          `Target.ingest` (i.e. `BaseLLM.infer(scripted_answer = ...)`, so the memory layer processes the history
          exactly like live turns), never generated. Each one keeps its **dataset session id**
          (`haystack_session_ids`), carried down to `Session.metadata['source_session_id']`
          so that recall can be asserted at the session level ;
        - a last session at `question_date` holds the question as its single **generated**
          turn ;
        - one evaluation, `official`, on the `longmemeval` axis (the official judging
          protocol) anchored on that turn, carrying the gold `answer`, the `question_type`
          and the `abstention` flag ;
        - the turns marked `has_answer` in the dataset carry an `evidence: true` label
          (the evidence of the mechanistic scorers, e.g. `episodic_recall`). This is the official gold : the
          `answer_session_ids` also list **distractor** sessions built for the question (a
          close but wrong event, date or owner) without any `has_answer` turn — the reference
          retrieval renames them `noans_*` — so they are never used as evidence ;
        - the question type (and `abstention`) are the scenario **tags** : the official
          per-category table is the scorecard's `by_tag` breakdown.

    Ids : `longmemeval.<variant>.<question_type>.<question_id>`, so that
    `run(scenarios = 'longmemeval.s.temporal-reasoning')` selects a category.

    Data : the official files (`longmemeval_s_cleaned.json` / `_m_cleaned.json` /
    `_oracle.json`, from https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned — the
    original `longmemeval_s.json` / `_m.json` names are accepted as a fallback) in
    `benchmarks/datasets/longmemeval/` by default (`source_options = {'longmemeval' :
    {'directory' : ..., 'variant' : 's'}}`).
"""

import os
import re
import random
import logging
import datetime

from utils import load_json, load_data

from ..scenario import DEFAULT_TURN_GAP, parse_scenario, match_selectors
from .source import Source

logger = logging.getLogger(__name__)

DEFAULT_DATASET_DIR = os.path.join('benchmarks', 'datasets', 'longmemeval')

# Candidate file names per variant, the first existing one is used : the `cleaned` release
# (noisy history sessions interfering with the answer removed) first, the original names as a
# fallback
VARIANTS    = {
    's'         : ('longmemeval_s_cleaned.json', 'longmemeval_s.json'),
    'm'         : ('longmemeval_m_cleaned.json', 'longmemeval_m.json'),
    'oracle'    : ('longmemeval_oracle.json', )
}

# Dataset timestamps look like `2023/05/20 (Sat) 02:21` : the weekday is dropped before
# parsing (locale-independent), then the formats below are tried, then ISO 8601
_WEEKDAY    = re.compile(r'\s*\([A-Za-z]+\.?\)')
_DATE_FORMATS   = ('%Y/%m/%d %H:%M:%S', '%Y/%m/%d %H:%M', '%Y/%m/%d', '%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M')

# Minimum gap (seconds) inserted between two sessions whose dates collide or overlap : the
# scenario clock (and the conversation log) must stay strictly monotonic
SESSION_GAP = 60.

_ID_UNSAFE  = re.compile(r'[^A-Za-z0-9_\-]')


def parse_date(value, tz = None):
    """ Dataset date (`str`, or a number already in seconds) -> float timestamp, a naive date
        being read in the time zone `tz` (an IANA name, `None` = the machine's) """
    if isinstance(value, (int, float)): return float(value)
    if not isinstance(value, str):
        raise ValueError('Unsupported LongMemEval date : {!r}'.format(value))
    if isinstance(tz, str):
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(tz)

    text = _WEEKDAY.sub('', value).strip()
    for fmt in _DATE_FORMATS:
        try:
            date = datetime.datetime.strptime(text, fmt)
            break
        except ValueError:
            continue
    else:
        date = datetime.datetime.fromisoformat(text)
    if date.tzinfo is None and tz is not None: date = date.replace(tzinfo = tz)
    return date.timestamp()


def resolve_filename(directory, variant):
    """ The first existing file of `VARIANTS[variant]` in `directory` (the first candidate when
        none exists : the "not found" error is raised at load time, listing every candidate) """
    candidates = [os.path.join(directory, name) for name in VARIANTS[variant]]
    for candidate in candidates:
        if os.path.exists(candidate): return candidate
    return candidates[0]


def is_abstention(question_id):
    return str(question_id).endswith('_abs')


def load_selection(filename):
    """ The `question_id`s of a selection file (yaml / json : a list, or a mapping with `ids`) """
    if not os.path.exists(filename):
        raise ValueError('LongMemEval selection file {} not found'.format(filename))
    data = load_data(filename)
    if isinstance(data, dict): data = data.get('ids', None)
    if not isinstance(data, (list, tuple)):
        raise ValueError('The selection file {} must hold a list of ids (or a mapping with `ids`)'.format(filename))
    return [str(i) for i in data]


def _sample(entries, n, seed):
    """ `n` entries : the first ones, or a seeded random sample (the original order kept) """
    if n is None or len(entries) <= n: return list(entries)
    if seed is None: return list(entries[:n])
    keep = set(id(e) for e in random.Random(seed).sample(entries, n))
    return [e for e in entries if id(e) in keep]


class LongMemEvalSource(Source):
    """
        Options (`source_options = {'longmemeval' : {...}}`) :
            - variant   : `'s'` (default, ~115k tokens of history), `'m'` (~500 sessions) or
              `'oracle'` (evidence sessions only)
            - directory : where the dataset files live (the first existing name of
              `VARIANTS[variant]` is used)
            - filename  : an explicit file (overrides `variant` / `directory`)
            - question_types    : restricts to these types (`str` or `list`)
            - ids   : restricts to these `question_id`s — a list, or a selection file (yaml /
              json : a list, or a mapping with an `ids` list, e.g.
              `selections/my_selection.yaml`) : a frozen selection
            - exclude_abstention    : drops the `_abs` questions
            - limit / seed  : keeps `limit` questions — the first ones (deterministic order)
              or a seeded random sample ; a `dict` `{question_type : n}` samples each type on its
              own (stratified), the types it does not name being dropped
            - timezone  : the calendar the (naive) dataset dates are read in, and the scenarios
              played in (`Scenario.timezone`) — e.g. `'UTC'` : a run that never depends on the
              machine. `None` (default) = the machine's local time
    """

    name    = 'longmemeval'
    lang    = 'en'

    def __init__(self,
                 variant    = 's',
                 *,

                 directory  = DEFAULT_DATASET_DIR,
                 filename   = None,

                 question_types = None,
                 ids    = None,
                 exclude_abstention = False,
                 limit  = None,
                 seed   = None,
                 timezone   = None,

                 ** options
                ):
        super().__init__(** options)
        # where the candidate names are looked up (`None` : explicit `filename`)
        self.directory  = directory if filename is None else None
        if filename is None:
            if variant not in VARIANTS:
                raise ValueError('Unknown LongMemEval variant {!r} (expected one of {})'.format(
                    variant, tuple(VARIANTS)
                ))
            filename = resolve_filename(directory, variant)

        self.variant    = variant
        self.filename   = filename

        if isinstance(question_types, str): question_types = [question_types]
        self.question_types = set(question_types) if question_types else None
        if isinstance(ids, str): ids = load_selection(ids)
        self.ids    = set(map(str, ids)) if ids else None
        self.exclude_abstention = exclude_abstention
        self.limit  = limit
        self.seed   = seed
        self.timezone   = timezone

        self._entries   = None

    ##############################
    #      Dataset loading       #
    ##############################

    @property
    def entries(self):
        """ The raw dataset entries (loaded once), in file order """
        if self._entries is None:
            if not os.path.exists(self.filename):
                tried = self.filename
                if self.directory is not None:
                    tried = ' / '.join(os.path.join(self.directory, name) for name in VARIANTS[self.variant])
                raise ValueError(
                    'LongMemEval file {} not found : download the dataset (see the module '
                    'docstring) or set `source_options = {{"longmemeval" : {{"directory" : ...}}}}'.format(
                        tried
                    )
                )
            self._entries = load_json(self.filename)
            if isinstance(self._entries, dict): self._entries = list(self._entries.values())
        return self._entries

    def scenario_id(self, entry):
        return 'longmemeval.{}.{}.{}'.format(
            self.variant,
            _ID_UNSAFE.sub('_', str(entry['question_type'])),
            _ID_UNSAFE.sub('_', str(entry['question_id']))
        )

    def select_entries(self, selectors = None):
        """ The entries passing the options **and** the run selectors (before conversion) """
        selected = []
        for entry in self.entries:
            if self.question_types and entry['question_type'] not in self.question_types: continue
            if self.ids and str(entry['question_id']) not in self.ids: continue
            if self.exclude_abstention and is_abstention(entry['question_id']): continue
            if not match_selectors(self.scenario_id(entry), selectors): continue
            selected.append(entry)

        if isinstance(self.limit, dict):
            by_type = {}
            for entry in selected: by_type.setdefault(entry['question_type'], []).append(entry)
            kept = set()
            for question_type, n in self.limit.items():
                kept.update(id(entry) for entry in _sample(by_type.get(question_type, []), n, self.seed))
            # the dataset order is kept (deterministic)
            return [entry for entry in selected if id(entry) in kept]

        if self.limit is not None: selected = _sample(selected, self.limit, self.seed)
        return selected

    def iter_scenarios(self, selectors = None):
        for entry in self.select_entries(selectors):
            yield self.convert(entry)

    def load(self, selectors = None):
        """ Only the selected entries are converted (the dataset is large) """
        scenarios = [
            parse_scenario(self.convert(entry), lang = self.lang)
            for entry in self.select_entries(selectors)
        ]
        logger.info('LongMemEval ({}) : {} scenario(s) selected'.format(self.variant, len(scenarios)))
        return scenarios

    ##############################
    #         Conversion         #
    ##############################

    def convert(self, entry):
        """ One dataset entry -> a raw scenario `dict` (see the module docstring) """
        question_id     = str(entry['question_id'])
        question_type   = str(entry['question_type'])
        abstention  = is_abstention(question_id)

        sessions, last_time = [], None
        for date, session_id, turns in self._sorted_sessions(entry):
            start = self._next_time(date, last_time, sessions[-1] if sessions else None)
            scripted = self._convert_turns(turns, where = '{}/{}'.format(question_id, session_id))
            if not scripted:
                logger.warning('LongMemEval {} : empty session {} skipped'.format(question_id, session_id))
                continue

            # the dataset session id is kept : it travels down to `Session.metadata`
            # (`source_session_id`), which is what allows a recall assertion at the session
            # level (the `has_answer` evidence sessions)
            sessions.append({'time' : start, 'id' : str(session_id), 'turns' : scripted})
            last_time = start

        question_time = self._next_time(
            parse_date(entry['question_date'], self.timezone), last_time, sessions[-1] if sessions else None
        )
        sessions.append({
            'time'  : question_time,
            'id'    : '{}/question'.format(question_id),
            'turns' : [{'user' : entry['question']}]
        })

        tags = [question_type] + (['abstention'] if abstention else [])
        return {
            'id'    : self.scenario_id(entry),
            'lang'  : self.lang,
            ** ({'timezone' : self.timezone} if self.timezone else {}),
            'tags'  : tags,
            'sessions'  : sessions,
            'evaluations'   : [{
                'id'    : 'official',
                'axis'  : 'longmemeval',
                'anchor'    : {'session' : len(sessions) - 1, 'turn' : 0},
                'question'  : entry['question'],
                'answer'    : entry['answer'],
                'question_type' : question_type,
                'abstention'    : abstention
            }]
        }

    def _sorted_sessions(self, entry):
        """ `(timestamp, session id, turns)` of the haystack, chronological (stable) """
        dates   = entry.get('haystack_dates', None) or []
        ids     = entry.get('haystack_session_ids', None) or []
        turns   = entry.get('haystack_sessions', None) or []
        if not (len(dates) == len(ids) == len(turns)):
            raise ValueError('LongMemEval {} : inconsistent haystack lengths'.format(entry.get('question_id')))

        items = [(parse_date(d, self.timezone), str(i), t) for d, i, t in zip(dates, ids, turns)]
        return sorted(items, key = lambda item: item[0])

    @staticmethod
    def _next_time(time, last_time, last_session):
        """ `time`, pushed after the previous session (its turns' virtual clock included)
            when the dates collide or overlap : the scenario clock stays strictly monotonic """
        if last_time is None: return time
        end = last_time + (len(last_session['turns']) - 1) * DEFAULT_TURN_GAP
        return max(time, end + SESSION_GAP)

    @staticmethod
    def _convert_turns(turns, *, where):
        """
            Pairs the session messages into scripted `(user, assistant)` turns. Consecutive
            same-role messages are merged (the scenario format is strictly alternating) ; an
            unanswered user message gets an empty scripted answer and, symmetrically, a leading
            assistant message (no user turn to attach it to : the sharegpt excerpts, ~8 % of
            the sessions of `longmemeval_s`, some of them assistant-only) an empty user
            message — the haystack stays the official one, and its `has_answer` evidence
            (`single-session-assistant` questions) is kept. `has_answer` marks the turn as
            `evidence`
        """
        scripted, current = [], None
        for message in turns:
            role    = message.get('role', None)
            content = message.get('content', None) or ''
            evidence    = bool(message.get('has_answer', False))

            if role == 'user':
                if current is not None and current['assistant'] is None:
                    current['user'] = current['user'] + '\n\n' + content
                    current['evidence'] = current['evidence'] or evidence
                    continue
                if current is not None: scripted.append(current)
                current = {'user' : content, 'assistant' : None, 'evidence' : evidence}
            elif role == 'assistant':
                if current is None:
                    current = {'user' : '', 'assistant' : None, 'evidence' : False}
                current['assistant'] = content if current['assistant'] is None else current['assistant'] + '\n\n' + content
                current['evidence'] = current['evidence'] or evidence
            else:
                logger.warning('LongMemEval {} : unknown role {!r} skipped'.format(where, role))

        if current is not None: scripted.append(current)

        result = []
        for turn in scripted:
            if turn['assistant'] is None:
                logger.warning('LongMemEval {} : unanswered user message, empty scripted answer'.format(where))
                turn['assistant'] = ''
            item = {'user' : turn['user'], 'assistant' : turn['assistant']}
            if turn['evidence']: item['evidence'] = True
            result.append(item)
        return result
