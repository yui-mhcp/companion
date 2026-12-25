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

import os
import time
import logging
import subprocess

from typing import Any, Dict, List
from dataclasses import dataclass, field, asdict

from utils import load_json, dump_json

from .scenario import canonical_json, normalize_selectors, match_selectors

logger = logging.getLogger(__name__)

# 1 : initial version
# 2 : `TurnRecord.scripted`, `ScenarioRecord.lang / prompt_lang`, `meta.lang` (v1 still loads)
# 3 : `SessionRecord.close_surface` (v1 / v2 still load, with an empty one)
# 4 : `TurnRecord.heard` (the older versions still load, without heard turn)
# 5 : `TurnRecord.speaker`, `SessionRecord.conversation / kind` (the older versions still load, without them)
# 6 : `TurnRecord.speaker_id`, `SessionRecord.description` (the older versions still load, without them)
# 7 : `SessionRecord.audience` (the older versions still load, without it)
# 8 : `SessionRecord.conv_name` (the older versions still load, without it)
# 9 : `TurnRecord.thread / action` (the older versions still load, without them)
# 10 : `TurnRecord.inner_id` (`thread` before, read from the older versions)
# 11 : `TurnRecord.images` (the older versions still load, without them)
ARTIFACT_VERSION    = 11

_META_FILE      = 'meta.json'
_SCENARIO_DIR   = 'scenarios'

DEFAULT_RESULTS_DIR = os.path.join('benchmarks', 'results', 'runs')

# the repetition `k > 0` of the run `base` is the run `{base}__r{k}` (the repetition 0 is `base`
# itself : a single run is the first repetition of its group)
REPEAT_SEPARATOR    = '__r'


@dataclass
class TurnRecord:
    """
        One played turn : the stimulus (`query` / `now`), the answer, the free-form
        mechanistic `surface` the target observed (latency, tokens, `prompt_hash`,
        `context_digest`, `memory`, ...) and the scenario's reference `labels` for the turn
        (copied from the scenario like the evaluations are, so a scorer only ever reads the
        artifact). Raw observations only — metrics live in the scorecards.

        A `scripted` turn was injected, not generated : `predicted` is the scenario's
        pre-written answer, and its `surface` (possibly empty) is the cost of the ingestion
        (`ingest_latency`, `memory`), never a generation surface — the generation scorers
        skip it (`scorers.iter_turns`)

        A `heard` turn is a message the agent heard without answering it (`Target.observe`) : it is
        `scripted` as well (not generated), without `predicted`, its `surface` the result of the
        recording (`heard`) and its cost

        `speaker` : the author of a turn of a room (its `speaker`, else the `user` of its session), `None` out of a room
        ; `speaker_id` : their stable id (the `speaker_id` of the turn, `None` : undeclared)

        `inner_id` : the id of the inner conversation the turn was played in (`None` : its conversation) ; `action` :
        what a turn that is not a message did (`ScenarioSession.actions` : `event`, `files`, `resume`, `None` : a
        message) ; `images` : the names of the images sent with its message (`None` : none)
    """
    index   : int
    query   : str
    predicted   : str
    now     : float
    surface : Dict[str, Any] = field(default_factory = dict)
    labels  : Dict[str, Any] = field(default_factory = dict)
    scripted    : bool  = False
    heard   : bool  = False
    speaker : str   = None
    speaker_id  : str   = None
    inner_id : str   = None
    action  : Dict[str, Any] = None
    images  : List[str] = None


@dataclass
class SessionRecord:
    """ One played session : its (virtual) start `time`, its `turns`, and the id it had in its
        source (`ScenarioSession.id` : a LongMemEval session id, a hand-authored label), `None`
        when it has none — the artifact stays self-describing, so a scorer can relate what was
        recalled to the source session it came from.

        `close_surface` is what the target observed when closing the session (`close_latency`,
        the memory state after the close — e.g. the final fold of the summaries), empty when it
        reports nothing. `conversation` / `kind` / `description` / `conv_name` / `audience` : the conversation of the agent
        the session belongs to, its kind, what it is, its readable name and who may read it (`ScenarioSession`, `None` :
        undeclared) """
    time    : float
    turns   : List[TurnRecord]
    id      : str   = None
    close_surface   : Dict[str, Any] = field(default_factory = dict)
    conversation    : str   = None
    kind    : str   = None
    description : str   = None
    conv_name   : str   = None
    audience    : List[Any] = None


@dataclass
class ScenarioRecord:
    """
        The played trace of one scenario. The scenario's `evaluations` are **copied** here
        (with resolved anchors) : scoring only ever reads artifacts, so a later edit of the
        YAML corpus can never silently corrupt the scoring of an old run — `scenario_hash`
        makes the drift *detectable* instead.

        `lang` is the scenario language, `prompt_lang` the language of the prompts it was
        actually played with (`run(lang = ...)` or, by default, `lang`), `timezone` the calendar
        it was played in (`Scenario.timezone`, `None` = the machine's).

        `git_sha` / `created_at` are per-record : an extended artifact keeps the provenance
        of each scenario individually.

        `probes` are the scenario's deterministic checks of the memory cards (`Scenario.probes`),
        copied like the evaluations (refreshed by `relabel`, like the labels)
    """
    scenario_id     : str
    scenario_hash   : str
    sessions    : List[SessionRecord]
    evaluations : List[dict]    = field(default_factory = list)
    tags    : List[str] = field(default_factory = list)
    lang    : str   = None
    prompt_lang : str   = None
    created_at  : float = field(default_factory = time.time)
    git_sha : str   = None
    timezone    : str   = None
    probes  : List[dict]    = field(default_factory = list)

    @classmethod
    def from_dict(cls, data):
        return cls(
            scenario_id     = data['scenario_id'],
            scenario_hash   = data['scenario_hash'],
            sessions    = [
                SessionRecord(
                    time = s['time'],
                    turns = [TurnRecord(** _turn_fields(t)) for t in s['turns']],
                    id = s.get('id', None),
                    close_surface = s.get('close_surface', None) or {},
                    conversation = s.get('conversation', None),
                    kind = s.get('kind', None),
                    description = s.get('description', None),
                    conv_name = s.get('conv_name', None),
                    audience = s.get('audience', None)
                )
                for s in data['sessions']
            ],
            evaluations = data.get('evaluations', None) or [],
            tags        = data.get('tags', None) or [],
            lang        = data.get('lang', None),
            prompt_lang = data.get('prompt_lang', None),
            created_at  = data.get('created_at', None),
            git_sha     = data.get('git_sha', None),
            timezone    = data.get('timezone', None),
            probes      = data.get('probes', None) or []
        )

    def to_dict(self):
        return asdict(self)


class RunArtifact:
    """
        Persisted result of `run(experiment, suite)` : the central contract between the two
        stages of the harness (generation / judge scoring).

        Stored as a **directory** — `meta.json` + one JSON file per scenario, each written
        atomically as soon as the scenario finishes — so that a crashed run resumes where it
        stopped, and a run **extends** (new scenarios added to the suite) without replaying
        what was already played : both are the same mechanism (see `runner.run`).
    """

    def __init__(self, directory, meta, scenarios = None):
        self.directory  = directory
        self.meta       = meta
        self._scenarios = dict(scenarios or {})
        # the selected scenarios a time-boxed `run` left unplayed (not persisted)
        self.pending    = []

    @property
    def scenario_dir(self):
        return os.path.join(self.directory, _SCENARIO_DIR)

    @property
    def run_id(self):
        return self.meta.get('run_id', None)

    def __len__(self):
        return len(self._scenarios)

    def __contains__(self, scenario_id):
        return scenario_id in self._scenarios

    def __iter__(self):
        """ Iterates the `ScenarioRecord`s in deterministic (id) order """
        for scenario_id in sorted(self._scenarios):
            yield self._scenarios[scenario_id]

    def get(self, scenario_id):
        return self._scenarios.get(scenario_id, None)

    def select(self, scenarios = None):
        """ Read-only view restricted to the records matching the `scenarios` selectors (same
            syntax as `run`, e.g. `'en.qa'`) — what `score(scenarios = ...)` scores """
        selectors = normalize_selectors(scenarios)
        if selectors is None: return self
        return RunArtifact(self.directory, self.meta, {
            scenario_id : record for scenario_id, record in self._scenarios.items()
            if match_selectors(scenario_id, selectors)
        })

    def relabel(self, root = None):
        """
            Read-only view whose turn `labels` are those of the **current** scenario files
            (`root`, default : the scenarios directory) — the labels are the specification the
            run is scored against, a label fixed after the run must count. A record keeps its
            recorded labels when its scenario is gone or its user turns changed (the transcript
            is then another stimulus), with a warning (see `current_labels`). Nothing is
            persisted : the run itself stays as it was played. The `probes` of the record are
            refreshed the same way
        """
        scenarios = {}
        for scenario_id, record in self._scenarios.items():
            scenario = current_scenario(record, root)
            if scenario is not None:
                record = ScenarioRecord.from_dict(record.to_dict())
                for session, session_labels in zip(record.sessions, _labels_of(scenario)):
                    for turn, turn_labels in zip(session.turns, session_labels):
                        turn.labels = dict(turn_labels)
                record.probes = [dict(probe) for probe in scenario.probes]
            scenarios[scenario_id] = record
        return RunArtifact(self.directory, self.meta, scenarios)

    def add(self, record):
        """ Registers `record` and persists it **atomically** (temp file + rename), so a
            crash mid-write never leaves a corrupt scenario file behind """
        os.makedirs(self.scenario_dir, exist_ok = True)
        dump_json(
            os.path.join(self.scenario_dir, record.scenario_id + '.json'), record.to_dict(), indent = 4, atomic = True
        )
        self._scenarios[record.scenario_id] = record
        return record

    def update_meta(self, ** changes):
        """ Updates (and re-persists) `meta.json` — used when an extension changes the suite """
        self.meta.update(changes)
        self.meta['updated_at'] = time.time()
        dump_json(os.path.join(self.directory, _META_FILE), self.meta, indent = 4, atomic = True)

    @property
    def repeat(self):
        """ `{'group', 'index'}` : the repetition this run is (`None` : a run outside of a group) """
        return self.meta.get('repeat', None)

    @classmethod
    def create(cls, directory, *, experiment, suite = None, target = None, lang = None, run_id = None, repeat = None):
        meta = {
            'artifact_version'  : ARTIFACT_VERSION,
            'run_id'    : run_id if run_id is not None else os.path.basename(os.path.normpath(directory)),
            'created_at'    : time.time(),
            'git_sha'   : get_git_sha(),
            'experiment'    : experiment,
            'suite'     : suite,
            'target'    : target,
            'lang'      : lang
        }
        if repeat is not None: meta['repeat'] = repeat
        os.makedirs(directory, exist_ok = True)
        dump_json(os.path.join(directory, _META_FILE), meta, indent = 4, atomic = True)
        return cls(directory, meta)

    @classmethod
    def load(cls, directory):
        meta_file = os.path.join(directory, _META_FILE)
        if not os.path.exists(meta_file):
            raise ValueError('{} is not a run artifact (no {})'.format(directory, _META_FILE))

        artifact = cls(directory, load_json(meta_file))

        if os.path.isdir(artifact.scenario_dir):
            for f in sorted(os.listdir(artifact.scenario_dir)):
                if not f.endswith('.json'): continue
                record = ScenarioRecord.from_dict(load_json(os.path.join(artifact.scenario_dir, f)))
                artifact._scenarios[record.scenario_id] = record

        return artifact

    @classmethod
    def load_or_create(cls, directory, *, experiment, suite = None, target = None, lang = None, run_id = None, repeat = None):
        """
            Loads the artifact at `directory` if it exists (resume / extension), otherwise
            creates it. Resuming **requires the exact same experiment config, target and forced
            prompt `lang`** : a same artifact must never mix configurations, that is what makes
            its deltas attributable. The target is checked on its own because it may differ from
            what the config declares (an already-built model passed to `runner.run`) — its `meta`
            records the actual model name. `repeat` (the repetition the run is) is recorded when
            missing : a single run becomes the first repetition of its group
        """
        if not os.path.exists(os.path.join(directory, _META_FILE)):
            return cls.create(
                directory, experiment = experiment, suite = suite, target = target, lang = lang,
                run_id = run_id, repeat = repeat
            )

        artifact = cls.load(directory)
        for key, value in (('experiment', experiment), ('target', target), ('lang', lang)):
            if canonical_json(artifact.meta.get(key)) != canonical_json(value):
                raise ValueError(
                    'The artifact {} was produced by another {} ({} vs {}) : resuming would mix '
                    'configurations. Use a different `run_id` / directory.'.format(
                        directory, key, artifact.meta.get(key), value
                    )
                )

        if suite is not None and canonical_json(artifact.meta.get('suite')) != canonical_json(suite):
            artifact.update_meta(suite = suite)
        if repeat is not None and artifact.repeat != repeat:
            artifact.update_meta(repeat = repeat)

        return artifact


def repeat_id(base, index):
    """ The run id (or directory) of the repetition `index` of `base` : `base` itself for the
        first one, `{base}__r{index}` for the next ones """
    if not index: return base
    return '{}{}{}'.format(str(base).rstrip('/' + os.sep), REPEAT_SEPARATOR, index)


class RunGroup:
    """
        The **repetitions** of one run : the same experiment played N times on the same suite
        (`runner.run_repeats`), each repetition a regular `RunArtifact` (`{base}`, `{base}__r1`,
        ...). What varies between them is the system itself (e.g. the batching of a runtime : the
        greedy decoding is not bit-exact under concurrent requests) : `scorecard.aggregate_scorecards`
        turns their scorecards into a mean / spread per metric and a success rate per probe.
    """

    def __init__(self, artifacts, run_id = None):
        self.artifacts  = list(artifacts)
        if not self.artifacts: raise ValueError('A `RunGroup` requires at least one run')
        self._run_id    = run_id

    @property
    def run_id(self):
        """ The id of the group : the id of its first repetition """
        if self._run_id is not None: return self._run_id
        repeat = self.artifacts[0].repeat
        return repeat['group'] if repeat else self.artifacts[0].run_id

    @property
    def run_ids(self):
        return [artifact.run_id for artifact in self.artifacts]

    @property
    def meta(self):
        """ The meta of the first repetition (experiment, target, suite : shared by the group) """
        return self.artifacts[0].meta

    def __len__(self):
        return len(self.artifacts)

    def __iter__(self):
        return iter(self.artifacts)

    def __getitem__(self, index):
        return self.artifacts[index]

    def __repr__(self):
        return '<RunGroup {} repeats={}>'.format(self.run_id, len(self))

    def select(self, scenarios = None):
        return RunGroup([artifact.select(scenarios) for artifact in self.artifacts], run_id = self.run_id)

    @classmethod
    def load(cls, base, *, results_dir = DEFAULT_RESULTS_DIR, repeats = None):
        """
            Loads the repetitions of `base` (a run id in `results_dir`, or a directory) : `base`,
            then `{base}__r1`, `{base}__r2`, ... while they exist — or exactly `repeats` of them
            (a missing one raises)
        """
        directory = base if os.path.isdir(base) or os.sep in str(base) else os.path.join(results_dir, base)
        artifacts, index = [], 0
        while repeats is None or index < repeats:
            path = repeat_id(directory, index)
            if not os.path.exists(os.path.join(path, _META_FILE)):
                if repeats is not None or index == 0:
                    raise ValueError('The repetition {} of {} does not exist ({})'.format(index, base, path))
                break
            artifacts.append(RunArtifact.load(path))
            index += 1
        return cls(artifacts)


def current_labels(record, root = None):
    """
        The gold labels of `record` (a `ScenarioRecord`) in the current scenario files
        (`[session][turn] -> dict`), or `None` when the scenario is gone or its user turns changed
        — the recorded labels must then be kept
    """
    scenario = current_scenario(record, root)
    return _labels_of(scenario) if scenario is not None else None

def current_scenario(record, root = None):
    """ The current `Scenario` of `record` (its file in `root`), `None` when it is gone or its user
        turns changed (see `current_labels`) """
    from .sources import load_scenarios, DEFAULT_SCENARIOS_DIR

    try:
        scenarios = load_scenarios(record.scenario_id, root = root or DEFAULT_SCENARIOS_DIR)
    except Exception:
        scenarios = []
    scenario = next((s for s in scenarios if s.id == record.scenario_id), None)

    if scenario is None or [list(s.turns) for s in scenario.sessions] != [
            [t.query for t in session.turns] for session in record.sessions]:
        logger.warning('Scenario {} : user turns changed (or scenario not found), its recorded labels are kept'.format(
            record.scenario_id
        ))
        return None
    return scenario

def _labels_of(scenario):
    return [
        [dict(session.labels[i]) if i < len(session.labels) else {} for i in range(len(session.turns))]
        for session in scenario.sessions
    ]


def get_git_sha():
    """ Best-effort commit sha for provenance (`None` outside a git repository) """
    try:
        out = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], capture_output = True, text = True, timeout = 5
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None

def _turn_fields(record):
    """ The fields of a `TurnRecord` from its json : `thread` (an artifact before the version 10) read as `inner_id` """
    if 'thread' not in record: return record
    record = dict(record)
    record.setdefault('inner_id', record.pop('thread'))
    return record
