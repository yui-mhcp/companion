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

from loggers import timer
from utils import load_data, resolve_near

from .scenario import Scenario, suite_hash, normalize_selectors, is_lang
from .sources import load_scenarios, DEFAULT_SCENARIOS_DIR
from .targets import build_target
from .artifact import (
    RunArtifact, RunGroup, ScenarioRecord, SessionRecord, TurnRecord, DEFAULT_RESULTS_DIR, get_git_sha, repeat_id
)

logger = logging.getLogger(__name__)


def load_experiment(filename):
    """ The experiment config `filename`, its `templates` found next to it, else from the working directory """
    experiment = load_data(filename)
    if experiment.get('templates', None):
        experiment['templates'] = resolve_near(experiment['templates'], filename)
    return experiment


@timer
def run(experiment,
        scenarios   = None,
        *,

        lang    = None,
        root    = DEFAULT_SCENARIOS_DIR,
        source_options  = None,

        model   = None,
        target  = None,
        run_id  = None,
        directory   = None,
        results_dir = DEFAULT_RESULTS_DIR,
        on_mismatch = 'replay',
        warmup  = True,
        repeat  = None,
        max_duration    = None
       ):
    """
        Plays the selected scenarios against the system described by `experiment` and persists
        the result as a `RunArtifact` — the generation stage of the harness (the judge scoring
        stage, `scoring.score`, runs later on the artifact, so the candidate and the judge never
        have to be loaded together).

        Arguments :
            - experiment    : experiment config (`dict` or YAML filename) — `name`, `target`
              type and the per-role models (`roles.conversation.{model, gen_params}`)
            - scenarios : what to play (see `sources.load_scenarios`) — `None` (default : every
              hand-authored scenario), a selector (`'en'`, `'en.qa'`, `'longmemeval'`) or a
              `list` of them (union) ; `Scenario`s / raw `dict`s are also accepted

            - lang  : forces the language of the prompts (`'fr'`, `'en'`) for every scenario.
              `None` (default) : each scenario is played in its own language. E.g.
              `run(..., scenarios = 'en', lang = 'fr')` measures how the french prompts cope
              with english-speaking users
            - root  : the hand-authored scenario tree
            - source_options    : `{source_name : kwargs}` for the registered external sources

            - model     : an already-built model overriding `roles.conversation.model` (the
              `gen_params` / `components` still come from `experiment`, see `build_target`)
            - target    : an already-built `Target` (overrides the one derived from `experiment`)
            - run_id / directory / results_dir  : the artifact lives in
              `directory or {results_dir}/{run_id}`. Pointing to an **existing** artifact
              resumes / extends it : scenarios already played (same content hash) are skipped,
              new ones are played and appended — crash recovery and suite extension are the
              same mechanism. Resuming requires the exact same experiment config, target
              (actual model included) **and** `lang`.
            - on_mismatch   : what to do when an already-played scenario changed on disk
              (content hash differs) : `'replay'` (default, overwrites the stale record),
              `'keep'` (skip anyway) or `'error'`
            - warmup    : whether to call `target.warmup()` before the first scenario actually
              played (never paid when every scenario is already in the artifact), so that the
              engine warm-up does not skew the `latency` of the first turn
            - repeat    : the index of the repetition this run is (see `run_repeats`) : the run
              `k > 0` lives in `{run_id}__r{k}` (`{directory}__r{k}`), and its meta records
              `repeat = {group, index}`. `None` (default) : a plain run
            - max_duration  : time budget (seconds) : no scenario is started once the budget is
              spent, nor when the mean duration of the scenarios played so far would exceed it.
              The run stops cleanly between two scenarios (resume it with the same `run_id`)
        Return :
            - artifact  : the (created or extended) `RunArtifact` ; `artifact.pending` lists the
              ids of the selected scenarios left unplayed by the time budget (`[]` : complete)
    """
    if model is not None and target is not None:
        raise ValueError('`model` and `target` cannot be provided together')
    if isinstance(experiment, str): experiment = load_experiment(experiment)

    selected = _load(scenarios, root = root, source_options = source_options)
    if target is None: target = build_target(experiment, model = model)

    return _run(
        experiment, selected, _describe_selection(scenarios), target,
        lang = lang, run_id = run_id, directory = directory, results_dir = results_dir,
        on_mismatch = on_mismatch, warmup = warmup, repeat = repeat, max_duration = max_duration
    )


@timer
def run_repeats(experiment,
                scenarios   = None,
                *,

                repeats = 1,
                run_id  = None,
                directory   = None,
                max_duration    = None,

                root    = DEFAULT_SCENARIOS_DIR,
                source_options  = None,
                model   = None,
                target  = None,
                ** kwargs
               ):
    """
        Plays the same run `repeats` times — the repetition `k` in `{run_id}__r{k}` (the first
        one in `run_id` itself : an existing single run is the first repetition of its group) —
        and returns their `RunGroup`. The repetitions are played one after the other (the whole
        suite each time) : a stopped group still holds complete repetitions. Each repetition
        resumes like `run` (re-running the same call completes / extends the group).

        The scenarios are resolved and the target built **once** (a large external source is
        loaded once). `max_duration` is the budget of the whole group : the group stops at the
        first repetition left incomplete (`artifact.pending`). The other kwargs are those of
        `run` (`lang`, `results_dir`, `on_mismatch`, `warmup`)
    """
    if repeats < 1: raise ValueError('`repeats` must be >= 1, got {}'.format(repeats))
    if run_id is None and directory is None:
        raise ValueError('`run_repeats` requires a `run_id` or a `directory` (the group id)')
    if model is not None and target is not None:
        raise ValueError('`model` and `target` cannot be provided together')
    if isinstance(experiment, str): experiment = load_experiment(experiment)

    selected = _load(scenarios, root = root, source_options = source_options)
    if target is None: target = build_target(experiment, model = model)

    t0, artifacts = time.time(), []
    for index in range(repeats):
        budget = None if max_duration is None else max(0., max_duration - (time.time() - t0))
        artifact = _run(
            experiment, selected, _describe_selection(scenarios), target, run_id = run_id,
            directory = directory, repeat = index, max_duration = budget, ** kwargs
        )
        artifacts.append(artifact)
        if artifact.pending:
            logger.warning('Repetition {} of {} left incomplete : the group stops ({} / {} repetitions)'.format(
                index, run_id or directory, len(artifacts), repeats
            ))
            break

    return RunGroup(artifacts)


def _load(scenarios, *, root, source_options):
    selected = load_scenarios(scenarios, root = root, source_options = source_options)
    if not selected:
        raise ValueError('No scenario selected ({!r} in {})'.format(scenarios, root))
    return selected


def _run(experiment,
         selected,
         description,
         target,
         *,

         lang   = None,
         run_id = None,
         directory  = None,
         results_dir    = DEFAULT_RESULTS_DIR,
         on_mismatch    = 'replay',
         warmup = True,
         repeat = None,
         max_duration   = None
        ):
    """ The body of `run` on resolved scenarios and target (see `run`) """
    if on_mismatch not in ('replay', 'keep', 'error'):
        raise ValueError('Unsupported `on_mismatch` : {}'.format(on_mismatch))
    if lang is not None and not is_lang(lang):
        raise ValueError('Invalid `lang` {!r} (expected a code like `fr`)'.format(lang))

    if repeat and run_id is None and directory is None:
        raise ValueError('A repetition requires a `run_id` or a `directory` (the group id)')

    if directory is None:
        if run_id is None:
            run_id = '{}_{}'.format(
                experiment.get('name', 'run'), time.strftime('%Y%m%d-%H%M%S')
            )
        directory = os.path.join(results_dir, run_id)

    group = run_id if run_id is not None else os.path.basename(os.path.normpath(directory))
    if repeat:
        directory = repeat_id(directory, repeat)
        run_id = repeat_id(run_id, repeat) if run_id is not None else None

    artifact = RunArtifact.load_or_create(
        directory,
        experiment  = experiment,
        suite   = {
            'scenarios' : description,
            'size'  : len(selected),
            'hash'  : suite_hash(selected)
        },
        target  = target.meta,
        lang    = lang,
        run_id  = run_id,
        repeat  = {'group' : group, 'index' : repeat} if repeat is not None else None
    )

    todo = []
    for scenario in selected:
        existing = artifact.get(scenario.id)
        if existing is not None:
            if existing.scenario_hash == scenario.hash:
                logger.info('Scenario {} already played, skipping'.format(scenario.id))
                continue
            elif on_mismatch == 'error':
                raise ValueError(
                    'Scenario {} changed since it was played (content hash mismatch)'.format(
                        scenario.id
                    )
                )
            elif on_mismatch == 'keep':
                logger.warning(
                    'Scenario {} changed since it was played : keeping the stale record'.format(
                        scenario.id
                    )
                )
                continue
            logger.warning('Scenario {} changed since it was played : replaying it'.format(
                scenario.id
            ))
        todo.append(scenario)

    t0, durations = time.time(), []
    artifact.pending = []
    try:
        for i, scenario in enumerate(todo):
            if max_duration is not None:
                elapsed = time.time() - t0
                mean    = sum(durations) / len(durations) if durations else 0.
                if elapsed >= max_duration or (durations and elapsed + mean > max_duration):
                    artifact.pending = [s.id for s in todo[i:]]
                    logger.warning(
                        'Time budget of {:.0f}s reached after {:.0f}s : {} scenario(s) left unplayed '
                        '(resume with the same run id {})'.format(
                            max_duration, elapsed, len(artifact.pending), artifact.run_id
                        )
                    )
                    break

            if warmup:
                target.warmup()
                warmup = False

            t_scenario = time.time()
            artifact.add(play_scenario(target, scenario, lang = lang))
            durations.append(time.time() - t_scenario)

            left = len(todo) - i - 1
            logger.info('[{}] {} / {} : {} played in {:.1f}s (elapsed {:.0f}s, ETA {:.0f}s)'.format(
                artifact.run_id, i + 1, len(todo), scenario.id, durations[-1], time.time() - t0,
                left * sum(durations) / len(durations)
            ))
    finally:
        target.close()

    return artifact


@timer
def play_scenario(target, scenario, *, lang = None):
    """
        Plays one scenario (every session, every turn — driving the virtual clock) and returns
        its `ScenarioRecord`. The prompts are in `lang`, or in the scenario language by default ;
        scripted turns are injected (`target.ingest`), heard ones recorded without answer
        (`target.observe`), the others generated (`target.send`) — a turn of a room with its author
        (`speaker`). A turn of an inner conversation (`inner`) is played in the inner conversation its conversation is
        suspended on, the actions of an inner conversation through the target (`inner_event`, `write_files`, `resume`) :
        such a scenario is played on a persisted agent (`open_scenario(persist = True)`).
        The scenario is the unit of history (`open_scenario` / `close_scenario`), the sessions
        its hard cuts.

        With a target whose `final_close` is `False`, the last session is dropped (`target.drop_session`) rather than
        closed when nothing reads what its close writes : a session with a generated turn, in a scenario without `probes`
    """
    prompt_lang = lang or scenario.lang
    logger.info('Playing scenario {} (prompts : {})'.format(scenario.id, prompt_lang or 'default'))

    sessions = []
    # the initial state and the time zone are only given when declared : a target without stores
    # (or without calendar) needs not know the arguments
    conversations = list(dict.fromkeys(sess.conversation for sess in scenario.sessions if sess.conversation))
    uses_inner  = any(any(sess.inner_turns) for sess in scenario.sessions)
    target.open_scenario(scenario.id, ** {
        ** ({'state' : scenario.state} if scenario.state else {}),
        ** ({'timezone' : scenario.timezone} if scenario.timezone else {}),
        ** ({'conversations' : conversations} if conversations else {}),
        ** ({'persist' : True} if uses_inner else {})
    })
    try:
        for index, sess in enumerate(scenario.sessions):
            target.open_session(sess.time, lang = prompt_lang, session_id = sess.id, ** {
                key : value for key, value in (
                    ('conversation', sess.conversation), ('user', sess.user), ('kind', sess.kind), ('description', sess.description),
                    ('conv_name', sess.conv_name), ('audience', sess.audience), ('roles', sess.roles)
                ) if value
            })

            turns = []
            try:
                for i, (text, now) in enumerate(zip(sess.turns, sess.turn_times)):
                    labels  = sess.labels[i] if i < len(sess.labels) else {}
                    # the author of a turn of a room : only given when declared (a target without rooms needs not know it)
                    speaker = {'user' : sess.speaker(i)} if sess.speaker(i) else {}
                    if sess.speaker_id(i): speaker['user_id'] = sess.speaker_id(i)
                    # the author recorded (a room, an inner conversation) : the speaker of the turn, else the user of
                    # its session
                    authored    = sess.kind == 'group' or sess.in_inner(i)
                    author  = (sess.speaker(i) or sess.user) if authored else None
                    author_id   = sess.speaker_id(i) if authored else None
                    action  = sess.action(i)
                    if action is not None:
                        output = _play_action(target, action, now) or {}
                        resumed = action['kind'] == 'resume'
                        turns.append(TurnRecord(
                            index = i, query = text, predicted = output.get('predicted', None), now = now,
                            surface = output.get('surface', None) or {}, labels = labels, scripted = not resumed,
                            heard = not resumed, inner_id = output.get('inner_id', None),
                            action = {k : v for k, v in action.items() if k != 'path'}
                        ))
                        continue
                    if sess.in_inner(i): speaker['in_inner'] = True
                    if sess.is_heard(i):
                        output = target.observe(text, now = now, ** speaker) or {}
                        turns.append(TurnRecord(
                            index = i, query = text, predicted = None, now = now,
                            surface = output.get('surface', None) or {},
                            labels = labels, scripted = True, heard = True, speaker = author, speaker_id = author_id,
                            inner_id = output.get('inner_id', None)
                        ))
                        continue
                    if sess.is_scripted(i):
                        # the ingestion may report its cost (`surface`), or nothing at all
                        output = target.ingest(text, sess.scripted[i], now = now, ** speaker) or {}
                        turns.append(TurnRecord(
                            index = i, query = text, predicted = sess.scripted[i], now = now,
                            surface = output.get('surface', None) or {},
                            labels = labels, scripted = True, speaker = author, speaker_id = author_id
                        ))
                        continue

                    # the images of the turn : only given when declared (a target without images needs not know it)
                    images = sess.images_of(i)
                    if images: speaker['images'] = list(images)
                    output = target.send(text, now = now, ** speaker)
                    turns.append(TurnRecord(
                        index   = i,
                        query   = text,
                        predicted   = output.get('predicted', None),
                        now     = now,
                        surface = output.get('surface', None) or {},
                        labels  = labels,
                        speaker = author,
                        speaker_id  = author_id,
                        inner_id    = output.get('inner_id', None),
                        images  = [os.path.basename(path) for path in images] if images else None
                    ))
            finally:
                # the close may report its cost and the memory state after it (final fold)
                drop = (
                    not target.final_close and index == len(scenario.sessions) - 1 and not scenario.probes
                    and any(not turn.scripted for turn in turns)
                )
                closed = (target.drop_session() if drop else target.close_session()) or {}

            sessions.append(SessionRecord(
                time = sess.time, turns = turns, id = sess.id,
                close_surface = closed.get('surface', None) or {},
                conversation = sess.conversation, kind = sess.kind, description = sess.description, conv_name = sess.conv_name,
                audience = list(sess.audience) if sess.audience is not None else None
            ))
    finally:
        target.close_scenario()

    return ScenarioRecord(
        scenario_id     = scenario.id,
        scenario_hash   = scenario.hash,
        tags        = scenario.tags,
        lang        = scenario.lang,
        prompt_lang = prompt_lang,
        sessions    = sessions,
        evaluations = [ev.to_dict() for ev in scenario.evaluations],
        git_sha     = get_git_sha(),
        timezone    = scenario.timezone,
        probes      = [dict(probe) for probe in scenario.probes]
    )


def _play_action(target, action, now):
    """ Plays an action of an inner conversation (see `ScenarioSession.actions`) through the target """
    if action['kind'] == 'event':
        return target.inner_event(action['event'], now = now, by = action.get('by', None),
                                   by_name = action.get('by_name', None), reason = action.get('reason', None))
    if action['kind'] == 'files':
        return target.write_files(action['path'], action['as'], now = now)
    return target.resume(now = now)

def _describe_selection(scenarios):
    """ JSON-able description of the selection for the artifact meta : the selectors (`None` =
        everything), or `'custom'` for programmatically built scenarios """
    if isinstance(scenarios, (Scenario, dict)) or (
        isinstance(scenarios, (list, tuple)) and not all(isinstance(s, str) for s in scenarios)
    ):
        return 'custom'
    selectors = normalize_selectors(scenarios)
    return None if selectors is None else list(selectors)
