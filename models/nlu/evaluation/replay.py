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
    `replay_memory` : replays the **recorded transcripts** of a run through the memory layer only.

    Every turn of the source `RunArtifact` is ingested as a scripted turn (`LLMTarget.ingest`,
    i.e. `BaseLLM.infer(scripted_answer = ...)`) : the recorded user text, the recorded answer,
    at the recorded time. The memories' classifiers — and everything downstream of them, working
    memory and segments — then run exactly as they did live : same session resolution, same
    events, same classifier input (the session history and the agent's answer), but **no answer is
    generated**. Only the classifier calls reach the runtime (a few hundred single-token calls
    instead of a full run), which makes it the iteration loop of the write path (prompt, joint
    `session_memory` vs split `working_memory` + `segments`, model) : the mechanistic metrics of a
    candidate are measured in seconds, on the exact transcripts it will be judged on.

    The result is a new `RunArtifact` mirroring the source one (same scenarios, hashes, labels,
    evaluations, queries and answers) whose turn `surface` holds the replayed memory observation
    (`memory`, and `gate_wait` : the ingestion time, which is essentially the classifiers) : the
    mechanistic scorers (`write_gate`, `segmentation`, `working_memory_recall`) score it like a
    live run. The scripted turns of the source stay flagged `scripted`.

    Limit : the transcripts are those of the source run. A classifier change that would have
    changed the **answers** (a different pin is a different prompt) is not reflected — the
    classifiers are measured on fixed inputs, which is exactly what their P / R / F1 needs ; the
    effect on the answers is the job of a live run.

    Replaying the source's own memory configuration reproduces its decisions (a sanity check of
    the tool), up to the runtime's numerical determinism.

    `relabel` (default) scores the replay against the **current** gold labels of the corpus : the
    labels are the specification of the classifiers, and a label fixed after the source run must count.
    They are taken from the scenario files only when the scenario still has the very same user
    turns (the transcript is then the same stimulus) ; otherwise the source labels are kept, with
    a warning.
"""

import os
import time
import logging

from loggers import timer

from .artifact import RunArtifact, ScenarioRecord, SessionRecord, TurnRecord, current_labels
from .targets import LLMTarget
from .runner import DEFAULT_RESULTS_DIR
from .sources import DEFAULT_SCENARIOS_DIR

logger = logging.getLogger(__name__)


@timer
def replay_memory(source,
                  model,
                  *,

                  memory,
                  scenarios = None,
                  relabel   = True,
                  root  = DEFAULT_SCENARIOS_DIR,

                  run_id    = None,
                  directory = None,
                  results_dir   = DEFAULT_RESULTS_DIR
                 ):
    """
        Replays `source` (a `RunArtifact`, or its directory) through the memory layer `memory`.

        Arguments :
            - source    : the run whose transcripts are replayed
            - model     : the loaded `BaseLLM` running the classifiers (the conversation model,
              unless a `classifier` configuration names its own)
            - memory    : the memory configuration (as in `components.memory` of an experiment
              config), e.g. `working_memory` + `segments` instead of `session_memory`
            - scenarios : restricts the replay to these selectors (e.g. `['en.qa', 'en.chat']`)
            - relabel   : whether to score against the current gold labels of the scenario files
              (`root`), see the module docstring
            - run_id / directory / results_dir  : where the replayed artifact lives (same
              convention as `runner.run`). An existing one is resumed (same source, same memory
              configuration) : already replayed scenarios are skipped
        Return :
            - artifact  : the replayed `RunArtifact`
    """
    if isinstance(source, str): source = RunArtifact.load(source)
    if not memory:
        raise ValueError('`memory` is required : replaying without a memory layer observes nothing')
    if scenarios is not None: source = source.select(scenarios)

    target_meta = source.meta.get('target', None) or {}
    target = LLMTarget(model, memory = memory, ** (target_meta.get('gen_params', None) or {}))

    if directory is None:
        if run_id is None:
            run_id = '{}_replay_{}'.format(source.run_id, time.strftime('%Y%m%d-%H%M%S'))
        directory = os.path.join(results_dir, run_id)

    artifact = RunArtifact.load_or_create(
        directory,
        experiment  = {
            'name'      : 'replay',
            'source_run'    : source.run_id,
            'components'    : {'memory' : memory}
        },
        suite   = source.meta.get('suite', None),
        target  = {** target.meta, 'replay_of' : source.run_id},
        lang    = source.meta.get('lang', None),
        run_id  = run_id
    )

    try:
        for record in source:
            existing = artifact.get(record.scenario_id)
            if existing is not None and existing.scenario_hash == record.scenario_hash:
                logger.info('Scenario {} already replayed, skipping'.format(record.scenario_id))
                continue

            labels = current_labels(record, root) if relabel else None
            artifact.add(replay_scenario(target, record, labels = labels))
    finally:
        target.close()

    return artifact


def replay_scenario(target, record, *, labels = None):
    """
        Replays one `ScenarioRecord` (every session, every turn) and returns its mirror record.
        `labels` (`[session][turn] -> dict`) replaces the recorded labels when given
    """
    logger.info('Replaying scenario {}'.format(record.scenario_id))

    sessions = []
    conversations = list(dict.fromkeys(session.conversation for session in record.sessions if session.conversation))
    target.open_scenario(record.scenario_id, ** {
        ** ({'timezone' : record.timezone} if record.timezone else {}),
        ** ({'conversations' : conversations} if conversations else {})
    })
    try:
        for session in record.sessions:
            target.open_session(session.time, lang = record.prompt_lang, session_id = session.id, ** {
                key : value for key, value in (
                    ('conversation', session.conversation), ('kind', session.kind), ('description', session.description),
                    ('conv_name', getattr(session, 'conv_name', None)), ('audience', session.audience)
                ) if value
            })

            turns = []
            try:
                for t, turn in enumerate(session.turns):
                    # a heard turn is heard again ; an aborted turn has no answer : it is replayed with an empty one
                    speaker = {'user' : turn.speaker} if turn.speaker else {}
                    if getattr(turn, 'speaker_id', None): speaker['user_id'] = turn.speaker_id
                    if turn.heard:  output = target.observe(turn.query, now = turn.now, ** speaker) or {}
                    else:           output = target.ingest(turn.query, turn.predicted or '', now = turn.now, ** speaker) or {}
                    surface = dict(output.get('surface', None) or {})
                    if 'ingest_latency' in surface:
                        surface['gate_wait'] = surface.pop('ingest_latency')

                    turns.append(TurnRecord(
                        index   = turn.index,
                        query   = turn.query,
                        predicted   = turn.predicted,
                        now     = turn.now,
                        surface = surface,
                        labels  = dict(turn.labels if labels is None else labels[len(sessions)][t]),
                        scripted    = turn.scripted,
                        heard   = turn.heard,
                        speaker = turn.speaker,
                        speaker_id  = getattr(turn, 'speaker_id', None)
                    ))
            finally:
                closed = target.close_session() or {}

            sessions.append(SessionRecord(
                time = session.time, turns = turns, id = session.id,
                close_surface = closed.get('surface', None) or {},
                conversation = session.conversation, kind = session.kind, description = session.description,
                conv_name = getattr(session, 'conv_name', None), audience = session.audience
            ))
    finally:
        target.close_scenario()

    return ScenarioRecord(
        scenario_id     = record.scenario_id,
        scenario_hash   = record.scenario_hash,
        tags        = list(record.tags),
        lang        = record.lang,
        prompt_lang = record.prompt_lang,
        sessions    = sessions,
        evaluations = list(record.evaluations),
        git_sha     = record.git_sha
    )
