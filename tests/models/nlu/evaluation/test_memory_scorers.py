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

""" The mechanistic scorers of the summary and episodic memories, on hand-built artifacts : ``summary_coverage`` (the history of
a session reaches the prompt without gap, within the bounds of the ``summaries`` memory, and a
closed session is entirely covered) and ``episodic_recall`` (the evidence of a probe among the
candidates / injected / in the prompt, the abstention probes, the offline ``simulate_selection``). """

import pytest

from models.nlu.evaluation import RunArtifact, ScenarioRecord, SessionRecord, TurnRecord, get_scorer
from models.nlu.evaluation.scorers.episodic_recall import simulate_selection


def make_artifact(tmp_path, records, memory = None):
    artifact = RunArtifact.create(
        str(tmp_path / 'handmade'), experiment = {'name' : 'x'},
        target = {'type' : 'llm', 'components' : {'memory' : memory}}
    )
    for record in records: artifact.add(record)
    return artifact

def turn(index, message, *, scripted = False, digest = None, labels = None, ** memory):
    surface = {'memory' : {'message' : message, ** memory}}
    if digest is not None: surface['context_digest'] = digest
    for key in ('gate_wait', ):
        if key in memory: surface[key] = surface['memory'].pop(key)
    return TurnRecord(
        index = index, query = 'q', predicted = 'a', now = float(index), surface = surface,
        labels = labels or {}, scripted = scripted
    )

def record(scenario_id, sessions, evaluations = (), tags = ()):
    return ScenarioRecord(
        scenario_id = scenario_id, scenario_hash = scenario_id, lang = 'fr', prompt_lang = 'fr',
        sessions = sessions, evaluations = list(evaluations), tags = list(tags)
    )

def evaluation(eval_id, session, index, ** params):
    return {'id' : eval_id, 'axis' : 'answer_correctness', 'anchor' : {'session' : session, 'turn' : index}, 'refs' : {}, 'params' : params}


# --- summary_coverage --------------------------------------------------------------


SUMMARY = {'summaries' : {'max_messages' : 2, 'slack' : 1, 'max_summaries' : 1}}

def test_summary_coverage_scorer(tmp_path):
    folded = {'summary:m0' : ['m0', 'a0', 'm1', 'a1']}
    session = SessionRecord(time = 0., turns = [
        turn(0, 'm0', scripted = True, summary_messages = {}),
        turn(1, 'm1', scripted = True, summary_messages = {}),
        turn(2, 'm2', scripted = True, summary_messages = {}),
        # the fold is applied at the end of this turn : it only counts from the next prompt on
        turn(3, 'm3', scripted = True, summary_messages = folded),
        # m0 / m1 summarized, m2 / m3 raw : no gap
        turn(4, 'm4', digest = {'messages' : ['m2', 'a2', 'm3', 'a3', 'm4'], 'summaries' : ['summary:m0']},
             summary_messages = folded, gate_wait = .1),
        # m2 missing (neither raw nor summarized), m4 duplicated (raw and... not covered : fine)
        turn(5, 'm5', digest = {'messages' : ['m3', 'a3', 'm4', 'a4', 'm5'], 'summaries' : ['summary:m0']},
             summary_messages = {** folded, 'summary:m2' : ['m2', 'a2']}, gate_wait = 2.)
    ], close_surface = {
        'close_latency' : 1.5,
        'memory' : {'summary_messages' : {** folded, 'summary:m2' : ['m2', 'a2', 'm3', 'a3', 'm4', 'a4', 'm5', 'a5']}}
    })
    # a session whose final fold failed, with a too large raw window and too many summaries
    incomplete = SessionRecord(time = 10., turns = [
        turn(0, 'n0', scripted = True, summary_messages = {}),
        turn(1, 'n1', scripted = True, summary_messages = {}),
        turn(2, 'n2', scripted = True, summary_messages = {}),
        turn(3, 'n3', scripted = True, summary_messages = {}),
        turn(4, 'n4', digest = {'messages' : ['n0', 'n1', 'n2', 'n3', 'n4'], 'summaries' : ['x', 'y']},
             summary_messages = {})
    ], close_surface = {'close_latency' : .5, 'memory' : {'summary_messages' : {}}})

    metrics = get_scorer('summary_coverage').score(make_artifact(tmp_path, [record('fr.a', [session, incomplete])], SUMMARY))
    # `x` / `y` are not summaries of the session : too many shown, none dropped
    assert metrics['n_dropped_summaries'] == 0

    assert metrics['n_turns'] == 3
    assert metrics['gaps'] == [{'scenario_id' : 'fr.a', 'session' : 0, 'turn' : 5, 'missing' : ['m2']}]
    assert metrics['n_gaps'] == 1 and metrics['gap_rate'] == 1 / 3
    assert metrics['n_duplicates'] == 0
    # 4 raw turns > max_messages + slack = 3, 2 summaries > max_summaries = 1
    assert metrics['n_overflows'] == 1 and metrics['max_raw_turns'] == 4
    assert metrics['n_summary_overflows'] == 1
    # folds : at the end of turns 3 and 5 ; the waits are split accordingly
    assert metrics['n_folds'] == 2
    assert metrics['gate_wait_fold']['total'] == 2. and metrics['gate_wait_no_fold']['total'] == .1
    assert metrics['n_closed'] == 2 and metrics['closed_covered'] == .5
    assert metrics['uncovered_sessions'] == [{'scenario_id' : 'fr.a', 'session' : 1, 'missing' : ['n0', 'n1', 'n2', 'n3', 'n4']}]
    assert metrics['close_latency']['total'] == 2.
    assert metrics['bounds'] == {'max_messages' : 2, 'slack' : 1, 'max_summaries' : 1}

def test_summary_coverage_dropped_summaries(tmp_path):
    # 3 summaries, `max_summaries = 2` : the oldest one is legitimately out of the prompt (its
    # messages stay covered) ; one of the 2 most recent missing from the prompt leaves a gap
    covered = {'summary:m0' : ['m0'], 'summary:m1' : ['m1'], 'summary:m2' : ['m2']}
    turns   = [turn(i, 'm{}'.format(i), scripted = True, summary_messages = covered if i == 2 else {}) for i in range(3)]
    session = SessionRecord(time = 0., turns = turns + [
        turn(3, 'm3', digest = {'messages' : ['m3'], 'summaries' : ['summary:m2']}, summary_messages = covered)
    ])
    memory  = {'summaries' : {'max_messages' : 2, 'slack' : 1, 'max_summaries' : 2}}
    metrics = get_scorer('summary_coverage').score(make_artifact(tmp_path, [record('fr.a', [session])], memory))

    assert metrics['n_dropped_summaries'] == 1
    assert metrics['gaps'] == [{'scenario_id' : 'fr.a', 'session' : 0, 'turn' : 3, 'missing' : ['m1']}]

def test_summary_coverage_scorer_defaults_and_memory_off(tmp_path):
    session = SessionRecord(time = 0., turns = [turn(0, 'm0', digest = {'messages' : ['m0']})])
    assert get_scorer('summary_coverage').score(make_artifact(tmp_path, [record('fr.a', [session])])) == {}

    session = SessionRecord(time = 0., turns = [turn(0, 'm0', digest = {'messages' : ['m0']}, summary_messages = {})])
    metrics = get_scorer('summary_coverage').score(make_artifact(tmp_path / 'b', [record('fr.a', [session])], {'summaries' : True}))
    # the memory defaults (`SummaryMemory`)
    assert metrics['bounds'] == {'max_messages' : 6, 'slack' : 3, 'max_summaries' : 4}
    assert metrics['n_gaps'] == 0 and metrics['n_closed'] == 0 and metrics['closed_covered'] is None


# --- episodic_recall ---------------------------------------------------------------


def two_sessions(probe_surface, ** params):
    """ A deposit `m0` (session 0, `evidence`), then a probe (session 1) observing `probe_surface` """
    digest, memory = probe_surface
    return [
        SessionRecord(time = 0., turns = [
            turn(0, 'm0', scripted = True, labels = {'evidence' : True}),
            turn(1, 'm1', scripted = True)
        ]),
        SessionRecord(time = 10., turns = [turn(0, 'p0', digest = digest, ** memory)])
    ]

CANDIDATES = [
    {'id' : 'summary:m1', 'kind' : 'summary', 'score' : .9, 'messages' : ['m1', 'a1']},
    {'id' : 'm0', 'kind' : 'turn', 'score' : .8},
    {'id' : 'm1', 'kind' : 'turn', 'score' : .7}
]

def test_episodic_recall_scorer(tmp_path):
    records = [
        # the raw evidence turn injected (rank 1)
        record('fr.raw', two_sessions(({'messages' : ['p0'], 'episodic' : ['m0']}, {'episodic_candidates' : CANDIDATES})),
               [evaluation('probe', 1, 0, evidence = True)], tags = ['temporal']),
        # only a summary covering it injected : recalled, but not exactly
        record('fr.summarize', two_sessions((
            {'messages' : ['p0'], 'episodic' : ['summary:m0']},
            {'episodic_candidates' : [{'id' : 'summary:m0', 'kind' : 'summary', 'score' : .6, 'messages' : ['m0', 'a0', 'm1']}]}
        )), [evaluation('probe', 1, 0, evidence = True)]),
        # retrieved but not selected
        record('fr.missed', two_sessions(({'messages' : ['p0'], 'episodic' : ['summary:m1']}, {'episodic_candidates' : CANDIDATES})),
               [evaluation('probe', 1, 0, evidence = True)]),
        # a baseline : no episodic memory, the evidence is not in the prompt
        record('fr.baseline', two_sessions(({'messages' : ['p0']}, {})), [evaluation('probe', 1, 0, evidence = True)]),
        # an abstention probe
        record('fr.abstention', two_sessions((
            {'messages' : ['p0'], 'episodic' : ['m1']}, {'episodic_candidates' : [{'id' : 'm1', 'kind' : 'turn', 'score' : .4}]}
        )), [evaluation('abstains', 1, 0, evidence = False, expected = 'abstained')])
    ]
    metrics = get_scorer('episodic_recall').score(make_artifact(tmp_path, records))

    assert (metrics['n_probes'], metrics['n_abstention'], metrics['n_searched']) == (4, 1, 3)
    assert metrics['retrieved'] == 1.
    assert metrics['injected'] == 2 / 3
    # `exact` / `in_context` also count the baseline
    assert metrics['exact'] == 1 / 4 and metrics['in_context'] == 2 / 4
    # ranks 1, 0, 1 among the 3 searched probes
    assert metrics['mrr'] == pytest.approx((.5 + 1 + .5) / 3)
    assert metrics['evidence_ratio']['max'] == pytest.approx(1.)
    assert metrics['abstention_best_score']['mean'] == .4 and metrics['abstention_injected']['mean'] == 1

    probes = {p['scenario_id'] : p for p in metrics['probes']}
    assert probes['fr.raw']['rank'] == 1 and probes['fr.raw']['score'] == .8
    assert probes['fr.raw']['ratio'] == pytest.approx(.8 / .9) and probes['fr.raw']['tags'] == ['temporal']
    assert probes['fr.summarize']['evidence'] == {'retrieved' : [True], 'injected' : [True], 'exact' : [False], 'in_context' : [True]}
    assert probes['fr.baseline']['evidence']['in_context'] == [False] and probes['fr.baseline']['rank'] is None

def test_episodic_recall_bindings(tmp_path):
    # keyed evidence : only the bound evaluation is a probe (the other one is the working memory's)
    sessions = [
        SessionRecord(time = 0., turns = [
            turn(0, 'm0', scripted = True, labels = {'evidence' : 'joint'}),
            turn(1, 'm1', scripted = True, labels = {'evidence' : True})
        ]),
        SessionRecord(time = 10., turns = [
            turn(0, 'p0', digest = {'messages' : ['p0']}),
            turn(1, 'p1', digest = {'messages' : ['p0', 'a0', 'p1'], 'working_memory' : ['m1']})
        ])
    ]
    records = [
        record('fr.keyed', sessions, [evaluation('joint', 1, 0, evidence = 'joint'), evaluation('other', 1, 1)]),
        # LongMemEval-like : no `evidence` param, every evaluation bound to the `evidence: true` turns
        record('lme.q', sessions, [evaluation('q', 1, 1)]),
        # no label, no param : not a recall scenario
        record('fr.none', [SessionRecord(time = 0., turns = [turn(0, 'x', digest = {})])], [evaluation('e', 0, 0)])
    ]
    probes = {p['scenario_id'] : p for p in get_scorer('episodic_recall').score(make_artifact(tmp_path, records))['probes']}

    assert set(probes) == {'fr.keyed', 'lme.q'}
    assert probes['fr.keyed']['evaluation_id'] == 'joint' and probes['fr.keyed']['evidence']['in_context'] == [False]
    # a pinned evidence is in the prompt, exactly
    assert probes['lme.q']['evidence']['exact'] == [True]

def test_episodic_recall_unobserved_probes(tmp_path):
    # memory off at the deposit (no message id) : the probe cannot be scored
    sessions = [
        SessionRecord(time = 0., turns = [TurnRecord(index = 0, query = 'q', predicted = 'a', now = 0., labels = {'evidence' : True})]),
        SessionRecord(time = 10., turns = [turn(0, 'p0', digest = {'messages' : ['p0']})])
    ]
    artifact = make_artifact(tmp_path, [record('fr.a', sessions, [evaluation('probe', 1, 0, evidence = True)])])
    assert get_scorer('episodic_recall').score(artifact) == {}

def test_simulate_selection(tmp_path):
    records = [
        record('fr.raw', two_sessions(({'messages' : ['p0'], 'episodic' : ['m0']}, {'episodic_candidates' : CANDIDATES})),
               [evaluation('probe', 1, 0, evidence = True)]),
        # the turn m1 is shown raw : it and the summary of its messages are de-duplicated, m0 is
        # the best remaining candidate
        record('fr.shown', two_sessions((
            {'messages' : ['m1', 'a1', 'p0'], 'episodic' : ['m0']}, {'episodic_candidates' : CANDIDATES}
        )), [evaluation('probe', 1, 0, evidence = True)]),
        record('fr.abstention', two_sessions((
            {'messages' : ['p0'], 'episodic' : ['m1']}, {'episodic_candidates' : [
                {'id' : 'm1', 'kind' : 'turn', 'score' : .4}, {'id' : 'm2', 'kind' : 'turn', 'score' : .37}
            ]}
        )), [evaluation('abstains', 1, 0, evidence = False)])
    ]
    artifact = make_artifact(tmp_path, records)

    # fr.raw : only summary:m1 (.9) is kept, m0 (.8) is below .95 x .9
    strict = simulate_selection(artifact, alpha = .95)
    assert strict['n_probes'] == 2 and strict['injected'] == .5 and strict['abstention_injected'] == 1.

    # fr.raw : summary:m1 and m0 (.8 >= .765)
    loose = simulate_selection(artifact, alpha = .85)
    assert loose['injected'] == 1. and loose['abstention_injected'] == 2.

    # an absolute floor above the abstention scores makes the memory abstain
    floor = simulate_selection(artifact, alpha = .85, threshold = .5)
    assert floor['abstention_injected'] == 0. and floor['injected'] == 1.


# --- state_updates -----------------------------------------------------------------


def _update(message, ** changes):
    return {'message' : message, 'changes' : changes, 'parsed' : True}

def test_state_updates_scorer(tmp_path):
    session0 = SessionRecord(time = 0., turns = [
        # a scene set by a scripted answer : scored
        turn(0, 'm0', scripted = True, labels = {'state' : ['scene']}, state_update = _update('m0', scene = 'au salon')),
        turn(1, 'm1', state_update = _update('m1')),
        # a false positive on `user`
        turn(2, 'm2', state_update = _update('m2', user = 'cuisine')),
        # a missed clear of `user`
        turn(3, 'm3', labels = {'state' : 'user'}, state_update = _update('m3'))
    ])
    session1 = SessionRecord(time = 10., turns = [
        # the update of another turn : a failed job
        turn(0, 'm4', state_update = _update('m3')),
        turn(1, 'm5', state_update = {** _update('m5'), 'parsed' : False}),
        # memory off on this turn : skipped
        turn(2, 'm6')
    ])
    # no `state` label anywhere : not gold
    ignored = SessionRecord(time = 0., turns = [turn(0, 'n0', state_update = _update('n0', scene = 'x'))])

    artifact = make_artifact(tmp_path, [record('s', [session0, session1]), record('other', [ignored])])
    metrics  = get_scorer('state_updates').score(artifact)

    assert metrics['scene']['tp'] == 1 and metrics['scene']['fp'] == 0 and metrics['scene']['n'] == 5
    assert metrics['user']['fp'] == 1 and metrics['user']['fn'] == 1 and metrics['user']['tp'] == 0
    assert metrics['any'] == {** metrics['any'], 'tp' : 1, 'fp' : 1, 'fn' : 1, 'tn' : 2}
    assert metrics['unchanged_rate'] == 3 / 5
    assert metrics['n_missing'] == 1 and metrics['n_unparsed'] == 1
    assert sorted((e['turn'], e['slot'], e['gold']) for e in metrics['errors']) == [(2, 'user', False), (3, 'user', True)]

def test_state_updates_scorer_precision_scenario(tmp_path):
    """ `state: []` declares a scenario without any change : every change is a false positive """
    session  = SessionRecord(time = 0., turns = [
        turn(0, 'm0', labels = {'state' : []}, state_update = _update('m0')),
        turn(1, 'm1', state_update = _update('m1', scene = 'à table'))
    ])
    metrics = get_scorer('state_updates').score(make_artifact(tmp_path, [record('p', [session])]))
    assert metrics['scene']['fp'] == 1 and metrics['scene']['precision'] == 0. and metrics['any']['tn'] == 1

def test_state_updates_scorer_reads_the_applied_changes(tmp_path):
    """ A value written again, a cleared empty slot : the tracker answered, nothing changed """
    session = SessionRecord(time = 0., turns = [
        turn(0, 'm0', labels = {'state' : []}, state_update = {** _update('m0', user = None), 'applied' : {}}),
        turn(1, 'm1', state_update = {** _update('m1', agent = 'x'), 'applied' : {'agent' : 'x'}})
    ])
    metrics = get_scorer('state_updates').score(make_artifact(tmp_path, [record('a', [session])]))
    assert 'user' not in metrics and metrics['agent']['fp'] == 1 and metrics['unchanged_rate'] == .5

def test_state_updates_scorer_without_observation(tmp_path):
    session = SessionRecord(time = 0., turns = [turn(0, 'm0', labels = {'state' : ['scene']})])
    assert get_scorer('state_updates').score(make_artifact(tmp_path, [record('x', [session])])) == {}
