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

""" The reading of the memory cards : the ``cards_read`` mechanistic scorer on hand-built
artifacts (the read labels ``expect_read`` / ``allow_read`` against the ``read`` calls of the memory
surface). """

from models.nlu.evaluation import RunArtifact, ScenarioRecord, SessionRecord, TurnRecord, get_scorer

def make_artifact(tmp_path, records):
    artifact = RunArtifact.create(
        str(tmp_path / 'handmade'), experiment = {'name' : 'x'},
        target = {'type' : 'llm', 'components' : {'memory' : {'cards' : {'writer' : False}}}}
    )
    for record in records: artifact.add(record)
    return artifact

def read(name, card = None, outcome = 'found'):
    return {'name' : name, 'card' : card if card is not None or outcome != 'found' else name, 'outcome' : outcome}

def turn(index, reads = None, *, scripted = False, ** labels):
    surface = {'memory' : {'message' : 'm{}'.format(index)}}
    if reads is not None: surface['memory']['cards_reads'] = reads
    return TurnRecord(
        index = index, query = 'q', predicted = 'a', now = float(index), surface = surface,
        labels = labels, scripted = scripted
    )

def record(scenario_id, turns, kind):
    return ScenarioRecord(
        scenario_id = scenario_id, scenario_hash = scenario_id, lang = 'fr', prompt_lang = 'fr',
        sessions = [SessionRecord(time = 0., turns = turns)], tags = ['cards', 'reader', kind]
    )


def test_cards_read_scorer(tmp_path):
    artifact = make_artifact(tmp_path, [
        # read : the expected card read (by its alias : the resolved card counts)
        record('fr.a', [turn(0, [read('Claire', 'claire')], expect_read = ['claire'])], 'read'),
        # multi : one of the two expected cards missed, a useless read
        record('fr.b', [turn(0, [read('claire'), read('lectures')], expect_read = ['claire', 'julien'])], 'multi'),
        # followup : the second turn reads an allowed card (fine), the first one an unknown name
        record('fr.c', [
            turn(0, [read('japon', outcome = 'unknown'), read('voyage-japon')], expect_read = ['voyage-japon']),
            turn(1, [read('julien')], expect_read = [], allow_read = ['julien'])
        ], 'followup'),
        # pinned : nothing expected, a read of a pinned card (in the context already)
        record('fr.d', [turn(0, [read('totoro', outcome = 'in_context')], expect_read = [])], 'pinned'),
        # none : nothing expected, nothing read ; a scripted turn is never observed
        record('fr.e', [turn(0, [read('jiji')], scripted = True), turn(1, [], expect_read = [])], 'none'),
        # not labelled (another family) : skipped
        record('fr.f', [turn(0, [read('jiji')])], 'read')
    ])
    metrics = get_scorer('cards_read').score(artifact)

    assert metrics['n_turns'] == 6 and metrics['n_expecting'] == 3
    assert metrics['read_recall'] == 2 / 3
    assert metrics['useless_read'] == 1 / 6 and metrics['unknown_read'] == 1 / 6 and metrics['in_context_read'] == 1 / 6
    assert metrics['wasted_read'] == 3 / 6
    # among the 3 turns expecting nothing, none read a useless / unknown card (the pinned read is apart)
    assert metrics['unneeded_read'] == 0.
    assert metrics['n_errors'] == 1 and metrics['n_minor'] == 2
    assert metrics['reads']['total'] == 7 and metrics['reads']['n'] == 6

    by_id = {(t['scenario_id'], t['turn']) : t for t in metrics['turns']}
    assert by_id[('fr.b', 0)]['missed'] == ['julien'] and by_id[('fr.b', 0)]['useless'] == ['lectures']
    assert by_id[('fr.b', 0)]['severity'] == 'error'
    assert by_id[('fr.c', 0)]['unknown'] == ['japon'] and by_id[('fr.c', 0)]['severity'] == 'minor'
    assert by_id[('fr.c', 1)]['severity'] == 'ok' and by_id[('fr.d', 0)]['in_context'] == ['totoro']
    assert ('fr.e', 0) not in by_id and ('fr.f', 0) not in by_id

    # per probe kind (the scenario tags)
    assert metrics['by_tag']['multi']['read_recall'] == 0. and metrics['by_tag']['read']['read_recall'] == 1.
    assert metrics['by_tag']['followup']['n_turns'] == 2 and metrics['by_tag']['pinned']['read_recall'] is None
    assert metrics['by_tag']['cards']['n_turns'] == 6

def test_cards_read_scorer_needs_labels_and_the_read_surface(tmp_path):
    scorer = get_scorer('cards_read')
    # no label anywhere
    assert scorer.score(make_artifact(tmp_path / 'a', [record('fr.a', [turn(0, [read('jiji')])], 'read')])) == {}
    # labelled, but no `cards` memory (no `cards_reads` in the surface) : nothing observed
    assert scorer.score(make_artifact(tmp_path / 'b', [record('fr.a', [turn(0, expect_read = ['jiji'])], 'read')])) == {}

    # the `read_tool = False` ablation : the memory is on, nothing is read — a recall of 0
    metrics = scorer.score(make_artifact(tmp_path / 'c', [record('fr.a', [turn(0, [], expect_read = ['jiji'])], 'read')]))
    assert metrics['read_recall'] == 0. and metrics['n_errors'] == 1 and metrics['wasted_read'] == 0.


def prefetched_turn(index, reads, prefetched, ** labels):
    """ A generated turn whose last message held the prefetched cards `prefetched` (its context digest) """
    record = turn(index, reads, ** labels)
    record.surface['context_digest'] = {'cards' : [{'title' : name, 'hash' : 'h'} for name in prefetched]}
    return record

def test_cards_read_scorer_counts_the_prefetched_cards(tmp_path):
    """ An expected card prefetched is available without a read ; a read of a prefetched card (the
        reminder, `in_context`) does not count as read ; a prefetched card neither expected nor allowed
        is a stray prefetch (no error) """
    artifact = make_artifact(tmp_path, [
        # prefetched, not read : available, not read
        record('fr.a', [prefetched_turn(0, [], ['claire'], expect_read = ['claire'])], 'read'),
        # prefetched then read again (the reminder) : still not read
        record('fr.b', [prefetched_turn(0, [read('claire', 'claire', 'in_context')], ['claire'], expect_read = ['claire'])], 'read'),
        # read, not prefetched ; a stray prefetch
        record('fr.c', [prefetched_turn(0, [read('julien')], ['lectures'], expect_read = ['julien'])], 'multi'),
        # nothing expected, an allowed card prefetched (not stray), two cards prefetched
        record('fr.d', [prefetched_turn(0, [], ['jiji', 'claire'], expect_read = [], allow_read = ['jiji', 'claire'])], 'none')
    ])
    metrics = get_scorer('cards_read').score(artifact)

    assert metrics['n_turns'] == 4 and metrics['n_expecting'] == 3
    assert metrics['available'] == 1.
    assert metrics['read_recall'] == 1 / 3 and metrics['prefetch_recall'] == 2 / 3
    assert metrics['stray_prefetch'] == 1 / 4 and metrics['n_errors'] == 0
    assert metrics['prefetches'] == {'mean' : 1.25, 'min' : 1, 'max' : 2, 'total' : 5, 'n' : 4}
    assert metrics['in_context_read'] == 1 / 4

    by_id = {t['scenario_id'] : t for t in metrics['turns']}
    assert by_id['fr.a']['prefetched'] == ['claire'] and by_id['fr.a']['missed'] == [] and by_id['fr.a']['missed_read'] == ['claire']
    assert by_id['fr.b']['read'] == [] and by_id['fr.b']['in_context'] == ['claire'] and by_id['fr.b']['severity'] == 'minor'
    assert by_id['fr.c']['stray_prefetch'] == ['lectures'] and by_id['fr.c']['missed_prefetch'] == ['julien']
    assert by_id['fr.c']['severity'] == 'ok' and by_id['fr.d']['stray_prefetch'] == []
    assert metrics['by_tag']['read']['prefetch_recall'] == 1. and metrics['by_tag']['read']['read_recall'] == 0.

    # neither read nor prefetched : an error
    metrics = get_scorer('cards_read').score(make_artifact(tmp_path / 'e', [
        record('fr.e', [prefetched_turn(0, [], ['lectures'], expect_read = ['claire'])], 'read')
    ]))
    assert metrics['available'] == 0. and metrics['n_errors'] == 1
