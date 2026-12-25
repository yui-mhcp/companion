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

""" The observation of the `cards` memory (`cards/observation.py`) : the snapshot of the evaluation (due after
a close, taken once, the records since the previous one, the duplicates by embedding), the surface of the last
written unit, the description of the frozen sections and of a candidate line """

import numpy as np

from models.nlu.memory.cards import CardStore, Operation
from models.nlu.memory.cards.observation import Snapshot, candidate, digest, index_surface, new_observed, write_surface
from models.nlu.memory.cards.reader.render import FrozenSections

from ._helpers import PROMPTS

def _write(name, content, rank):
    return Operation(op = 'write', target = name, rank = rank, data = {
        'name' : name, 'description' : name, 'content' : content, 'kind' : 'topic', 'aliases' : [], 'parent' : None
    })

def _store():
    store = CardStore(None)
    store.seed([{'name' : 'velo', 'content' : '- Vélo bleu.'}], agenda = [{'when' : '2027-01-01', 'text' : 'Garage'}], t = 1.)
    return store

def test_a_snapshot_is_due_after_a_close_only():
    snapshot = Snapshot(enabled = True)
    assert not snapshot.due
    snapshot.arm(True)
    assert snapshot.due
    snapshot.arm(False)
    assert not snapshot.due
    disabled = Snapshot()
    disabled.arm(True)
    assert not disabled.due

def test_a_snapshot_covers_the_records_since_the_previous_one():
    store, decisions = _store(), [{'unit' : 'u1'}]
    snapshot = Snapshot(enabled = True)
    first    = snapshot.take(store, decisions, nearest = False)
    assert [record['id'] for record in first['journal']] == ['seed:velo', 'seed:agenda:A1']
    assert first['decisions'] == decisions and (first['n_cards'], first['n_entries']) == (1, 1)
    assert snapshot.take(store, decisions) is first                                     # taken once
    assert snapshot.offsets == {'journal' : 2, 'decisions' : 1}

    # the next close : what came since, and the nearest card of each created one
    store.commit([_write('velo-bleu', '- Vélo bleu de course.', 0)], unit = 'u2', t = 2., base = store.state, prompts = PROMPTS)
    lines = store.claim_missing('m')
    store.add_vectors(lines, np.ones((len(lines), 4)), 'm')
    decisions.append({'unit' : 'u2'})
    snapshot.arm(True)
    second = snapshot.take(store, decisions)
    assert [record['id'] for record in second['journal']] == ['u2#0'] and second['decisions'] == [{'unit' : 'u2'}]
    assert second['duplicates'] == [{'name' : 'velo-bleu', 'nearest' : 'velo', 'score' : 1.}]
    assert snapshot.offsets == {'journal' : 3, 'decisions' : 2}

def test_the_surface_of_a_written_unit():
    assert write_surface(None) is None
    accepted = Operation(op = 'write', target = 'nausicaa').to_record()
    rejected = {** Operation(op = 'edit', target = 'user').to_record(), 'status' : 'rejected', 'error' : 'no_match'}
    decision = {
        'unit' : 'u1', 'operations' : [accepted, accepted, rejected], 'commit_rejected' : [{'error' : 'stale_write'}],
        'grouped' : [
            {'card' : 'user', 'target' : 'user-musique', 'lines' : 3}, {'card' : 'user', 'target' : 'user-films', 'pointer' : True}
        ],
        'oversize' : {'user-musique' : 2000}, 'rounds' : [{}, {}], 'latency' : 1.5, 'n_output_tokens' : 42
    }
    assert write_surface(decision) == {
        'unit' : 'u1', 'operations' : {'write' : 2}, 'rejected' : {'no_match' : 1}, 'commit_rejected' : {'stale_write' : 1},
        'grouped' : ['user-musique'], 'pointed' : ['user-films'], 'oversize' : {'user-musique' : 2000}, 'rounds' : 2,
        'latency' : 1.5, 'n_output_tokens' : 42
    }

def test_the_surface_of_the_frozen_sections():
    assert index_surface(None, 0) == {'entries' : 0, 'omitted' : 0, 'refreshes' : 0}
    frozen = FrozenSections(pinned = 'pinned', index = None, hidden = {'user' : 3}, entries = 0, omitted = 2)
    assert index_surface(frozen, 4) == {
        'entries' : 0, 'omitted' : 2, 'refreshes' : 4, 'sections' : {'pinned_cards' : digest('pinned'), 'memory_index' : None},
        'pinned_truncated' : {'user' : 3}
    }
    assert digest('pinned') == {'hash' : digest('pinned')['hash'], 'chars' : 6} and len(digest('x')['hash']) == 16
    assert digest('') is None

def test_the_observations_of_a_turn():
    assert new_observed() == {
        'cards_reads' : [], 'cards_agenda' : [], 'cards_candidates' : [], 'cards_prefetch_ms' : None, 'cards_embedded' : 0,
        'cards_prefetch_skipped' : False
    }
    assert candidate((0.123456789, 'nausicaa', 2, '- x.'), {'nausicaa'}) == {'name' : 'nausicaa', 'line' : 2, 'score' : round(0.123456789, 4), 'lexical' : True}
