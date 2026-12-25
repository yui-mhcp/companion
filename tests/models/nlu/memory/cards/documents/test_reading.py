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

""" The state of the documents pass for an agent (`cards/documents/reading.py`) : the plans (a root per content, never
twice), the slots of the units (one per document until taken, its result taken once), the failed units skipped until
the next load, the decisions journaled once, and its persistence """

import threading

import pytest

from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.documents import CARDS, EMPTY, SEARCH, DocumentReading

KEY = lambda sha: (lambda k: 'doc:{}/{}~documents'.format(sha, k))

def _plan(sha, root, n = 3, status = CARDS, t = 1.):
    return {'id' : sha, 'root' : root, 'title' : 'T', 'n' : n, 'status' : status, 'origin' : 'upload', 't' : t}

def test_plans():
    reading = DocumentReading(None)
    reading.add_plan(_plan('b', 'doc-b', t = 2.))
    reading.add_plan(_plan('a', 'doc-a', t = 1.))
    assert reading.add_plan(_plan('a', 'doc-other'))['root'] == 'doc-a'              # kept
    with pytest.raises(ValueError): reading.add_plan(_plan('c', 'doc-a'))
    assert [p['id'] for p in reading.all_plans()] == ['a', 'b'] and reading.sha_of_root('doc-b') == 'b'
    assert reading.roots() == {'doc-a', 'doc-b'} and reading.plan('x') is None

    assert reading.claim_parsing('x') and not reading.claim_parsing('x')
    reading.release_parsing('x')
    assert reading.claim_parsing('x')

def test_slots_and_decisions():
    reading, key = DocumentReading(None), KEY('a')
    reading.add_plan(_plan('a', 'doc-a'))
    reading.add_plan(_plan('s', 'doc-s', n = 0, status = EMPTY))
    assert reading.next_k('a', key) == 1 and reading.next_k('s', KEY('s')) is None        # no unit

    slot = reading.start('a', 1, key(1), owner = 'me')
    assert reading.slot('a') is slot and reading.start('a', 2, key(2), owner = 'other') is None
    assert not reading.take(slot)                                    # not done yet
    threading.Thread(target = slot.finish, args = ('result', )).start()
    assert slot.wait(5) and reading.take(slot) and not reading.take(slot)   # taken once
    assert reading.slot('a') is None

    assert reading.journal({'id' : 'write:' + key(1), 'unit' : key(1), 'operations' : []})
    assert not reading.journal({'id' : 'write:' + key(1), 'unit' : key(1)})
    assert reading.next_k('a', key) == 2 and reading.decided_units('a', key) == 1

    # a failed unit : the next ones wait, until the next load
    slot = reading.start('a', 2, key(2), owner = 'me')
    slot.finish(None)
    assert reading.take(slot) and reading.next_k('a', key) == 0
    reading.clear_failed()
    assert reading.next_k('a', key) == 2

    # a unit whose result failed to apply (its callback raised) : the same, until the next load
    reading.fail(key(2))
    assert reading.next_k('a', key) == 0
    reading.clear_failed()
    assert reading.next_k('a', key) == 2

def test_one_reading_per_store(tmp_path):
    store = CardStore(str(tmp_path / 'cards'))
    reading = DocumentReading.open(store)
    assert DocumentReading.open(store) is reading and DocumentReading.open(CardStore(None)) is not DocumentReading.open(CardStore(None))
    reading.add_plan(_plan('a', 'doc-a'))
    reading.journal({'id' : 'write:' + KEY('a')(1), 'unit' : KEY('a')(1), 'operations' : []})
    DocumentReading.release(store)

    again = DocumentReading.open(store)
    assert again is not reading and again.plan('a')['root'] == 'doc-a' and again.is_decided(KEY('a')(1))
    DocumentReading.release(store)

def test_a_plan_completed_later(tmp_path):
    """ A plan recorded again with its fields changed (its root kept) : the last record prevails, after a reload too """
    store   = CardStore(str(tmp_path / 'cards'))
    reading = DocumentReading.open(store)
    reading.add_plan(_plan('a', 'doc-a', n = 0, status = SEARCH))
    plan = reading.update_plan('a', n = 4, status = CARDS, root = 'doc-other')
    assert (plan['id'], plan['n'], plan['status'], plan['root']) == ('a', 4, CARDS, 'doc-a')
    assert reading.next_k('a', KEY('a')) == 1 and reading.update_plan('a', n = 5)['version'] == 3
    with pytest.raises(KeyError): reading.update_plan('x', n = 1)
    DocumentReading.release(store)

    again = DocumentReading.open(store)
    assert again.plan('a')['n'] == 5 and [p['id'] for p in again.all_plans()] == ['a'] and again.sha_of_root('doc-a') == 'a'
    DocumentReading.release(store)
