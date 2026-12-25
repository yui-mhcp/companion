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

""" The decisions of the background tasks (`decisions.py`) : the record of a committed result, and whether a journaled
decision still has to be committed. """

from types import SimpleNamespace

from models.nlu.memory.cards.decisions import decision_record, has_effect, needs_commit

class _Rejected:
    def to_record(self):
        return {'op' : 'write', 'status' : 'rejected', 'error' : 'stale_write'}

def test_decision_record():
    result = SimpleNamespace(to_record = lambda: {'unit' : 'u1', 'operations' : []})
    assert decision_record(result, [], [], t = 3.) == {'unit' : 'u1', 'operations' : [], 't' : 3., 'commit_rejected' : []}
    record = decision_record(result, [_Rejected()], [{'card' : 'a', 'target' : 'a-b', 'lines' : 3}])
    assert record['commit_rejected'] == [_Rejected().to_record()] and record['grouped'][0]['target'] == 'a-b'

def test_a_decision_needs_its_commit_while_it_changes_the_cards():
    store    = SimpleNamespace(is_consolidated = lambda unit: unit == 'done')
    accepted = {'unit' : 'u1', 'operations' : [{'status' : 'rejected'}, {'status' : 'ok'}]}
    assert has_effect(accepted) and needs_commit(accepted, store)
    assert not needs_commit({** accepted, 'unit' : 'done'}, store)
    assert not has_effect({'unit' : 'u2', 'operations' : [{'status' : 'rejected'}]})
    # a decision of the rethemer : its single `operation`
    assert needs_commit({'unit' : 'theme:a@2', 'operation' : {'op' : 'theme'}}, store)
    assert not has_effect({'unit' : 'theme:a@2', 'operation' : None})
