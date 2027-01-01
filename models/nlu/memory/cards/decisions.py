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
    The **decisions** of the background tasks of the `cards` memory (the writing passes, the documents pass, the
    rethemer, the reorganizer) : the record of a result once committed, and whether a journaled decision still has to be committed (a
    crash between the journal and the commit : `load` commits it again, without LLM call).
"""

from .card import OK

def decision_record(result, rejected, grouped, ** extra):
    """ The record of `result` (its `to_record`) once committed : `extra`, then the operations rejected by the commit
        (`commit_rejected`) and the groups it made (`grouped`, when any) """
    return {
        ** result.to_record(), ** extra, 'commit_rejected' : [op.to_record() for op in rejected],
        ** ({'grouped' : grouped} if grouped else {})
    }

def has_effect(record):
    """ Whether the decision `record` changes the cards : an accepted operation (`operations`), or its `operation` """
    return bool(record.get('operation', None)) or any(op.get('status') == OK for op in record.get('operations', None) or [])

def needs_commit(record, store):
    """ Whether the decision `record` changes the cards and its unit is not in the journal of `store` """
    return has_effect(record) and not store.is_consolidated(record['unit'])
