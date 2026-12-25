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

""" The errors of the admission (`memory/admission.py`) : their code, their occupant, and their pickling (they cross the
process of a served model, see `BaseLLM.stream`). """

import pickle

from models.nlu.memory import ConversationBusy, HandoverFailed, MemoryAdmissionError, Occupant

def test_the_errors_are_picklable():
    occupant = Occupant('a', '/agent')
    for error in (MemoryAdmissionError('policy', 'a contradiction'), ConversationBusy(occupant, until = 12.5), HandoverFailed(occupant)):
        copy = pickle.loads(pickle.dumps(error))
        assert type(copy) is type(error) and copy.code == error.code and str(copy) == str(error)
        assert getattr(copy, 'occupant', None) == getattr(error, 'occupant', None)
        assert getattr(copy, 'until', None) == getattr(error, 'until', None)

def test_a_failed_handover_is_a_busy_conversation():
    error = HandoverFailed(Occupant('a'))
    assert isinstance(error, ConversationBusy) and error.code == 'handover' and error.occupant.conv_id == 'a'
    assert ConversationBusy(Occupant('a')).code == 'busy'
