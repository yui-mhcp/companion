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
    `TurnRefused` : a turn refused before its session is resolved — the conversation left untouched, the request of the
    turn ended. Raised by the conversation itself (its `kind` contradicted, a second participant in a `dm`, a
    conversation suspended on an inner conversation : `ConversationSuspended`, a speaker without the floor in an inner
    conversation) and, through `MemoryAdmissionError`, by the admission of the memories (see
    `models/nlu/memory/admission.py`). A caller (a bot) reads its `code`.
"""

# the codes of the refusals of a conversation
KIND_MISMATCH   = 'kind'
DM_PARTICIPANT  = 'dm'
# a turn of a conversation suspended on an inner conversation, a request of an inner conversation that does not exist or
# is not active, a speaker without the floor in an inner conversation, an event of an inner conversation from someone
# who may not decide it, or invalid in its status, the edits of its delivery refused (a text its tool refuses, or what
# was reviewed changed since : `review_stale`), an approval of its delivery whose review its tool fails to make
# (`review_failed`)
SUSPENDED       = 'suspended'
NOT_SUSPENDED   = 'not_suspended'
UNKNOWN_INNER   = 'unknown_inner'
INNER_CLOSED    = 'inner_closed'
SPEAKER         = 'speaker'
APPROVER        = 'approver'
INNER_STATUS    = 'inner_status'
EDITS_INVALID   = 'edits_invalid'
REVIEW_STALE    = 'review_stale'
REVIEW_FAILED   = 'review_failed'

class TurnRefused(RuntimeError):
    """ A refused turn : `code` (`kind`, `dm`, or a code of the memories) and a message (never shown to the model) —
        picklable (it crosses the process of a served model) """
    def __init__(self, code, message = None):
        super().__init__('{} : {}'.format(code, message) if message else code)
        self.code   = code
        self.message    = message

    def __reduce__(self):
        return type(self), (self.code, self.message)

class ConversationSuspended(TurnRefused):
    """ A turn of a conversation suspended on one of its inner conversations (`inner_id`) : the turn waits for the
        resumption of the conversation (a caller may queue it) — picklable """
    def __init__(self, inner_id, message = None):
        super().__init__(SUSPENDED, message or 'the conversation waits for its inner conversation {}'.format(inner_id))
        self.inner_id = inner_id

    def __reduce__(self):
        return type(self), (self.inner_id, self.message)
