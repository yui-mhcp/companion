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
    `SpecialCard` : a card bound to a **reserved name**, with its own policy. The rest of the
    pipeline only knows this interface : adding a special card = dropping a module in this package
    (registered by scan, see `__init__.py`).

    The interface (the rendering of the pinned cards for the agent is generic, see `cards/reader/render.py`) :
        - `name`    : the reserved name
        - `pinned`  : always shown to the writer, and pinned in the system prompt of the agent
        - `default(user_name, prompts)` : the card created at its first need (`None` : none)
        - `check(op, turns, toolkit)`   : refuses an operation that breaks the policy (`CardError`, its
          message among its `messages`)
    The tools of a special card with its own operations (the agenda's) are tools of the writer, see
    `cards/tools/`.
"""

class SpecialCard:
    name    = None
    pinned  = False
    # `{key : Translation}` : the messages of its errors
    messages    = {}

    def __repr__(self):
        return '<{} name={}>'.format(self.__class__.__name__, self.name)

    def default(self, user_name, prompts):
        """ The `Card` created at the first need of the writer (`None` : the card must exist) """
        return None

    def check(self, op, turns, toolkit):
        """ Raises a `CardError` when the `write` / `edit` operation `op` (its evidence : `turns`, the
            `ExcerptTurn`s) of the writer `toolkit` breaks the policy of the card """
