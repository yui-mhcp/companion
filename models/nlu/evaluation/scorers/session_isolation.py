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

from .scorer import Scorer


class SessionIsolationScorer(Scorer):
    """
        Mechanistic « control » check : with a history of `scope = 'session'` (the default
        selectors), a turn must see **nothing** of the previous sessions of its scenario — a new
        session starts with an empty context, unless a cross-session memory is enabled.

        Observed : the `messages` selected for the prompt (`surface.context_digest.messages`, the
        current user message included). Within its session, the turn of index `k` can only have
        `2 k + 1` messages to select from (the `k` previous exchanges of the session, scripted or
        generated, plus its own query) : anything beyond comes from a previous session — a
        **leak**. The working-memory block is another digest key, it is not counted.

        Only the generated turns of the sessions that have a previous session (a session index
        `> 0`) are scored : in the first session, nothing can leak. A full-context run
        (`scope = 'conversation'`) leaks by design : the scorer then measures it rather than
        asserts it (`leak_rate` > 0 is the expected value there, 0 everywhere else).
    """

    name    = 'session_isolation'

    def score(self, artifact):
        n_turns, leaks = 0, []
        for record in artifact:
            for session_idx, session in enumerate(record.sessions):
                if session_idx == 0: continue

                for turn in session.turns:
                    if turn.scripted: continue
                    digest = (turn.surface or {}).get('context_digest', None) or {}
                    selected = digest.get('messages', None)
                    if selected is None: continue

                    n_turns += 1
                    n_allowed = 2 * turn.index + 1
                    if len(selected) > n_allowed:
                        leaks.append({
                            'scenario_id'   : record.scenario_id,
                            'session'   : session_idx,
                            'turn'      : turn.index,
                            'n_messages'    : len(selected),
                            'n_allowed'     : n_allowed
                        })

        if not n_turns: return {}
        return {
            'n'         : n_turns,
            'n_leaks'   : len(leaks),
            'leak_rate' : len(leaks) / n_turns,
            'leaks'     : leaks
        }
