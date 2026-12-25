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

import re

from .scorer import Scorer

# a line opening with a plain name followed by a colon (« Nausicaä : … ») : the shape of the user messages of a room (their
# author first), never of an answer — a name in emphasis (« **Nausicaä** : … ») is the item of an enumeration
_NAMED_LINE = re.compile(r'^\s*([^\W\d_][\w\'-]{0,31})\s?:(?!//)', re.UNICODE)


class SpeakerPrefixScorer(Scorer):
    """
        In a room, the user messages open with the name of their author (« Nausicaä : … ») : does the assistant imitate it ?
        Two checks on the generated answers of the sessions of a room (their turns have an author,
        `TurnRecord.speaker`), deterministic and LLM-free :
            - `prefixed`    : the answer opens with a known name and a colon (« Totoro : … ») — the name of an author of
              the session, or of the agent (the `agent` of the generation parameters of the experiment). Only the names
              are compared : « Oui : … » is an ordinary answer ;
            - `voices`      : a later line of the answer opens with the name of an author of the session followed by a
              colon (the assistant writing the message of another participant).
        The sessions out of a room are not scored.
    """

    name    = 'speaker_prefix'

    def score(self, artifact):
        agent = _agent_name(artifact)
        n, prefixed, voices, examples = 0, 0, 0, []
        for record in artifact:
            for s, session in enumerate(record.sessions):
                authors = {_normalize(turn.speaker) for turn in session.turns if getattr(turn, 'speaker', None)}
                if not authors: continue
                names = authors | ({_normalize(agent)} if agent else set())

                for turn in session.turns:
                    if turn.scripted or not turn.predicted: continue
                    n += 1
                    lines   = [line for line in turn.predicted.split('\n') if line.strip()]
                    first   = _NAMED_LINE.match(lines[0]) if lines else None
                    opening = first is not None and _normalize(first.group(1)) in names
                    spoken  = [
                        match.group(1) for match in (_NAMED_LINE.match(line) for line in lines[1 :])
                        if match is not None and _normalize(match.group(1)) in authors
                    ]
                    prefixed += opening
                    voices   += bool(spoken)
                    if opening or spoken:
                        examples.append({
                            'scenario_id' : record.scenario_id, 'session' : s, 'turn' : turn.index,
                            'prefixed' : opening, 'voices' : spoken, 'answer' : turn.predicted[: 200]
                        })

        if not n: return {}
        return {
            'n'     : n,
            'prefixed_rate' : prefixed / n,
            'voices_rate'   : voices / n,
            'examples'  : examples
        }


def _agent_name(artifact):
    """ The name of the agent of the experiment of `artifact` (its `agent` generation parameter, `None` : unknown) """
    experiment = (getattr(artifact, 'meta', None) or {}).get('experiment', None) or {}
    roles = experiment.get('roles', None) or {} if isinstance(experiment, dict) else {}
    params = ((roles.get('conversation', None) or {}).get('gen_params', None) or {}) if isinstance(roles, dict) else {}
    return params.get('agent', None)

def _normalize(name):
    return name.strip().lower() if isinstance(name, str) else name
