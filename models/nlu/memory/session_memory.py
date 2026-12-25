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
    `SessionMemory` : the working memory **and** the segments of a session, fed by a **single**
    question per turn (`session`) instead of one question each — the joint write gate.

    It is a memory of its own (`session_memory`), the combination of the two others : every
    behavior (pins, selector, segmentation, storage, reconstruction) is theirs, through the
    cooperative mixins (see `base_memory.py`) ; only the question differs, and it is asked once
    (`QuestionMemory` appears once in its MRO).
    Hence "joint" and "split" are not modes : the configuration enables either `session_memory`
    or `working_memory` + `segments` (both at once is rejected by the `MemoryList`).

    The question (`1` = nothing · `2` = pin · `3` = new topic · `4` = both) is kept
    **byte-identical**, so the runs made with it stay replayable : never
    edit its text, define a new question instead. Known weakness : it couples the labels (the `4`
    drags the `2` : a turn to pin tends to be flagged as a new topic as well).

    Storage : `{session_dir}/memory/session_memory/` holds its decisions (`decisions/`, both
    values per turn) and its closed segments (`boundaries/`).
"""

from utils import dedent

from .utils import Question
from .working_memory import WorkingMemory
from .segment_memory import SegmentMemory

class SessionMemory(WorkingMemory, SegmentMemory):
    """ Arguments : those of `WorkingMemory` and `SegmentMemory` (plus `directory` / `classifier`) """
    name    = 'session_memory'
    question    = Question('session', answers = {
        '1' : {'pin' : False, 'new_topic' : False},
        '2' : {'pin' : True,  'new_topic' : False},
        '3' : {'pin' : False, 'new_topic' : True},
        '4' : {'pin' : True,  'new_topic' : True}
    }, default = '2', text = {
        'fr'    : dedent("""
            {{- "\nDeux questions sur le dernier message de l'utilisateur :\n" -}}
            {{- "- RETENIR : l'utilisateur y confie-t-il quelque chose à garder sous la main pour la suite de cette session ? Oui seulement si :\n" -}}
            {{- "  a) il demande de retenir, noter ou garder une information (« retiens », « note bien », « n'oublie pas ») ;\n" -}}
            {{- "  b) il pose une contrainte ou une consigne " + (agent | elide('que')) + " devra respecter dans la suite (allergie, interdit, règle à suivre) ;\n" -}}
            {{- "  c) il donne un identifiant arbitraire qu'il voudra retrouver (code, mot de passe, numéro, référence).\n" -}}
            {{- "  Non pour : les détails ou faits personnels qui servent au sujet en cours, une préférence ou un projet simplement mentionnés, une question, un avis, une demande de rappel d'une chose déjà dite, ou le verbe « retenir » employé dans un autre sens.\n" -}}
            {{- "- SUJET : ouvre-t-il un nouveau sujet, sans rapport avec les échanges précédents (un retour à un sujet plus ancien compte comme nouveau sujet) ? Une suite, une précision ou un autre aspect du même sujet n'est pas un nouveau sujet. Sans échanges précédents, le sujet ne change pas.\n" -}}
            {{- "\nRéponds par un seul chiffre :\n" -}}
            {{- "1 = rien à retenir, même sujet\n" -}}
            {{- "2 = à retenir, même sujet\n" -}}
            {{- "3 = rien à retenir, nouveau sujet\n" -}}
            {{- "4 = à retenir, nouveau sujet\n" -}}
            {{- "Si le message correspond à a), b) ou c) mais que tu hésites, choisis de retenir." -}}
        """),
        'en'    : dedent("""
            {{- "\nTwo questions about the user's latest message:\n" -}}
            {{- "- REMEMBER: does the user entrust something to keep at hand for the rest of this session? Yes only if:\n" -}}
            {{- "  a) they ask to remember, note or keep a piece of information (“remember”, “note that”, “don't forget”);\n" -}}
            {{- "  b) they set a constraint or an instruction " + agent + " will have to respect later on (allergy, something forbidden, a rule to follow);\n" -}}
            {{- "  c) they give an arbitrary identifier they will want back (code, password, number, reference).\n" -}}
            {{- "  No for: details or personal facts that serve the current topic, a preference or a plan merely mentioned, a question, an opinion, a request to recall something already said, or the verb “remember” used in another sense.\n" -}}
            {{- "- TOPIC: does it open a new topic, unrelated to the previous exchanges (going back to an older topic counts as a new topic)? A follow-up, a precision or another aspect of the same topic is not a new topic. Without previous exchanges, the topic does not change.\n" -}}
            {{- "\nAnswer with a single digit:\n" -}}
            {{- "1 = nothing to remember, same topic\n" -}}
            {{- "2 = remember, same topic\n" -}}
            {{- "3 = nothing to remember, new topic\n" -}}
            {{- "4 = remember, new topic\n" -}}
            {{- "If the message matches a), b) or c) but you hesitate, choose to remember." -}}
        """)
    })

    def __repr__(self):
        return '<SessionMemory pinned={}/{} segment={} turns={} closed={}>'.format(
            len(self), self.max_items, self.segment_id, len(self.segmenter), len(self.boundaries)
        )
