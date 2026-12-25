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
    `WorkingMemory` : the session scratchpad.

    It restores the immediacy that the segment-batched extraction loses ("remember X" ->
    two turns later "what was it ?") : a turn whose message is worth keeping at hand is **pinned
    as is** (no reformulation), and the pinned messages are rendered as a stable block after
    the history of the prompt (`working_memory_format` in `models/nlu/prompts/templates`, at the
    start of the last message, or in the system prompt when `working_memory` is in the `prompt_order`).

    Its question, `pin`, is **narrow** : the turn deposits something worth keeping at hand — an
    explicit request to remember, a constraint the agent must respect for the rest of the session,
    or an arbitrary identifier (code, reference, ...). Bias : in doubt, pin (a spurious pin costs
    less than a forgotten one).

    It is a plain bounded FIFO of `Message` : no query, no embedding, nothing on the hot path
    but a list copy. Scoped to the **session** (cleared when the session closes). Its storage is
    its own decisions (the `decisions` log) : `load` re-pins the messages decided `pin`, in order.

    Working memory ≠ segments : the working memory serves the **read** path (only the pinned
    turns, right away), the segments serve the **write** path (every turn of a topic).

    Reformulated items (or the replacement of a pinned fact) would only change *what* is pinned :
    `pin` takes any `Message`, so a rewritten `Message` fits without migration.
"""

from utils import dedent

from .question_memory import QuestionMemory
from .utils import Question, answer_of

class WorkingMemory(QuestionMemory):
    """
        Arguments :
            - max_items : bound on the number of pinned messages ; the oldest are evicted first
              (`None` = unbounded)
            - max_length    : token budget of the block in the prompt (`float` = ratio of the
              turn budget, `None` = the remaining budget)
            - include_answer    : whether a pinned turn also pins the agent's answer to it
            - kwargs    : see `QuestionMemory` (`directory`, `classifier`)
    """
    name    = 'working_memory'
    question    = Question(
        'pin', answers = {'1' : {'pin' : True}, '0' : {'pin' : False}}, default = '1', text = {
            'fr'    : dedent("""
                {{- "\nQuestion : dans son dernier message, l'utilisateur confie-t-il quelque chose à garder sous la main pour la suite de cette session ? Oui seulement si :\n" -}}
                {{- "  a) il demande de retenir, noter ou garder une information (« retiens », « note bien », « n'oublie pas ») ;\n" -}}
                {{- "  b) il pose une contrainte ou une consigne " + (agent | elide('que')) + " devra respecter dans la suite (allergie, régime, interdit, règle à suivre) ;\n" -}}
                {{- "  c) il donne un identifiant arbitraire qu'il voudra retrouver (code, mot de passe, numéro de suivi, de place ou de réservation, référence), même sans demander de le retenir.\n" -}}
                {{- "Non pour : les détails ou faits personnels qui servent au sujet en cours, une préférence, un projet ou une liste de choses à faire simplement mentionnés, une question, un avis, ou le verbe « retenir » employé dans un autre sens.\n" -}}
                {{- "Non, toujours, quand l'utilisateur redemande une information déjà donnée (« c'était quoi le code ? », « rappelle-moi… ») : il cherche l'information, il ne la confie pas.\n" -}}
                {{- "\nRéponds par un seul chiffre : 1 = oui, 0 = non. Si le message correspond à a), b) ou c) mais que tu hésites, réponds 1." -}}
            """),
            'en'    : dedent("""
                {{- "\nQuestion: in their latest message, does the user entrust something to keep at hand for the rest of this session? Yes only if:\n" -}}
                {{- "  a) they ask to remember, note or keep a piece of information (“remember”, “note that”, “don't forget”);\n" -}}
                {{- "  b) they set a constraint or an instruction " + agent + " will have to respect later on (allergy, diet, something forbidden, a rule to follow);\n" -}}
                {{- "  c) they give an arbitrary identifier they will want back (code, password, tracking, seat or booking number, reference), even without asking to remember it.\n" -}}
                {{- "No for: details or personal facts that serve the current topic, a preference, a plan or a to-do list merely mentioned, a question, an opinion, or the verb “remember” used in another sense.\n" -}}
                {{- "Always no when the user asks back for information already given (“what was the code?”, “remind me…”): they are looking for the information, not entrusting it.\n" -}}
                {{- "\nAnswer with a single digit: 1 = yes, 0 = no. If the message matches a), b) or c) but you hesitate, answer 1." -}}
            """)
        }
    )

    def __init__(self, conv, session, *, max_items = 10, max_length = None, include_answer = False, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.max_items  = max_items
        self.max_length = max_length
        self.include_answer = include_answer

        self._items = []

    def __len__(self):
        return len(self._items)

    def __contains__(self, message):
        message_id = str(getattr(message, 'id', message))
        return any(str(item.id) == message_id for item in self._items)

    def __repr__(self):
        return '<WorkingMemory {}/{} items>'.format(len(self._items), self.max_items)

    def items(self):
        """ The pinned messages, oldest first (a copy) """
        return list(self._items)

    def ids(self):
        return [str(item.id) for item in self._items]

    def pin(self, message):
        """
            Pins `message` (a `Message`), returning whether it was added : a message already
            pinned is not duplicated (but kept at its original position, the block stays
            byte-identical). Evicts the oldest items beyond `max_items`
        """
        if message in self: return False

        self._items.append(message)
        self._evict()
        return True

    def clear(self):
        """ Empties the scratchpad, returning the evicted messages """
        items, self._items = self._items, []
        return items

    def _evict(self):
        if self.max_items is not None:
            while len(self._items) > self.max_items: self._items.pop(0)

    def _pin_turn(self, message_id):
        """ Pins the user message `message_id` (and its answer with `include_answer`) ; a message
            that is not in the session is ignored """
        message = self.session.get_message(message_id)
        if message is None: return

        self.pin(message)
        if self.include_answer:
            answer = answer_of(self.session, message)
            if answer is not None: self.pin(answer)

    ##############################
    #           Events           #
    ##############################

    def apply_decision(self, decision):
        super().apply_decision(decision)
        if decision.values.get('pin', False): self._pin_turn(decision.message)

    def on_session_close(self, session):
        super().on_session_close(session)
        self.clear()

    def get_selectors(self, turn):
        """ The `working_memory` selector, when the scratchpad holds something (none otherwise :
            the baseline path is then strictly untouched) """
        selectors = super().get_selectors(turn)
        if self._items:
            selector = {'name' : 'last', 'items' : self.items(), 'max_items' : len(self._items)}
            if self.max_length is not None: selector['max_length'] = self.max_length
            selectors['working_memory'] = selector
        return selectors

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        """ Re-pins the messages decided `pin`, in the order the decisions were applied """
        super().load()
        self._items = []
        for decision in self.recorded_decisions():
            if decision.values.get('pin', False): self._pin_turn(decision.message)

    def surface(self):
        return {** super().surface(), 'working_memory' : self.ids()}

    def get_config(self):
        return {
            ** super().get_config(),
            'max_items' : self.max_items,
            'max_length'    : self.max_length,
            'include_answer'    : self.include_answer
        }
