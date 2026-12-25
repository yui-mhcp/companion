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

""" The **v0** prompts of the turn classifier, frozen (``prompts_turn_classifier`` of
``models/nlu/prompts/templates/{fr,en}.py`` before the questions moved into their memories) :
the reference of the byte-identity test (``test_classifier.py``). Never edit them. """

from utils import dedent

V0_SYSTEM_FORMAT = {
    'fr'    : dedent("""
        {{- "Tu es le module de triage mémoire de " + (classifier_agent_name or "Assistant") + ", une compagne IA. Tu ne réponds pas à " -}}
        {{- "l'utilisateur : tu classes le dernier échange, et tu réponds uniquement par un chiffre." -}}
    """),
    'en'    : dedent("""
        {{- "You are the memory triage module of " + (classifier_agent_name or "Assistant") + ", an AI companion. You do not answer the " -}}
        {{- "user: you classify the latest exchange, and you answer with a single digit only." -}}
    """)
}

V0_FORMAT = {
    'fr'    : dedent("""
        {%- set agent = classifier_agent_name or "Assistant" -%}
        {%- if classifier_history -%}
            {{- "Échanges précédents :\n" -}}
            {%- for m in classifier_history -%}
                {{- ("Utilisateur : " if m['role'] == 'user' else agent + " : ") + m['text']|trim + "\n" -}}
            {%- endfor -%}
            {{- "\n" -}}
        {%- endif -%}
        {{- "Dernier échange :\nUtilisateur : " + text|trim + "\n" -}}
        {%- if classifier_answer -%}
            {{- agent + " : " + classifier_answer|trim + "\n" -}}
        {%- endif -%}
        {%- if classifier_question == 'pin' -%}
            {{- "\nQuestion : dans son dernier message, l'utilisateur confie-t-il quelque chose à garder sous la main pour la suite de cette session ? Oui seulement si :\n" -}}
            {{- "  a) il demande de retenir, noter ou garder une information (« retiens », « note bien », « n'oublie pas ») ;\n" -}}
            {{- "  b) il pose une contrainte ou une consigne que " + agent + " devra respecter dans la suite (allergie, régime, interdit, règle à suivre) ;\n" -}}
            {{- "  c) il donne un identifiant arbitraire qu'il voudra retrouver (code, mot de passe, numéro de suivi, de place ou de réservation, référence), même sans demander de le retenir.\n" -}}
            {{- "Non pour : les détails ou faits personnels qui servent au sujet en cours, une préférence, un projet ou une liste de choses à faire simplement mentionnés, une question, un avis, ou le verbe « retenir » employé dans un autre sens.\n" -}}
            {{- "Non, toujours, quand l'utilisateur redemande une information déjà donnée (« c'était quoi le code ? », « rappelle-moi… ») : il cherche l'information, il ne la confie pas.\n" -}}
            {{- "\nRéponds par un seul chiffre : 1 = oui, 0 = non. Si le message correspond à a), b) ou c) mais que tu hésites, réponds 1." -}}
        {%- elif classifier_question == 'new_topic' -%}
            {{- "\nQuestion : le dernier message de l'utilisateur ouvre-t-il un nouveau sujet, sans rapport avec les échanges précédents ? Un retour à un sujet plus ancien compte comme nouveau sujet.\n" -}}
            {{- "Ne sont pas un nouveau sujet : une suite, une précision ou un autre aspect du même sujet, ni une information ou une consigne confiée en passant (un code, une demande de retenir quelque chose).\n" -}}
            {{- "\nRéponds par un seul chiffre : 1 = oui, 0 = non." -}}
        {%- else -%}
            {{- "\nDeux questions sur le dernier message de l'utilisateur :\n" -}}
            {{- "- RETENIR : l'utilisateur y confie-t-il quelque chose à garder sous la main pour la suite de cette session ? Oui seulement si :\n" -}}
            {{- "  a) il demande de retenir, noter ou garder une information (« retiens », « note bien », « n'oublie pas ») ;\n" -}}
            {{- "  b) il pose une contrainte ou une consigne que " + agent + " devra respecter dans la suite (allergie, interdit, règle à suivre) ;\n" -}}
            {{- "  c) il donne un identifiant arbitraire qu'il voudra retrouver (code, mot de passe, numéro, référence).\n" -}}
            {{- "  Non pour : les détails ou faits personnels qui servent au sujet en cours, une préférence ou un projet simplement mentionnés, une question, un avis, une demande de rappel d'une chose déjà dite, ou le verbe « retenir » employé dans un autre sens.\n" -}}
            {{- "- SUJET : ouvre-t-il un nouveau sujet, sans rapport avec les échanges précédents (un retour à un sujet plus ancien compte comme nouveau sujet) ? Une suite, une précision ou un autre aspect du même sujet n'est pas un nouveau sujet. Sans échanges précédents, le sujet ne change pas.\n" -}}
            {{- "\nRéponds par un seul chiffre :\n" -}}
            {{- "1 = rien à retenir, même sujet\n" -}}
            {{- "2 = à retenir, même sujet\n" -}}
            {{- "3 = rien à retenir, nouveau sujet\n" -}}
            {{- "4 = à retenir, nouveau sujet\n" -}}
            {{- "Si le message correspond à a), b) ou c) mais que tu hésites, choisis de retenir." -}}
        {%- endif -%}
    """),
    'en'    : dedent("""
        {%- set agent = classifier_agent_name or "Assistant" -%}
        {%- if classifier_history -%}
            {{- "Previous exchanges:\n" -}}
            {%- for m in classifier_history -%}
                {{- ("User: " if m['role'] == 'user' else agent + ": ") + m['text']|trim + "\n" -}}
            {%- endfor -%}
            {{- "\n" -}}
        {%- endif -%}
        {{- "Latest exchange:\nUser: " + text|trim + "\n" -}}
        {%- if classifier_answer -%}
            {{- agent + ": " + classifier_answer|trim + "\n" -}}
        {%- endif -%}
        {%- if classifier_question == 'pin' -%}
            {{- "\nQuestion: in their latest message, does the user entrust something to keep at hand for the rest of this session? Yes only if:\n" -}}
            {{- "  a) they ask to remember, note or keep a piece of information (“remember”, “note that”, “don't forget”);\n" -}}
            {{- "  b) they set a constraint or an instruction " + agent + " will have to respect later on (allergy, diet, something forbidden, a rule to follow);\n" -}}
            {{- "  c) they give an arbitrary identifier they will want back (code, password, tracking, seat or booking number, reference), even without asking to remember it.\n" -}}
            {{- "No for: details or personal facts that serve the current topic, a preference, a plan or a to-do list merely mentioned, a question, an opinion, or the verb “remember” used in another sense.\n" -}}
            {{- "Always no when the user asks back for information already given (“what was the code?”, “remind me…”): they are looking for the information, not entrusting it.\n" -}}
            {{- "\nAnswer with a single digit: 1 = yes, 0 = no. If the message matches a), b) or c) but you hesitate, answer 1." -}}
        {%- elif classifier_question == 'new_topic' -%}
            {{- "\nQuestion: does the user's latest message open a new topic, unrelated to the previous exchanges? Going back to an older topic counts as a new topic.\n" -}}
            {{- "Not a new topic: a follow-up, a precision or another aspect of the same topic, nor a piece of information or an instruction entrusted in passing (a code, a request to remember something).\n" -}}
            {{- "\nAnswer with a single digit: 1 = yes, 0 = no." -}}
        {%- else -%}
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
        {%- endif -%}
    """)
}
