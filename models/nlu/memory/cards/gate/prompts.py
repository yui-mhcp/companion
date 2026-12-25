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
    The texts of the **gate** (`Translation`s, French and English) :
        - `SYSTEM`  : the frame of the questions on the cards and of the confirmations (the `system` section, a jinja
                      template : `gate_agent`)
        - `CARD`    : the question on a card (a single letter) — a `str.format` template : `{people}`, `{agent}`,
                      `{card}`, `{description}`, `{path}`, `{lines}`, `{answers}`
        - `LINE_SYSTEM` / `LINE_QUESTION` / `LINE_ANSWERS` : the frame of the questions on the lines (jinja :
                      `gate_agent`, `gate_statuses`), the question on a line (a single letter, `str.format` : `{people}`,
                      `{card}`, `{level}`, `{description}`, `{line}`, `{answers}`) and its answers
        - `CONFIRM` : the confirmation of a change of status (a single letter) : `{people}`, `{agent}`, `{card}`,
                      `{before}`, `{after}`, `{effect}`
        - `STATUS_LINE` / `DELETED` / `SEALED` : a line before and after a change (a line deleted by the conversation, a
                      line whose card no longer reaches its layer)
        - `ACCESS` / `ANSWERS` / `EFFECTS` : the description of a layer by its access (the criteria of the statuses), the
                      answers of a card, the effect of a change
    An agent may give its own texts (`template` : a task of the prompt templates, or `{key : {lang : text}}`, the keys
    `TEMPLATE_KEYS` : `system`, `card`, `confirm`, the description of a status `access_open`, `access_announced`,
    `unsure`, the answers of a card `answer_open`, `answer_announced`, `answer_private`, `answer_unsure`, the question on a
    line `line_system`, `line_question`, `line_answer_*`) : the gate may speak with its voice and judge with its own
    criteria. `get_prompts(lang, template)` : the texts in `lang`, French for another language.
"""

import logging

from utils.translation import Translation, get_translation

logger = logging.getLogger(__name__)

LANGS   = ('fr', 'en')

SYSTEM  = Translation(
    fr = "Tu es le module de mémoire à long terme {{ gate_agent | elide }}. Tu ne parles à personne. Tu décides de ce {{ gate_agent | elide('que') }} peut montrer de soi dans ses autres conversations.",
    en = 'You are the long-term memory module of {{ gate_agent }}. You talk to no one. You decide what {{ gate_agent }} may show of itself in its other conversations.'
)

ACCESS  = {
    'open'      : Translation(
        fr = "- `{name}` : toutes les conversations la voient. Un trait général de soi (un goût, une préférence, un trait de caractère, une façon d'être) ou une information générale sur le monde, qui ne nomme aucune personne connue.",
        en = '- `{name}`: every conversation sees it. A general trait of oneself (a taste, a preference, a trait of character, a way of being) or a general information on the world, naming no known person.'
    ),
    'announced' : Translation(
        fr = "- `{name}` : les autres conversations savent qu'elle existe et la lisent si on le leur demande. Une information générale qui nomme une personne connue. Jamais une relation ni une habitude partagée.",
        en = '- `{name}`: the other conversations know it exists and read it when asked. A general information naming a known person. Never a relationship nor a shared habit.'
    )
}
UNSURE_STATUS   = Translation(
    fr = "- `unsure` : tu ne sais pas en juger. La ligne reste privée.",
    en = "- `unsure`: you cannot judge it. The line stays private."
)

NONE    = Translation(fr = '(aucune)', en = '(none)')

CARD    = Translation(
    fr = '''Personnes de cette conversation : {people}

{agent} range son identité en fiches. Une fiche :
Fiche : {card}
Description : {description}
Dans : {path}
Ses premières lignes :
{lines}

La question porte sur le thème de la fiche (son nom et sa description), pas sur ses lignes. Chaque ligne sera jugée à part ensuite, et une ligne privée restera privée. Un thème général de soi (des goûts, une personnalité, une apparence, des envies, des avis) peut être vu de toutes les conversations. Un thème qui nomme une personne connue reste sur demande. Un thème intime en lui-même (une relation précise, des fantasmes, des moments vécus ensemble) reste privé.
Son nom et sa description peuvent-ils être vus dans les autres conversations ?
{answers}
Réponds par une seule lettre.''',
    en = '''People of this conversation: {people}

{agent} keeps its identity in cards. A card:
Card: {card}
Description: {description}
In: {path}
Its first lines:
{lines}

The question is about the theme of the card (its name and its description), not about its lines. Each line will be judged apart afterwards, and a private line will stay private. A general theme of oneself (tastes, a personality, an appearance, wishes, opinions) may be seen by every conversation. A theme naming a known person stays on request. A theme intimate in itself (a specific relationship, fantasies, moments lived together) stays private.
May its name and its description be seen in the other conversations?
{answers}
Answer with a single letter.'''
)

CONFIRM = Translation(
    fr = '''Personnes de cette conversation : {people}

Une ligne de l'identité de {agent}, dans la fiche {card}, change de statut.
Avant : {before}
Maintenant : {after}
{effect}
Est-ce juste ?
a) oui
b) non, ne change rien à ce qui est partagé
Réponds par une seule lettre.''',
    en = '''People of this conversation: {people}

A line of the identity of {agent}, in the card {card}, changes its status.
Before: {before}
Now: {after}
{effect}
Is it right?
a) yes
b) no, change nothing of what is shared
Answer with a single letter.'''
)
STATUS_LINE = Translation(fr = '({status}) {line}', en = '({status}) {line}')
DELETED     = Translation(fr = '(supprimée de cette conversation)', en = '(deleted from this conversation)')
SEALED      = Translation(
    fr = "(privée : sa fiche {card} n'est plus partagée à ce niveau)",
    en = '(private: its card {card} is no longer shared at this level)'
)

ANSWERS = {
    'open'      : Translation(fr = 'a) par toutes les conversations (`{name}`)', en = 'a) by every conversation (`{name}`)'),
    'announced' : Translation(fr = 'b) seulement sur demande (`{name}`)', en = 'b) only when asked (`{name}`)'),
    'private'   : Translation(
        fr = "c) jamais : la fiche et ses sous-fiches restent privées",
        en = 'c) never: the card and its sub-cards stay private'
    ),
    'unsure'    : Translation(fr = 'd) je ne sais pas', en = "d) I don't know")
}

LINE_SYSTEM = Translation(
    fr = r'''Tu es le module de mémoire à long terme {{ gate_agent | elide }}. Tu ne parles à personne. Tu décides de ce {{ gate_agent | elide('que') }} peut montrer de soi dans ses autres conversations.

# Ta tâche

On te montre une ligne de l'identité {{ gate_agent | elide }}, écrite dans une conversation privée. Les autres conversations {{ gate_agent | elide }} ne voient que ce qui est partagé. Les statuts :
{{ gate_statuses }}
- privé : seule cette conversation la voit.
Tu réponds par une seule lettre, parmi les choix proposés.

# Règles

1. Une personne connue est quelqu'un que {{ gate_agent }} connaît personnellement : une personne de cette conversation, un proche, un ami. Une figure publique (un artiste, un auteur, une personnalité) n'en est pas une.
2. Une ligne centrée sur une autre personne reste privée.
3. Une ligne sur la relation avec quelqu'un, une habitude partagée ou un moment vécu ensemble reste privée, même si elle ne nomme personne. Une date, un projet commun, un cadeau ou un choix fait ensemble le trahissent souvent.
4. Une ligne générale qui nomme une personne connue va au plus dans le statut des informations sur demande.
5. Si une ligne manque de contexte pour en juger, réponds « je ne sais pas ». Elle restera privée. Une ligne manque de contexte quand elle se compare à la vie d'une autre personne, ou quand elle renvoie à une scène qu'elle ne décrit pas (« son équivalent de… », « contrairement à… »).''',
    en = r'''You are the long-term memory module of {{ gate_agent }}. You talk to no one. You decide what {{ gate_agent }} may show of itself in its other conversations.

# Your task

You are shown a line of the identity of {{ gate_agent }}, written in a private conversation. The other conversations of {{ gate_agent }} only see what is shared. The statuses:
{{ gate_statuses }}
- private: only this conversation sees it.
You answer with a single letter, among the choices offered.

# Rules

1. A known person is someone {{ gate_agent }} knows personally: a person of this conversation, a relative, a friend. A public figure (an artist, an author, a celebrity) is not one.
2. A line centred on another person stays private.
3. A line about the relationship with someone, a shared habit or a moment lived together stays private, even when it names no one. A date, a common project, a gift or a choice made together often gives it away.
4. A general line naming a known person goes at most into the status of the information given on request.
5. If a line lacks the context to judge it, answer « I don't know ». It will stay private. A line lacks context when it compares itself to the life of another person, or when it refers to a scene it does not describe (« its equivalent of… », « unlike… »).'''
)

LINE_QUESTION   = Translation(
    fr = '''Personnes de cette conversation : {people}

Fiche : {card} ({level})
Description : {description}

Ligne : {line}
Quel statut pour cette ligne ?
{answers}
Réponds par une seule lettre.''',
    en = '''People of this conversation: {people}

Card: {card} ({level})
Description: {description}

Line: {line}
Which status for this line?
{answers}
Answer with a single letter.'''
)

LINE_ANSWERS    = {
    'open'      : Translation(fr = 'a) `{name}` : toutes les conversations la voient', en = 'a) `{name}`: every conversation sees it'),
    'announced' : Translation(fr = 'b) `{name}` : seulement sur demande', en = 'b) `{name}`: only when asked'),
    'private'   : Translation(fr = 'c) privée : seule cette conversation la voit', en = 'c) private: only this conversation sees it'),
    'unsure'    : Translation(fr = 'd) je ne sais pas (elle reste privée)', en = "d) I don't know (it stays private)")
}

EFFECTS = {
    'add'       : Translation(
        fr = 'La ligne sera montrée dans les autres conversations (`{layer}`).',
        en = 'The line will be shown in the other conversations (`{layer}`).'
    ),
    'move'      : Translation(
        fr = "La ligne d'avant sera remplacée par celle-ci, dans `{layer}`.",
        en = 'The line before will be replaced by this one, in `{layer}`.'
    ),
    'retire'    : Translation(
        fr = "La ligne d'avant ne sera plus montrée dans les autres conversations.",
        en = 'The line before will no longer be shown in the other conversations.'
    )
}

TEMPLATE_KEYS   = (
    'system', 'card', 'confirm', 'access_open', 'access_announced', 'unsure', 'answer_open', 'answer_announced',
    'answer_private', 'answer_unsure', 'line_system', 'line_question', 'line_answer_open', 'line_answer_announced',
    'line_answer_private', 'line_answer_unsure'
)

class GatePrompts:
    """ The texts of the gate in one language (see the module docstring) """
    def __init__(self, lang, template = None):
        self.lang   = lang
        self.system = get_translation(SYSTEM, lang)
        self.card   = get_translation(CARD, lang)
        self.confirm    = get_translation(CONFIRM, lang)
        self.none   = get_translation(NONE, lang)
        self.status_line    = get_translation(STATUS_LINE, lang)
        self.deleted    = get_translation(DELETED, lang)
        self.sealed     = get_translation(SEALED, lang)
        self.unsure_status  = get_translation(UNSURE_STATUS, lang)
        self.access = {access : get_translation(text, lang) for access, text in ACCESS.items()}
        self.answers    = {key : get_translation(text, lang) for key, text in ANSWERS.items()}
        self.line_system    = get_translation(LINE_SYSTEM, lang)
        self.line_question  = get_translation(LINE_QUESTION, lang)
        self.line_answers   = {key : get_translation(text, lang) for key, text in LINE_ANSWERS.items()}
        self.effects    = {key : get_translation(text, lang) for key, text in EFFECTS.items()}
        self.template   = None
        if template is not None: self._apply(template)

    def _apply(self, template):
        """ The texts of `template` replacing the default ones, in the language of the prompts if it has it """
        if isinstance(template, str):
            from ....prompts import get_task_templates

            texts = get_task_templates(template)
            if not texts: raise ValueError('No prompt template is registered for the task {!r}'.format(template))
        elif isinstance(template, dict):
            texts = {key : value.to_dict() if isinstance(value, Translation) else dict(value) for key, value in template.items()}
        else:
            raise ValueError('A template is a task name or `{{key : {{lang : text}}}}`, got {!r}'.format(template))
        unknown = set(texts) - set(TEMPLATE_KEYS)
        if unknown: raise ValueError('Unknown key(s) of a gate template : {} (expected {})'.format(sorted(unknown), TEMPLATE_KEYS))
        for key, values in texts.items():
            if self.lang in values: self._set(key, values[self.lang])
            else: logger.warning('The gate template has no `{}` text in {} : the default one is used'.format(key, self.lang))
        self.template = template if isinstance(template, str) else ''

    def _set(self, key, text):
        """ The text of the template key `key` (see `TEMPLATE_KEYS`) """
        if key.startswith('line_answer_'):  self.line_answers[key[len('line_answer_') :]] = text
        elif key.startswith('access_'): self.access[key[len('access_') :]] = text
        elif key.startswith('answer_'): self.answers[key[len('answer_') :]] = text
        elif key == 'unsure':           self.unsure_status = text
        else:                           setattr(self, key, text)

def get_prompts(lang = None, template = None):
    """ The `GatePrompts` of `lang` (French for another language), with the texts of `template` """
    return GatePrompts(lang if lang in LANGS else 'fr', template = template)
