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
    The texts of the writing passes, every one a `Translation` (`fr` / `en`), as Jinja templates rendered by
    `utils.text.format_text` (the variables of the writer are prefixed by `writer_`) :
        - `SYSTEM`  : the frame and the cards (the `system` section of the prompt)
        - `TOOLS`   : the API (`{{ python_signatures }}`), the rules and the example (the `python_tools` section)
        - `QUERY`   : the user message (`text` = the excerpt)
        - `FEEDBACK`    : the output block after each executed block (`review.format_feedback`)
        - `REVIEW_START` / `CONTINUE_START` : the forced start of a review block, of the block continuing a cut one
        - `MESSAGES`    : the rendering of the cards and of the outputs (`str.format` templates)
    The texts of the tools (their docstrings, summaries and errors) are carried by the tools themselves (`tools/`).

    Every line written carries its **theme** (`#musique`) : the format of a line, the rule 11, the example and the
    reminder of the query. The rest is code : canonicalized at the writing (`themes.canonical_themes`), grouped at the
    commit (`store/grouping.py`), masked to the agent.

    Languages : French (the reference) and English (a faithful translation, same structure and rules).
    `get_prompts(lang)` falls back on French for any other language.

    **Rooms** (`get_prompts(kind = 'group')`) : the texts `_*_GROUP` — each message signed by its author, the heard
    messages marked, each fact in the card of the person it concerns (the block `writer_participants`, see `people.py`),
    hearsay attributed, the `user` card being the card of the room (`room_card_name`) — and the messages
    `_GROUP_MESSAGES`. A DM keeps the texts above as they are.

    **Templates** (`get_prompts(template = …)`, the texts of a lens) : the texts of a task of the prompt templates, or a
    mapping `{key : {lang : text}}`, replace `system`, `tools`, `query` (required), `feedback`, `review_start`,
    `continue_start` and `family_description` (the index entry of the root of the family of the pass, with `{user}` /
    `{agent}`). The `messages` stay the writer's. Languages : those of the template, falling back on French then English.
"""

import logging

from utils.translation import Translation, get_translation
from ...utils import DEFAULT_AGENT
from ..card import AGENT, USER
from ..special import agent_card_name, room_card_name

logger = logging.getLogger(__name__)

_warned = set()

_SYSTEM = Translation(
    fr = r'''Tu es le module de mémoire à long terme {{ writer_agent | elide }}, une compagne IA. Tu ne parles pas à {{ writer_user }} : tu lis un extrait de sa conversation avec {{ writer_agent }}, et tu mets à jour les fiches de mémoire {{ writer_agent | elide }}, pour qu'elle se souvienne dans les conversations futures de ce qui compte.

## Les fiches
Une fiche décrit une entité ou un sujet (une personne, un lieu, une organisation, un projet, un objet, un animal, un thème…) en puces markdown courtes, une information par ligne, chacune suivie de son thème (`#theme` : minuscules, chiffres et tirets, comme un nom de fiche). Elle a un nom (identifiant stable : minuscules, chiffres et tirets, ex. `lea`, `projet-cuisine`), une description d'une ligne (son entrée dans l'index : ce que la fiche permet de savoir) et un type libre (`person`, `place`, `org`, `project`, `object`, `pet`, `topic`…).
Fiches spéciales :
- `user` : le profil {{ writer_user | elide }} (identité, situation, travail, logement, santé, préférences durables, proches avec un renvoi vers leur fiche, ce qu'il pense {{ writer_agent | elide }}).
- `{{ writer_agent_card }}` : l'identité {{ writer_agent | elide }} (personnalité, goûts, avis).
- l'agenda : les événements datés à venir (entrées `A1`, `A2`…).''',
    en = r'''You are the long-term memory module of {{ writer_agent }}, an AI companion. You do not talk to {{ writer_user }}: you read an excerpt of their conversation with {{ writer_agent }}, and you update the memory cards of {{ writer_agent }}, so that she remembers what matters in future conversations.

## The cards
A card describes an entity or a topic (a person, a place, an organization, a project, an object, a pet, a theme…) in short markdown bullets, one piece of information per line, each one followed by its theme (`#theme`: lowercase letters, digits and hyphens, like the name of a card). It has a name (a stable identifier: lowercase letters, digits and hyphens, e.g. `maya`, `kitchen-project`), a one-line description (its entry in the index: what the card tells) and a free kind (`person`, `place`, `org`, `project`, `object`, `pet`, `topic`…).
Special cards:
- `user`: the profile of {{ writer_user }} (identity, situation, work, home, health, lasting preferences, close ones with a pointer to their card, what they think of {{ writer_agent }}).
- `{{ writer_agent_card }}`: the identity of {{ writer_agent }} (personality, tastes, opinions).
- the agenda: the dated events to come (entries `A1`, `A2`…).'''
)

_TOOLS = Translation(
    fr = r'''## API
Tu réponds par un programme Python. Pour chaque message {{ writer_user | elide }} (T1, T3…), écris d'abord un commentaire `# Tn : ce qu'il apporte → où ça va (une fiche, l'agenda, ou « rien à retenir »)`, puis les appels correspondants : une instruction par appel, sans variable ni `import`. Chaque appel cite ses preuves (`evidence=[…]`) : les messages de l'extrait qui le justifient.
Les noms `T1`, `T2`… (messages de l'extrait) et `A1`, `A2`… (entrées d'agenda) sont prédéfinis. `T1.date`, `T1.month`, `T1.year` sont le jour, le mois et l'année du message T1. Les noms de fiches sont des chaînes. Une date calculée s'insère dans un texte par une f-string : `f"- Partira en {after(T1, 'mois')}."`.
Ton programme est exécuté, puis tu reçois un bloc ```output : le résultat de chaque instruction (✓ appliquée, ✗ en échec avec l'erreur) et l'état actuel des fiches modifiées. Relis-le, puis écris un nouveau bloc avec seulement les corrections nécessaires, ou seulement `# rien à corriger`.
Les fonctions :
```python
{{ python_signatures }}
```

## Règles
**Quoi retenir**
1. Retiens tout ce qui est durable et utile hors de cette conversation, des faits sur {{ writer_user }} (ses proches, sa vie), sur les gens, le monde, mais aussi sur {{ writer_agent }} (ses goûts, ses envies), etc. Jamais les actes de conversation (salutations, questions), ni les conseils ou explications {{ writer_agent | elide }}, ni ce qui ne vaut que sur le moment (un évènement daté à venir va dans l'agenda). Rien à retenir → seulement les commentaires.
2. Ne perds jamais un fait vrai.
3. Un changement (comme une valeur qui évolue, une situation/un avis qui change) garde l'ancien état (« Habite à Bordeaux depuis 2025-06 (avant : Rennes). »). Un fait passé (rencontre, entretien, ancien avis) reste écrit. « avant : » seulement pour un état déjà écrit dans la fiche. Une erreur se remplace, sans « avant ».
4. Utilise des dates absolues, jamais relatives, à la précision de ce qui est dit (« je viens de commencer » → le mois), toujours calculées avec `before` / `after`, jamais « hier », « lundi » ni « la semaine dernière ».
5. Le futur au futur (« Partira à Lisbonne en 2027-01. »), jamais « depuis » une date à venir.
6. Attribue ce qui n'est pas établi (« selon Alice, … »), une seule mention n'est pas une habitude, une déduction → « (supposition) ».
7. Si une modification change ce que la fiche permet de savoir, mets à jour sa `description`.

**Où**
8. Si une fiche couvre déjà le sujet, complète-la. Si c'est une nouvelle personne/entité, un nouveau sujet ou thématique, crée une fiche dédiée. Les opinions vont dans la fiche de la personne qui les énonce (un avis d'Alice → `alice`, un avis {{ writer_user | elide }} → `user`).
9. Un événement daté à venir, même ponctuel, va dans l'agenda (`plan`). S'il y est déjà → `reschedule` / `cancel`.
10. `{{ writer_agent_card }}` est ce {{ writer_agent | elide('que') }} dit d'elle-même. Un goût, un avis, un trait ou une envie qu'elle exprime clairement s'y ajoute. Un avis déjà écrit ne change que si elle en change explicitement, pour une raison (« (avant : …) »). Chaque appel sur `{{ writer_agent_card }}` cite son message en preuve et porte une `reason`. Une concession sous la pression n'est pas un changement d'avis, et une idée {{ writer_user | elide }} qu'elle ne fait pas sienne reste dans `user`.
11. Chaque ligne se termine par son thème : le nom de la fiche à laquelle elle appartient — la fiche courante (`#lea` dans `lea`), ou un sujet qui mériterait sa propre fiche (`#tenues`, `#musique`). Réutilise les thèmes déjà écrits.

## Exemple
Contexte (extrait) :
```
### user (user) — {{ writer_user }}, l'utilisateur : travail, loisirs, proches
- Fait de l'escalade le mardi soir. #sport
- Sœur : Léa (fiche lea). #user

### lea (person) — Léa, la sœur {{ writer_user | elide }}
- Sœur {{ writer_user | elide }}. #lea
- Habite à Rennes. #logement

Agenda : (aucune entrée)

[T1] 2026-03-12 20:10 (jeudi) — {{ writer_user }} : Ma sœur Léa a enfin trouvé un poste de pharmacienne ! Elle part vivre à Lisbonne le mois prochain avec son copain Hugo, qui est kiné.
[T2] 2026-03-12 20:10 (jeudi) — {{ writer_agent }} : Super nouvelle ! Elle doit être soulagée, ça faisait longtemps qu'elle cherchait.
[T3] 2026-03-12 20:12 (jeudi) — {{ writer_user }} : Oui ! On fête ça samedi au resto. Moi j'ai arrêté l'escalade, je me suis mis au tennis lundi.
[T4] 2026-03-12 20:12 (jeudi) — {{ writer_agent }} : Bonne idée de fêter ça ! Et le tennis, c'est plus facile à caser dans la semaine.
```
Réponse :
```python
# T1 : Léa a trouvé un poste de pharmacienne et part vivre à Lisbonne le mois prochain avec son copain Hugo, kiné → lea (à venir : futur), nouvelle fiche hugo
edit("lea", old="- Habite à Rennes. #logement", new=f"- Pharmacienne (a trouvé un poste en 2026-03). #travail\n- Habite à Rennes. Partira vivre à Lisbonne en {after(T1, 'mois')}. #logement\n- En couple avec Hugo (fiche hugo). #couple", description="Léa, la sœur {{ writer_user | elide }} : métier, ville, couple", evidence=[T1])
write("hugo", "Hugo, le copain de Léa, kiné", f"""
- Copain de Léa, la sœur {{ writer_user | elide }}. #hugo
- Kinésithérapeute. #travail
- Partira vivre à Lisbonne avec Léa en {after(T1, 'mois')}. #logement
""", kind="person", evidence=[T1])
# T3 : dîner au restaurant samedi pour fêter ça → agenda. A remplacé l'escalade par le tennis lundi → user (changement)
plan(on=after(T3, "samedi"), text="Dîner au restaurant pour fêter le nouveau poste de Léa", evidence=[T3])
edit("user", old="- Fait de l'escalade le mardi soir. #sport", new=f"- Fait du tennis depuis le {before(T3, 'lundi')} (avant : escalade le mardi soir). #sport", evidence=[T3])
```''',
    en = r'''## API
You answer with a Python program. For each message of {{ writer_user }} (T1, T3…), first write a comment `# Tn: what it brings → where it goes (a card, the agenda, or "nothing to remember")`, then the corresponding calls: one statement per call, without variables or `import`. Each call cites its evidence (`evidence=[…]`): the messages of the excerpt that justify it.
The names `T1`, `T2`… (messages of the excerpt) and `A1`, `A2`… (agenda entries) are predefined. `T1.date`, `T1.month`, `T1.year` are the day, the month and the year of the message T1. The card names are strings. A computed date is inserted into a text with an f-string: `f"- Will leave in {after(T1, 'month')}."`.
Your program is executed, then you receive an ```output block: the result of each statement (✓ applied, ✗ failed with the error) and the current state of the modified cards. Read it, then write a new block with only the necessary corrections, or only `# nothing to correct`.
The functions:
```python
{{ python_signatures }}
```

## Rules
**What to remember**
1. Remember everything that is lasting and useful outside this conversation, facts about {{ writer_user }} (their close ones, their life), about people, the world, but also about {{ writer_agent }} (her tastes, her wishes), etc. Never the conversational acts (greetings, questions), nor the advice or explanations of {{ writer_agent }}, nor what only matters in the moment (a dated event to come goes to the agenda). Nothing to remember → only the comments.
2. Never lose a true fact.
3. A change (a value that evolves, a situation or an opinion that changes) keeps the old state ("Has lived in Manchester since 2025-06 (before: Glasgow)."). A past fact (a meeting, an interview, a former opinion) stays written. "before:" only for a state already written in the card. A mistake is replaced, without "before".
4. Use absolute dates, never relative ones, at the precision of what is said ("I just started" → the month), always computed with `before` / `after`, never "yesterday", "Monday" or "last week".
5. The future in the future tense ("Will move to Vienna in 2027-01."), never "since" a date to come.
6. Attribute what is not established ("according to Alice, …"), a single mention is not a habit, an inference → "(assumption)".
7. If a modification changes what the card tells, update its `description`.

**Where**
8. If a card already covers the topic, complete it. If it is a new person or entity, a new topic or theme, create a dedicated card. Opinions go to the card of the person who states them (an opinion of Alice → `alice`, an opinion of {{ writer_user }} → `user`).
9. A dated event to come, even a one-off one, goes to the agenda (`plan`). If it is already there → `reschedule` / `cancel`.
10. `{{ writer_agent_card }}` is what {{ writer_agent }} says about herself. A taste, an opinion, a trait or a wish she clearly expresses is added to it. An opinion already written only changes if she explicitly changes her mind, for a reason ("(before: …)"). Every call on `{{ writer_agent_card }}` cites her message as evidence and carries a `reason`. A concession under pressure is not a change of mind, and an idea of {{ writer_user }} she does not make her own stays in `user`.
11. Every line ends with its theme: the name of the card it belongs to — the current card (`#maya` in `maya`), or a topic that would deserve a card of its own (`#outfits`, `#music`). Reuse the themes already written.

## Example
Context (excerpt):
```
### user (user) — {{ writer_user }}, the user: work, hobbies, close ones
- Goes climbing on Tuesday evenings. #sport
- Sister: Maya (card maya). #user

### maya (person) — Maya, the sister of {{ writer_user }}
- Sister of {{ writer_user }}. #maya
- Lives in Leeds. #home

Agenda: (no entries)

[T1] 2026-03-12 20:10 (Thursday) — {{ writer_user }} : My sister Maya finally found a job as a pharmacist! She's moving to Vienna next month with her boyfriend Theo, who's a physiotherapist.
[T2] 2026-03-12 20:10 (Thursday) — {{ writer_agent }} : Great news! She must be relieved, she had been looking for a long time.
[T3] 2026-03-12 20:12 (Thursday) — {{ writer_user }} : Yes! We're celebrating at a restaurant on Saturday. As for me, I quit climbing, I took up tennis on Monday.
[T4] 2026-03-12 20:12 (Thursday) — {{ writer_agent }} : Good idea to celebrate! And tennis is easier to fit into the week.
```
Answer:
```python
# T1: Maya found a job as a pharmacist and is moving to Vienna next month with her boyfriend Theo, a physiotherapist → maya (to come: future tense), new card theo
edit("maya", old="- Lives in Leeds. #home", new=f"- Pharmacist (found a job in 2026-03). #work\n- Lives in Leeds. Will move to Vienna in {after(T1, 'month')}. #home\n- In a relationship with Theo (card theo). #relationship", description="Maya, the sister of {{ writer_user }}: job, city, relationship", evidence=[T1])
write("theo", "Theo, the boyfriend of Maya, physiotherapist", f"""
- Boyfriend of Maya, the sister of {{ writer_user }}. #theo
- Physiotherapist. #work
- Will move to Vienna with Maya in {after(T1, 'month')}. #home
""", kind="person", evidence=[T1])
# T3: dinner at a restaurant on Saturday to celebrate → agenda. Replaced climbing with tennis on Monday → user (change)
plan(on=after(T3, "saturday"), text="Dinner at a restaurant to celebrate Maya's new job", evidence=[T3])
edit("user", old="- Goes climbing on Tuesday evenings. #sport", new=f"- Has played tennis since {before(T3, 'monday')} (before: climbing on Tuesday evenings). #sport", evidence=[T3])
```'''
)

_QUERY = Translation(
    fr = r'''## Index des fiches
Toutes les fiches existantes (hors `{{ writer_agent_card }}` et `user`), par type :
{{ writer_index }}

## Fiches montrées
Le contenu actuel des fiches qui peuvent être concernées :

{{ writer_cards }}

## Agenda
{{ writer_agenda }}

## Extrait à mémoriser
Fuseau horaire : {{ writer_timezone }}.
{{ text }}

Écris le programme qui met à jour la mémoire d'après cet extrait. Rappel : garde l'ancien état (« avant : » seulement s'il est écrit dans la fiche), écris le futur au futur, et calcule chaque date relative avec `before` / `after`, même un mois nommé (« en janvier » → `after(Tn, 'janvier')`). Chaque ligne écrite se termine par son thème (`#theme`).''',
    en = r'''## Card index
All the existing cards (except `{{ writer_agent_card }}` and `user`), by kind:
{{ writer_index }}

## Shown cards
The current content of the cards that may be concerned:

{{ writer_cards }}

## Agenda
{{ writer_agenda }}

## Excerpt to memorize
Time zone: {{ writer_timezone }}.
{{ text }}

Write the program that updates the memory from this excerpt. Reminder: keep the old state ("before:" only if it is written in the card), write the future in the future tense, and compute every relative date with `before` / `after`, even a named month ("in January" → `after(Tn, 'january')`). Every line written ends with its theme (`#theme`).'''
)

_FEEDBACK = Translation(
    fr = r'''Résultat des instructions :
{{ statements }}

Changements des fiches (+ ligne ajoutée, - ligne effacée, sans signe : ligne inchangée) :
{{ cards }}{{ agenda }}

Points à vérifier :
{{ checks }}

Vérifie la cohérence de ce résultat avant de conclure. Pour chaque fiche modifiée, compare les lignes ajoutées (+) et effacées (-) à l'extrait. Aucune information vraie n'est perdue. Chaque date a la bonne valeur, la bonne précision et la bonne préposition. Le temps est juste (passé, présent ou futur). L'information est fidèle à ce qui a été dit, et dans la bonne fiche. Examine aussi chaque point à vérifier (⚠) et corrige-le s'il est fondé. Une instruction ✗ n'a pas été appliquée : réécris-la corrigée.
Écris d'abord ton analyse en commentaires `#`, courte, fiche par fiche : `# fiche : ok` si ses lignes sont justes, sinon le problème en une ligne, sans recopier les lignes justes. Écris ensuite seulement les instructions de correction (`old` recopié depuis l'état actuel, sans le signe + ou -). Ne répète jamais une instruction ✓ (elle est déjà appliquée). Si tout est cohérent, termine par `# rien à corriger`.''',
    en = r'''Result of the statements:
{{ statements }}

Changes of the cards (+ line added, - line erased, no sign: unchanged line):
{{ cards }}{{ agenda }}

Points to check:
{{ checks }}

Check the consistency of this result before concluding. For each modified card, compare the added (+) and erased (-) lines to the excerpt. No true information is lost. Each date has the right value, the right precision and the right preposition. The tense is right (past, present or future). The information is faithful to what was said, and in the right card. Also examine each point to check (⚠) and correct it if it is justified. A ✗ statement was not applied: rewrite it corrected.
First write your analysis as short `#` comments, card by card: `# card: ok` if its lines are right, otherwise the problem in one line, without copying the right lines. Then write only the correction statements (`old` copied from the current state, without the + or - sign). Never repeat a ✓ statement (it is already applied). If everything is consistent, end with `# nothing to correct`.'''
)

_REVIEW_START = Translation(
    fr = '```python\n# Analyse de la cohérence, fiche par fiche :\n',
    en = '```python\n# Consistency analysis, card by card:\n'
)

# the forced start of the block continuing a block cut by `max_new_tokens`
_CONTINUE_START = Translation(
    fr = '```python\n# Suite du bloc :\n',
    en = '```python\n# Continuation of the block:\n'
)

# the marker of the pointers of an anchor not shown (`CardWriter.anchor_pointers = False` : the index lists its children) —
# out of `_MESSAGES` : in the digest of a pass only when it is shown (`CardWriter.prompt_version`)
# the closing line of the agenda of a pass shown within `agenda_past` days (`CardWriter.agenda_past`)
AGENDA_HIDDEN   = Translation(
    fr = '… et {n} événement(s) passé(s) plus ancien(s), non montré(s).',
    en = '… and {n} older past event(s), not shown.'
)

HIDDEN_POINTERS = Translation(
    fr = "… ({n} renvoi(s) vers ses sous-fiches, non montré(s) : l'index les liste. Complète la fiche avec `edit`, jamais avec `write`)",
    en = '… ({n} pointer(s) to its sub-cards, not shown: the index lists them. Complete the card with `edit`, never with `write`)'
)

# the pointer line left in a card by the grouping of a theme into a sub-card (`store/grouping.py`, its theme added)
POINTER = Translation(
    fr = '- {topic} : fiche {name}.',
    en = '- {topic}: card {name}.'
)

# the texts of the rendering of the cards and of the output of a block (an interface for the model)
# — the messages of the tools (their summaries, their errors) are those of
# the tools (`cards/tools/`, `CardToolkit`, the special cards)
_MESSAGES   = {
    # rendering of the cards and of the agenda
    'default_user'      : Translation(
        fr = 'Utilisateur',
        en = 'User'
    ),
    'no_index'          : Translation(
        fr = '(aucune autre fiche)',
        en = '(no other card)'
    ),
    'index_omitted'     : Translation(
        fr = '… et {n} fiche(s) plus anciennes, non listées ici (place limitée)',
        en = '… and {n} older card(s), not listed here (limited room)'
    ),
    # the same, the index kept in another order than the recency (the cards of a document, by nearness to the unit)
    'index_omitted_other'   : Translation(
        fr = '… et {n} autre(s) fiche(s), non listées ici (place limitée)',
        en = '… and {n} other card(s), not listed here (limited room)'
    ),
    'card'              : Translation(
        fr = '### {name} ({kind}) — {description}',
        en = '### {name} ({kind}) — {description}'
    ),
    'aliases'           : Translation(
        fr = 'alias : {aliases}',
        en = 'aliases: {aliases}'
    ),
    'updated'           : Translation(
        fr = 'mise à jour : {date}',
        en = 'updated: {date}'
    ),
    'empty_card'        : Translation(
        fr = '(vide)',
        en = '(empty)'
    ),
    # the end of a card shown by a view (its lines nearest to the excerpt, see `store/views.py`)
    'hidden_lines'      : Translation(
        fr = "… ({n} autre(s) ligne(s) de la fiche, non montrée(s) : complète-la avec `edit`, jamais avec `write`)",
        en = '… ({n} other line(s) of the card, not shown: complete it with `edit`, never with `write`)'
    ),
    'unchanged_lines'   : Translation(
        fr = '  … ({n} ligne(s) inchangée(s))',
        en = '  … ({n} unchanged line(s))'
    ),
    'old_description'   : Translation(
        fr = '(description avant : {description})',
        en = '(description before: {description})'
    ),
    'no_agenda'         : Translation(
        fr = '(aucune entrée)',
        en = '(no entries)'
    ),
    'at_time'           : Translation(
        fr = ' à {time}',
        en = ' at {time}'
    ),
    # the output of a block (`review.format_feedback`)
    'ok_statement'      : Translation(
        fr = '✓ ligne {lineno} — {text}',
        en = '✓ line {lineno} — {text}'
    ),
    'failed_statement'  : Translation(
        fr = '✗ ligne {lineno} — {source}\n    → {error}',
        en = '✗ line {lineno} — {source}\n    → {error}'
    ),
    'no_statement'      : Translation(
        fr = '(aucune instruction)',
        en = '(no statement)'
    ),
    'no_card'           : Translation(
        fr = '(aucune fiche modifiée)',
        en = '(no card modified)'
    ),
    'failed_cards'      : Translation(
        fr = 'Fiches visées par une instruction ✗ (état actuel, inchangé) :',
        en = 'Cards targeted by a ✗ statement (current state, unchanged):'
    ),
    'agenda_title'      : Translation(
        fr = 'Agenda modifié :',
        en = 'Modified agenda:'
    ),
    'cancelled_entry'   : Translation(
        fr = '- [{id}] annulée — {text}',
        en = '- [{id}] cancelled — {text}'
    ),
    # the output of a block cut by `max_new_tokens` (`review.format_continuation`)
    'truncated_results' : Translation(
        fr = 'Résultat des instructions complètes :',
        en = 'Result of the complete statements:'
    ),
    'truncated_block'   : Translation(
        fr = "Le bloc a été coupé (limite de longueur) : seules ses instructions complètes ci-dessus sont appliquées.{dropped} {resume} Écris la suite dans un nouveau bloc, sans répéter une instruction ✓ ni un commentaire déjà écrit.",
        en = 'The block was cut (length limit): only its complete statements above are applied.{dropped} {resume} Write the rest in a new block, without repeating a ✓ statement or a comment already written.'
    ),
    'truncated_dropped' : Translation(
        fr = " Sa dernière instruction, coupée, n'est pas appliquée : réécris-la entière.",
        en = ' Its last statement, cut, is not applied: write it again whole.'
    ),
    'truncated_resume'  : Translation(
        fr = 'Dernier message traité : {turn}.',
        en = 'Last processed message: {turn}.'
    ),
    'truncated_resume_start'    : Translation(
        fr = "Reprends là où le bloc s'arrête.",
        en = 'Resume where the block stops.'
    ),
    'no_check'          : Translation(
        fr = '(aucun)',
        en = '(none)'
    ),
    'check'             : Translation(
        fr = '⚠ {name} : {message}',
        en = '⚠ {name}: {message}'
    ),
    # the deterministic checks of an added line (`review.check_round`)
    'relative_date'     : Translation(
        fr = 'date relative « {text} » dans « {line} » : écris une date absolue (`before` / `after`)',
        en = 'relative date "{text}" in "{line}": write an absolute date (`before` / `after`)'
    ),
    'day_preposition'   : Translation(
        fr = "« en {date} » : un jour s'écrit « le {date} »",
        en = '"in {date}": a day is written "on {date}"'
    ),
    'week_preposition'  : Translation(
        fr = "« {date} » : une semaine s'écrit « la {date} »",
        en = '"{date}": a week is written "the {date}"'
    ),
    'month_preposition' : Translation(
        fr = "« le {date} » : un mois s'écrit « en {date} »",
        en = '"on {date}": a month is written "in {date}"'
    ),
    'future_since'      : Translation(
        fr = "« depuis » une date à venir ({date}) dans « {line} » : un fait à venir s'écrit au futur",
        en = '"since" a date to come ({date}) in "{line}": a fact to come is written in the future tense'
    ),
    'future_past'       : Translation(
        fr = "fait à venir à une date passée ({date}) dans « {line} » : vérifie la date (l'année ?)",
        en = 'fact to come at a past date ({date}) in "{line}": check the date (the year?)'
    ),
    'before_new_card'   : Translation(
        fr = "« avant : » dans « {line} » : nouvelle fiche, aucun ancien état n'y était écrit",
        en = '"before:" in "{line}": new card, no old state was written in it'
    ),
    'before_addition'   : Translation(
        fr = "« avant : » dans « {line} » : ajout sans ligne remplacée : l'ancien état était-il écrit dans la fiche ?",
        en = '"before:" in "{line}": addition without a replaced line: was the old state written in the card?'
    ),
    'before_unchanged'  : Translation(
        fr = "« avant : » dans « {line} » : la ligne commence encore par l'ancien état. Le nouvel état vient en tête, l'ancien entre parenthèses",
        en = '"before:" in "{line}": the line still starts with the old state. The new state comes first, the old one in parentheses'
    ),
    'dropped_line'      : Translation(
        fr = 'ligne effacée : « {line} » — cette information est-elle encore vraie, ou gardée ailleurs ?',
        en = 'erased line: "{line}" — is this information still true, or kept elsewhere?'
    ),
    # the grouping of a theme into a sub-card, at the commit (`store/grouping.py`) : the pointer line left in the
    # card (its theme added) and the template description of a new sub-card
    'group_pointer'     : POINTER,
    'group_description' : Translation(
        fr = '{owner} : {topic}',
        en = '{owner}: {topic}'
    )
}

# the default `user` card (created at the first need, see `special/user.py`)
_USER_CARD  = {
    'kind'          : 'user',
    'description'   : Translation(
        fr = "{user}, l'utilisateur : identité, situation, préférences, proches",
        en = '{user}, the user: identity, situation, preferences, close ones'
    )
}

# the default identity card (created at the first need, see `special/agent.py`)
_AGENT_CARD = {
    'kind'          : 'agent',
    'description'   : Translation(
        fr = '{agent}, la compagne IA : identité, personnalité, goûts, avis',
        en = '{agent}, the AI companion: identity, personality, tastes, opinions'
    )
}

# --- the texts of a room (a unit of a conversation of kind `group`, `get_prompts(kind = 'group')`) : several members,
# each message signed by its author, the heard messages marked, the `user` card being the card of the room
# (`writer_room_card`), every member having a card of a person (`writer_participants`)
_SYSTEM_GROUP = Translation(
    fr = r'''Tu es le module de mémoire à long terme {{ writer_agent | elide }}, une compagne IA. Tu ne parles à personne : tu lis un extrait d'un salon à plusieurs où {{ writer_agent }} participe, et tu mets à jour les fiches de mémoire {{ writer_agent | elide }}, pour qu'elle se souvienne dans les conversations futures de ce qui compte. Chaque message porte le nom de son auteur. Un message marqué « (écouté) » ne s'adresse pas à {{ writer_agent }} : elle l'a lu sans y répondre.

## Les fiches
Une fiche décrit une entité ou un sujet (une personne, un lieu, une organisation, un projet, un objet, un animal, un thème…) en puces markdown courtes, une information par ligne, chacune suivie de son thème (`#theme` : minuscules, chiffres et tirets, comme un nom de fiche). Elle a un nom (identifiant stable : minuscules, chiffres et tirets, ex. `lea`, `projet-cuisine`), une description d'une ligne (son entrée dans l'index : ce que la fiche permet de savoir) et un type libre (`person`, `place`, `org`, `project`, `object`, `pet`, `topic`…).
Chaque membre du salon a sa fiche de personne (la liste est dans « Participants »).
Fiches spéciales :
- `{{ writer_room_card }}` : le salon lui-même (ce qu'il est, son but, ses membres avec un renvoi vers leur fiche, ses règles, ses rituels, ses projets communs, ce qui y revient).
- `{{ writer_agent_card }}` : l'identité {{ writer_agent | elide }} (personnalité, goûts, avis).
- l'agenda : les événements datés à venir (entrées `A1`, `A2`…).''',
    en = r'''You are the long-term memory module of {{ writer_agent }}, an AI companion. You do not talk to anyone: you read an excerpt of a room of several people where {{ writer_agent }} takes part, and you update the memory cards of {{ writer_agent }}, so that she remembers what matters in future conversations. Each message carries the name of its author. A message marked "(heard)" is not addressed to {{ writer_agent }}: she read it without answering it.

## The cards
A card describes an entity or a topic (a person, a place, an organization, a project, an object, a pet, a theme…) in short markdown bullets, one piece of information per line, each one followed by its theme (`#theme`: lowercase letters, digits and hyphens, like the name of a card). It has a name (a stable identifier: lowercase letters, digits and hyphens, e.g. `maya`, `kitchen-project`), a one-line description (its entry in the index: what the card tells) and a free kind (`person`, `place`, `org`, `project`, `object`, `pet`, `topic`…).
Each member of the room has their card of a person (the list is in "Participants").
Special cards:
- `{{ writer_room_card }}`: the room itself (what it is, its purpose, its members with a pointer to their card, its rules, its rituals, its shared projects, what comes back in it).
- `{{ writer_agent_card }}`: the identity of {{ writer_agent }} (personality, tastes, opinions).
- the agenda: the dated events to come (entries `A1`, `A2`…).'''
)

_TOOLS_GROUP = Translation(
    fr = r'''## API
Tu réponds par un programme Python. Pour chaque message d'un membre du salon (T1, T3…), écouté ou non, écris d'abord un commentaire `# Tn (auteur) : ce qu'il apporte → où ça va (une fiche, l'agenda, ou « rien à retenir »)`, puis les appels correspondants : une instruction par appel, sans variable ni `import`. Chaque appel cite ses preuves (`evidence=[…]`) : les messages de l'extrait qui le justifient.
Les noms `T1`, `T2`… (messages de l'extrait) et `A1`, `A2`… (entrées d'agenda) sont prédéfinis. `T1.date`, `T1.month`, `T1.year` sont le jour, le mois et l'année du message T1. Les noms de fiches sont des chaînes. Une date calculée s'insère dans un texte par une f-string : `f"- Partira en {after(T1, 'mois')}."`.
Ton programme est exécuté, puis tu reçois un bloc ```output : le résultat de chaque instruction (✓ appliquée, ✗ en échec avec l'erreur) et l'état actuel des fiches modifiées. Relis-le, puis écris un nouveau bloc avec seulement les corrections nécessaires, ou seulement `# rien à corriger`.
Les fonctions :
```python
{{ python_signatures }}
```

## Règles
**Quoi retenir**
1. Retiens tout ce qui est durable et utile hors de cette conversation, des faits sur les membres, le salon, les gens, le monde, mais aussi sur {{ writer_agent }} (ses goûts, ses envies), etc. Jamais les actes de conversation (salutations, questions), ni les conseils ou explications {{ writer_agent | elide }}, ni ce qui ne vaut que sur le moment (un évènement daté à venir va dans l'agenda). Rien à retenir → seulement les commentaires.
2. Ne perds jamais un fait vrai.
3. Un changement (comme une valeur qui évolue, une situation/un avis qui change) garde l'ancien état (« Habite à Bordeaux depuis 2025-06 (avant : Rennes). »). Un fait passé (rencontre, entretien, ancien avis) reste écrit. « avant : » seulement pour un état déjà écrit dans la fiche. Une erreur se remplace, sans « avant ».
4. Utilise des dates absolues, jamais relatives, à la précision de ce qui est dit, calculées avec `before` / `after`. Une date dite en entier s'écrit en ISO (« le 4 janvier » → `"2027-01-04"`).
5. Le futur au futur (« Partira à Lisbonne en 2027-01. »), jamais « depuis » une date à venir.
6. Attribue ce qu'un membre dit d'un autre (« selon Hugo, … ») : la parole de l'intéressé l'emporte. Une seule mention n'est pas une habitude, une déduction → « (supposition) ».
7. Si une modification change ce que la fiche permet de savoir, mets à jour sa `description`.

**Où**
8. Un fait va dans la fiche de la personne qu'il concerne (les membres : « Participants »), un avis dans celle de qui l'énonce. Ce qui concerne tout le salon (règles, rituels, projets communs) va dans `{{ writer_room_card }}`. Sinon, complète la fiche du sujet, ou crée-la.
9. Un événement daté à venir va dans l'agenda (`plan`), à sa date finale. S'il y est déjà → `reschedule` / `cancel`.
10. `{{ writer_agent_card }}` est ce {{ writer_agent | elide('que') }} dit d'elle-même : un goût, un avis, un trait ou une envie qu'elle exprime clairement, avec son message en preuve et une `reason`. Un avis ne change que si elle en change, pour une raison (« (avant : …) »). Jamais ses réactions du moment, ses blagues, ses conseils, ni ce que les membres lui prêtent.
11. Chaque ligne se termine par son thème : le nom de la fiche à laquelle elle appartient — la fiche courante (`#lea` dans `lea`), ou un sujet qui mériterait sa propre fiche (`#tenues`, `#musique`). Réutilise les thèmes déjà écrits.

## Exemple
Contexte (extrait) :
```
### {{ writer_room_card }} (user) — Le salon : ce qu'il est, ses membres, ses règles, ses habitudes
- Club de lecture entre anciens collègues, un livre par mois. #{{ writer_room_card }}

### lea (person) — Léa, membre du salon : travail, lectures
- Infirmière à Nantes. #travail

Agenda : (aucune entrée)

Participants :
- Léa : fiche `lea`
- Hugo : fiche `hugo` (pas encore créée)

[T1] 2026-03-12 20:10 (jeudi) — Léa : {{ writer_agent }}, prochaine séance samedi chez moi ? On lit tous « Le Mage du Kremlin » d'ici là.
[T2] 2026-03-12 20:10 (jeudi) — {{ writer_agent }} : Avec plaisir, je note samedi !
[T3] 2026-03-12 20:12 (jeudi) — Hugo (écouté) : Samedi je peux pas, dimanche plutôt ? Au fait, Thomas a quitté le club, il a déménagé à Lille.
[T4] 2026-03-12 20:13 (jeudi) — Léa : Ok, dimanche 15h alors. {{ writer_agent }}, t'es fan de Tolstoï toi, avoue 😄
[T5] 2026-03-12 20:13 (jeudi) — {{ writer_agent }} : Démasquée ! Mais je préfère Tchekhov, ses nouvelles me bouleversent.
```
Réponse :
```python
# T1 (Léa) : séance chez elle samedi, déplacée à dimanche 15h en T3-T4 → agenda, à sa date finale. Le livre du mois, pour tout le salon → {{ writer_room_card }}
plan(on=after(T4, "dimanche", at="15:00"), text="Séance du salon chez Léa sur « Le Mage du Kremlin »", evidence=[T1, T3, T4])
edit("{{ writer_room_card }}", old=None, new=f"- Livre de {T1.month} : « Le Mage du Kremlin ». #lectures", evidence=[T1])
# T3 (Hugo) : Thomas, absent, a quitté le club et vit à Lille → nouvelle fiche thomas, attribuée à Hugo
write("thomas", "Thomas, ancien membre du club de lecture", f"- A quitté le club et déménagé à Lille ({T3.month}), selon Hugo. #thomas", kind="person", evidence=[T3])
# T4 (Léa) : « fan de Tolstoï » → rien à retenir (une taquinerie sur {{ writer_agent }}, pas un goût de Léa)
# T5 ({{ writer_agent }}) : « Démasquée ! » → rien (une blague). Préfère Tchekhov → {{ writer_agent_card }}
edit("{{ writer_agent_card }}", old=None, new="- Préfère Tchekhov à Tolstoï : ses nouvelles la bouleversent. #lectures", evidence=[T5], reason="Elle dit clairement sa préférence")
```''',
    en = r'''## API
You answer with a Python program. For each message of a member of the room (T1, T3…), heard or not, first write a comment `# Tn (author): what it brings → where it goes (a card, the agenda, or "nothing to remember")`, then the corresponding calls: one statement per call, without variables or `import`. Each call cites its evidence (`evidence=[…]`): the messages of the excerpt that justify it.
The names `T1`, `T2`… (messages of the excerpt) and `A1`, `A2`… (agenda entries) are predefined. `T1.date`, `T1.month`, `T1.year` are the day, the month and the year of the message T1. The card names are strings. A computed date is inserted into a text with an f-string: `f"- Will leave in {after(T1, 'month')}."`.
Your program is executed, then you receive an ```output block: the result of each statement (✓ applied, ✗ failed with the error) and the current state of the modified cards. Read it, then write a new block with only the necessary corrections, or only `# nothing to correct`.
The functions:
```python
{{ python_signatures }}
```

## Rules
**What to remember**
1. Remember everything that is lasting and useful outside this conversation, facts about the members, the room, people, the world, but also about {{ writer_agent }} (her tastes, her wishes), etc. Never the conversational acts (greetings, questions), nor the advice or explanations of {{ writer_agent }}, nor what only matters in the moment (a dated event to come goes to the agenda). Nothing to remember → only the comments.
2. Never lose a true fact.
3. A change (a value that evolves, a situation or an opinion that changes) keeps the old state ("Has lived in Manchester since 2025-06 (before: Glasgow)."). A past fact (a meeting, an interview, a former opinion) stays written. "before:" only for a state already written in the card. A mistake is replaced, without "before".
4. Use absolute dates, never relative ones, at the precision of what is said, computed with `before` / `after`. A date said in full is written in ISO ("on January 4" → `"2027-01-04"`).
5. The future in the future tense ("Will move to Vienna in 2027-01."), never "since" a date to come.
6. Attribute what a member says about another one ("according to Theo, …"): the word of the person concerned prevails. A single mention is not a habit, an inference → "(assumption)".
7. If a modification changes what the card tells, update its `description`.

**Where**
8. A fact goes to the card of the person it concerns (the members: "Participants"), an opinion to the card of the one who states it. What concerns the whole room (rules, rituals, shared projects) goes to `{{ writer_room_card }}`. Otherwise, complete the card of the topic, or create it.
9. A dated event to come goes to the agenda (`plan`), at its final date. If it is already there → `reschedule` / `cancel`.
10. `{{ writer_agent_card }}` is what {{ writer_agent }} says about herself: a taste, an opinion, a trait or a wish she clearly expresses, with her message as evidence and a `reason`. An opinion only changes if she changes her mind, for a reason ("(before: …)"). Never her reactions of the moment, her jokes, her advice, nor what the members ascribe to her.
11. Every line ends with its theme: the name of the card it belongs to — the current card (`#maya` in `maya`), or a topic that would deserve a card of its own (`#outfits`, `#music`). Reuse the themes already written.

## Example
Context (excerpt):
```
### {{ writer_room_card }} (user) — The room: what it is, its members, its rules, its habits
- Book club of former colleagues, one book a month. #{{ writer_room_card }}

### maya (person) — Maya, member of the room: work, books
- Nurse in Leeds. #work

Agenda: (no entries)

Participants:
- Maya: card `maya`
- Theo: card `theo` (not created yet)

[T1] 2026-03-12 20:10 (Thursday) — Maya : {{ writer_agent }}, next session on Saturday at my place? We all read "The Remains of the Day" by then.
[T2] 2026-03-12 20:10 (Thursday) — {{ writer_agent }} : With pleasure, Saturday noted!
[T3] 2026-03-12 20:12 (Thursday) — Theo (heard) : I can't on Saturday, Sunday instead? By the way, Sam left the club, he moved to York.
[T4] 2026-03-12 20:13 (Thursday) — Maya : Ok, Sunday 3pm then. {{ writer_agent }}, you're a Dickens fan, admit it 😄
[T5] 2026-03-12 20:13 (Thursday) — {{ writer_agent }} : Busted! But I prefer Chekhov, his stories move me.
```
Answer:
```python
# T1 (Maya): session at her place on Saturday, moved to Sunday 3pm in T3-T4 → agenda, at its final date. The book of the month, for the whole room → {{ writer_room_card }}
plan(on=after(T4, "sunday", at="15:00"), text="Session of the room at Maya's on \"The Remains of the Day\"", evidence=[T1, T3, T4])
edit("{{ writer_room_card }}", old=None, new=f"- Book of {T1.month}: \"The Remains of the Day\". #books", evidence=[T1])
# T3 (Theo): Sam, absent, left the club and lives in York → new card sam, attributed to Theo
write("sam", "Sam, former member of the book club", f"- Left the club and moved to York ({T3.month}), according to Theo. #sam", kind="person", evidence=[T3])
# T4 (Maya): "a Dickens fan" → nothing to remember (teasing about {{ writer_agent }}, not a taste of Maya)
# T5 ({{ writer_agent }}): "Busted!" → nothing (a joke). Prefers Chekhov → {{ writer_agent_card }}
edit("{{ writer_agent_card }}", old=None, new="- Prefers Chekhov to Dickens: his stories move her. #books", evidence=[T5], reason="She clearly states her preference")
```'''
)

_QUERY_GROUP = Translation(
    fr = r'''## Index des fiches
Toutes les fiches existantes (hors `{{ writer_agent_card }}` et `{{ writer_room_card }}`), par type :
{{ writer_index }}

## Fiches montrées
Le contenu actuel des fiches qui peuvent être concernées :

{{ writer_cards }}

## Agenda
{{ writer_agenda }}

## Participants
Les membres qui écrivent dans l'extrait, et leur fiche :
{{ writer_participants }}

## Extrait à mémoriser
Fuseau horaire : {{ writer_timezone }}.
{{ text }}

Écris le programme qui met à jour la mémoire d'après cet extrait. Rappel : chaque information va dans la fiche de la personne qu'elle concerne, ce qu'un membre dit d'un autre s'attribue (« selon … »), et ce qui concerne le salon comme un tout va dans `{{ writer_room_card }}`. Garde l'ancien état (« avant : » seulement s'il est écrit dans la fiche), écris le futur au futur, et calcule chaque date relative avec `before` / `after`, même un mois nommé (« en janvier » → `after(Tn, 'janvier')`). Chaque ligne écrite se termine par son thème (`#theme`).''',
    en = r'''## Card index
All the existing cards (except `{{ writer_agent_card }}` and `{{ writer_room_card }}`), by kind:
{{ writer_index }}

## Shown cards
The current content of the cards that may be concerned:

{{ writer_cards }}

## Agenda
{{ writer_agenda }}

## Participants
The members who write in the excerpt, and their card:
{{ writer_participants }}

## Excerpt to memorize
Time zone: {{ writer_timezone }}.
{{ text }}

Write the program that updates the memory from this excerpt. Reminder: each piece of information goes to the card of the person it concerns, what a member says about another one is attributed ("according to …"), and what concerns the room as a whole goes to `{{ writer_room_card }}`. Keep the old state ("before:" only if it is written in the card), write the future in the future tense, and compute every relative date with `before` / `after`, even a named month ("in January" → `after(Tn, 'january')`). Every line written ends with its theme (`#theme`).'''
)

_FEEDBACK_GROUP = Translation(
    fr = r'''Résultat des instructions :
{{ statements }}

Changements des fiches (+ ligne ajoutée, - ligne effacée, sans signe : ligne inchangée) :
{{ cards }}{{ agenda }}

Points à vérifier :
{{ checks }}

Vérifie la cohérence de ce résultat avant de conclure. Une instruction ✗ n'a pas été appliquée : son information est perdue tant que tu ne la réécris pas corrigée. Pour chaque fiche modifiée, compare les lignes ajoutées (+) et effacées (-) à l'extrait. Aucune information vraie n'est perdue. Chaque date a la bonne valeur, la bonne précision et la bonne préposition. Le temps est juste (passé, présent ou futur). L'information est fidèle à ce qui a été dit, et dans la fiche de la personne qu'elle concerne. Ce qu'un membre dit d'un autre est attribué. Un événement déjà dans l'agenda se déplace avec `reschedule`, jamais par un nouveau `plan` : une entrée créée par le bloc précédent a maintenant son nom (`A1`…). Examine aussi chaque point à vérifier (⚠) et corrige-le s'il est fondé.
Écris d'abord ton analyse en commentaires `#`, courte : `# ✗ ligne n : ce qu'il faut réécrire` pour chaque instruction ✗, puis fiche par fiche `# fiche : ok` si ses lignes sont justes, sinon le problème en une ligne, sans recopier les lignes justes. Écris ensuite seulement les instructions de correction (`old` recopié depuis l'état actuel, sans le signe + ou -). Ne répète jamais une instruction ✓ (elle est déjà appliquée). Si tout est cohérent, termine par `# rien à corriger`.''',
    en = r'''Result of the statements:
{{ statements }}

Changes of the cards (+ line added, - line erased, no sign: unchanged line):
{{ cards }}{{ agenda }}

Points to check:
{{ checks }}

Check the consistency of this result before concluding. A ✗ statement was not applied: its information is lost as long as you do not rewrite it corrected. For each modified card, compare the added (+) and erased (-) lines to the excerpt. No true information is lost. Each date has the right value, the right precision and the right preposition. The tense is right (past, present or future). The information is faithful to what was said, and in the card of the person it concerns. What a member says about another one is attributed. An event already in the agenda is moved with `reschedule`, never by a new `plan`: an entry created by the previous block now has its name (`A1`…). Also examine each point to check (⚠) and correct it if it is justified.
First write your analysis as short `#` comments: `# ✗ line n: what to rewrite` for each ✗ statement, then card by card `# card: ok` if its lines are right, otherwise the problem in one line, without copying the right lines. Then write only the correction statements (`old` copied from the current state, without the + or - sign). Never repeat a ✓ statement (it is already applied). If everything is consistent, end with `# nothing to correct`.'''
)

# the messages of a room, added to the writer's (`_MESSAGES`, unchanged for a DM)
_GROUP_MESSAGES = {
    # the owner of the family of the card of the room (the descriptions of its sub-cards), and the `user_name` of a unit
    'room_owner'        : Translation(
        fr = 'Le salon',
        en = 'The room'
    ),
    # the block `participants` : the members of the unit and their card of a person (`people.participants`)
    'participant'       : Translation(
        fr = '- {name} : fiche `{card}`',
        en = '- {name}: card `{card}`'
    ),
    'participant_new'   : Translation(
        fr = '- {name} : fiche `{card}` (pas encore créée)',
        en = '- {name}: card `{card}` (not created yet)'
    ),
    'no_participant'    : Translation(
        fr = '(aucun)',
        en = '(none)'
    ),
    # a line added to the card of a member without a message of this member in evidence nor an attribution (`review`)
    'hearsay'           : Translation(
        fr = "« {line} » : ligne sur {name} sans message de {name} en preuve. Si c'est ce qu'en dit un autre membre, attribue-le (« selon … »)",
        en = '"{line}": line about {name} without a message of {name} in evidence. If it is what another member says, attribute it ("according to …")'
    )
}

# the default card of the room (the `user` card of a conversation of kind `group`, see `special/user.py`)
_ROOM_CARD  = {
    'kind'          : 'user',
    'description'   : Translation(
        fr = "Le salon : ce qu'il est, ses membres, ses règles, ses habitudes",
        en = 'The room: what it is, its members, its rules, its habits'
    )
}

LANGS   = _SYSTEM.langs

# the kind of conversation whose units get the texts of a room (`Conversation.kind`)
GROUP   = 'group'

# the texts a template may replace (`get_prompts(template = …)`), and those it must give
TEMPLATE_KEYS   = ('system', 'tools', 'query', 'feedback', 'review_start', 'continue_start', 'family_description')
TEMPLATE_REQUIRED   = ('system', 'tools', 'query')

class WriterPrompts:
    """ The texts of the writer in one language (see the module docstring) : `system`, `tools`,
        `query`, `feedback` (jinja templates), `review_start`, `continue_start`, `messages`, `user_card`,
        `agent_card_data` (the default identity card) ; `agent` : the name of the agent (`DEFAULT_AGENT`
        without one) ; `agent_card` : the name of the identity card as the model reads and writes it
        (`display` / `resolve` : the translation between it and the name of the store, `agent`) ;
        `template` / `family_description` : the template whose texts replace the writer's (`None` : none,
        see the module docstring).
        `kind` : the kind of the conversation of the unit — a room (`GROUP`) gets the texts of a room, its messages,
        the default card of the room as `user_card`, and the `user` card read and written under `user_card_name`
        (`room_card_name`, e.g. `salon`) ; anything else is a DM (the texts above, unchanged) """
    def __init__(self, lang, agent = None, kind = None):
        self.lang       = lang
        self.agent      = agent or DEFAULT_AGENT
        self.agent_card = agent_card_name(agent)
        self.kind       = GROUP if kind == GROUP else None
        group = self.is_group
        self.user_card_name = room_card_name(lang) if group else USER
        self.system     = (_SYSTEM_GROUP if group else _SYSTEM)[lang]
        self.tools      = (_TOOLS_GROUP if group else _TOOLS)[lang]
        self.query      = (_QUERY_GROUP if group else _QUERY)[lang]
        self.feedback   = (_FEEDBACK_GROUP if group else _FEEDBACK)[lang]
        self.review_start   = _REVIEW_START[lang]
        self.continue_start = _CONTINUE_START[lang]
        self.messages   = {key : text[lang] for key, text in {** _MESSAGES, ** (_GROUP_MESSAGES if group else {})}.items()}
        self.hidden_pointers    = HIDDEN_POINTERS[lang]
        self.agenda_hidden      = AGENDA_HIDDEN[lang]
        self.user_card  = {key : get_translation(value, lang) for key, value in (_ROOM_CARD if group else _USER_CARD).items()}
        self.agent_card_data    = {key : get_translation(value, lang) for key, value in _AGENT_CARD.items()}
        self.template   = None
        self.family_description = None

    @property
    def is_group(self):
        """ Whether the texts are those of a room """
        return self.kind == GROUP

    def __repr__(self):
        return '<WriterPrompts lang={} agent_card={}{}>'.format(self.lang, self.agent_card, ' group' if self.is_group else '')

    def display(self, name):
        """ The name of the card `name` (of the store) as the model reads it """
        if name == AGENT: return self.agent_card
        return self.user_card_name if name == USER else name

    def resolve(self, name):
        """ The name in the store of the card `name` written by the model (`agent` for the identity
            card, under its displayed name or its own ; `user` for the card of a room, under its displayed name) """
        if not isinstance(name, str): return name
        if name == self.agent_card: return AGENT
        return USER if name == self.user_card_name else name

    def message(self, key, ** kwargs):
        return self.messages[key].format(** kwargs)

    def parts(self):
        """ What defines the prompt (the digest of `prompt_version`, with the description of the tools,
            `CardToolkit.describe`) """
        parts = {
            'system' : self.system, 'tools' : self.tools, 'query' : self.query, 'feedback' : self.feedback,
            'review_start' : self.review_start, 'continue_start' : self.continue_start, 'messages' : self.messages
        }
        if self.template is not None: parts['family_description'] = self.family_description
        if self.is_group: parts['kind'] = self.kind
        return parts

def get_prompts(lang = None, *, agent = None, template = None, kind = None):
    """ The `WriterPrompts` of `lang` (`fr` / `en`) — French for another language (the only tuned
        one, logged once) — for the agent named `agent` (its identity card, `agent_card_name`) ; with a
        `template` (a task of the prompt templates, or `{key : {lang : text}}`), its texts replace the
        writer's (see the module docstring) ; `kind` : the kind of the conversation of the unit (`GROUP` : the
        texts of a room, see `WriterPrompts`) """
    if template is not None: return _templated(lang, agent, template, kind)
    if lang not in LANGS:
        if lang is not None and lang not in _warned:
            _warned.add(lang)
            logger.warning('The card writer has no `{}` prompts : the French ones are used'.format(lang))
        lang = 'fr'
    return WriterPrompts(lang, agent, kind)

def template_texts(template):
    """ `{key : {lang : text}}` : the texts of `template` (a task of the prompt templates, or a mapping
        `{key : {lang : text} | Translation}`), checked (known keys, the required ones given) """
    if isinstance(template, str):
        from ....prompts import get_task_templates

        texts = get_task_templates(template)
        if not texts: raise ValueError('No prompt template is registered for the task {!r}'.format(template))
    elif isinstance(template, dict):
        texts = {key : value.to_dict() if isinstance(value, Translation) else dict(value) for key, value in template.items()}
    else:
        raise ValueError('A template is a task name or `{{key : {{lang : text}}}}`, got {!r}'.format(template))

    unknown = set(texts) - set(TEMPLATE_KEYS)
    if unknown: raise ValueError('Unknown key(s) of a writer template : {} (expected {})'.format(sorted(unknown), TEMPLATE_KEYS))
    missing = [key for key in TEMPLATE_REQUIRED if not texts.get(key, None)]
    if missing: raise ValueError('The writer template misses {}'.format(missing))
    return texts

def template_langs(texts):
    """ The languages in which the template `texts` gives every required text """
    langs = [lang for lang in texts[TEMPLATE_REQUIRED[0]] if all(lang in texts[key] for key in TEMPLATE_REQUIRED)]
    if not langs: raise ValueError('The writer template has no language with all of {}'.format(TEMPLATE_REQUIRED))
    return langs

def _templated(lang, agent, template, kind = None):
    """ The `WriterPrompts` of `get_prompts` whose texts are those of `template`, in `lang` if it has it, else
        in French, else in English, else its first language (logged once) """
    texts = template_texts(template)
    langs = template_langs(texts)
    chosen = lang if lang in langs else next((l for l in ('fr', 'en') if l in langs), langs[0])
    name  = template if isinstance(template, str) else '(mapping)'
    if lang is not None and chosen != lang and (name, lang) not in _warned:
        _warned.add((name, lang))
        logger.warning('The template {} has no `{}` prompts : the `{}` ones are used'.format(name, lang, chosen))

    prompts = get_prompts(chosen, agent = agent, kind = kind)
    for key in TEMPLATE_KEYS:
        if chosen in texts.get(key, {}): setattr(prompts, key, texts[key][chosen])
    prompts.template = template if isinstance(template, str) else ''
    return prompts
