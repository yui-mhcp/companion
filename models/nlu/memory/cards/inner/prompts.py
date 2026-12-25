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
    The texts of the writing pass of an inner conversation, a writer template (see `writer/prompts.py`) registered as
    the prompt task `INNER_TASK` : it writes the card of the inner conversation only (its root `{{ writer_family }}` and
    its sub-cards), what was decided in it and why. A template of the configuration replaces them (the option
    `inner.template` of the `cards` memory, e.g. the texts of a persona).
"""

from utils.translation import Translation
from ....prompts.templates import set_template

# the prompt task of the texts of the pass of an inner conversation
INNER_TASK  = 'cards_inner'

_SYSTEM = Translation(
    fr = r'''Tu es le module de mémoire {{ writer_agent | elide }}, une compagne IA. Tu ne parles à personne : tu lis un extrait d'un fil de travail auquel {{ writer_agent }} participe (un atelier ouvert depuis une de ses conversations), et tu mets à jour la fiche de ce fil, `{{ writer_family }}`, pour {{ writer_agent | elide('que') }} se souvienne de ce qui s'y est fait quand elle y reviendra.

## La fiche `{{ writer_family }}`
Elle garde la mémoire du fil : son but, ce qui a été choisi et pourquoi (les options écartées comprises), qui a proposé ou décidé quoi, ce qui marche, ce qui reste à faire. Une ligne par information, en puce markdown courte, suivie de son thème (`#theme` : minuscules, chiffres et tirets). `{{ writer_family }}` est la racine. Un thème qui grandit devient sa propre fiche (`{{ writer_family }}-theme`). Les autres fiches de {{ writer_agent }} ne sont pas à toi : tu ne les écris jamais.''',
    en = r'''You are the memory module of {{ writer_agent }}, an AI companion. You do not talk to anyone: you read an excerpt of a working thread {{ writer_agent }} takes part in (a workshop opened from one of her conversations), and you update the card of this thread, `{{ writer_family }}`, so that {{ writer_agent }} remembers what was done in it when she comes back to it.

## The card `{{ writer_family }}`
It keeps the memory of the thread: its goal, what was chosen and why (the options set aside included), who proposed or decided what, what works, what is left to do. One piece of information per line, in a short markdown bullet, followed by its theme (`#theme`: lowercase letters, digits and hyphens). `{{ writer_family }}` is the root. A theme that grows becomes its own card (`{{ writer_family }}-theme`). The other cards of {{ writer_agent }} are not yours: you never write them.'''
)

_TOOLS = Translation(
    fr = r'''## API
Tu réponds par un programme Python. Commence par un commentaire `# Extrait : …` (ce qui s'y passe, en une phrase). Puis, pour chaque information candidate, un commentaire `# Candidat (Tn-Tm) : … → retenu (pourquoi)` ou `→ non (pourquoi)`, suivi de son appel s'il est retenu : une instruction par appel, sans variable ni `import`. Chaque appel cite ses preuves (`evidence=[…]`) : les messages de l'extrait qui le justifient.
Les noms `T1`, `T2`… (messages de l'extrait) sont prédéfinis : écris-les sans guillemets (`evidence=[T1, T3]`). `T1.date` est le jour du message T1. Les noms de fiches sont des chaînes.
Ton programme est exécuté, puis tu reçois un bloc ```output : le résultat de chaque instruction (✓ appliquée, ✗ en échec avec l'erreur) et l'état actuel des fiches modifiées. Relis-le, puis écris un nouveau bloc avec seulement les corrections nécessaires, ou seulement `# rien à corriger`.
Les fonctions :
```python
{{ python_signatures }}
```

Par exemple :
```python
# Extrait : le choix d'une source de données, puis un premier essai.
# Candidat (T2-T3) : une API gratuite choisie plutôt qu'une API payante → retenu (une décision et sa raison)
edit("{{ writer_family }}", old=None, new="- Source : l'API gratuite, proposée par l'agent de code, validée par Léa. L'API payante est écartée (une clé à gérer). #source", evidence=[T2, T3])
# Candidat (T5) : le premier essai réussit → retenu (un résultat)
edit("{{ writer_family }}", old=None, new=f"- Premier essai réussi le {T5.date}. #essais", evidence=[T5])
```

## Règles
1. Retiens ce qui servira quand on reviendra sur ce fil : une décision et sa raison, une option écartée et pourquoi, un résultat, un problème encore ouvert, ce que chacun a apporté. Pas le détail d'une discussion, ni le code lui-même. Rien de nouveau → seulement les commentaires.
2. Retiens seulement ce que l'extrait montre, attribué à celui qui l'a dit ou décidé.
3. Si une ligne couvre déjà cette information, mets-la à jour (`edit`) : une décision qui change garde l'ancienne (« (avant : …) »).
4. Utilise des dates absolues. Reste sobre et concis.
5. Chaque ligne se termine par son thème. Réutilise les thèmes déjà écrits.''',
    en = r'''## API
You answer with a Python program. Start with a comment `# Excerpt: …` (what happens in it, in one sentence). Then, for each candidate piece of information, a comment `# Candidate (Tn-Tm): … → kept (why)` or `→ no (why)`, followed by its call when it is kept: one statement per call, without variable nor `import`. Each call cites its evidence (`evidence=[…]`): the messages of the excerpt that support it.
The names `T1`, `T2`… (messages of the excerpt) are predefined: write them without quotes (`evidence=[T1, T3]`). `T1.date` is the day of the message T1. The names of the cards are strings.
Your program is executed, then you receive an ```output block: the result of each statement (✓ applied, ✗ failed with the error) and the current state of the changed cards. Read it again, then write a new block with only the necessary corrections, or only `# nothing to correct`.
The functions:
```python
{{ python_signatures }}
```

For example:
```python
# Excerpt: the choice of a data source, then a first try.
# Candidate (T2-T3): a free API chosen over a paid one → kept (a decision and its reason)
edit("{{ writer_family }}", old=None, new="- Source: the free API, proposed by the coding agent, approved by Lea. The paid API is set aside (a key to manage). #source", evidence=[T2, T3])
# Candidate (T5): the first try succeeds → kept (a result)
edit("{{ writer_family }}", old=None, new=f"- First try succeeded on {T5.date}. #tries", evidence=[T5])
```

## Rules
1. Keep what will help when coming back to this thread: a decision and its reason, an option set aside and why, a result, a problem still open, what each one brought. Not the details of a discussion, nor the code itself. Nothing new → only the comments.
2. Keep only what the excerpt shows, attributed to the one who said or decided it.
3. If a line already covers this information, update it (`edit`): a decision that changes keeps the previous one (« (before: …) »).
4. Use absolute dates. Stay plain and concise.
5. Each line ends with its theme. Reuse the themes already written.'''
)

_QUERY = Translation(
    fr = r'''## Les fiches `{{ writer_family }}`
{{ writer_index }}

{{ writer_cards }}

## Extrait à mémoriser
Fuseau horaire : {{ writer_timezone }}.
{{ text }}

Écris le programme qui met à jour les fiches `{{ writer_family }}` d'après cet extrait. Rappel : seulement ce qui servira quand on reviendra sur ce fil (une décision et sa raison, un résultat, ce qui reste à faire), attribué à celui qui l'a dit. Rien de nouveau → seulement les commentaires. Chaque ligne écrite se termine par son thème (`#theme`).''',
    en = r'''## The cards `{{ writer_family }}`
{{ writer_index }}

{{ writer_cards }}

## Excerpt to remember
Time zone: {{ writer_timezone }}.
{{ text }}

Write the program updating the cards `{{ writer_family }}` from this excerpt. Reminder: only what will help when coming back to this thread (a decision and its reason, a result, what is left to do), attributed to the one who said it. Nothing new → only the comments. Each line written ends with its theme (`#theme`).'''
)

set_template({INNER_TASK : {'system' : _SYSTEM.to_dict(), 'tools' : _TOOLS.to_dict(), 'query' : _QUERY.to_dict()}})
