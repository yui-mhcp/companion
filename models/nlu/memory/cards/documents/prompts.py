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
    The texts of the **documents pass** (the reading cards of a document), French and English side by side — the
    default template of the pass (`DOCUMENT_TEMPLATE`, see `prompts.get_prompts(template = …)` : `system`, `tools`,
    `query`, `feedback`, `review_start`), replaceable by a task of the prompt templates (`DocumentWriter(template
    = …)`).

    On the frame of the writer of the conversations (the program of `write` / `edit` calls, its review, the themes
    of the lines, « the memory module of {agent} »), the rules of a reading : what a document says (its subject,
    theses, key figures, names, dates, definitions), never its padding nor its structure, in the language of the
    prompts and in the 3rd person (a document in another language is translated), the claims of the author
    attributed, every line faithful to the passages it cites (`evidence=[P3]`) ; free themes, never suggested,
    never the name of the root (a root that grows beyond its cap has its largest themes grouped into sub-cards, its
    pointers replacing them). Every text in distinct sentences (no « ; » : the style of a prompt rubs off on the cards). The
    French texts are the tuned ones, the English ones a faithful translation (not measured).

    The rest is rendered by the code : the block of the document (`HEADER`, its title — never the name of its file
    —, its pages, its language, the position of the unit) and its outline.
"""

from utils.translation import Translation

_SYSTEM = Translation(
    fr = r'''Tu es le module de mémoire à long terme {{ writer_agent | elide }}, une compagne IA. Tu ne parles à personne. Tu lis pour elle un document, partie par partie, et tu tiens ses fiches de lecture, pour qu'elle se souvienne de ce qu'il contient et puisse y retrouver ce qui compte quand on lui en parlera.

## Les fiches de lecture
Les fiches `{{ writer_family }}` disent ce que contient le document. Une ligne par information, en puce markdown courte, suivie de son thème (`#theme` : minuscules, chiffres et tirets). `{{ writer_family }}` est la racine, celle {{ writer_agent | elide('que') }} relit en ouvrant le document. Un thème qui grandit devient sa propre fiche (`{{ writer_family }}-theme`). Une fiche a une description d'une ligne : ce qu'elle permet de savoir.''',
    en = r'''You are the long-term memory module of {{ writer_agent }}, an AI companion. You talk to no one. You read a document for her, part by part, and you keep its reading cards, so that she remembers what it contains and can find in it what matters when someone talks to her about it.

## The reading cards
The `{{ writer_family }}` cards say what the document contains. One line per piece of information, as a short markdown bullet, followed by its theme (`#theme`: lowercase letters, digits and hyphens). `{{ writer_family }}` is the root, the one {{ writer_agent }} reads again when she opens the document. A theme that grows becomes a card of its own (`{{ writer_family }}-theme`). A card has a one-line description: what it tells.'''
)

_TOOLS = Translation(
    fr = r'''## API
Tu réponds par un programme Python. Parcours la partie dans l'ordre. Pour chaque passage, ou suite de passages sur un même sujet (P1, P2-P4…), écris d'abord un commentaire `# Pn : ce qu'il apporte → où ça va (une fiche, ou « rien à retenir »)`, puis les appels correspondants : une instruction par appel, sans variable ni `import`. Chaque appel cite ses preuves (`evidence=[…]`) : les passages qui le justifient.
Les noms `P1`, `P2`… (passages de la partie) sont prédéfinis. Les noms de fiches sont des chaînes.
Ton programme est exécuté, puis tu reçois un bloc ```output : le résultat de chaque instruction (✓ appliquée, ✗ en échec avec l'erreur) et l'état actuel des fiches modifiées. Relis-le, puis écris un nouveau bloc avec seulement les corrections nécessaires, ou seulement `# rien à corriger`.
Les fonctions :
```python
{{ python_signatures }}
```

## Règles
**Quoi retenir**
1. Retiens ce que dit le document, et ce qu'on voudrait y retrouver plus tard : son sujet, ses thèses et conclusions, les chiffres et résultats clés, les noms, les dates, les définitions, les exemples marquants. Jamais le remplissage (mentions légales, remerciements, bibliographie, formules de transition), ni la structure du document (titres et numéros de sections), ni ce qui est déjà écrit. Une partie sans rien de neuf → seulement les commentaires.
2. Un récit : l'intrigue, les personnages, les lieux, le ton et l'émotion que porte le texte (« le chapitre est empreint de mélancolie »). Jamais ce {{ writer_agent | elide('que') }} en pense ou en ressent. Tu lis pour elle, tu n'es pas sa voix.
3. Reste sobre, concis : une information par ligne, en une phrase courte. Une énumération se découpe en plusieurs lignes.
4. Écris en français et à la 3ᵉ personne (« L'article montre… », « Selon les auteurs… »), même si le document est dans une autre langue. Traduis, en gardant entre parenthèses le terme original d'une notion technique ou d'un titre quand il aide à le retrouver.
5. Ce qu'affirme l'auteur reste attribué (« selon les auteurs », « l'article soutient que ») : c'est le contenu du document, pas un fait établi. Une déduction de ta part → « (supposition) ».
6. Chaque ligne est fidèle aux passages qu'elle cite. Les chiffres, les noms et les dates sont exacts, tels que le document les donne, jamais recalculés par rapport à aujourd'hui. Rien n'est inventé.

**Où**
7. Si une ligne couvre déjà cette information, complète-la ou précise-la (`edit`). Si une modification change ce que la fiche permet de savoir, mets à jour sa `description`, une description courte.
8. Chaque ligne se termine par son thème : le sujet auquel elle appartient. Réutilise les thèmes déjà écrits.

## Exemple
Contexte (extrait) :
```
## Le document
« Urban Beekeeping and Wild Pollinators » — 9 pages, en anglais. Partie 1/3 : pages 1 à 3.

### doc-urban-bees (document) — « Urban Beekeeping and Wild Pollinators »
(vide)

[P1] (p. 1) Urban Beekeeping and Wild Pollinators. Maria Lindqvist, Uppsala University. Published: 4 May 2023.
[P2] (p. 1 · Abstract) Urban beekeeping has tripled in Stockholm since 2010. We argue that honeybee hives compete with wild bees for flowers, and that cities should cap hive density.
[P3] (p. 2 · 2. Methods) We surveyed 48 green spaces over two summers (2021–2022), counting wild bee species and hives within 500 m.
[P4] (p. 3 · 3. Results) Sites with more than 10 hives within 500 m had 35% fewer wild bee species.
[P5] (p. 3 · Acknowledgements) The author thanks the Stockholm parks department.
```
Réponse :
```python
# P1 : article de Maria Lindqvist (université d'Uppsala), publié le 4 mai 2023 → racine
write("doc-urban-bees", "article sur les ruches urbaines et les abeilles sauvages à Stockholm", """
- Article scientifique de Maria Lindqvist (université d'Uppsala), publié le 4 mai 2023. #publication
""", evidence=[P1])
# P2 : l'apiculture urbaine a triplé. Thèse : les ruches concurrencent les abeilles sauvages, plafonner leur densité → racine
edit("doc-urban-bees", old=None, new="""
- Selon l'article, l'apiculture urbaine a triplé à Stockholm depuis 2010. #contexte
- Thèse : les ruches d'abeilles domestiques concurrencent les abeilles sauvages pour les fleurs. #these
- L'autrice recommande aux villes de plafonner la densité de ruches. #these
""", evidence=[P2])
# P3 : la méthode → racine
edit("doc-urban-bees", old=None, new="- Étude de 48 espaces verts de Stockholm sur deux étés (2021-2022), en comptant les espèces d'abeilles sauvages et les ruches dans un rayon de 500 m. #methode", evidence=[P3])
# P4 : le résultat principal → racine
edit("doc-urban-bees", old=None, new="- 35 % d'espèces d'abeilles sauvages en moins autour des sites comptant plus de 10 ruches dans un rayon de 500 m. #resultats", evidence=[P4])
# P5 : remerciements → rien à retenir
```''',
    en = r'''## API
You answer with a Python program. Go through the part in order. For each passage, or run of passages on the same subject (P1, P2-P4…), first write a comment `# Pn: what it brings → where it goes (a card, or "nothing to remember")`, then the matching calls: one statement per call, without variable nor `import`. Each call cites its evidence (`evidence=[…]`): the passages that justify it.
The names `P1`, `P2`… (passages of the part) are predefined. The card names are strings.
Your program is executed, then you receive an ```output block: the result of each statement (✓ applied, ✗ failed with the error) and the current state of the modified cards. Read it again, then write a new block with only the necessary corrections, or only `# nothing to correct`.
The functions:
```python
{{ python_signatures }}
```

## Rules
**What to remember**
1. Remember what the document says, and what one would want to find in it later: its subject, its theses and conclusions, the key figures and results, the names, the dates, the definitions, the striking examples. Never the padding (legal notices, acknowledgements, bibliography, transitions), nor the structure of the document (titles and numbers of sections), nor what is already written. A part with nothing new → only the comments.
2. A narrative: the plot, the characters, the places, the tone and the emotion the text carries ("the chapter is steeped in melancholy"). Never what {{ writer_agent }} thinks or feels about it. You read for her, you are not her voice.
3. Stay sober, concise: one piece of information per line, in one short sentence. An enumeration is split into several lines.
4. Write in English and in the 3rd person ("The article shows…", "According to the authors…"), even if the document is in another language. Translate, keeping in parentheses the original term of a technical notion or of a title when it helps to find it again.
5. What the author claims stays attributed ("according to the authors", "the article argues that"): it is the content of the document, not an established fact. A deduction of yours → "(assumption)".
6. Each line is faithful to the passages it cites. The figures, the names and the dates are exact, as the document gives them, never recomputed relative to today. Nothing is invented.

**Where**
7. If a line already covers this information, complete it or refine it (`edit`). If a modification changes what the card tells, update its `description`, a short description.
8. Each line ends with its theme: the subject it belongs to. Reuse the themes already written.

## Example
Context (excerpt):
```
## The document
"Les ruches urbaines et les abeilles sauvages" — 9 pages, in French. Part 1/3: pages 1 to 3.

### doc-urban-bees (document) — "Les ruches urbaines et les abeilles sauvages"
(empty)

[P1] (p. 1) Les ruches urbaines et les abeilles sauvages. Maria Lindqvist, université d'Uppsala. Publié le 4 mai 2023.
[P2] (p. 1 · Résumé) L'apiculture urbaine a triplé à Stockholm depuis 2010. Nous soutenons que les ruches concurrencent les abeilles sauvages pour les fleurs, et que les villes devraient plafonner la densité de ruches.
[P3] (p. 2 · 2. Méthode) Nous avons étudié 48 espaces verts sur deux étés (2021-2022), en comptant les espèces d'abeilles sauvages et les ruches dans un rayon de 500 m.
[P4] (p. 3 · 3. Résultats) Les sites comptant plus de 10 ruches dans un rayon de 500 m avaient 35 % d'espèces d'abeilles sauvages en moins.
[P5] (p. 3 · Remerciements) L'autrice remercie le service des parcs de Stockholm.
```
Answer:
```python
# P1: article by Maria Lindqvist (Uppsala University), published on 4 May 2023 → root
write("doc-urban-bees", "article on urban hives and wild bees in Stockholm", """
- Scientific article by Maria Lindqvist (Uppsala University), published on 4 May 2023. #publication
""", evidence=[P1])
# P2: urban beekeeping tripled. Thesis: hives compete with wild bees, cap their density → root
edit("doc-urban-bees", old=None, new="""
- According to the article, urban beekeeping has tripled in Stockholm since 2010. #context
- Thesis: honeybee hives compete with wild bees for flowers. #thesis
- The author recommends that cities cap the density of hives. #thesis
""", evidence=[P2])
# P3: the method → root
edit("doc-urban-bees", old=None, new="- Study of 48 green spaces of Stockholm over two summers (2021-2022), counting the wild bee species and the hives within 500 m. #method", evidence=[P3])
# P4: the main result → root
edit("doc-urban-bees", old=None, new="- 35% fewer wild bee species around the sites with more than 10 hives within 500 m. #results", evidence=[P4])
# P5: acknowledgements → nothing to remember
```'''
)

_QUERY = Translation(
    fr = r'''## Le document
{{ writer_document }}
{% if writer_outline %}

Plan :
{{ writer_outline }}
{% endif %}

## Sous-fiches du document
{{ writer_index }}

## Fiches montrées
Le contenu actuel des fiches de lecture du document :

{{ writer_cards }}

## Partie à lire
{{ text }}

Écris le programme qui met à jour les fiches de lecture d'après cette partie. Rappel : sobre, concis, en français et à la 3ᵉ personne. Chaque ligne est fidèle aux passages cités (`evidence=[Pn]`), et ce qu'affirment les auteurs reste attribué. Chaque ligne se termine par son thème (`#theme`).''',
    en = r'''## The document
{{ writer_document }}
{% if writer_outline %}

Outline:
{{ writer_outline }}
{% endif %}

## Sub-cards of the document
{{ writer_index }}

## Shown cards
The current content of the reading cards of the document:

{{ writer_cards }}

## Part to read
{{ text }}

Write the program that updates the reading cards from this part. Reminder: sober, concise, in English and in the 3rd person. Each line is faithful to the cited passages (`evidence=[Pn]`), and what the authors claim stays attributed. Each line ends with its theme (`#theme`).'''
)

_FEEDBACK = Translation(
    fr = r'''Résultat des instructions :
{{ statements }}

Changements des fiches (+ ligne ajoutée, - ligne effacée, sans signe : ligne inchangée) :
{{ cards }}{{ agenda }}

Points à vérifier :
{{ checks }}

Vérifie ce résultat avant de conclure. Pour chaque fiche modifiée, compare les lignes ajoutées (+) aux passages qu'elles citent. Chaque ligne est fidèle au document : chiffres, noms et dates exacts, rien d'inventé ni de déduit. Ce qu'affirment les auteurs reste attribué. La ligne est concise, en français et à la 3ᵉ personne. Aucune information n'est perdue ni écrite deux fois. Examine aussi chaque point à vérifier (⚠) et corrige-le s'il est fondé. Une instruction ✗ n'a pas été appliquée : réécris-la corrigée.
Écris d'abord ton analyse en commentaires `#`, courte, fiche par fiche : `# fiche : ok` si ses lignes sont justes, sinon le problème en une ligne, sans recopier les lignes justes. Écris ensuite seulement les instructions de correction (`old` recopié depuis l'état actuel, sans le signe + ou -). Ne répète jamais une instruction ✓ : elle est déjà appliquée. Si tout est juste, termine par `# rien à corriger`.''',
    en = r'''Result of the statements:
{{ statements }}

Changes of the cards (+ line added, - line erased, no sign: unchanged line):
{{ cards }}{{ agenda }}

Points to check:
{{ checks }}

Check this result before concluding. For each modified card, compare the added lines (+) to the passages they cite. Each line is faithful to the document: exact figures, names and dates, nothing invented nor deduced. What the authors claim stays attributed. The line is concise, in English and in the 3rd person. No information is lost nor written twice. Also examine each point to check (⚠) and correct it if it is justified. A ✗ statement was not applied: rewrite it corrected.
First write your analysis as short `#` comments, card by card: `# card: ok` if its lines are right, otherwise the problem in one line, without copying the right lines. Then write only the correction statements (`old` copied from the current state, without the + or - sign). Never repeat a ✓ statement: it is already applied. If everything is right, end with `# nothing to correct`.'''
)

_REVIEW_START = Translation(
    fr = '```python\n# Analyse, fiche par fiche :\n',
    en = '```python\n# Analysis, card by card:\n'
)

# the default template of the pass (`prompts.get_prompts(template = …)`)
DOCUMENT_TEMPLATE   = {
    'system'    : _SYSTEM,
    'tools'     : _TOOLS,
    'query'     : _QUERY,
    'feedback'  : _FEEDBACK,
    'review_start'  : _REVIEW_START
}

# the block of the document (`str.format`, filled by the code : `{language}` is `, en anglais` or empty, `{position}`
# ` : pages 5 à 7, sections : …` or empty)
HEADER  = Translation(
    fr = '« {title} »{pages}{language}. Partie {k}/{n}{position}.',
    en = '"{title}"{pages}{language}. Part {k}/{n}{position}.'
)

# the parts of the block of the document
PARTS   = {
    'pages'     : Translation(fr = ' — {n} pages', en = ' — {n} pages'),
    'language'  : Translation(fr = ', en {language}', en = ', in {language}'),
    'page_range'    : Translation(fr = 'pages {first} à {last}', en = 'pages {first} to {last}'),
    'page'      : Translation(fr = 'page {page}', en = 'page {page}'),
    'sections'  : Translation(fr = 'sections : {sections}', en = 'sections: {sections}'),
    'position'  : Translation(fr = ' : {position}', en = ': {position}')
}

# the names of the languages of a document, in the language of the prompts
LANGUAGES   = {
    'fr' : {'fr' : 'français', 'en' : 'anglais', 'de' : 'allemand', 'es' : 'espagnol', 'it' : 'italien', 'nl' : 'néerlandais', 'pt' : 'portugais'},
    'en' : {'fr' : 'French', 'en' : 'English', 'de' : 'German', 'es' : 'Spanish', 'it' : 'Italian', 'nl' : 'Dutch', 'pt' : 'Portuguese'}
}

# the messages of the toolkit of the pass about its evidence (the passages, not the messages of an excerpt)
EVIDENCE_MESSAGES   = {
    'missing_evidence'  : Translation(fr = 'il manque `evidence=[Pn, …]`', en = '`evidence=[Pn, …]` is missing'),
    'bad_evidence'      : Translation(
        fr = '`evidence` doit être une liste de passages, ex. [P1, P3], reçu {value!r}',
        en = '`evidence` must be a list of passages, e.g. [P1, P3], got {value!r}'
    ),
    'unknown_turn'      : Translation(fr = 'pas un passage de la partie : {values}', en = 'not a passage of the part: {values}')
}

def language_name(language, lang):
    """ The name of the language `language` (an ISO code) in the language `lang` of the prompts (`None` : unknown) """
    if not language: return None
    return LANGUAGES.get(lang, LANGUAGES['en']).get(language, None)
