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
    The texts of the **rethemer** (`Translation`s, French — the reference, measured — and English, a faithful
    translation of it) :
        - `SYSTEM`  : the frame (the `system` section of the prompt, a jinja template : `themer_agent`)
        - `TOOLS`   : the task, the stub of the tool (`{{ python_signatures }}`), the rules and the example — the
                      `python_tools_format` of its call, i.e. the `python_tools` section of the system prompt
        - `QUERY`   : the user message : the card, its numbered lines (its lines themed by the card itself), and the
                      themes already waiting in the card with their lines (`WAITING`, not numbered) — `str.format`
                      templates
        - `MERGE_TOOLS` / `MERGE_QUERY` : the same, for a card whose lines all wait under themes too small to become a
                      sub-card (the **merge** : its lines numbered with their current theme, its sub-cards listed, see
                      `task.py`)
        - `THEME_TOOL`  : the docstring of the tool `theme`
        - `REVIEW`  : the output of the program when it raises a problem (`output` : one line per problem —
                      `bad_name`, `too_long`, `own`, `missing` (the lines without theme, each one with its text) —,
                      then the themes of the program with their number of lines, `themes`) — `str.format` templates
    `get_prompts(lang)` : the texts in `lang`, French for another language.
"""

from utils.translation import Translation, get_translation

SYSTEM  = Translation(
    fr = "Tu es le module de mémoire à long terme {{ themer_agent | elide }}, une compagne IA. Tu ne parles à personne. Tu ranges ses fiches de mémoire.",
    en = 'You are the long-term memory module of {{ themer_agent }}, an AI companion. You talk to no one. You tidy up her memory cards.'
)

TOOLS   = Translation(
    fr = r'''# Ta tâche

On te montre une fiche, ses lignes numérotées `L1`, `L2`… Toutes ses lignes portent le même thème : le sujet de la fiche. Donne à chaque ligne un thème plus précis, en regroupant les lignes qui parlent du même sujet. Écris un programme Python :

```python
{{ python_signatures }}
```

Avant chaque appel, un commentaire `# thème : ce que ces lignes ont en commun`.

# Règles

1. Chaque ligne reçoit un thème, un seul. Cite les lignes par leur numéro, ne les recopie jamais.
2. Un thème couvre un sujet précis, qu'on voudrait retrouver d'un coup. Il regroupe le plus souvent plusieurs lignes : une ligne seule ne prend un thème à elle que si son sujet n'a rien de commun avec les autres lignes. Deux petits sujets voisins partagent un thème. Jamais de fourre-tout (« divers », « autres », « général »), ni le sujet de la fiche entière.
3. Le nom d'un thème est en français, même si les lignes citent des termes dans une autre langue.

# Exemple

Fiche `user-cuisine` (Marc : cuisine) :
L1 : Cuisine presque tous les soirs.
L2 : Fait son pain lui-même, au levain.
L3 : Son levain s'appelle Gaston, il a 3 ans.
L4 : Rate souvent la cuisson de la croûte.
L5 : Veut essayer le pain de seigle.
L6 : Restaurant préféré : un libanais près de chez lui.
L7 : Va au restaurant japonais avec sa sœur une fois par mois.
L8 : Évite le restaurant le vendredi soir (trop de monde).
L9 : Commande une pizza le dimanche soir.
L10 : Ne mange plus de viande rouge depuis 2025.
L11 : Aime les plats épicés.
L12 : A acheté un robot pâtissier en 2026.
L13 : Cherche une bonne cocotte en fonte.

```python
# habitudes : ce qu'il cuisine et mange au quotidien
theme("habitudes", [L1, L10, L11], description="Les habitudes alimentaires de Marc")
# pain : le pain au levain qu'il fait lui-même
theme("pain", [L2, L3, L4, L5], description="Le pain au levain de Marc")
# restaurants : où et quand il mange dehors ou commande
theme("restaurants", [L6, L7, L8, L9], description="Les restaurants et les commandes de Marc")
# equipement : ses ustensiles
theme("equipement", [L12, L13], description="L'équipement de cuisine de Marc")
```''',
    en = r'''# Your task

You are shown a card, its lines numbered `L1`, `L2`… All its lines carry the same theme: the topic of the card. Give each line a finer theme, grouping the lines that talk about the same topic. Write a Python program:

```python
{{ python_signatures }}
```

Before each call, a comment `# theme: what these lines have in common`.

# Rules

1. Each line gets a theme, a single one. Cite the lines by their number, never copy them.
2. A theme covers a precise topic, one we would want to find at once. It usually groups several lines: a single line gets a theme of its own only if its topic has nothing in common with the other lines. Two small neighbouring topics share a theme. Never a catch-all ("misc", "other", "general"), nor the topic of the whole card.
3. The name of a theme is in English, even if the lines quote terms in another language.

# Example

Card `user-cooking` (Marc: cooking):
L1: Cooks almost every evening.
L2: Bakes his own bread, with sourdough.
L3: His sourdough starter is called Gaston, it is 3 years old.
L4: Often fails the baking of the crust.
L5: Wants to try rye bread.
L6: Favourite restaurant: a Lebanese one near his home.
L7: Goes to a Japanese restaurant with his sister once a month.
L8: Avoids restaurants on Friday evenings (too crowded).
L9: Orders a pizza on Sunday evenings.
L10: No longer eats red meat since 2025.
L11: Likes spicy dishes.
L12: Bought a stand mixer in 2026.
L13: Is looking for a good cast-iron pot.

```python
# habits: what he cooks and eats every day
theme("habits", [L1, L10, L11], description="The eating habits of Marc")
# bread: the sourdough bread he bakes himself
theme("bread", [L2, L3, L4, L5], description="The sourdough bread of Marc")
# restaurants: where and when he eats out or orders
theme("restaurants", [L6, L7, L8, L9], description="The restaurants and the orders of Marc")
# equipment: his utensils
theme("equipment", [L12, L13], description="The cooking equipment of Marc")
```'''
)

MERGE_TOOLS = Translation(
    fr = r'''# Ta tâche

On te montre une fiche trop longue, ses lignes numérotées `L1`, `L2`… avec leur thème actuel. Ces thèmes sont trop petits : aucun ne rassemble assez de lignes pour devenir une sous-fiche, alors toutes les lignes restent dans la fiche. Donne à chaque ligne un thème plus large, en regroupant les lignes qui parlent d'un même sujet. Écris un programme Python :

```python
{{ python_signatures }}
```

Avant chaque appel, un commentaire `# thème : ce que ces lignes ont en commun`.

# Règles

1. Chaque ligne reçoit un thème, un seul. Cite les lignes par leur numéro, ne les recopie jamais.
2. Un thème rassemble plusieurs lignes, au moins trois quand c'est possible. Regroupe les petits sujets voisins sous un sujet plus large qui les couvre tous. Une ligne garde un thème à elle seulement si son sujet n'a rien de commun avec les autres lignes. Jamais de fourre-tout (« divers », « autres », « général »), ni le sujet de la fiche entière.
3. Quand des lignes parlent du sujet d'une sous-fiche existante, donne-leur son nom exact : elles y seront rangées.
4. Le nom d'un thème est en français, même si les lignes citent des termes dans une autre langue.

# Exemple

Fiche `user-cuisine` (Marc : cuisine). Sous-fiche existante : `equipement` (L'équipement de cuisine de Marc).
L1 (levain) : Son levain s'appelle Gaston, il a 3 ans.
L2 (croute) : Rate souvent la cuisson de la croûte.
L3 (seigle) : Veut essayer le pain de seigle.
L4 (libanais) : Restaurant préféré : un libanais près de chez lui.
L5 (japonais) : Va au restaurant japonais avec sa sœur une fois par mois.
L6 (pizza) : Commande une pizza le dimanche soir.
L7 (robot) : A acheté un robot pâtissier en 2026.

```python
# pain : le pain au levain qu'il fait lui-même
theme("pain", [L1, L2, L3], description="Le pain au levain de Marc")
# restaurants : où et quand il mange dehors ou commande
theme("restaurants", [L4, L5, L6], description="Les restaurants et les commandes de Marc")
# equipement : la sous-fiche existante de ses ustensiles
theme("equipement", [L7], description="L'équipement de cuisine de Marc")
```''',
    en = r'''# Your task

You are shown a card that is too long, its lines numbered `L1`, `L2`… with their current theme. These themes are too small: none of them gathers enough lines to become a sub-card, so every line stays in the card. Give each line a broader theme, grouping the lines that talk about the same topic. Write a Python program:

```python
{{ python_signatures }}
```

Before each call, a comment `# theme: what these lines have in common`.

# Rules

1. Each line gets a theme, a single one. Cite the lines by their number, never copy them.
2. A theme gathers several lines, at least three when possible. Group the small neighbouring topics under a broader topic that covers them all. A line keeps a theme of its own only if its topic has nothing in common with the other lines. Never a catch-all ("misc", "other", "general"), nor the topic of the whole card.
3. When lines talk about the topic of an existing sub-card, give them its exact name: they will be moved into it.
4. The name of a theme is in English, even if the lines quote terms in another language.

# Example

Card `user-cooking` (Marc: cooking). Existing sub-card: `equipment` (The cooking equipment of Marc).
L1 (starter): His sourdough starter is called Gaston, it is 3 years old.
L2 (crust): Often fails the baking of the crust.
L3 (rye): Wants to try rye bread.
L4 (lebanese): Favourite restaurant: a Lebanese one near his home.
L5 (japanese): Goes to a Japanese restaurant with his sister once a month.
L6 (pizza): Orders a pizza on Sunday evenings.
L7 (mixer): Bought a stand mixer in 2026.

```python
# bread: the sourdough bread he bakes himself
theme("bread", [L1, L2, L3], description="The sourdough bread of Marc")
# restaurants: where and when he eats out or orders
theme("restaurants", [L4, L5, L6], description="The restaurants and the orders of Marc")
# equipment: the existing sub-card of his utensils
theme("equipment", [L7], description="The cooking equipment of Marc")
```'''
)

MERGE_QUERY = Translation(
    fr = "Fiche `{name}` ({description}), {n} lignes à regrouper. Le nom d'un thème : au plus {max_name} caractères.{children}{waiting}\n\nSes lignes, avec leur thème actuel :\n{lines}",
    en = 'Card `{name}` ({description}), {n} lines to group. The name of a theme: at most {max_name} characters.{children}{waiting}\n\nIts lines, with their current theme:\n{lines}'
)

# the sub-cards of a card merged (`{children}` of `MERGE_QUERY`, empty without any)
CHILDREN    = Translation(
    fr = '\n\nSes sous-fiches existantes (un thème à leur nom range les lignes dedans) :\n{children}',
    en = '\n\nIts existing sub-cards (a theme of their name moves the lines into them):\n{children}'
)
CHILD       = Translation(fr = '`{name}` : {description}', en = '`{name}`: {description}')

# a numbered line of a merge, with its current theme
MERGE_LINE  = Translation(fr = 'L{k} ({theme}) : {line}', en = 'L{k} ({theme}): {line}')

QUERY   = Translation(
    fr = "Fiche `{name}` ({description}), {n} lignes. Le nom d'un thème : au plus {max_name} caractères.{waiting}\n\nSes lignes :\n{lines}",
    en = 'Card `{name}` ({description}), {n} lines. The name of a theme: at most {max_name} characters.{waiting}\n\nIts lines:\n{lines}'
)

# the themes already waiting in the card (`{waiting}` of the query, empty without any), each one with its lines
WAITING = Translation(
    fr = "\n\nThèmes déjà posés dans la fiche : leurs lignes ne sont pas numérotées et gardent leur thème. Donne aussi un de ces thèmes, sous son nom exact, aux lignes numérotées qui en parlent.\n{themes}",
    en = '\n\nThemes already set in the card: their lines are not numbered and keep their theme. Also give one of these themes, under its exact name, to the numbered lines about it.\n{themes}'
)
WAITING_THEME   = Translation(fr = '`{name}`{description} :', en = '`{name}`{description}:')


# a numbered line of the query
LINE    = Translation(fr = 'L{k} : {line}', en = 'L{k}: {line}')

THEME_TOOL  = Translation(
    fr = "Donne le thème `name` aux lignes `lines` (ex. [L3, L7, L9]). `name` : le sujet en un slug court (1 à 3 mots en français, minuscules, sans accent, des tirets). `description` : une phrase courte, ce que ces lignes permettent de savoir.",
    en = 'Gives the theme `name` to the lines `lines` (e.g. [L3, L7, L9]). `name`: the topic as a short slug (1 to 3 words in English, lowercase, no accents, hyphens). `description`: a short sentence, what these lines tell.'
)

REVIEW  = {
    'output'    : Translation(
        fr = "Résultat de ton programme :\n{problems}\n\n{themes}\n\nCorrige avec de nouveaux appels `theme` : un nouvel appel donne de nouveau un thème aux lignes qu'il cite. Si tout est correct, écris seulement `# ok`.",
        en = 'Result of your program:\n{problems}\n\n{themes}\n\nCorrect it with new `theme` calls: a new call gives a theme again to the lines it cites. If everything is correct, only write `# ok`.'
    ),
    'themes'    : Translation(fr = 'Thèmes de ton programme : {themes}.', en = 'Themes of your program: {themes}.'),
    'bad_name'  : Translation(
        fr = "✗ `{name}` : un thème est un slug de 1 à 3 mots en français, minuscules, sans accent, des tirets, au plus {max} caractères. Ses lignes n'ont pas de thème.",
        en = '✗ `{name}`: a theme is a slug of 1 to 3 words in English, lowercase, no accents, hyphens, at most {max} characters. Its lines have no theme.'
    ),
    'too_long'  : Translation(
        fr = "✗ `{name}` : nom trop long ({length} caractères, au plus {max}). Ses lignes n'ont pas de thème.",
        en = '✗ `{name}`: name too long ({length} characters, at most {max}). Its lines have no theme.'
    ),
    'own'       : Translation(
        fr = "✗ `{name}` : c'est le sujet de la fiche entière. Donne à ces lignes un thème plus précis.",
        en = '✗ `{name}`: it is the topic of the whole card. Give these lines a finer theme.'
    ),
    'missing'   : Translation(
        fr = "✗ ces lignes n'ont pas de thème :\n{lines}\nDonne à chacune le thème le plus proche parmi ceux de ton programme, ou un nouveau thème si son sujet est vraiment différent.",
        en = '✗ these lines have no theme:\n{lines}\nGive each one the closest theme among those of your program, or a new theme if its topic is really different.'
    )
}

# the forced start of the review block
LEAD    = '```python\n'

LANGS   = ('fr', 'en')

class ThemerPrompts:
    """ The texts of the rethemer in one language (see the module docstring) """
    def __init__(self, lang):
        self.lang   = lang
        self.system = get_translation(SYSTEM, lang)
        self.tools  = get_translation(TOOLS, lang)
        self.query  = get_translation(QUERY, lang)
        self.line   = get_translation(LINE, lang)
        self.waiting    = get_translation(WAITING, lang)
        self.waiting_theme  = get_translation(WAITING_THEME, lang)
        self.theme_tool = THEME_TOOL
        self.review = {key : get_translation(text, lang) for key, text in REVIEW.items()}
        self.merge_tools    = get_translation(MERGE_TOOLS, lang)
        self.merge_query    = get_translation(MERGE_QUERY, lang)
        self.merge_line = get_translation(MERGE_LINE, lang)
        self.children   = get_translation(CHILDREN, lang)
        self.child      = get_translation(CHILD, lang)

    def __repr__(self):
        return '<ThemerPrompts lang={}>'.format(self.lang)

    def parts(self, merge = False):
        """ What defines the prompt (the digest of `prompt_version`) : with `merge`, the texts of the merge too """
        parts = {
            'system' : self.system, 'tools' : self.tools, 'query' : self.query, 'line' : self.line,
            'waiting' : self.waiting, 'waiting_theme' : self.waiting_theme,
            'theme_tool' : get_translation(self.theme_tool, self.lang), 'review' : self.review, 'lead' : LEAD
        }
        if merge: parts.update({
            'merge_tools' : self.merge_tools, 'merge_query' : self.merge_query, 'merge_line' : self.merge_line,
            'children' : self.children, 'child' : self.child
        })
        return parts

def get_prompts(lang = None):
    """ The `ThemerPrompts` of `lang` (French for another language) """
    return ThemerPrompts(lang if lang in LANGS else 'fr')
