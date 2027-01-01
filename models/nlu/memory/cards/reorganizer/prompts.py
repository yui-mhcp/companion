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
    The questions of the **reorganizer** (`Translation`s, French — the reference, measured — and English, a faithful
    translation of it). The frame `SYSTEM` is a jinja template (`reorganizer_agent`), the others are `str.format`
    templates :
        - `CATALOGUE` / `CATALOGUE_QUERY`   : the card of a line, by its name, among every card of the family (`cards` :
                      a `CATALOGUE_ROW` each) — the system prompt is the same for every line of a card
        - `COHERENT`    : whether the lines grouped under a new theme share one topic (`YES` / `NO`)
        - `GROUP`       : the card of a group of lines, by its letter
        - `LINE`        : the card of a single line, by its letter
        - `CANDIDATE` / `EXAMPLE`   : a card offered by a letter, one of its lines
    `get_prompts(lang)` : the texts in `lang`, French for another language.
"""

from utils.translation import Translation, get_translation

# the letters of the answers : those of the cards offered (`LETTERS`), no card, yes, no
LETTERS = 'abcdefghijklmnopqrstuvw'
NONE, YES, NO   = 'y', 'o', 'n'

SYSTEM  = Translation(
    fr = "Tu es le module de mémoire à long terme {{ reorganizer_agent | elide }}, une compagne IA. Tu ne parles à personne. Tu ranges ses fiches de mémoire.",
    en = 'You are the long-term memory module of {{ reorganizer_agent }}, an AI companion. You talk to no one. You tidy up her memory cards.'
)

# after the frame, for the questions answered by a letter
LETTER_ONLY = Translation(fr = ' Tu réponds uniquement par une lettre.', en = ' You only answer with a letter.')

# what decides the card of a line
FEELING = Translation(
    fr = "Seul compte le sujet principal de la ligne : ce qui s'y passe ou ce qu'elle apprend, pas ce qu'elle cite en passant, ni l'émotion ressentie.",
    en = 'Only the main topic of the line matters: what happens in it or what it tells, not what it mentions in passing, nor the emotion felt.'
)

CATALOGUE   = Translation(
    fr = """

On te donne une ligne de mémoire. Dis dans quelle fiche on la chercherait. Tu réponds uniquement par le nom exact d'une fiche de la liste, ou `{none}`.

# Règles

1. {feeling}
2. La fiche la plus précise l'emporte.
3. Une fiche accueille tout ce qui touche à son sujet, pas seulement ce qui ressemble à la ligne montrée.
4. Si aucune fiche n'a ce sujet, réponds `{none}`. Un sujet seulement voisin ne suffit pas.

# Les fiches, chacune avec une de ses lignes

{cards}""",
    en = """

You are given a memory line. Tell in which card one would look for it. You only answer with the exact name of a card of the list, or `{none}`.

# Rules

1. {feeling}
2. The most precise card wins.
3. A card takes everything about its topic, not only what looks like the line shown.
4. If no card has this topic, answer `{none}`. A merely neighbouring topic is not enough.

# The cards, each one with one of its lines

{cards}"""
)

CATALOGUE_QUERY = Translation(
    fr = 'Ligne : {line}\n\nLe nom de sa fiche, ou `{none}` :',
    en = 'Line: {line}\n\nThe name of its card, or `{none}`:'
)

# the answer of the catalogue for a line without card
CATALOGUE_NONE  = Translation(fr = 'aucune', en = 'none')

CATALOGUE_ROW   = Translation(fr = '- {title} : {line}', en = '- {title}: {line}')

COHERENT    = Translation(
    fr = """Ces lignes ont été regroupées sous le thème « {theme} » :
{lines}

Parlent-elles toutes, ou presque toutes, d'un même sujet précis ? Un fourre-tout (« vie personnelle », « détails », « divers ») n'est pas un sujet précis.

o : oui, un même sujet précis.
n : non, elles parlent de choses sans rapport.

Ta réponse, une lettre :""",
    en = """These lines were grouped under the theme "{theme}":
{lines}

Are they all, or almost all, about one precise topic? A catch-all ("personal life", "details", "misc") is not a precise topic.

o: yes, one precise topic.
n: no, they are about unrelated things.

Your answer, one letter:"""
)

GROUP   = Translation(
    fr = """Ces lignes parlent d'un même sujet, « {theme} » :
{lines}

Dans laquelle de ces fiches les chercherait-on ? Chaque fiche est montrée avec quelques-unes de ses lignes.

{candidates}
y : aucune, leur sujet n'a pas encore de fiche.

Ta réponse, une lettre :""",
    en = """These lines are about one topic, "{theme}":
{lines}

In which of these cards would one look for them? Each card is shown with some of its lines.

{candidates}
y: none, their topic has no card yet.

Your answer, one letter:"""
)

LINE    = Translation(
    fr = """Une ligne de mémoire :
{lines}

Dans laquelle de ces fiches la chercherait-on ? Chaque fiche est montrée avec quelques-unes de ses lignes. {feeling}

{candidates}
y : aucune, son sujet n'a pas encore de fiche.

Ta réponse, une lettre :""",
    en = """A memory line:
{lines}

In which of these cards would one look for it? Each card is shown with some of its lines. {feeling}

{candidates}
y: none, its topic has no card yet.

Your answer, one letter:"""
)

CANDIDATE   = Translation(fr = '{letter} : {title}', en = '{letter}: {title}')
EXAMPLE     = '  - {}'
BULLET      = '- {}'

LANGS   = ('fr', 'en')

class ReorganizerPrompts:
    """ The texts of the reorganizer in one language (see the module docstring) """
    def __init__(self, lang):
        self.lang   = lang
        self.system = get_translation(SYSTEM, lang)
        self.letter_only    = get_translation(LETTER_ONLY, lang)
        self.feeling    = get_translation(FEELING, lang)
        self.catalogue  = get_translation(CATALOGUE, lang)
        self.catalogue_query    = get_translation(CATALOGUE_QUERY, lang)
        self.catalogue_none = get_translation(CATALOGUE_NONE, lang)
        self.catalogue_row  = get_translation(CATALOGUE_ROW, lang)
        self.coherent   = get_translation(COHERENT, lang)
        self.group      = get_translation(GROUP, lang)
        self.line       = get_translation(LINE, lang)
        self.candidate  = get_translation(CANDIDATE, lang)

    def __repr__(self):
        return '<ReorganizerPrompts lang={}>'.format(self.lang)

    def parts(self):
        """ What defines the prompts (the digest of `prompt_version`) """
        return dict(vars(self))

def get_prompts(lang = None):
    """ The `ReorganizerPrompts` of `lang` (French for another language) """
    return ReorganizerPrompts(lang if lang in LANGS else 'fr')
