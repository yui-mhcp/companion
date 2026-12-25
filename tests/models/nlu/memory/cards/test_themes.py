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

""" The forms of a line (`cards/themes.py`) : its theme (read tolerantly, written canonical), its
normalized form and the slugs """

import pytest

from models.nlu.memory.cards.themes import (
    by_theme, canonical_themes, line_theme, normalize, set_theme, slugify, strip_theme, theme_slug
)

@pytest.mark.parametrize('text, slug', [
    ('Nausicaä', 'nausicaa'), ("Musique à l'oreille", 'musique-a-l-oreille'), ('  pain--maison ', 'pain-maison'), ('!!', '')
])
def test_slugify(text, slug):
    assert slugify(text) == slug

def test_normalize_ignores_case_accents_bullets_themes_and_punctuation():
    assert normalize('- Habite à Rennes. #logement') == normalize('habite a rennes') == 'habite a rennes'
    assert normalize('* Aime   le THÉ !') == 'aime le the'

def test_the_theme_of_a_line():
    assert line_theme('- Aime Max Richter. #musique') == '#musique'
    assert line_theme('- Aime la musique.') is None and line_theme('- Le #1 du classement.') is None
    assert line_theme('- Écoute du jazz. #Musique-Été') == '#Musique-Été'        # read tolerantly

def test_strip_and_set_a_theme():
    text = '- Aime Max Richter. #musique\n- Habite à Rennes. #logement'
    assert strip_theme(text) == '- Aime Max Richter.\n- Habite à Rennes.'           # the newlines kept
    assert set_theme('- Aime Max Richter. #musique', '#user-musique') == '- Aime Max Richter. #user-musique'
    assert set_theme('- Aime Max Richter. #musique', None) == '- Aime Max Richter.'

def test_lines_by_theme():
    lines = ['- A. #musique', '- B.', '- C. #sport', '- D. #musique']
    assert by_theme(lines) == {'#musique' : ['- A. #musique', '- D. #musique'], None : ['- B.'], '#sport' : ['- C. #sport']}
    assert list(by_theme(lines)) == ['#musique', None, '#sport']

def test_canonical_themes():
    text = '- Pianiste. #Musique\n- Habite à Lyon. #user\n- Joue du piano. #user-piano\n- Sans thème.\n- Vide. #!!'
    assert canonical_themes(text, 'user', 'user').split('\n') == [
        '- Pianiste. #user-musique', '- Habite à Lyon. #user', '- Joue du piano. #user-piano', '- Sans thème.', '- Vide.'
    ]
    # in a sub-card : its own name (or its end) is its core, a name of the namespace of the root is kept, a short
    # theme is a child of the card
    assert canonical_themes('- A. #user-piano\n- B. #concerts\n- C. #piano\n- D. #user-musique', 'user-piano', 'user') == (
        '- A. #user-piano\n- B. #user-piano-concerts\n- C. #user-piano\n- D. #user-musique'
    )
    assert canonical_themes('- A. #tenues', 'totoro-tenues', 'totoro') == '- A. #totoro-tenues'
    # the last word of the card is not repeated : `#piano-jazz` in `user-piano` is its child `jazz`
    assert canonical_themes('- A. #piano-jazz\n- B. #pianiste', 'user-piano', 'user') == '- A. #user-piano-jazz\n- B. #user-piano-pianiste'
    assert canonical_themes(None, 'user', 'user') is None

def test_theme_slug():
    assert theme_slug('user-piano-musique', 'user-piano') == 'musique' and theme_slug('user-musique', 'user-piano') is None
    assert theme_slug(None, 'user') is None
