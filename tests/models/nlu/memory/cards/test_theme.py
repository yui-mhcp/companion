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

""" The `theme` operation (`cards/tools/theme.py`) : the themes of the lines of a card set, matched on its current
content, the descriptions of the new themes kept in the card, lossless ; never offered to a writing pass """

import pytest

from models.nlu.memory.cards import CardError, CardToolkit, Operation
from models.nlu.memory.cards.writer.toolkit import tool_classes
from models.nlu.memory.cards.tools.theme import THEME, Theme

from ._helpers import card, state

SOURCE = {'unit' : 'theme:x@1', 'messages' : []}

def _op(lines, themes = None, name = 'user-projet'):
    return Operation(op = THEME, target = name, rank = 0, data = {'name' : name, 'lines' : lines, 'themes' : themes or {}})

def test_the_themes_of_the_lines_are_set():
    current = state(card('user-projet', '- Le nom : Totoro. #user-projet', '- Porte du noir. #user-projet', '- Pointeur : fiche user-projet-x. #user-projet'))
    changed, _ = Theme.apply(current, _op(
        [['- Porte du noir.', 'user-projet-tenues'], ['- Absent.', 'user-projet-y']],
        {'user-projet-tenues' : ' Les tenues de Totoro ', 'user-projet-y' : 'aucune ligne'}
    ), t = 5., source = SOURCE)
    assert changed.lines == [
        '- Le nom : Totoro. #user-projet', '- Porte du noir. #user-projet-tenues', '- Pointeur : fiche user-projet-x. #user-projet'
    ]
    # the descriptions of the themes some line has, the others dropped
    assert changed.themes == {'user-projet-tenues' : 'Les tenues de Totoro'} and changed.version == 2

def test_a_line_changed_since_keeps_its_theme():
    """ Matched on the current content by the normalized form (case, accents, bullet) : a line edited since the
        rethemer read the card is not found, it keeps its theme """
    current = state(card('user-projet', '- porte du NOIR #user-projet', '- Porte du blanc désormais. #user-projet'))
    changed, _ = Theme.apply(current, _op([['- Porte du noir.', 'user-projet-a'], ['- Porte du blanc.', 'user-projet-b']]), t = 5., source = SOURCE)
    assert changed.lines == ['- porte du NOIR #user-projet-a', '- Porte du blanc désormais. #user-projet']

def test_an_unknown_card_is_refused():
    with pytest.raises(CardError) as error:
        Theme.apply(state(), _op([]), t = 5., source = SOURCE)
    assert error.value.code == 'unknown_card'

def test_the_operation_is_not_offered_to_a_writing_pass():
    assert THEME not in [tool.name for tool in tool_classes()] and THEME not in CardToolkit.describe()['tools']
    assert [tool.name for tool in tool_classes(['theme'])] == [THEME]
