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

""" The views : written as JSON out of the engine then read again (every key and value checked, the files refused, the
size bounded), shown by a call of any tool (an effect with the id of its call), never failing it. """

import pytest

from models.nlu.tools import Tool, tool
from models.nlu.tools.tool_calls import NATIVE, PYTHON, ToolCall, ToolRound, add_call_note, execute_round, execute_tool_calls
from models.nlu.tools import Toolkit
from models.nlu.tools.views import (
    ICONS, MAX_VIEW_LENGTH, Cell, Diff, Display, Fact, Facts, Grid, Media, Note, Text, Tile, Tiles, View, show_view
)

VIEW = View('Weather', [
    Tiles([Tile('Sat', icon = 'sun', alt = 'clear sky', value = '15°', detail = '6°'), Tile(value = 3, tone = 'warn')], label = 'Days'),
    Facts([Fact('Wind', ['12 km/h', 3], warn = True)]), Note('Windy', warn = True), Text('**b**', format = 'markdown'),
    Grid([[Cell('X', tone = 'ok', mark = True), '']])
], summary = 'Sunny')

def test_a_view_is_read_as_it_is_written():
    assert View.from_dict(VIEW.to_dict()) == VIEW
    # the optional keys left out, the texts and the cells as they are
    short = View.from_dict({'title' : 'T', 'blocks' : ['a', {'type' : 'grid', 'rows' : [['x', 1]]}, {'type' : 'tiles', 'tiles' : [{'value' : 4}]}]})
    assert short == View('T', [Text('a'), Grid([['x', '1']]), Tiles([Tile(value = '4')])])

@pytest.mark.parametrize('data, message', [
    (None, 'object'), ([], 'object'), ({'blocks' : ['a']}, 'title'), ({'title' : 'T'}, 'blocks'), ({'title' : 'T', 'blocks' : []}, 'blocks'),
    ({'title' : 'T', 'blocks' : ['a'], 'html' : 'x'}, 'html'), ({'title' : ['T'], 'blocks' : ['a']}, 'title')
])
def test_a_wrong_view_is_refused(data, message):
    with pytest.raises(ValueError, match = message): View.from_dict(data)

@pytest.mark.parametrize('block, message', [
    (3, 'object'), ({'text' : 'a'}, 'unknown block'), ({'type' : ['text']}, 'unknown block'), ({'type' : 'html', 'text' : 'a'}, 'unknown block'),
    ({'type' : 'text'}, 'complete'), ({'type' : 'text', 'text' : {}}, '`text`'), ({'type' : 'text', 'text' : 'a', 'format' : 'html'}, 'format'),
    ({'type' : 'note', 'text' : 'a', 'warn' : 'yes'}, '`warn`'), ({'type' : 'facts'}, 'facts'),
    ({'type' : 'facts', 'facts' : [{'values' : []}]}, 'complete'), ({'type' : 'facts', 'facts' : [{'label' : 'a', 'values' : [{}]}]}, 'value'),
    ({'type' : 'grid', 'rows' : [['a'], []]}, 'rows'), ({'type' : 'tiles', 'tiles' : []}, 'at least one'),
    ({'type' : 'tiles', 'tiles' : [{'icon' : 'tornado'}]}, 'icon'), ({'type' : 'tiles', 'tiles' : [{'tone' : 'pink'}]}, 'tone')
])
def test_a_wrong_block_is_refused(block, message):
    with pytest.raises(ValueError, match = message): View.from_dict({'title' : 'T', 'blocks' : [block]})

@pytest.mark.parametrize('block', [Media('/uploads/a.png'), Diff('--- a/x\n+++ b/x\n'), Diff('')])
def test_a_block_of_the_engine_is_refused_unless_trusted(block):
    data = View('T', [block]).to_dict()
    with pytest.raises(ValueError, match = 'unknown block'): View.from_dict(data)
    assert View.from_dict(data, trusted = True).blocks == [block]

def test_the_defaults_of_a_view_are_not_written():
    """ The keys at their default left out, a neutral cell written as its text : a large board fits """
    assert View('T', ['a', Note('b'), Facts([Fact('c')]), Tiles([Tile(value = 0)]), Grid([['', Cell('X', mark = True)]])]).to_dict() == {
        'title' : 'T', 'blocks' : [
            {'type' : 'text', 'text' : 'a'}, {'type' : 'note', 'text' : 'b'},
            {'type' : 'facts', 'facts' : [{'label' : 'c', 'values' : []}]}, {'type' : 'tiles', 'tiles' : [{'value' : '0'}]},
            {'type' : 'grid', 'rows' : [['', {'text' : 'X', 'mark' : True}]]}
        ]
    }
    board = {'title' : 'T', 'blocks' : [{'type' : 'grid', 'rows' : [[{'text' : 'P', 'tone' : 'accent'}] * 19] * 19}]}
    assert View.from_dict(board).to_dict() == board

def test_a_view_is_bounded_and_json():
    with pytest.raises(ValueError, match = 'too long'): View.from_dict({'title' : 'T', 'blocks' : ['a' * MAX_VIEW_LENGTH]})
    with pytest.raises(ValueError):
        View.from_dict({'title' : 'T', 'blocks' : [{'type' : 'facts', 'facts' : [{'label' : 'a', 'values' : [float('nan')]}]}]})

class Weather(Tool):
    """ A tool showing what it found """
    name    = 'weather'

    def __init__(self, view = VIEW):
        self.view = view
        super().__init__()

    def call(self, place : str):
        self.shown = self.show(self.view)
        if place == 'nowhere': raise ValueError('unknown place')
        return 'sunny'

def test_a_call_shows_its_view():
    call = execute_tool_calls([ToolCall('weather', {'place' : 'Lyon'})], {'weather' : Weather()})[0]
    assert call.output == 'sunny' and call.effects == [Display(VIEW, tool = 'weather', call_id = call.id)]
    assert call.effects[0].to_record() == {'call_id' : call.id, 'tool' : 'weather', 'display' : VIEW.to_dict()}
    # a failed call shows nothing
    assert execute_tool_calls([ToolCall('weather', {'place' : 'nowhere'})], {'weather' : Weather()})[0].effects == []

def test_a_function_shows_a_view():
    @tool
    def weather(place : str):
        """ The weather """
        show_view(VIEW)
        return 'sunny'
    call = execute_tool_calls([ToolCall('weather', {'place' : 'Lyon'})], {'weather' : weather})[0]
    assert call.effects[0].view is VIEW

@pytest.mark.parametrize('view', [None, View('T'), View('T', ['a' * MAX_VIEW_LENGTH]), View('T', [Facts([Fact('a', [object()])])])])
def test_a_view_never_fails_its_call(view):
    weather = Weather(view)
    call = execute_tool_calls([ToolCall('weather', {'place' : 'Lyon'})], {'weather' : weather})[0]
    assert call.output == 'sunny' and call.effects == [] and weather.shown is False

def test_nothing_is_shown_out_of_a_turn():
    weather = Weather()
    assert weather('Lyon') == 'sunny' and weather.shown is False

def test_a_note_ends_the_result_of_its_call():
    calls = [ToolCall('weather', {'place' : place}) for place in ('Lyon', 'Paris')]
    native = ToolRound(index = 0, mode = NATIVE, calls = calls)
    execute_round(native, None, [Weather()])
    add_call_note(native, calls[1].id, 'note')
    assert [call.output for call in calls] == ['sunny', 'sunny\nnote']

    program = ToolRound(index = 0, mode = PYTHON, code = "weather('Lyon')")
    execute_round(program, Toolkit([Weather()]), [Weather()])
    add_call_note(program, program.id, 'note')
    assert program.output == 'sunny\nnote' and program.effects[0].call_id == program.id
