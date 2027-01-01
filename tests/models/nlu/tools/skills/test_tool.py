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

""" ``SkillTool`` : a skill as a versioned tool, deferred by default — its signature rebuilt from its description
(rendered, converted and bound like any tool), its texts from its manifest, its call run by the runner (its result, a
wrong input, a timeout), a call that does not match its signature refused with its signature, each call recorded ; the
formats of the dates of the runner and of the model the same. """

import sys
import typing

import pytest

from models.nlu.tools import ToolError, Toolkit
from models.nlu.tools.skills import SkillCatalog, SkillRunner, SkillTool, annotation_of, call_text, date_kinds, types_note
from models.nlu.tools.skills.dates import HINTS, TYPE_TEXTS, TYPES_NOTE, SoftDate, SoftPeriod
from models.nlu.tools.tool_calls import ToolCall, execute_tool_calls

from ._helpers import runs_skills, write_skill

@pytest.fixture
def skill(tmp_path):
    write_skill(tmp_path / 'skills', 'echo')
    catalog = SkillCatalog(str(tmp_path / 'skills'), runner = SkillRunner(sys.executable, timeout = 2))
    calls   = []
    return SkillTool(catalog.skills()['echo'], catalog.runner, on_call = calls.append), calls

DATES_CODE = '''
import datetime
from typing import Annotated, Optional

def echo(place: str, when: Annotated[Optional[tuple[datetime.date, datetime.date]], "the period"] = None,
         day: datetime.date = None, today: datetime.date = None) -> dict:
    return {'when' : list(when) if when else None, 'day' : day, 'today' : today}
'''
# Thursday 2026-12-10, 19:30 in Paris
THURSDAY = 1796927400.

def _dated(tmp_path, ** kwargs):
    write_skill(tmp_path / 'skills', 'echo', code = DATES_CODE, test = None)
    catalog = SkillCatalog(str(tmp_path / 'skills'), runner = SkillRunner(sys.executable, timeout = 5))
    calls   = []
    tool = SkillTool(catalog.skills()['echo'], catalog.runner, on_call = calls.append, ** kwargs)
    tool.set_clock(THURSDAY, 'Europe/Paris')
    return tool, calls

def test_soft_dates(tmp_path):
    tool, calls = _dated(tmp_path)
    # the day of the turn is filled by the engine, never shown
    assert tool.call_text() == 'echo(place: str, when: Optional[period] = None, day: date = None)'
    assert 'today' not in tool.to_json('fr')['function']['parameters']['properties']
    assert tool.signature.parameters['when'].annotation == typing.Optional[SoftPeriod]
    description = tool.to_json('fr')['function']['parameters']['properties']['when']['description']
    assert description.startswith('the period') and HINTS[('period', True)].get('fr') in description

    assert tool(place = 'x', when = 'ce week-end') == {'when' : ['2026-12-12', '2026-12-13'], 'day' : None, 'today' : '2026-12-10'}
    assert tool(place = 'x', when = ['samedi', 'dimanche'], day = 'demain')['day'] == '2026-12-11'
    assert tool(place = 'x', when = 'samedi')['when'] == ['2026-12-12', '2026-12-12']
    # recorded as written, and as received
    assert calls[0]['arguments']['when'] == 'ce week-end' and calls[0]['resolved']['when'] == ['2026-12-12', '2026-12-13']

    with pytest.raises(ToolError) as error: tool(place = 'x', when = 'bientôt')
    assert error.value.code == 'invalid_date' and calls[-1]['error'] == 'date'
    with pytest.raises(ToolError) as error: tool(place = 'x', day = 'ce week-end')
    assert error.value.code == 'not_a_day'

def test_the_note_of_the_dates(tmp_path):
    """ The types of the dates of a skill, in order, and the sentence telling how they are written : the types present
        only, none without date """
    tool, _ = _dated(tmp_path)
    assert date_kinds(tool.entry) == ['date', 'period']
    assert types_note([], 'fr') is None and types_note(None) is None
    for lang in ('fr', 'en'):
        both = types_note(['period', 'date'], lang)
        assert both.startswith(TYPES_NOTE[True].get(lang).split('{')[0])
        assert both.index(TYPE_TEXTS[('date', True)].get(lang)) < both.index(TYPE_TEXTS[('period', True)].get(lang))
        assert TYPE_TEXTS[('date', True)].get(lang) not in types_note(['period'], lang)
    assert TYPE_TEXTS[('date', False)].get('fr') in types_note(['date'], 'fr', soft = False)
    assert ';' not in types_note(['date', 'period'], 'fr')

def test_iso_dates_only(tmp_path):
    tool, _ = _dated(tmp_path, soft_dates = False)
    assert tool(place = 'x', when = '2026-12-12/2026-12-13')['when'] == ['2026-12-12', '2026-12-13']
    with pytest.raises(ToolError) as error: tool(place = 'x', when = 'ce week-end')
    assert error.value.code == 'invalid_date' and HINTS[('period', False)].get('en') in error.value.format('en')

def test_a_skill_is_a_deferred_versioned_tool(skill):
    tool, _ = skill
    assert tool.deferred and tool.name == 'echo' and tool.version == tool.entry.version
    assert tool.call_text() == "echo(text: str, times: int = 2, sep: Literal['-', ' '] = ' ', tags: Optional[list[str]] = None)"
    schema = tool.to_json('fr')['function']
    assert schema['description'] == 'Répète un texte.' and tool.to_json('en')['function']['description'] == 'Repeats a text.'
    assert schema['parameters']['required'] == ['text']
    assert schema['parameters']['properties']['text'] == {'type' : 'string', 'description' : 'the text to repeat'}
    assert schema['parameters']['properties']['sep']['enum'] == ['-', ' ']
    # bound by a toolkit like any tool : nothing injected
    assert Toolkit([tool]).tools[0] is tool and tool.bind(model = object()) is tool
    assert call_text(tool.entry) == tool.call_text()
    declared = SkillTool(tool.entry, tool.runner, deferred = False)
    assert not declared.deferred and declared.call_text() == tool.call_text()

def test_call(skill):
    tool, calls = skill
    assert tool('a', times = 3, sep = '-') == {'text' : 'a-a-a', 'tags' : []}
    assert calls[-1]['name'] == 'echo' and calls[-1]['error'] is None and calls[-1]['version'] == tool.version
    assert calls[-1]['arguments'] == {'text' : 'a', 'times' : 3, 'sep' : '-'}
    tool('x' * 500, times = 1)
    assert len(calls[-1]['arguments']['text']) < 300

@runs_skills
def test_errors(skill):
    tool, calls = skill
    with pytest.raises(ToolError) as error: tool(text = 'a', times = -1)
    assert error.value.code == 'failed' and 'times is positive' in error.value.format('en')
    with pytest.raises(ToolError) as error: tool(text = 'a', times = 101)
    assert error.value.code == 'timeout'
    assert [call['error'] for call in calls] == ['value', 'timeout']

def test_native_calls_are_converted_and_bound(skill):
    tool, _ = skill
    good, bad = ToolCall(name = 'echo', arguments = {'text' : 'a', 'times' : 2}), ToolCall(name = 'echo', arguments = {'times' : 2})
    execute_tool_calls([good, bad], {'echo' : tool}, lang = 'en')
    assert good.error is None and '"a a"' in good.output
    assert 'invalid_arguments' in bad.error and tool.call_text() in bad.error and 'the text to repeat' in bad.error

def test_annotation_of_a_date():
    assert annotation_of({'type' : 'string', 'format' : 'date'}) is SoftDate
    assert annotation_of({'anyOf' : [{'type' : 'string', 'format' : 'period'}, {'type' : 'null'}]}) == typing.Optional[SoftPeriod]

def test_annotation_of():
    assert annotation_of({'type' : 'string'}) is str and annotation_of({}) is typing.Any
    assert annotation_of({'type' : 'array', 'items' : {'type' : 'integer'}}) == list[int]
    assert annotation_of({'type' : 'object', 'additionalProperties' : {'type' : 'number'}}) == dict[str, float]
    assert annotation_of({'anyOf' : [{'type' : 'boolean'}, {'type' : 'null'}]}) == typing.Optional[bool]
    assert annotation_of({'type' : 'string', 'enum' : ['a', 'b']}) == typing.Literal['a', 'b']

def test_the_formats_of_the_dates_of_the_runner():
    """ The runner (standard library only) writes the formats the model reads """
    from models.nlu.tools.skills import dates, runner

    assert (runner.DATE_FORMAT, runner.PERIOD_FORMAT, runner.TODAY) == (dates.DATE_FORMAT, dates.PERIOD_FORMAT, dates.TODAY)

DISPLAY_CODE = '''
def echo(text: str) -> str:
    return text

def display(result, lang):
    return {'title' : lang, 'blocks' : [{'type' : 'html' if result == 'bad' else 'text', 'text' : result}]}
'''

@pytest.mark.parametrize('beta', [False, True])
def test_the_view_of_a_skill(tmp_path, beta):
    write_skill(tmp_path / 'skills', 'echo', code = DISPLAY_CODE, test = None, metadata = {'display' : 'skill.py:display'})
    catalog = SkillCatalog(str(tmp_path / ('active' if beta else 'skills')), runner = SkillRunner(sys.executable, timeout = 5))
    entry, calls = catalog.skills(str(tmp_path / 'skills'))['echo'], []
    assert entry.beta is beta

    def run(text, lang):
        tool = SkillTool(entry, catalog.runner, on_call = calls.append, display_lang = lang)
        return execute_tool_calls([ToolCall('echo', {'text' : text})], {'echo' : tool})[0]

    call = run('a', 'fr')
    assert call.output == 'a' and [effect.to_record()['display']['title'] for effect in call.effects] == ['fr']
    # not shown by the caller : never asked
    assert run('bad', None).effects == [] and 'display_error' not in calls[-1]
    # a wrong view : the result stands, the agent told in the workshop only
    call = run('bad', 'fr')
    assert call.error is None and call.result == 'bad' and call.effects == []
    assert 'html' in calls[-1]['display_error'] and (call.output != 'bad') is beta
