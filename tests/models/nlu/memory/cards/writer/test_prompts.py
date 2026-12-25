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

""" The texts of the writer (`cards/prompts.py`), structurally — never their sentences : both languages hold
the same keys and placeholders (the texts of the tools too), each template uses only the variables the writer
gives it, a name starting with a vowel is elided, the language falls back on French, the identity card is
translated between its displayed name and its name in the store, and `prompt_version` identifies a prompt """

import re
import string

import jinja2
import jinja2.meta
import pytest

from utils.text import elide, format_text
from models.nlu.conversations import Message
from models.nlu.memory.cards import AGENT, CardWriter, WriterPrompts, check_round, get_prompts
from models.nlu.memory.utils import Unit, dates

from .._helpers import TZ, card, run, state, tool_texts, toolkit, unit

LANGS = ('fr', 'en')

# the variables given to each template (`CardWriter.prompt_kwargs`, `PromptFormatter`, `review.format_feedback`)
WRITER_VARIABLES = {'writer_user', 'writer_agent', 'writer_agent_card'}
VARIABLES = {
    'system'    : WRITER_VARIABLES,
    'tools'     : WRITER_VARIABLES | {'python_signatures'},
    'query'     : WRITER_VARIABLES | {'writer_index', 'writer_cards', 'writer_agenda', 'writer_timezone', 'text'},
    'feedback'  : {'statements', 'cards', 'agenda', 'checks'}
}

def _fields(text):
    return {field for _, field, _, _ in string.Formatter().parse(text) if field}

def _variables(template):
    env = jinja2.Environment()
    env.filters['elide'] = elide
    return jinja2.meta.find_undeclared_variables(env.parse(template))

def test_both_languages_hold_the_same_texts():
    fr, en = get_prompts('fr'), get_prompts('en')
    assert set(fr.messages) == set(en.messages) and set(fr.user_card) == set(en.user_card)
    assert set(fr.agent_card_data) == set(en.agent_card_data)
    for key, text in fr.messages.items():
        assert _fields(text) == _fields(en.messages[key]), key
    for part in VARIABLES:
        assert _variables(getattr(fr, part)) == _variables(getattr(en, part)), part
    # the same numbered rules
    rules = lambda text: re.findall(r'^(\d+)\. ', text, re.M)
    assert rules(fr.tools) == rules(en.tools) and rules(fr.tools)

def test_the_texts_of_the_tools_exist_in_both_languages():
    for key, texts in tool_texts():
        assert set(texts) == set(LANGS), key
        assert _fields(texts['fr']) == _fields(texts['en']), key

@pytest.mark.parametrize('lang', LANGS)
def test_each_template_uses_the_variables_of_the_writer(lang):
    prompts = get_prompts(lang)
    for part, given in VARIABLES.items():
        assert _variables(getattr(prompts, part)) <= given, part
    # the identity card is a variable of the frame, the API and the query
    for part in ('system', 'tools', 'query'):
        assert 'writer_agent_card' in _variables(getattr(prompts, part))
    # the forced starts open a python block
    assert prompts.review_start.startswith('```python\n') and prompts.continue_start.startswith('```python\n')

def test_a_vowel_name_is_elided():
    """ « d'Anna », never « de Anna » : the frame and the API of the writer """
    prompts   = get_prompts('fr', agent = 'Anna')
    variables = {'writer_user' : 'Émile', 'writer_agent' : 'Anna', 'writer_agent_card' : prompts.agent_card}
    texts     = format_text(prompts.system, ** variables) + format_text(prompts.tools, python_signatures = '', ** variables)
    assert "d'Anna" in texts and "d'Émile" in texts
    assert 'de Anna' not in texts and 'de Émile' not in texts and 'que Anna' not in texts

def test_the_language_falls_back_on_french():
    assert get_prompts('en').lang == 'en' and get_prompts('xx').lang == 'fr' and get_prompts(None).lang == 'fr'
    assert isinstance(get_prompts('fr'), WriterPrompts)

def test_the_prompts_translate_the_identity_card():
    prompts = get_prompts('fr', agent = 'Totoro')
    assert (prompts.agent, prompts.agent_card) == ('Totoro', 'totoro')
    assert prompts.display(AGENT) == 'totoro' and prompts.display('velo') == 'velo'
    assert prompts.resolve('totoro') == AGENT and prompts.resolve(AGENT) == AGENT and prompts.resolve('velo') == 'velo'
    assert get_prompts('fr').agent_card == AGENT

def test_the_prompt_version():
    writer  = CardWriter()
    version = writer.prompt_version(get_prompts('fr'), 'Totoro')
    assert version == writer.prompt_version(get_prompts('fr'), 'Totoro')
    assert version != writer.prompt_version(get_prompts('fr'), 'Calcifer') != writer.prompt_version(get_prompts('en'), 'Calcifer')
    # the task's `agent_name` overrides the agent of the unit
    named = CardWriter(agent_name = 'Totoro')
    assert named.prompt_version(get_prompts('fr'), 'Calcifer') == version
    assert named.get_prompts('fr', 'Calcifer').agent_card == 'totoro' and CardWriter().get_prompts(None, 'Calcifer').lang == 'fr'
    assert CardWriter(lang = 'en').get_prompts(unit('x').lang).lang == 'fr'

@pytest.mark.parametrize('lang', LANGS)
def test_the_example_is_a_valid_program(lang):
    """ The example of the API section, run on its own context (its cards and its messages, parsed from the
        prompt) : every statement succeeds and no line is flagged by the checks """
    prompts   = get_prompts(lang, agent = 'Totoro')
    variables = {'writer_user' : 'anna', 'writer_agent' : 'Totoro', 'writer_agent_card' : prompts.agent_card}
    example   = format_text(prompts.tools, python_signatures = '', ** variables).rsplit('\n## ', 1)[1]
    context, code = re.search(r'```\n(.*?)```.*?```python\n(.*?)```', example, re.S).groups()

    cards, current = [], None
    for line in context.split('\n'):
        header = re.match(r'### (\S+) \((\w+)\) — (.*)', line)
        if header:
            current = {'name' : header.group(1), 'kind' : header.group(2), 'description' : header.group(3), 'lines' : []}
            cards.append(current)
        elif line.startswith('- ') and current is not None:
            current['lines'].append(line)
    turns = re.findall(r'^\[T\d+\] (\d{4}-\d\d-\d\d \d\d:\d\d) \S+ — [^:]+ : (.*)$', context, re.M)
    messages = [
        Message(role = 'user' if i % 2 == 0 else 'assistant', content = content, user = 'anna', id = 'm{}'.format(i),
                time = dates.parse_iso(when, tz = TZ)[0])
        for i, (when, content) in enumerate(turns)
    ]
    assert cards and len(messages) >= 2

    api    = toolkit(
        state(* [card(c['name'], * c['lines'], kind = c['kind'], description = c['description']) for c in cards]),
        Unit(id = 'u', conv = 'c', session = 's', lang = lang, tz = TZ, messages = messages), prompts = prompts
    )
    round_ = run(api, code)
    assert [s.error for s in round_.statements if s.error] == [] and api.accepted
    assert check_round(round_, prompts, today = dates.format_iso(messages[-1].time, 'day', tz = TZ)) == []
