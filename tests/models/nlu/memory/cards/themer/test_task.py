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

""" The rethemer (`cards/themer/task.py`) : the card alone in its context (its lines numbered without their theme nor
their bullet, its pointers neither shown nor numbered, the themes already waiting shown with their lines, not
numbered, never its children), one `infer` whose tool loop reviews a program raising a problem, no call without line to theme, the
lines of the store written only, the `ThemeResult` and its record ; the texts of the prompts """

import pytest

from utils.translation import get_translation
from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.themer import CardThemer, ThemeResult, get_prompts, theme_key
from models.nlu.memory.cards.themer import prompts as themer_prompts

from .._helpers import card, state

CARD_LINES = ['- Nom : Totoro. #user-projet', '- Tenues : fiche user-projet-tenues. #user-projet', '- Aime la mer. #user-projet']

def _store(lines = CARD_LINES, ** projet):
    store = CardStore(None)
    store.seed([
        {'name' : 'user', 'description' : 'anna', 'content' : '- x.'},
        {'name' : 'user-projet', 'description' : 'anna : son projet', 'parent' : 'user', 'content' : '\n'.join(lines), ** projet},
        {'name' : 'user-projet-tenues', 'description' : 'ses tenues', 'parent' : 'user-projet', 'content' : '- Du noir.'}
    ], t = 10.)
    return store

def test_the_context_is_the_card_alone():
    context = CardThemer(slug_length = 20).context('user-projet', _store().state, lang = 'fr', agent = 'Totoro')
    prompts = get_prompts('fr')
    assert context.numbered == [0, 2] and (context.display, context.root) == ('user-projet', 'user')
    assert context.query == prompts.query.format(
        name = 'user-projet', description = 'anna : son projet', n = 2, max_name = 20,
        lines = '\n'.join([prompts.line.format(k = 1, line = 'Nom : Totoro.'), prompts.line.format(k = 2, line = 'Aime la mer.')]),
        waiting = ''
    )
    assert 'tenues' not in context.query and context.agent == 'Totoro' and context.waiting == {}

def test_the_themes_already_waiting_are_shown_not_numbered():
    lines = CARD_LINES + ['- Nage le matin. #user-projet-mer', '- Plongée en été. #user-projet-mer']
    store = _store(lines, themes = {'user-projet-mer' : 'La mer'})
    context = CardThemer().context('user-projet', store.state, lang = 'fr', agent = 'Totoro')
    prompts = get_prompts('fr')
    assert context.numbered == [0, 2] and context.waiting == {'user-projet-mer' : [3, 4]}
    block = '\n'.join([prompts.waiting_theme.format(name = 'mer', description = ' (La mer)'), '- Nage le matin.', '- Plongée en été.'])
    assert prompts.waiting.format(themes = block) in context.query and 'L3' not in context.query

def test_a_card_without_line_to_theme_is_not_sent(tool_llm):
    store = _store(['- Tenues : fiche user-projet-tenues. #user-projet', '- Nage. #user-projet-mer'])
    result = CardThemer().theme('user-projet', store, model = tool_llm, lang = 'fr')
    assert tool_llm.model.calls == [] and result.operation is None and result.numbered == 0 and result.waiting == 1

def test_a_program_reviewed_on_problem(tool_llm):
    store  = _store()
    tool_llm.model.reply_text = [
        'theme("projet", [L1], description="x")\n```',
        'theme("identite", [L1], description="Qui est Totoro")\ntheme("loisirs", [L2], description="Ses loisirs")\n```'
    ]
    result = CardThemer().theme('user-projet', store, model = tool_llm, lang = 'fr', agent = 'Totoro')
    assert len(tool_llm.model.calls) == 2 and [p['code'] for p in result.problems] == ['own', 'missing']
    assert result.outputs[0].startswith(get_prompts('fr').review['output'].split('{')[0]) and result.outputs[1] is None
    assert result.unit == theme_key('user-projet', 1) and result.t == 10. and result.missing == []
    assert result.operation.data['lines'] == [['- Nom : Totoro.', 'user-projet-identite'], ['- Aime la mer.', 'user-projet-loisirs']]
    again = ThemeResult.from_record(result.to_record())
    assert again.operation.to_record() == result.operation.to_record() and again.unit == result.unit
    assert CardThemer().theme('absent', store, model = tool_llm) is None

def test_the_lines_of_another_store_are_not_numbered(tool_llm):
    """ `holder` : the store written, whose lines only are rethemed and whose version of the card is decided """
    store, own = _store(), CardStore(None)
    own.seed([{'name' : 'user-projet', 'content' : CARD_LINES[2]}], t = 10.)
    own.put([{'name' : 'user-projet', 'content' : CARD_LINES[2], 'description' : 'x'}], unit = 'u', t = 11.)
    tool_llm.model.reply_text = ['theme("mer", [L1], description="La mer")\n```']
    result = CardThemer().theme('user-projet', store, model = tool_llm, lang = 'fr', holder = own)
    assert result.numbered == 1 and result.unit == theme_key('user-projet', own.get('user-projet').version)
    assert result.operation.data['lines'] == [['- Aime la mer.', 'user-projet-mer']]
    assert CardThemer().theme('user', store, model = tool_llm, holder = own) is None

def test_the_prompt_version():
    themer = CardThemer()
    assert themer.prompt_version(get_prompts('fr')) == themer.prompt_version(get_prompts('fr'))
    assert themer.prompt_version(get_prompts('fr')) != themer.prompt_version(get_prompts('en'))
    assert get_prompts('de').lang == 'fr'

@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_the_texts_of_the_prompts(lang):
    """ Both languages, every text, no « ; » (it rubs off on what the model writes) """
    texts = [get_translation(value, lang) for value in (
        themer_prompts.SYSTEM, themer_prompts.TOOLS, themer_prompts.QUERY, themer_prompts.LINE, themer_prompts.THEME_TOOL,
        themer_prompts.WAITING, themer_prompts.WAITING_THEME
    )] + [get_translation(value, lang) for value in themer_prompts.REVIEW.values()]
    assert all(text and ';' not in text for text in texts)
    assert '{{ python_signatures }}' in get_translation(themer_prompts.TOOLS, lang)

def test_a_pointer_to_a_deeper_card_is_never_numbered():
    """ A pointer to a grandchild (lines routed to it) is a pointer : never numbered, like a pointer to a child """
    store = _store(CARD_LINES + ['- Robes : fiche user-projet-tenues-robes. #user-projet'])
    store.seed([{'name' : 'user-projet-tenues-robes', 'description' : 'ses robes', 'parent' : 'user-projet-tenues', 'content' : '- Rouge.'}], t = 11.)
    context = CardThemer().context('user-projet', store.state, lang = 'fr', agent = 'Totoro')
    assert context.numbered == [0, 2] and 'Robes' not in context.query
