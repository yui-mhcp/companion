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
merge of a card of small themes, the `ThemeResult` and its record ; the texts of the prompts """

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

MERGE_LINES = [
    '- Tenues : fiche user-projet-tenues. #user-projet', '- Nage le matin. #user-projet-nage',
    '- Plongée en été. #user-projet-plongee', '- Surf à Biarritz. #user-projet-surf', '- Nage en hiver. #user-projet-nage'
]

def test_a_card_of_small_themes_is_merged():
    """ No line themed by the card, every theme waiting under `min_lines` : its lines numbered with their theme, its
        sub-cards listed (never their lines) ; without `merge`, nothing to send """
    store   = _store(MERGE_LINES)
    prompts = get_prompts('fr')
    assert CardThemer().context('user-projet', store.state, lang = 'fr').numbered == []
    context = CardThemer(merge = True, slug_length = 20).context('user-projet', store.state, lang = 'fr', agent = 'Totoro')
    assert context.merging and context.numbered == [1, 2, 3, 4] and context.waiting == {}
    assert context.query == prompts.merge_query.format(
        name = 'user-projet', description = 'anna : son projet', n = 4, max_name = 20, waiting = '',
        children = prompts.children.format(children = prompts.child.format(name = 'tenues', description = 'ses tenues')),
        lines = '\n'.join([
            prompts.merge_line.format(k = 1, theme = 'nage', line = 'Nage le matin.'),
            prompts.merge_line.format(k = 2, theme = 'plongee', line = 'Plongée en été.'),
            prompts.merge_line.format(k = 3, theme = 'surf', line = 'Surf à Biarritz.'),
            prompts.merge_line.format(k = 4, theme = 'nage', line = 'Nage en hiver.')
        ])
    )
    assert 'Du noir' not in context.query
    # a theme of `min_lines` lines waits, shown not numbered ; a card with a line themed by itself : the usual context
    big = CardThemer(merge = True, min_lines = 2).context('user-projet', store.state, lang = 'fr')
    assert big.numbered == [2, 3] and big.waiting == {'user-projet-nage' : [1, 4]}
    assert not CardThemer(merge = True).context('user-projet', _store().state, lang = 'fr').merging

def test_a_merge_gives_broader_themes(tool_llm):
    store = _store(MERGE_LINES)
    tool_llm.model.reply_text = ['theme("mer", [L1, L2, L3, L4], description="La mer")\n```']
    themer = CardThemer(merge = True)
    result = themer.theme('user-projet', store, model = tool_llm, lang = 'fr', agent = 'Totoro')
    assert result.merge and result.numbered == 4 and result.problems == []
    assert [theme for _, theme in result.operation.data['lines']] == ['user-projet-mer'] * 4
    assert result.operation.data['themes'] == {'user-projet-mer' : 'La mer'}
    assert ThemeResult.from_record(result.to_record()).merge
    assert result.prompt_version == themer.prompt_version(get_prompts('fr'), 'Totoro', merge = True) != \
        themer.prompt_version(get_prompts('fr'), 'Totoro')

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
        themer_prompts.WAITING, themer_prompts.WAITING_THEME, themer_prompts.MERGE_TOOLS, themer_prompts.MERGE_QUERY,
        themer_prompts.MERGE_LINE, themer_prompts.CHILDREN, themer_prompts.CHILD
    )] + [get_translation(value, lang) for value in themer_prompts.REVIEW.values()]
    assert all(text and ';' not in text for text in texts)
    assert all('{{ python_signatures }}' in get_translation(text, lang) for text in (themer_prompts.TOOLS, themer_prompts.MERGE_TOOLS))

def test_a_pointer_to_a_deeper_card_is_never_numbered():
    """ A pointer to a grandchild (lines routed to it) is a pointer : never numbered, like a pointer to a child """
    store = _store(CARD_LINES + ['- Robes : fiche user-projet-tenues-robes. #user-projet'])
    store.seed([{'name' : 'user-projet-tenues-robes', 'description' : 'ses robes', 'parent' : 'user-projet-tenues', 'content' : '- Rouge.'}], t = 11.)
    context = CardThemer().context('user-projet', store.state, lang = 'fr', agent = 'Totoro')
    assert context.numbered == [0, 2] and 'Robes' not in context.query
