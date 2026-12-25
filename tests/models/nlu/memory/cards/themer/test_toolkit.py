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

""" The tool of the rethemer (`cards/themer/toolkit.py`) : the lines `L1…` of the card (its pointers excluded), the
calls recorded and checked (a slug empty, too long, the topic of the card or of an ancestor), the lines left without
theme shown again with their text, the themes of the program listed, the review on problem only, the fold of the calls
into one `theme` operation (the last call wins, a theme already waiting keeps its description) """

from models.nlu.memory.cards.themer import BAD_NAME, MISSING, OWN, TOO_LONG, ThemeToolkit, get_prompts
from models.nlu.tools import Interpreter, ToolRound
from models.nlu.tools.tool_calls import PYTHON

from .._helpers import card

PROMPTS = get_prompts('fr')
CARD    = card('user-projet', '- Nom : Totoro. #user-projet', '- Porte du noir. #user-projet', '- Tenues : fiche user-projet-tenues. #user-projet',
               '- Aime la mer. #user-projet', description = 'anna : son projet')

def _api(** kwargs):
    return ThemeToolkit(CARD, display = 'user-projet', root = 'user', numbered = [0, 1, 3], prompts = PROMPTS, ** {'slug_length' : 10, ** kwargs})

def _run(api, code):
    program = Interpreter(api, bindings = api.bindings(), profile = 'expressions', lang = 'fr').run(code)
    tool_round = ToolRound(index = api.rounds, mode = PYTHON, code = code, program = program)
    api.finalize(tool_round)
    return tool_round

def test_the_lines_and_the_tool():
    api = _api()
    assert list(api.bindings()) == ['L1', 'L2', 'L3'] and api.bindings()['L3'].index == 3
    assert list(api.leaves())[0].to_signature('fr').startswith('def theme(name: str, lines: list, description: str):')
    assert '{{ python_signatures }}' in api.tools_format and api.lead == '```python\n'

def test_a_program_without_problem_stops_the_loop():
    api = _api()
    tool_round = _run(api, 'theme("identité", [L1], description="Qui est Totoro")\ntheme("style", [L2, L3], description="Son style")')
    assert tool_round.stop and tool_round.output is None and api.problems == []
    # the canonical themes, as written in the card : its children
    assert [call['theme'] for call in api.calls] == ['user-projet-identite', 'user-projet-style']
    op = api.operation('user-projet')
    assert op.op == 'theme' and op.data['lines'] == [
        ['- Nom : Totoro.', 'user-projet-identite'], ['- Porte du noir.', 'user-projet-style'], ['- Aime la mer.', 'user-projet-style']
    ]
    assert op.data['themes'] == {'user-projet-identite' : 'Qui est Totoro', 'user-projet-style' : 'Son style'}

def test_the_problems_are_reviewed_once():
    api = _api()
    tool_round = _run(api, '\n'.join([
        'theme("projet", [L1], description="x")',                      # the topic of the card
        'theme("un-nom-bien-trop-long", [L2], description="x")',        # beyond the slug length
        'theme("!!", [L3], description="x")',                           # no slug
    ]))
    assert not tool_round.stop and [p['code'] for p in api.problems] == [OWN, TOO_LONG, BAD_NAME, MISSING]
    review = PROMPTS.review
    missing = '\n'.join(PROMPTS.line.format(k = k, line = line) for k, line in ((1, 'Nom : Totoro.'), (2, 'Porte du noir.'), (3, 'Aime la mer.')))
    assert tool_round.output == review['output'].format(problems = '\n'.join([
        review[OWN].format(name = 'projet', max = 10), review[TOO_LONG].format(name = 'un-nom-bien-trop-long', length = 21, max = 10),
        review[BAD_NAME].format(name = '!!', max = 10), review[MISSING].format(lines = missing)
    ]), themes = review['themes'].format(themes = ''))
    # the review : a new call themes the lines again, the last one wins ; then the loop stops whatever
    tool_round = _run(api, 'theme("style", [L1, L2, L3], description="Son style")\ntheme("mer", [L3], description="La mer")')
    assert tool_round.stop and api.missing() == []
    themes, overridden = api.assignment()
    assert themes == {0 : 'user-projet-style', 1 : 'user-projet-style', 3 : 'user-projet-mer'}
    assert overridden == [[3, 'user-projet-style', 'user-projet-mer']]

def test_an_ancestor_is_no_finer_theme():
    api = _api()
    tool_round = _run(api, 'theme("user", [L1, L2, L3], description="x")')
    assert api.calls[0]['theme'] == 'user' and [p['code'] for p in api.problems] == [OWN, MISSING] and not tool_round.stop

def test_the_review_lists_the_themes_of_the_program_and_of_the_card():
    api = _api(waiting = {'user-projet-mer' : 2})
    tool_round = _run(api, 'theme("style", [L1, L2], description="Son style")')
    assert [p['code'] for p in api.problems] == [MISSING]
    assert PROMPTS.review['themes'].format(themes = 'mer (2), style (2)') in tool_round.output

def test_a_theme_already_waiting_keeps_its_description():
    waiting = CARD.copy(themes = {'user-projet-mer' : 'La mer'})
    api = ThemeToolkit(waiting, display = 'user-projet', root = 'user', numbered = [0, 1, 3], prompts = PROMPTS, slug_length = 10)
    _run(api, 'theme("mer", [L3], description="Autre")\ntheme("style", [L1, L2], description="Son style")')
    assert api.operation('user-projet').data['themes'] == {'user-projet-style' : 'Son style'}

def test_a_program_themeing_nothing():
    api = _api(max_rounds = 1)
    tool_round = _run(api, '# rien')
    assert tool_round.stop and api.operation('user-projet') is None and [p['code'] for p in api.problems] == [MISSING]

def test_a_cut_block_is_executed_then_its_missing_lines_reviewed():
    api = _api()
    assert api.continue_truncated
    program = Interpreter(api, bindings = api.bindings(), profile = 'expressions', lang = 'fr').run('theme("style", [L1], description="x")')
    tool_round = ToolRound(index = 0, mode = PYTHON, code = '', program = program, truncated = True, dropped = 'theme("mer", [L')
    api.finalize(tool_round)
    assert not tool_round.stop and api.missing() == [2, 3] and [p['code'] for p in api.problems] == [MISSING]
