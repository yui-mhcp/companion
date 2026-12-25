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

""" The single-letter questions of the gate (`cards/gate/questions.py`) : the answers of a card stop at its cap (the
filter's, its parent's), a child of a card answered private is never asked, a doubt is recorded as such, an unparseable
answer seals ; a confirmation is refused by default ; a line is asked alone with its card, its answers up to its cap. """

from models.nlu.memory.cards.gate import CardItem, GateQuestions

LAYERS = [('public', 'open'), ('protected', 'announced')]

def _item(name, parent = 'agent', depth = 1, cap = 'open'):
    return CardItem(name = name, display = name, description = name, digest = name, parent = parent, depth = depth, cap = cap)

def test_the_levels_of_the_cards(tool_llm):
    tool_llm.model.reply_text = ['b', 'a', 'c', 'z']
    items  = [_item('totoro-a'), _item('totoro-b', cap = 'announced'), _item('totoro-c'), _item('totoro-a-x', 'totoro-a', 2), _item('totoro-c-x', 'totoro-c', 2)]
    result = GateQuestions().cards(items, model = tool_llm, layers = LAYERS, levels = {'agent' : 'open'}, lang = 'fr')
    answers = {name : (a['layer'], a['stage'], a['parsed']) for name, a in result.answers.items()}
    # `totoro-b` capped : `a` is not offered (the fake runtime answers it anyway : the default)
    assert answers == {
        'totoro-a' : ('protected', 'llm', True), 'totoro-b' : (None, 'llm', False), 'totoro-c' : (None, 'llm', True),
        'totoro-a-x' : (None, 'llm', False)
    }
    assert len(tool_llm.model.calls) == 4 and len(tool_llm.model.calls[1]['allowed_tokens']) == 3

def test_a_doubt_and_a_confirmation(tool_llm):
    tool_llm.model.reply_text = ['d', 'x']
    result = GateQuestions().cards([_item('totoro-a')], model = tool_llm, layers = LAYERS, levels = {}, lang = 'fr')
    assert result.answers['totoro-a']['stage'] == 'unsure' and result.answers['totoro-a']['layer'] is None
    item   = {'key' : 'k', 'card' : 'totoro', 'before' : '(public) a', 'after' : '(private) b', 'effect' : '.'}
    assert GateQuestions().confirm([item], model = tool_llm, lang = 'fr').answers == {'k' : {'answer' : False, 'parsed' : False}}

def test_the_status_of_each_line(tool_llm, monkeypatch):
    """ A question per line : the line alone with its card (its level, its description), the answers up to its cap, the
        statuses (a layer, `private`, `unsure`) and the answers recorded """
    from models.nlu.memory.cards.gate import GateContext, LineItem, get_prompts

    texts, infer = [], GateQuestions.infer
    monkeypatch.setattr(GateQuestions, 'infer', lambda self, model, text, ** kwargs: texts.append((text, kwargs['system'])) or infer(self, model, text, ** kwargs))
    tool_llm.model.reply_text = ['a', 'b', 'c', 'd']
    lines   = [
        LineItem('totoro-gouts', '- Aime le jazz. #totoro-gouts', 'k1', 'open'), LineItem('totoro-gouts', '- Joue avec Anna.', 'k2', 'announced'),
        LineItem('agent', '- Aime la pluie.', 'k3', 'open'), LineItem('agent', '- Aime le the.', 'k4', 'open')
    ]
    context = GateContext(
        lines = lines, levels = {'totoro-gouts' : 'open', 'agent' : 'open'}, people = ['Anna'], layers = LAYERS, lang = 'fr',
        agent = 'Totoro', descriptions = {'totoro-gouts' : 'Totoro : gouts'}
    )
    result  = GateQuestions().lines(context, model = tool_llm)
    assert result.statuses == {0 : 'public', 1 : 'protected', 2 : 'private', 3 : 'unsure'}
    assert [(a['ref'], a['answer'], a['allowed']) for a in result.answers] == [('L1', 'a', 'abcd'), ('L2', 'b', 'bcd'), ('L3', 'c', 'abcd'), ('L4', 'd', 'abcd')]
    prompts = get_prompts('fr')
    # the line alone (without its theme), its card and its description, the frame with the statuses
    assert 'Aime le jazz.' in texts[0][0] and '#totoro-gouts' not in texts[0][0] and 'Totoro : gouts' in texts[0][0]
    assert 'Joue avec Anna' not in texts[0][0] and prompts.none in texts[2][0]
    assert prompts.line_answers['open'].format(name = 'public') not in texts[1][0]
    assert prompts.access['announced'].format(name = 'protected') in texts[0][1]
    # what a record keeps of the task : its model and prompt version, its latency and tokens (the answers : by the face)
    assert set(result.to_record()) == {'model', 'prompt_version', 'lang', 'latency', 'n_input_tokens', 'n_output_tokens'}
