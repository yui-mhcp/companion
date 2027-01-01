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

""" The reorganizer (`cards/reorganizer/task.py`) : a line moves only when two answers agree, among the cards of its family (never
an ancestor), else it stays ; the core of a pinned card never moves ; a new theme needs enough lines confirming it ; the
lines of the store written only ; a job stopped goes on with the answers it has ; the record of the decision ; the texts """

import pytest

from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.reorganizer import CardReorganizer, ReorganizeResult, reorganize_key
from models.nlu.memory.cards.reorganizer.prompts import get_prompts

from ._helpers import Answers, embed, play_groups

FAMILY  = [
    {'name' : 'user', 'kind' : 'user', 'description' : 'anna', 'content' : '- Pharmacienne. #user\n- Le quai du port. #user-quai'},
    {'name' : 'user-loisirs', 'parent' : 'user', 'description' : 'anna : loisirs', 'content' : '\n'.join([
        '- Roule en velo. #user-loisirs', '- Joue du piano. #user-loisirs-piano', '- Cuit du pain. #user-loisirs'
    ])},
    {'name' : 'user-sport', 'parent' : 'user', 'description' : 'anna : sport', 'content' : '- Court le matin. #user-sport'},
    {'name' : 'user-musique', 'parent' : 'user', 'description' : 'anna : musique', 'content' : '- Aime Satie. #user-musique'}
]

def _store(cards = FAMILY, ** kwargs):
    store = CardStore(None, ** kwargs)
    store.seed(cards, t = 10.)
    return store

def _play(model, name = 'user-loisirs', store = None, task = None, ** kwargs):
    return (task or CardReorganizer()).reorganize(name, store or _store(), model = model, embed = embed, lang = 'fr', agent = 'Totoro', ** kwargs)

def _lines(result):
    return dict(result.operation.data['lines']) if result.operation is not None else {}

def test_a_line_moves_when_two_answers_agree(monkeypatch):
    play_groups(monkeypatch)
    result = _play(Answers({'Roule en velo.' : 'user-sport', 'Joue du piano.' : 'user-musique'}))
    assert _lines(result) == {'- Roule en velo.' : 'user-sport', '- Joue du piano.' : 'user-musique'}
    assert result.numbered == 3 and result.unit == reorganize_key('user-loisirs', 1) and result.t == 10.
    # the root is never offered : a line never goes back up
    assert all('user' not in asked['candidates'] for asked in result.asked)

def test_a_line_waits_in_doubt(monkeypatch):
    """ No card in the catalogue, no card in the close view, or the card itself : the line stays """
    play_groups(monkeypatch)
    assert _play(Answers({'Roule en velo.' : 'user-sport'}, catalogue = {'Roule en velo.' : None})).operation is None
    assert _play(Answers({'Roule en velo.' : None}, catalogue = {'Roule en velo.' : 'user-sport'})).operation is None
    assert _play(Answers({'Roule en velo.' : 'user-loisirs'})).operation is None
    assert _play(Answers({'Roule en velo.' : 'inconnue'})).operation is None

def test_two_cards_named_are_decided_by_a_third_answer(monkeypatch):
    play_groups(monkeypatch)
    model  = Answers({'Roule en velo.' : 'user-sport'}, catalogue = {'Roule en velo.' : 'user-musique'})
    result = _play(model)
    questions = [asked for asked in result.asked if asked['kind'] == 'line' and asked['lines'] == ['Roule en velo.']]
    assert len(questions) == 2 and questions[1]['candidates'] == questions[0]['candidates'][::-1]
    assert _lines(result) == {'- Roule en velo.' : 'user-sport'}

def test_the_core_of_a_pinned_card_never_moves(monkeypatch):
    contexts = play_groups(monkeypatch)
    result = _play(Answers({'Pharmacienne.' : 'user-sport', 'Le quai du port.' : 'user-sport'}), 'user')
    assert result.numbered == 1 and _lines(result) == {'- Le quai du port.' : 'user-sport'} and contexts == []

CRUMBS  = ['Nage a {}.'.format(place) for place in ('Nice', 'Brest', 'Calais', 'Dieppe')]

def _crumbs():
    lines = '\n'.join('- {} #user-loisirs-{}'.format(line, i) for i, line in enumerate(CRUMBS))
    return _store([{** card, 'content' : lines} if card['name'] == 'user-loisirs' else card for card in FAMILY])

def test_a_new_theme_needs_enough_lines_confirming_it(monkeypatch):
    contexts = play_groups(monkeypatch, {'nage' : CRUMBS})
    theme    = 'user-loisirs-nage'
    result   = _play(Answers(dict.fromkeys(CRUMBS, None) | dict.fromkeys(CRUMBS[: 3], theme), catalogue = dict.fromkeys(CRUMBS, None)), store = _crumbs())
    assert _lines(result) == {'- ' + line : theme for line in CRUMBS[: 3]} and result.dropped == 0
    assert result.operation.data['themes'] == {theme : 'Sur nage'} and len(contexts) == 1
    # confirmed by two lines only, or not about one topic : given up
    result = _play(Answers(dict.fromkeys(CRUMBS, None) | dict.fromkeys(CRUMBS[: 2], theme), catalogue = dict.fromkeys(CRUMBS, None)), store = _crumbs())
    assert result.operation is None and result.dropped == 1
    assert _play(Answers(dict.fromkeys(CRUMBS, theme), catalogue = dict.fromkeys(CRUMBS, None), coherent = False), store = _crumbs()).operation is None

def test_a_group_goes_to_an_existing_card_each_line_confirming(monkeypatch):
    play_groups(monkeypatch, {'nage' : CRUMBS})
    result = _play(Answers(dict.fromkeys(CRUMBS[: 3], 'user-sport') | {CRUMBS[3] : None}), store = _crumbs())
    assert _lines(result) == {'- ' + line : 'user-sport' for line in CRUMBS[: 3]}

def test_the_lines_of_the_store_written_only(monkeypatch):
    play_groups(monkeypatch)
    own = _store([{'name' : 'user-loisirs', 'content' : '- Joue du piano. #user-loisirs-piano'}])
    result = _play(Answers({'Roule en velo.' : 'user-sport', 'Joue du piano.' : 'user-musique'}), holder = own)
    assert result.numbered == 1 and _lines(result) == {'- Joue du piano.' : 'user-musique'}
    assert _play(Answers(), 'user-sport', holder = own) is None

def test_a_job_stopped_goes_on_with_its_answers(monkeypatch):
    """ Stopped after two answers : no decision ; launched again, only what is left is asked, the same decision """
    play_groups(monkeypatch)
    homes, whole = {'Roule en velo.' : 'user-sport', 'Joue du piano.' : 'user-musique'}, Answers({'Roule en velo.' : 'user-sport', 'Joue du piano.' : 'user-musique'})
    expected = _play(whole)
    task, model = CardReorganizer(), Answers(homes)
    result = _play(model, task = task, stop = lambda: len(model.asked) >= 2)
    assert result.interrupted and result.operation is None and len(model.asked) == 2
    result = _play(model, task = task)
    assert not result.interrupted and result.operation.to_record() == expected.operation.to_record()
    assert result.asked == expected.asked and sorted(model.asked) == sorted(whole.asked)

def test_a_job_stopped_at_once_computes_nothing(monkeypatch):
    play_groups(monkeypatch)
    model, encoded = Answers(), []
    def encode(texts, ** kwargs):
        encoded.append(texts)
        return embed(texts)
    result = CardReorganizer().reorganize('user-loisirs', _store(), model = model, embed = encode, lang = 'fr', agent = 'Totoro', stop = lambda: True)
    assert result.interrupted and result.operation is None and model.asked == [] and encoded == []

def test_the_record_of_a_decision(monkeypatch):
    play_groups(monkeypatch)
    task   = CardReorganizer()
    result = _play(Answers({'Roule en velo.' : 'user-sport'}), task = task)
    again  = ReorganizeResult.from_record(result.to_record())
    assert again.operation.to_record() == result.operation.to_record() and again.asked == result.asked
    assert result.prompt_version and result.prompt_version != _play(Answers(), task = CardReorganizer(k = 4)).prompt_version
    assert _play(Answers(), 'absente') is None
    with pytest.raises(ValueError): CardReorganizer(k_all = 40)

@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_the_texts_of_the_prompts(lang):
    """ Every text, no « ; » (it rubs off on what the model writes) """
    parts = get_prompts(lang).parts()
    assert parts['lang'] == lang and all(text and ';' not in text for text in parts.values())
    assert get_prompts('de').lang == 'fr'
