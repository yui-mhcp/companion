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

""" The ``cards`` memory, its reorganizer face (`CardMemoryReorganizer`) : the third step of a card over its cap, after the grouping
and the rethemer — off by default, a pinned card at once, another one once the rethemer left it over its cap, never a
document nor the cards of an inner conversation ; the shared lines within their layer ; the decision committed again without
LLM ; the job stopped by a turn or a close, then taken again ; the rethemer free again after its success """

import threading
import collections

from concurrent.futures import ThreadPoolExecutor

import pytest

from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.reorganizer import ReorganizeLog, reorganize_key
from models.nlu.memory.cards.space import LayerSet, line_origins
from models.nlu.memory.cards.themer import THEMED, UNTHEMABLE
from models.nlu.memory.cards.themer.task import CardThemer
from models.nlu.memory.cards.themes import strip_theme

from ._helpers import T0, FakeEmbedder, card_memories, play_turn
from .cards.reorganizer._helpers import Answers, play_groups

SPORTS  = ['Court {} km.'.format(n) for n in ('dix', 'vingt', 'trente', 'quarante')]
CARDS   = [
    {'name' : 'user', 'kind' : 'user', 'description' : 'anna', 'content' : '- Pharmacienne. #user'},
    {'name' : 'user-loisirs', 'parent' : 'user', 'description' : 'anna : loisirs', 'content' : '\n'.join(
        ['- Lit beaucoup. #user-loisirs-lecture'] + ['- {} #user-loisirs-{}'.format(line, i) for i, line in enumerate(SPORTS)]
    )},
    {'name' : 'user-sport', 'parent' : 'user', 'description' : 'anna : sport', 'content' : '- Nage. #user-sport'}
]
HOMES   = dict.fromkeys(SPORTS, 'user-sport')
UNIT    = reorganize_key('user-loisirs', 1)

def _memories(model, cards = CARDS, *, card_max_tokens = 150, reorganizer = True, embedder = None, ** kwargs):
    """ A memory whose cap leaves `user-loisirs` over it, its lines crumbs : nothing for the grouping nor for the rethemer """
    return card_memories(model, ** {
        'seed' : {'cards' : cards}, 'card_max_tokens' : card_max_tokens, 'writer' : {'max_turns' : 10}, 'reorganizer' : reorganizer,
        'embedder' : embedder or FakeEmbedder(), ** kwargs
    })

def _count_chars(monkeypatch):
    from models.nlu.memory.utils import TokenCounter
    monkeypatch.setattr(TokenCounter, 'count_text', lambda self, text: len(text))

@pytest.fixture(autouse = True)
def _setup(monkeypatch):
    _count_chars(monkeypatch)
    play_groups(monkeypatch)

def test_the_lines_left_by_the_rethemer_are_spread():
    model    = Answers(HOMES)
    memories = _memories(model)
    cards    = memories['cards']
    assert set(cards.over_cap()) == {'user-loisirs'}
    play_turn(memories, 'bonjour', T0)

    # step 2 first (no line of its own : nothing to do), then step 3
    assert cards.theme_log.last('user-loisirs')['outcome'] == UNTHEMABLE
    (decision, ) = cards.reorganize_log_of(cards.store).records()
    assert decision['id'] == UNIT and decision['outcome'] == THEMED and len(decision['asked']) >= 2 * len(SPORTS)
    assert cards.store.get('user-loisirs').lines == ['- Lit beaucoup. #user-loisirs-lecture']      # no pointer to a cousin
    assert cards.store.get('user-sport').lines == ['- Nage. #user-sport'] + ['- {} #user-sport'.format(line) for line in SPORTS]
    surface = memories.surface()['cards_reorganize']
    assert surface['moved'] == 4 and surface['outcome'] == THEMED

    # decided : nothing asked again ; the rethemer is free to try the card at its next overflow
    n = len(model.asked)
    play_turn(memories, 'suite', T0 + 60)
    log = cards.theme_log
    assert len(model.asked) == n and len(log.records()) == 1
    assert log.due('user-loisirs', 'theme:user-loisirs@9', 160, relieved = cards.relieved('user-loisirs', cards.store))
    assert not log.due('user-loisirs', 'theme:user-loisirs@9', 160)

def test_off_by_default_or_without_embedder():
    for kwargs in ({'reorganizer' : False}, {'embedder' : None, 'themer' : False}):
        model    = Answers(HOMES)
        memories = _memories(model, ** kwargs)
        play_turn(memories, 'bonjour', T0)
        assert model.asked == [] and set(memories['cards'].over_cap()) == {'user-loisirs'}
    model    = Answers(HOMES)
    memories = card_memories(model, seed = {'cards' : CARDS}, card_max_tokens = 150, writer = {'max_turns' : 10}, reorganizer = True)
    play_turn(memories, 'bonjour', T0)
    assert model.asked == [] and memories['cards'].reorganizer is None
    assert card_memories(model, seed = {'cards' : CARDS})['cards'].get_config()['reorganizer'] is False

def test_a_pinned_card_goes_straight_to_the_last_step():
    core  = '- Pharmacienne a Lyon. #user'
    lines = '\n'.join([core] + ['- {} #user-{}'.format(line, i) for i, line in enumerate(SPORTS)])
    model = Answers({** HOMES, 'Pharmacienne a Lyon.' : 'user-sport'})
    memories = _memories(model, [{** CARDS[0], 'content' : lines}, CARDS[2]], card_max_tokens = 1000, pinned_max_tokens = 100)
    cards = memories['cards']
    assert set(cards.over_cap()) == {'user'}
    play_turn(memories, 'bonjour', T0)
    assert cards.theme_log.records() == [] and cards.store.get('user').lines[0] == core
    assert len(cards.store.get('user-sport').lines) == 5 and cards.over_cap() == {}

def test_the_cards_of_a_document_are_left_out():
    memories = _memories(Answers(HOMES))
    cards    = memories['cards']
    assert not cards.reorganize_blocked('user-loisirs') and cards.reorganize_blocked('doc-potager')

def test_a_card_the_rethemer_has_not_seen_is_not_due(monkeypatch):
    """ The rethemer failed : its step is not done """
    def fail(self, context, model): raise RuntimeError('Rethemer failure (test)')
    monkeypatch.setattr(CardThemer, 'run', fail)
    model    = Answers(HOMES)
    memories = _memories(model)
    play_turn(memories, 'bonjour', T0)
    assert model.asked == [] and memories['cards'].reorganize_log_of(memories['cards'].store).records() == []

def test_a_decision_is_committed_again_without_llm(tmp_path):
    directory = str(tmp_path / 'agent')
    memories  = _memories(Answers(HOMES), directory = directory, store = 'conversation')
    play_turn(memories, 'bonjour', T0)
    conv_dir  = memories.conv.conv_dir
    (record, ) = memories['cards'].reorganize_log_of(memories['cards'].store).records()
    memories['cards'].release_directory(directory)
    CardStore.release(conv_dir)
    # the decision journaled, its commit lost : another conversation with the cards as they were
    try:
        again = _memories(Answers(), directory = directory, store = 'conversation', conv_id = 'c2')
        log   = again['cards'].reorganize_log_of(again['cards'].store)
        log.journal(record)
        log.resumed = False
        again.load()
        assert again.model.asked == [] and len(again['cards'].store.get('user-sport').lines) == 5
        assert again['cards'].store.is_consolidated(UNIT)
    finally:
        CardStore.release(again.conv.conv_dir)

##############################
#         Interruption       #
##############################

@pytest.mark.timeout(30)
def test_a_job_stops_for_a_turn_and_for_a_close():
    """ The job in progress when a turn starts, or when the session closes : stopped at its next question, nothing decided ; it
        goes on once the turn is over, asking only what is left """
    reached, go = threading.Event(), threading.Event()
    def before():
        if len(model.asked) == 1 and not go.is_set():
            reached.set()
            go.wait(10)
    model    = Answers(HOMES, before = before)
    executor, applier = ThreadPoolExecutor(max_workers = 1), ThreadPoolExecutor(max_workers = 1)
    memories = _memories(model, executor = executor)
    memories.applier = applier
    log = memories['cards'].reorganize_log_of(memories['cards'].store)
    try:
        play_turn(memories, 'bonjour', T0)
        assert reached.wait(10)
        memories.begin_turn()
        go.set()
        executor.submit(int).result()                   # the job is over
        assert len(model.asked) == 2 and log.records() == []
        memories.flush(hurried = True)                  # a close : the job is not launched again
        assert len(model.asked) == 2 and log.records() == [] and not memories['cards'].scheduler.busy
        memories.end_turn()

        play_turn(memories, 'suite', T0 + 60)           # the next session
        memories.flush()
        (decision, ) = log.records()
        assert decision['outcome'] == THEMED and len(model.asked) == len(set(model.asked))
    finally:
        go.set()
        executor.shutdown()
        applier.shutdown()

@pytest.mark.timeout(30)
def test_nothing_is_launched_during_a_turn():
    """ A card due during a turn : no job, no embedding of its family, whatever the events ; launched at the end of the turn """
    model    = Answers(HOMES)
    executor, applier = ThreadPoolExecutor(max_workers = 1), ThreadPoolExecutor(max_workers = 1)
    memories = _memories(model, executor = executor)
    memories.applier = applier
    cards    = memories['cards']
    launched, job = [], cards.reorganizer.job
    cards.reorganizer.job = lambda * args, ** kwargs: launched.append(args[0]) or job(* args, ** kwargs)
    try:
        memories.begin_turn()
        play_turn(memories, 'bonjour', T0)
        for _ in range(5):
            executor.submit(int).result()
            memories.emit('test_event')
        assert launched == [] and model.asked == []
        assert cards.theme_log.last('user-loisirs')['outcome'] == UNTHEMABLE       # its turn has come

        memories.end_turn()
        memories.flush()
        assert launched == ['user-loisirs']
        (decision, ) = cards.reorganize_log_of(cards.store).records()
        assert decision['outcome'] == THEMED
    finally:
        executor.shutdown()
        applier.shutdown()

def test_nothing_starts_while_the_agent_is_handed_over(monkeypatch):
    memories = _memories(Answers(HOMES))
    cards    = memories['cards']
    monkeypatch.setattr(type(cards), 'handing_over', property(lambda self: True))
    play_turn(memories, 'bonjour', T0)
    assert memories.model.asked == [] and not cards.scheduler.busy

##############################
#           Layers           #
##############################

LAYERS  = {'public' : {'access' : 'open', 'roots' : ['agent']}}
SHARED  = [
    {'name' : 'agent', 'kind' : 'identity', 'description' : 'Totoro', 'content' : '- Vit en foret. #totoro\n' + '\n'.join(
        '- {} #totoro-{}'.format(line, i) for i, line in enumerate(SPORTS))},
    {'name' : 'totoro-sport', 'parent' : 'agent', 'description' : 'Totoro : sport', 'content' : '- Nage. #totoro-sport'}
]

def _layered(model, directory, conv_id, ** kwargs):
    return _memories(model, [], directory = directory, store = 'conversation', conv_id = conv_id, layers = LAYERS, kind = 'dm', ** {
        'seed' : {'shared' : {'public' : SHARED}, 'cards' : [
            {'name' : 'totoro-secret', 'parent' : 'agent', 'description' : 'Totoro : secrets', 'content' : '- Un secret. #totoro-secret'}
        ]}, 'pinned_max_tokens' : 100, 'card_max_tokens' : 1000, 'publish' : {'publishers' : ['a']}, ** kwargs
    })

def _play_layered(memories, text = 'bonjour', t = T0):
    play_turn(memories, text, t, agent = 'Totoro')
    return memories['cards'].store.layers[0][1]

def test_the_shared_lines_move_within_their_layer(tmp_path):
    """ Their text, their id and their layer kept, for every conversation ; the layer never sees a private card """
    directory = str(tmp_path / 'agent')
    model = Answers(dict.fromkeys(SPORTS, 'totoro-sport'))
    a, b  = _layered(model, directory, 'a'), _layered(Answers(), directory, 'b')
    try:
        layer = a['cards'].store.layers[0][1]
        ids   = {line_id for card in layer.state.cards.values() for line_id, _ in card.ids.values()}
        # `b` publishes nothing : it never tidies the layer
        assert _play_layered(b).get('agent').version == 1 and b.model.asked == []
        _play_layered(a)
        assert layer.get('totoro-sport').lines == ['- Nage. #totoro-sport'] + ['- {} #totoro-sport'.format(line) for line in SPORTS]
        assert ids <= {line_id for card in layer.state.cards.values() for line_id, _ in card.ids.values()}
        assert a['cards'].store.own.get('agent') is None or a['cards'].store.own.get('agent').overrides == {}
        assert b['cards'].store.get('totoro-sport').lines == layer.get('totoro-sport').lines
        assert not any('secret' in text for _, text in model.asked) and 'totoro-secret' not in layer.state.cards
        assert set(line_origins(layer, 'public').values()) == {None}
        (decision, ) = a['cards'].reorganize_log_of(layer).records()
        assert layer.is_consolidated(decision['unit']) and not a['cards'].store.own.is_consolidated(decision['unit'])
    finally:
        a['cards'].release_directory(directory)
        for memories in (a, b): CardStore.release(memories.conv.conv_dir)
        LayerSet.release(directory)
        ReorganizeLog.release_store(layer)

##############################
#       The three steps      #
##############################

BOOKS   = ['Lit {}.'.format(what) for what in ('des romans', 'des contes', 'des essais')]
MEALS   = ['Cuit {}.'.format(what) for what in ('du pain', 'des tartes', 'du riz')]

def _hobbies(root):
    """ A card for the three steps : a theme to group, lines of its own to theme, crumbs to spread — one of them (`SPORTS[0]`)
        written in its cousin too """
    name, sport = root + '-loisirs', root + '-sport'
    return [
        {'name' : name, 'parent' : 'agent' if root == 'totoro' else root, 'description' : root + ' : loisirs', 'content' : '\n'.join(
            ['- {} #{}-lecture'.format(line, name) for line in BOOKS] + ['- {} #{}'.format(line, name) for line in MEALS] +
            ['- {} #{}-{}'.format(line, name, i) for i, line in enumerate(SPORTS)]
        )},
        {'name' : sport, 'parent' : 'agent' if root == 'totoro' else root, 'description' : root + ' : sport', 'content' :
            '- Nage. #{0}\n- {1} #{0}'.format(sport, SPORTS[0])}
    ]

def _texts(state):
    """ Every line of a state but the pointers, without its theme : the copies counted """
    return collections.Counter(
        strip_theme(line).strip('- ') for card in state.cards.values() for line in card.lines if ' : fiche ' not in line
    )

@pytest.mark.parametrize('root', ['user', 'totoro'])
def test_the_three_steps_follow_one_another(tmp_path, monkeypatch, root):
    """ The grouping, then the rethemer, then the reorganizer, on the lines of the conversation (`user`) and on those of a layer
        (`totoro`) : each step commits what it can, no copy of a line is lost """
    directory, shared = str(tmp_path / 'agent'), root == 'totoro'
    name  = root + '-loisirs'
    play_groups(monkeypatch, {'cuisine' : MEALS})
    model = Answers(dict.fromkeys(SPORTS, root + '-sport'))
    cards = _hobbies(root)
    if shared: seed = {'shared' : {'public' : [{** SHARED[0], 'content' : '- Vit en foret. #totoro'}] + cards}, 'cards' : []}
    else:      seed = {'cards' : [CARDS[0]] + cards}
    memories = _layered(model, directory, 'a', seed = seed, card_max_tokens = 200, pinned_max_tokens = 1000)
    memory   = memories['cards']
    store    = memory.store.layers[0][1] if shared else memory.store.own
    try:
        before = _texts(store.state)
        assert before[SPORTS[0]] == 2 and set(memory.over_cap()) == {name}
        _play_layered(memories)
        assert _texts(store.state) == before and memory.over_cap() == {}
        units = list(dict.fromkeys(record['unit'].split(':')[0] for record in store.journal if record['unit']))
        assert [unit for unit in units if unit in ('group', 'theme', 'reorganize')] == ['group', 'theme', 'reorganize']
        assert {name + '-lecture', name + '-cuisine'} <= set(store.state.cards)
        assert len(store.get(root + '-sport').lines) == 2 + len(SPORTS)
    finally:
        memory.release_directory(directory)
        CardStore.release(memories.conv.conv_dir)
        LayerSet.release(directory)
