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

""" The ``cards`` memory, its rethemer face (`CardMemoryThemer`) : a card over its cap once grouped (a sub-card whose
lines all carry its name) rethemed in the background on a fake LLM, its children made by the grouping of the commit,
the decision journaled at the agent level with its outcome, a card with eligible themes grouped without LLM, an
`unthemable` card left until it grows, a decision
committed again by `load`, the face off with `themer = False` """

from models.nlu.memory.cards import CardStore, ThemeLog
from models.nlu.memory.cards.themer import THEMED, UNTHEMABLE, theme_key

from ._helpers import T0, card_memories, play_turn, program

LINES = ['- Le projet a commence en {} avec un premier prototype.'.format(2020 + i) for i in range(4)] + \
        ['- Totoro porte une tenue {} le soir pour sortir.'.format(c) for c in ('noire', 'rouge', 'bleue', 'verte')]

SEED  = {'cards' : [
    {'name' : 'user', 'kind' : 'user', 'description' : 'anna', 'content' : '- Pharmacienne. #user'},
    {'name' : 'user-projet', 'description' : 'anna : son projet', 'parent' : 'user',
     'content' : '\n'.join(line + ' #user-projet' for line in LINES)}
]}

PROGRAM = program(
    '# historique : les debuts du projet',
    'theme("historique", [L1, L2, L3, L4], description="Les débuts du projet")',
    '# tenues : ses tenues',
    'theme("tenues", [L5, L6, L7, L8], description="Les tenues de Totoro")'
)

def _memories(model, ** kwargs):
    """ A memory whose cap (one token per character) leaves `user-projet` over it """
    return card_memories(model, seed = SEED, card_max_tokens = 350, writer = {'max_turns' : 10}, ** kwargs)

def test_a_card_over_its_cap_is_rethemed_then_grouped(tool_llm):
    tool_llm.model.reply_text = [PROGRAM]
    memories = _memories(tool_llm)
    cards    = memories['cards']
    assert set(cards.over_cap()) == {'user-projet'}

    play_turn(memories, 'bonjour', T0)          # the first event : the derived queue is taken
    assert len(tool_llm.model.calls) == 1       # the program, no review (no problem)
    projet = cards.store.get('user-projet')
    children = {card.name : card for card in cards.store.state.children('user-projet')}
    assert set(children) == {'user-projet-historique', 'user-projet-tenues'}
    assert children['user-projet-tenues'].description == 'Les tenues de Totoro' and children['user-projet-tenues'].parent == 'user-projet'
    assert len(children['user-projet-tenues'].lines) == 4 and len(projet.lines) == 2 and projet.themes == {}
    assert cards.over_cap() == {}

    (decision, ) = cards.theme_log.records()
    assert decision['id'] == theme_key('user-projet', 1) and decision['outcome'] == THEMED
    assert {g['target'] for g in decision['grouped'] if not g.get('pointer')} == set(children)
    assert set(memories.surface()['cards_theme']['grouped']) == set(children)
    # nothing left to do : no other call
    play_turn(memories, 'suite', T0 + 60)
    assert len(tool_llm.model.calls) == 1

def test_a_card_with_eligible_themes_is_grouped_without_llm(tool_llm):
    """ A card over its cap whose themes are eligible (no commit touched it since) is grouped by the code : no call """
    themed = [line + ' #user-projet-historique' for line in LINES[: 4]] + [line + ' #user-projet-tenues' for line in LINES[4 :]]
    seed   = {'cards' : [SEED['cards'][0], {** SEED['cards'][1], 'content' : '\n'.join(themed)}]}
    memories = card_memories(tool_llm, seed = seed, card_max_tokens = 350, writer = {'max_turns' : 10})
    cards    = memories['cards']
    assert set(cards.over_cap()) == {'user-projet'}

    play_turn(memories, 'bonjour', T0)
    assert tool_llm.model.calls == [] and cards.theme_log.records() == []
    assert {card.name for card in cards.store.state.children('user-projet')} == {'user-projet-historique', 'user-projet-tenues'}
    assert cards.over_cap() == {} and cards.store.is_consolidated('group:user-projet@1')

def test_an_unthemable_card_waits_until_it_grows(tool_llm):
    tool_llm.model.reply_text = [program('# rien'), program('# ok')]
    memories = _memories(tool_llm)
    cards    = memories['cards']
    play_turn(memories, 'bonjour', T0)
    (decision, ) = cards.theme_log.records()
    assert decision['outcome'] == UNTHEMABLE and decision['operation'] is None and decision['missing'] == list(range(1, 9))
    calls = len(tool_llm.model.calls)
    play_turn(memories, 'suite', T0 + 60)
    assert len(tool_llm.model.calls) == calls and 'user-projet' in cards.over_cap()

def test_a_card_is_grouped_without_llm_once_per_version(tool_llm, monkeypatch):
    """ A card that grouping leaves over its cap is not grouped again at each scheduling : same version, same groups """
    tool_llm.model.reply_text = [program('# rien')]
    memories = _memories(tool_llm)
    cards    = memories['cards']
    units    = []
    regroup  = cards.store.regroup
    monkeypatch.setattr(cards.store, 'regroup', lambda names, ** kwargs: units.append(kwargs['unit']) or regroup(names, ** kwargs))

    for i in range(3): play_turn(memories, 'tour {}'.format(i), T0 + 60 * i)
    assert units == ['group:user-projet@1'] and 'user-projet' in cards.over_cap()

def test_a_decision_is_committed_again_by_load(tool_llm):
    """ A decision journaled but not committed (a crash between the two) : committed again without LLM """
    tool_llm.model.reply_text = [PROGRAM]
    memories = _memories(tool_llm, themer = False)
    cards    = memories['cards']
    play_turn(memories, 'bonjour', T0)
    assert not tool_llm.model.calls and cards.store.state.children('user-projet') == []

    # the decision of the rethemer of another instance, run on the same version
    other = _memories(tool_llm)
    themer = other['cards'].themer
    result = themer.theme('user-projet', cards.store, model = tool_llm)
    cards.theme_log.journal({** result.to_record(), 'outcome' : THEMED, 'tokens_after' : 0})
    cards.theme_log.resumed = False
    cards.load()
    assert {card.name for card in cards.store.state.children('user-projet')} == {'user-projet-historique', 'user-projet-tenues'}
    assert cards.store.is_consolidated(result.unit)

def test_the_cards_of_an_agent_are_rethemed_once(tool_llm, tmp_path):
    """ Two conversations of the agent : a card in flight in one is not taken by the other ; the log is shared """
    directory = str(tmp_path)
    try:
        first  = _memories(tool_llm, directory = directory, conv_id = 'c1', store = 'agent')['cards']
        second = _memories(tool_llm, directory = directory, conv_id = 'c2', store = 'agent')['cards']
        assert first.theme_log is second.theme_log is ThemeLog.open(first.store)
        key = theme_key('user-projet', first.store.get('user-projet').version)
        assert first.theme_log.claim('user-projet', key) and second._next_theme_job() is None
        first.theme_log.release('user-projet', key)
        assert second._next_theme_job()[0] == key
    finally:
        CardStore.release(directory)
        ThemeLog.release_store(CardStore.open(directory))
        CardStore.release(directory)

def test_the_options_of_the_rethemer(tool_llm):
    cards = _memories(tool_llm, themer = {'max_new_tokens' : 512})['cards']
    assert cards.themer.max_new_tokens == 512 and cards.themer.slug_length == cards.grouping_options['slug_length']
    assert cards.get_config()['themer'] == {'max_new_tokens' : 512}
    cards = _memories(tool_llm, themer = False)['cards']
    assert cards.themer is None and cards.get_config()['themer'] is False and 'cards_theme' not in cards.surface()

def test_the_rethemer_measures_a_card_as_the_grouping(tool_llm):
    """ With `compact`, the cap of a card is measured with its pointers compacted, by the rethemer and at a commit """
    names = ['user-projet-{}'.format(name) for name in ('plan', 'tests', 'code', 'docs')]
    seed  = {'cards' : [SEED['cards'][0], {** SEED['cards'][1], 'content' : '\n'.join(
        '- {} : fiche {}. #user-projet'.format(name.split('-')[-1].capitalize(), name) for name in names
    )}] + [{'name' : name, 'content' : '- x.', 'description' : 'anna : ' + name.split('-')[-1], 'parent' : 'user-projet'} for name in names]}
    for compact in ('none', 'plain', {'pointers' : 'all'}):
        cards = card_memories(tool_llm, seed = seed, card_max_tokens = 120, writer = {}, compact = compact)['cards']
        state = cards.store.state
        card  = state.cards['user-projet']
        assert ('user-projet' in cards.over_cap()) is (compact == 'none')
        assert cards.grouping().size(card, state) == cards.card_tokens(card, state)
        assert ('compact' in cards.get_config()) is (compact != 'none')
