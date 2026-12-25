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

""" The ``cards`` memory, its evaluation hooks : the ``cards_snapshot`` of the surface
after a session close only (``snapshot = True`` : the journal records and the decisions since the previous
snapshot, the nearest card of each created card, the sizes of the state), taken once per close ; the
digests of the frozen sections in ``cards_index``. The writer is the real ``CardWriter`` on the fake LLM
(scripted program, then a review with nothing to correct). """

import hashlib

from types import SimpleNamespace

from ._helpers import NOTHING, REVIEW, T0, FakeEmbedder, card_memories, close_session, play_turn, program

SEED = {
    'cards'  : [
        {'name' : 'user', 'kind' : 'user', 'description' : 'anna', 'content' : '- Prenom : anna.'},
        {'name' : 'velo', 'kind' : 'object', 'description' : 'Le velo bleu de anna', 'content' : '- Velo bleu de course.'}
    ],
    'agenda' : [{'when' : '2027-02-01', 'text' : 'Dentiste'}, {'when' : '2027-03-01', 'text' : 'Garage'}]
}

def _memories(model, ** kwargs):
    memories = card_memories(model, ** {'writer' : {'max_turns' : 2}, 'seed' : SEED, 'snapshot' : True, ** kwargs})
    return memories.conv, memories

def _begin(memories, now):
    """ The `turn_begin` event of a new turn (nothing else) """
    memories.emit('turn_begin', SimpleNamespace(session = memories.session, message = None, now = now, kwargs = {}))


def test_the_snapshot_is_in_the_surface_after_a_close_only(tool_llm):
    conv, memories = _memories(tool_llm, embedder = FakeEmbedder())
    cards = memories['cards']
    tool_llm.model.reply_text = [
        program(
            'write("velo-bleu", "Le velo bleu de course de anna", "- Velo bleu de course.", kind="object", evidence=[T1])',
            'plan(on="2027-01-20", text="Sortie velo", evidence=[T1])'
        ), REVIEW
    ]
    play_turn(memories, 'Mon velo bleu de course', T0)
    play_turn(memories, 'Sortie velo le 20 janvier', T0 + 60)
    play_turn(memories, 'Et toi ?', T0 + 120)                # closes the first unit : written
    assert len(cards.decisions) == 1
    assert 'cards_snapshot' not in memories.surface()        # a turn : no snapshot

    tool_llm.model.calls.clear()
    tool_llm.model.reply_text = [NOTHING]
    close_session(conv, memories, now = T0 + 200)
    surface  = memories.surface()
    snapshot = surface['cards_snapshot']

    # the journal since the start : the seeds, then the operations of the unit, then the pointer of `velo` to its new
    # child `velo-bleu`
    assert [r['id'] for r in snapshot['journal']] == [
        'seed:user', 'seed:velo', 'seed:agenda:A1', 'seed:agenda:A2'
    ] + ['{}#{}'.format(snapshot['decisions'][0]['unit'], rank) for rank in (0, 1, 2)]
    assert snapshot['journal'] == cards.store.records()
    assert [d['unit'] for d in snapshot['decisions']] == [d['unit'] for d in cards.decisions]
    assert len(snapshot['decisions']) == 2                   # the unit of the close too
    # the created card (not the agenda entry) and its nearest card by embedding
    (duplicate, ) = snapshot['duplicates']
    assert duplicate['name'] == 'velo-bleu' and duplicate['nearest'] == 'velo'
    assert duplicate['score'] == round(duplicate['score'], 4) and 0.5 < duplicate['score'] <= 1.
    assert (snapshot['n_cards'], snapshot['n_entries']) == (2, 3)    # velo + velo-bleu ; A1, A2 + the plan

    # taken once per close : the same object, the offsets advanced once
    assert memories.surface()['cards_snapshot'] is snapshot
    assert cards._snapshot.offsets == {'journal' : 7, 'decisions' : 2}

    # the next turn : no snapshot any more
    _begin(memories, T0 + 300)
    assert 'cards_snapshot' not in memories.surface()

def test_the_snapshot_is_incremental(tool_llm):
    """ The records and decisions since the previous snapshot only (the close hook of the memory is
        called on an open session : two « closes » of one list) """
    conv, memories = _memories(tool_llm, writer = {'max_turns' : 1})
    cards = memories['cards']
    tool_llm.model.reply_text = [NOTHING] * 4
    play_turn(memories, 'un', T0)
    cards.on_session_close(memories.session)
    first = cards.take_snapshot()
    assert len(first['journal']) == 4 and first['duplicates'] == []

    _begin(memories, T0 + 60)
    assert 'cards_snapshot' not in cards.surface()
    tool_llm.model.calls.clear()
    tool_llm.model.reply_text = [program('write("nausicaa", "Nausicaa", "- Soeur.", kind="person", evidence=[T1])'), REVIEW]
    play_turn(memories, 'Ma soeur Nausicaa', T0 + 60)
    play_turn(memories, 'fin', T0 + 120)                     # the unit of `Ma soeur Nausicaa` is written
    cards.on_session_close(memories.session)
    second = cards.surface()['cards_snapshot']
    assert [r['card'] for r in second['journal']] == ['nausicaa']
    assert [d['unit'] for d in second['decisions']] == [d['unit'] for d in list(cards.decisions)[len(first['decisions']) :]]
    # without embedder : a created card has no nearest card
    assert second['duplicates'] == [{'name' : 'nausicaa', 'nearest' : None, 'score' : None}]

def test_no_snapshot_by_default(tool_llm):
    conv, memories = _memories(tool_llm, snapshot = False)
    tool_llm.model.reply_text = [NOTHING]
    play_turn(memories, 'un', T0)
    close_session(conv, memories, now = T0 + 60)
    assert 'cards_snapshot' not in memories.surface()
    assert memories['cards'].get_config()['snapshot'] is False

def test_the_index_surface_has_the_digests_of_the_frozen_sections(tool_llm):
    conv, memories = _memories(tool_llm, writer = False)
    turn = play_turn(memories, 'bonjour', T0, lang = 'fr')
    index  = memories.surface()['cards_index']
    pinned = turn.selectors['pinned_cards_selector']['items'][0]['text']
    text   = turn.selectors['memory_index_selector']['items'][0]['text']
    assert index['sections'] == {
        'pinned_cards'  : {'hash' : hashlib.sha1(pinned.encode('utf-8')).hexdigest()[: 16], 'chars' : len(pinned)},
        'memory_index'  : {'hash' : hashlib.sha1(text.encode('utf-8')).hexdigest()[: 16], 'chars' : len(text)}
    }
    # stable while the sections are frozen
    play_turn(memories, 'encore', T0 + 60, lang = 'fr')
    assert memories.surface()['cards_index']['sections'] == index['sections']

    # no section : no digest
    conv, memories = _memories(tool_llm, writer = False, seed = {})
    play_turn(memories, 'bonjour', T0)
    assert memories.surface()['cards_index']['sections'] == {'pinned_cards' : None, 'memory_index' : None}
