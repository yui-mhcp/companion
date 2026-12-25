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

""" The ``cards`` memory, its write face (`CardMemoryWriter`) : units (internal segmenter, cut by a ``segment_close``
when a memory of segments is in the list, split at the close), FIFO writing by the real ``CardWriter`` on a fake LLM
(scripted programs and reviews), commit to the agent's store (the rejections of the commit, the grouping of the
themes beyond the cap), decisions, persistence and reconstruction (re-queued units, a decision committed again
without LLM), seed, options and surface. """

import os

import pytest

from models.nlu.memory import CardMemory, build_memories
from models.nlu.memory.cards import CardStore, Operation, get_prompts

from ._helpers import NOTHING, REVIEW, T0, card_memories, close_session, open_session, play_turn, program

def _memories(model, ** kwargs):
    """ A `cards` memory writing units of 2 turns (`kwargs` : its other options) """
    return card_memories(model, ** {'writer' : {'max_turns' : 2}, ** kwargs})

def _play(memories, n, start = 0):
    for i in range(start, start + n): play_turn(memories, 'message {}'.format(i), T0 + 60 * i)

##############################
#        Units / writing     #
##############################

def test_the_order_of_the_faces():
    """ The faces of the memory over their base : each hook goes through them in this order (`super()`), the base and
    its scheduler first initialized """
    from models.nlu.memory.cards import (
        CardMemoryBase, CardMemoryDocuments, CardMemoryGate, CardMemoryReader, CardMemoryThemer, CardMemoryWriter
    )
    faces = [cls for cls in CardMemory.__mro__ if cls in (
        CardMemoryReader, CardMemoryWriter, CardMemoryDocuments, CardMemoryThemer, CardMemoryGate, CardMemoryBase
    )]
    assert faces == [CardMemoryReader, CardMemoryWriter, CardMemoryDocuments, CardMemoryThemer, CardMemoryGate, CardMemoryBase]

def test_without_writer_no_source_has_a_job(tool_llm):
    """ `writer : False` : the documents, the rethemer and the gate have no job either (the scheduler is idle) """
    memories = card_memories(tool_llm, writer = False, documents = True)
    cards = memories['cards']
    play_turn(memories, 'Bonjour', T0)
    assert cards.writer is None and not cards.scheduler.busy and cards.pending == 0

def test_internal_units_are_written_and_committed(tool_llm):
    memories = _memories(tool_llm)
    cards    = memories['cards']
    tool_llm.model.reply_text = [
        program('write("nausicaa", "Nausicaa, la soeur de anna", "- Soeur de anna.", kind="person", evidence=[T1])'), REVIEW
    ]

    play_turn(memories, 'Ma soeur Nausicaa est pharmacienne', T0)
    play_turn(memories, 'Elle vit a Rennes', T0 + 60)
    assert cards.pending == 0 and not tool_llm.model.calls          # the segment is still open

    # the third turn closes the segment of the first two (`max_turns = 2`) : one unit, written
    play_turn(memories, 'Et toi ?', T0 + 120)
    assert len(tool_llm.model.calls) == 2                            # the program, then one review
    assert cards.store.get('nausicaa').content == '- Soeur de anna.'
    assert cards.store.get('nausicaa').sources[-1]['messages'] == [str(memories.session.messages[0].id)]

    decision = list(cards.decisions)[0]
    assert decision['id'] == 'write:{}'.format(decision['unit']) and decision['commit_rejected'] == []
    assert [r['index'] for r in decision['rounds']] == [0, 1] and decision['rounds'][1]['output'] is None
    assert memories.surface()['cards_write']['operations'] == {'write' : 1}

    # the rest of the session is a unit of its own, written at the close : nothing to remember, no review
    tool_llm.model.reply_text = [NOTHING]
    tool_llm.model.calls.clear()
    close_session(memories.conv, memories, now = T0 + 200)
    assert len(tool_llm.model.calls) == 1 and len(cards.decisions) == 2 and cards.pending == 0

def test_the_writer_sees_the_previous_unit(tool_llm):
    """ FIFO : the second unit is written after the commit of the first (its `edit` finds the card) """
    memories = _memories(tool_llm, writer = {'max_turns' : 1})
    cards    = memories['cards']
    tool_llm.model.reply_text = [
        program('write("velo", "Le velo de anna", "- Velo bleu.", evidence=[T1])'), REVIEW,
        program('edit("velo", old="- Velo bleu.", new="- Velo rouge (avant : bleu).", evidence=[T1])'), REVIEW
    ]
    for i, text in enumerate(['Mon velo est bleu', 'Je l ai repeint en rouge', 'fin']):
        play_turn(memories, text, T0 + 60 * i)

    assert cards.store.get('velo').content == '- Velo rouge (avant : bleu).' and cards.store.get('velo').version == 2
    assert [d['operations'][0]['status'] for d in cards.decisions] == ['ok', 'ok']

def test_the_segments_memory_cuts_the_units(tool_llm):
    """ A memory of segments in the list : its `segment_close` cuts the internal segment before its
        own `max_turns` guard (used when present, never required) """
    memories = card_memories(tool_llm, memories = {'segments' : {'classifier' : False, 'max_turns' : 2}})
    cards    = memories['cards']
    tool_llm.model.reply_text = [NOTHING]

    _play(memories, 3)
    unit, = cards.unit_log
    assert unit['turns'] == [str(m.id) for m in memories.session.messages if m.role == 'user'][:2]
    assert len(cards.decisions) == 1 and len(cards.segmenter) == 1   # the third turn opens the next unit

def test_a_long_segment_is_split_by_tokens(tool_llm):
    memories = _memories(tool_llm, writer = {'max_turns' : 10, 'max_tokens' : 30})
    tool_llm.model.reply_text = [NOTHING]
    for i in range(4): play_turn(memories, 'mot ' * 20 + str(i), T0 + 60 * i)
    close_session(memories.conv, memories, now = T0 + 300)

    units = list(memories['cards'].unit_log)
    assert len(units) > 1 and sum(len(unit['turns']) for unit in units) == 4

def test_a_failed_unit_is_skipped(tool_llm):
    """ A failed job : the unit is skipped (no retry, the writer being greedy) and the next one is
        written ; without a decision, it is queued again at the next load """
    memories = _memories(tool_llm, writer = {'max_turns' : 1})
    cards    = memories['cards']
    run, attempts = cards.writer.run, []
    def flaky(context, model):
        attempts.append(context.unit.id)
        if len(attempts) == 1: raise RuntimeError('writer failure (test)')
        return run(context, model)
    cards.writer.run = flaky
    tool_llm.model.reply_text = [NOTHING] * 2

    _play(memories, 2)                  # closes the unit of `message 0` : it fails
    assert len(attempts) == 1 and len(cards.decisions) == 0 and cards.pending == 0

    _play(memories, 1, start = 2)       # the unit of `message 1`, not the failed one
    assert len(attempts) == 2 and attempts[0] != attempts[1]
    assert [d['unit'] for d in cards.decisions] == [attempts[1]]

##############################
#           Commit           #
##############################

def test_the_rejections_of_the_commit_are_in_the_decision(tool_llm):
    """ Another conversation changes a card while the writer replaces it : a `stale_write`, journaled with the
        decision and observed by the surface, the card unchanged """
    seed     = {'cards' : [{'name' : 'velo', 'description' : 'Le velo', 'content' : '- Velo bleu.'}]}
    memories = _memories(tool_llm, seed = seed)
    cards    = memories['cards']
    run      = cards.writer.run
    def concurrent(context, model):
        result = run(context, model)
        other  = Operation(op = 'edit', target = 'velo', rank = 0, data = {'name' : 'velo', 'old' : None, 'new' : '- Rapide.', 'description' : None})
        cards.store.commit([other], unit = 'other', t = T0, base = cards.store.state, prompts = get_prompts('fr'))
        return result
    cards.writer.run = concurrent
    tool_llm.model.reply_text = [program('write("velo", "Le velo", "- Velo rouge.", evidence=[T1])'), REVIEW]

    for i, text in enumerate(['Mon velo est rouge', 'Il roule bien', 'fin']): play_turn(memories, text, T0 + 60 * i)
    decision, = cards.decisions
    assert [op['error'] for op in decision['commit_rejected']] == ['stale_write']
    assert memories.surface()['cards_write']['commit_rejected'] == {'stale_write' : 1}
    assert cards.store.get('velo').lines == ['- Velo bleu.', '- Rapide.']

def test_the_themes_beyond_the_cap_are_grouped_at_the_commit(tool_llm):
    """ A root card over `card_max_tokens` (one token per character with the fake tokenizer) : its largest theme
        becomes a sub-card ; a card still over its cap is reported (`oversize` : the rethemer takes it) """
    memories = _memories(tool_llm, card_max_tokens = 80, themer = False)
    cards    = memories['cards']
    lines    = ['- Poste numero {} a la pharmacie de Rennes. #travail'.format(i) for i in range(3)]
    tool_llm.model.reply_text = [
        program('write("nausicaa", "Nausicaa", "- Soeur de anna. #nausicaa\\n{}", kind="person", evidence=[T1])'.format('\\n'.join(lines))), REVIEW
    ]
    _play(memories, 3)

    travail = cards.store.get('nausicaa-travail')
    assert travail.parent == 'nausicaa' and len(travail.lines) == 3 and len(cards.store.get('nausicaa').lines) == 2
    decision, = cards.decisions
    assert decision['grouped'] == [{'card' : 'nausicaa', 'target' : 'nausicaa-travail', 'lines' : 3}]
    assert set(decision['oversize']) == {'nausicaa-travail'}
    surface = memories.surface()['cards_write']
    assert surface['grouped'] == ['nausicaa-travail'] and set(surface['oversize']) == {'nausicaa-travail'}

##############################
#   Persistence / reloading  #
##############################

def test_a_failed_job_is_written_again_at_the_next_load(tool_llm, tmp_path):
    memories = card_memories(tool_llm, directory = str(tmp_path), memory_dir = str(tmp_path / 'memory'), writer = {'max_turns' : 2})
    cards    = memories['cards']
    def fail(* args, ** kwargs): raise RuntimeError('writer failure (test)')
    cards.writer.run = fail
    _play(memories, 3)

    assert len(cards.unit_log) == 1 and len(cards.decisions) == 0
    cards.save()

    rebuilt = CardMemory(memories.conv, memories.session, writer = {'max_turns' : 2}, directory = cards.directory)
    rebuilt.load()
    assert [(record['id'], lens) for record, lens in rebuilt._queue] == [(record['id'], None) for record in cards.unit_log]
    CardStore.release(str(tmp_path))

def test_a_decision_is_committed_again_without_llm(tool_llm, tmp_path):
    """ A crash between the decision and the store : the reconstruction commits the decision """
    directory = str(tmp_path / 'agent')
    memories  = card_memories(tool_llm, directory = directory, memory_dir = os.path.join(directory, 'm'), writer = {'max_turns' : 2})
    tool_llm.model.reply_text = [program('write("nausicaa", "Nausicaa", "- Soeur.", evidence=[T1])'), REVIEW]
    _play(memories, 3)
    cards = memories['cards']
    cards.decisions.save_data()                                 # the journal of the store is lost

    store = CardStore(cards.store.path)                         # a fresh process : nothing in the store
    assert store.get('nausicaa') is None

    import models.nlu.memory.cards.store.store as module
    module._stores[os.path.abspath(cards.store.path)] = store
    try:
        tool_llm.model.calls.clear()
        rebuilt = CardMemory(memories.conv, memories.session, writer = {'max_turns' : 2}, directory = cards.directory)
        rebuilt.load()
        assert store.get('nausicaa').content == '- Soeur.' and not tool_llm.model.calls and not rebuilt._queue
    finally:
        module._stores.pop(os.path.abspath(cards.store.path), None)

def test_the_store_is_shared_by_the_conversations_of_an_agent(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    a = card_memories(tool_llm, conv_id = 'a', directory = directory, store = 'agent')
    b = card_memories(tool_llm, conv_id = 'b', directory = directory, store = 'agent')
    try:
        assert a['cards'].store is b['cards'].store
        assert a['cards'].store.path == os.path.join(os.path.abspath(directory), 'memory', 'cards')
    finally:
        CardStore.release(directory)

def test_the_speakers_are_restored_at_load(tool_llm):
    """ A memory rebuilt after a restart (its session closed by the `MemoryManager`, without a new turn)
        takes the language and the agent of the last turns back : its last unit is written in them """
    conv, session = open_session()
    for i in range(2):
        session.add_message(
            text = 'message {}'.format(i), role = 'user', user = 'anna', time = T0 + 60 * i,
            metadata = {'lang' : 'en', 'agent' : 'Totoro'}
        )
        session.add_message(text = 'answer {}'.format(i), role = 'assistant', time = T0 + 60 * i)

    memories = build_memories(conv, session, {'cards' : {'writer' : {'max_turns' : 10}}}, model = tool_llm)
    memories.load()
    cards = memories['cards']
    assert (cards.lang, cards.agent) == ('en', 'Totoro')

    tool_llm.model.reply_text = [NOTHING]
    close_session(conv, memories, now = T0 + 300)
    unit, = cards.unit_log
    assert (unit['lang'], unit['agent'], len(unit['turns'])) == ('en', 'Totoro', 2)
    assert list(cards.decisions)[0]['lang'] == 'en' and list(cards.decisions)[0]['agent'] == 'Totoro'

##############################
#     Options / surface      #
##############################

def test_an_unknown_option_is_rejected():
    conv, session = open_session()
    with pytest.raises(ValueError, match = 'prefetch'): CardMemory(conv, session, prefetch = {'max_card' : 1})
    with pytest.raises(ValueError, match = 'agenda'):   CardMemory(conv, session, agenda = {'futur' : 3})
    with pytest.raises(TypeError): CardMemory(conv, session, writer = {'max_card' : 1})
    with pytest.raises(TypeError): CardMemory(conv, session, unknown = 1)

def test_seed_and_config(tool_llm):
    seed = {
        'cards' : [{'name' : 'user', 'kind' : 'user', 'description' : 'anna', 'content' : '- Prenom : anna.', 'updated' : '2026-01-02'}],
        'agenda' : [{'id' : 'A1', 'when' : '2027-03-01', 'text' : 'Dentiste'}]
    }
    memories = card_memories(tool_llm, seed = seed, writer = False)
    cards    = memories['cards']
    assert cards.store.get('user').content == '- Prenom : anna.' and cards.store.get('user').version == 1
    assert [entry.id for entry in cards.store.agenda()] == ['A1']
    assert cards.writer is None and cards.get_config()['writer'] is False

    play_turn(memories, 'bonjour', T0)
    close_session(memories.conv, memories, now = T0 + 60)
    assert not tool_llm.model.calls and len(cards.decisions) == 0

    config = CardMemory(memories.conv, memories.session).get_config()
    assert config['writer']['max_turns'] == 10 and config['writer']['max_rounds'] == 3
    assert config['card_max_tokens'] == 1200 and config['snapshot'] is False
