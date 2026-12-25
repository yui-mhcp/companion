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

""" The ``cards`` memory with a lens (a fake lens : the family ``lens-x``, the texts of a test template) : the passes
of a unit run in order (its main pass, then its lens, before the next unit), the lens keyed ``{unit}~{lens}`` (its
commit, its decision), seeing the diff of the main pass while the main writer never sees the family, the embeddings of
a unit computed once for its passes ; a lens waiting for the main pass of its unit ; the reconstruction (the passes
without decision re-queued, a lens decision committed again without LLM, never the decision of a pass no longer
configured) ; the families disjoint, the cards of a family written before it warned ; the units written before the lens (never caught up, unless asked : ``backfill``) ; the configuration,
the surface, the cap of the root, and the prefetch of a family never linked by its name. """

import os
import logging

from types import SimpleNamespace

import numpy as np
import pytest

from models.nlu.memory import CardMemory, build_memories
from models.nlu.memory.cards import Card, CardStore, Operation, get_prompts

from ._helpers import NOTHING, REVIEW, T0, card_memories, close_session, hear, play_turn, program
from .cards._helpers import LENS_TEMPLATE

FAMILY  = {'name' : 'lens-x', 'kind' : 'relation', 'name_bonus' : 0}
LENSES  = {'x' : {'template' : LENS_TEMPLATE, 'family' : FAMILY}}

def _memories(model, ** kwargs):
    """ A `cards` memory writing units of 1 turn, with the lens `x` """
    return card_memories(model, ** {'writer' : {'max_turns' : 1}, 'lenses' : LENSES, ** kwargs})

def _play(memories, texts, start = 0):
    for i, text in enumerate(texts): play_turn(memories, text, T0 + 60 * (start + i))

def _prompt(llm, i):
    return llm.tokenizer.decode(list(llm.model.calls[i]['inputs'][0]))

def _rebuild(memories, model, memory_dir, ** cards):
    """ The `cards` memory of `memories` rebuilt (a restart) with the options `cards`, loaded """
    rebuilt = build_memories(memories.conv, memories.session, {'cards' : cards}, model = model, directory = memory_dir)
    rebuilt.load()
    return rebuilt

##############################
#         The passes         #
##############################

def test_the_passes_of_a_unit_run_in_order(tool_llm):
    memories = _memories(tool_llm)
    cards    = memories['cards']
    tool_llm.model.reply_text = [
        program('write("velo", "Le velo de anna", "- Velo bleu.", evidence=[T1])'), REVIEW,        # u1 : main
        program('edit("lens-x", old=None, new="- Un velo ensemble. #velo", evidence=[T1])'), REVIEW,  # u1 : lens
        NOTHING, NOTHING                                                                            # u2 : main, lens
    ]
    _play(memories, ['Mon velo est bleu', 'Il roule bien', 'fin'])

    u1, u2 = [record['id'] for record in cards.unit_log][: 2]
    assert all(record['passes'] == ['x'] for record in cards.unit_log)
    assert [d['unit'] for d in cards.decisions] == [u1, u1 + '~x', u2, u2 + '~x'] and cards.pending == 0
    lens_decisions = [d for d in cards.decisions if d.get('pass_name', None) == 'x']
    assert [d['id'] for d in lens_decisions] == ['write:{}~x'.format(u1), 'write:{}~x'.format(u2)]
    assert [d['diff_lines'] for d in lens_decisions] == [1, 0]

    # the lens wrote its family (its root created at its first need), keyed by its pass in the journal
    root = cards.store.get('lens-x')
    assert root.lines == ['- Un velo ensemble. #lens-x-velo'] and root.kind == 'relation'
    assert [r['id'] for r in cards.store.records() if r['unit'] == u1 + '~x'] == [u1 + '~x#0']

    # the lens is shown the diff of the main pass ; the main writer never sees the family
    assert 'DIFF\n' in _prompt(tool_llm, 2) and '+ - Velo bleu.' in _prompt(tool_llm, 2)
    assert 'lens-x' not in _prompt(tool_llm, 4)

    surface = memories.surface()
    assert surface['cards_write']['unit'] == u2 and surface['cards_write_x']['unit'] == u2 + '~x'

def test_the_lens_waits_for_the_main_pass_of_its_unit(tool_llm):
    """ The main pass of a unit fails : its lens is skipped too (written again at the next load), the next unit is
        written in full """
    memories = _memories(tool_llm)
    cards    = memories['cards']
    main, lens, calls = cards.writer.run, cards.lenses['x'].run, []
    def flaky(context, model):
        calls.append(('main', context.unit.id))
        if len(calls) == 1: raise RuntimeError('writer failure (test)')
        return main(context, model)
    def counted(context, model):
        calls.append(('lens', context.unit.id))
        return lens(context, model)
    cards.writer.run, cards.lenses['x'].run = flaky, counted
    tool_llm.model.reply_text = [NOTHING, NOTHING]

    _play(memories, ['message 0', 'message 1', 'message 2'])
    u1, u2 = [record['id'] for record in cards.unit_log][: 2]
    assert calls == [('main', u1), ('main', u2), ('lens', u2)]
    assert [d['unit'] for d in cards.decisions] == [u2, u2 + '~x']

def test_the_passes_without_decision_are_queued_again(tool_llm, tmp_path):
    directory  = str(tmp_path / 'agent')
    memory_dir = os.path.join(directory, 'm')
    memories   = _memories(tool_llm, directory = directory, memory_dir = memory_dir)
    cards      = memories['cards']
    cards.lenses['x'].run = lambda context, model: (_ for _ in ()).throw(RuntimeError('lens failure (test)'))
    tool_llm.model.reply_text = [NOTHING]
    _play(memories, ['message 0', 'message 1'])
    u1 = list(cards.unit_log)[0]['id']
    assert [d['unit'] for d in cards.decisions] == [u1]
    cards.save()

    try:
        rebuilt = CardMemory(memories.conv, memories.session, writer = {'max_turns' : 1}, lenses = LENSES, directory = cards.directory)
        rebuilt.load()
        assert [(record['id'], lens) for record, lens in rebuilt._queue] == [(u1, 'x')]
        # without the lens configured : its pass is skipped (never written by another pass)
        rebuilt = CardMemory(memories.conv, memories.session, writer = {'max_turns' : 1}, directory = cards.directory)
        rebuilt.load()
        assert [(record['id'], lens) for record, lens in rebuilt._queue] == [(u1, 'x')]
        rebuilt.scheduler.pump()
        assert not rebuilt._queue and not rebuilt.scheduler.busy
    finally:
        CardStore.release(directory)

def test_a_lens_decision_is_committed_again_without_llm(tool_llm, tmp_path):
    """ A crash between the decision of the lens and the store : the reconstruction commits it (its root included) """
    directory  = str(tmp_path / 'agent')
    memories   = _memories(tool_llm, directory = directory, memory_dir = os.path.join(directory, 'm'))
    tool_llm.model.reply_text = [NOTHING, program('edit("lens-x", old=None, new="- Un moment.", evidence=[T1])'), REVIEW]
    _play(memories, ['message 0', 'message 1'])
    cards = memories['cards']
    assert cards.store.get('lens-x').lines == ['- Un moment.']
    cards.decisions.save_data()

    store = CardStore(cards.store.path)                         # a fresh process : nothing in the store
    import models.nlu.memory.cards.store.store as module
    module._stores[os.path.abspath(cards.store.path)] = store
    try:
        tool_llm.model.calls.clear()
        rebuilt = CardMemory(memories.conv, memories.session, writer = {'max_turns' : 1}, lenses = LENSES, directory = cards.directory)
        rebuilt.load()
        root = store.get('lens-x')
        assert root.lines == ['- Un moment.'] and root.kind == 'relation' and not tool_llm.model.calls and not rebuilt._queue
    finally:
        module._stores.pop(os.path.abspath(cards.store.path), None)
        CardStore.release(directory)

def test_a_decision_of_a_pass_no_longer_configured_is_not_committed(tool_llm, tmp_path, caplog):
    """ A crash between the decision of the lens and the store, then the lens removed from the configuration : its
        decision is never committed by another pass (neither its prompts nor its scope) """
    directory  = str(tmp_path / 'agent')
    memories   = _memories(tool_llm, directory = directory, memory_dir = os.path.join(directory, 'm'))
    tool_llm.model.reply_text = [NOTHING, program('edit("lens-x", old=None, new="- Un moment.", evidence=[T1])'), REVIEW]
    _play(memories, ['message 0', 'message 1'])
    cards = memories['cards']
    cards.decisions.save_data()

    store = CardStore(cards.store.path)                         # a fresh process : nothing in the store
    import models.nlu.memory.cards.store.store as module
    module._stores[os.path.abspath(cards.store.path)] = store
    try:
        with caplog.at_level(logging.WARNING):
            rebuilt = CardMemory(memories.conv, memories.session, writer = {'max_turns' : 1}, directory = cards.directory)
            rebuilt.load()
        assert 'lens-x' not in store.state.cards and 'not committed' in caplog.text
    finally:
        module._stores.pop(os.path.abspath(cards.store.path), None)
        CardStore.release(directory)

def test_the_embeddings_of_a_unit_are_computed_once(tool_llm):
    """ The main pass and the lens search the cards with the same queries : embedded once per unit """
    class CountingEmbedder:
        calls = []
        def embed(self, texts, ** kwargs):
            self.calls.append(list(texts))
            return np.asarray([[float('velo' in t.lower()) + 1e-3, 1.] for t in texts], dtype = 'float32')

    embedder = CountingEmbedder()
    seed     = {'cards' : SEED['cards'] + [{'name' : 'lens-x-velo', 'description' : 'un velo', 'content' : '- Un velo partage.'}]}
    memories = _memories(tool_llm, seed = seed, embedder = embedder, prefetch = False)
    tool_llm.model.reply_text = [NOTHING, NOTHING]
    _play(memories, ['Mon velo est bleu', 'fin'])
    queries = [call for call in embedder.calls if call and call[0] == 'Mon velo est bleu']
    assert len([d for d in memories['cards'].decisions]) == 2 and len(queries) == 1

##############################
#     Older units, backfill  #
##############################

def test_the_older_units_are_backfilled_on_demand(tool_llm, tmp_path):
    directory  = str(tmp_path / 'agent')
    memory_dir = str(tmp_path / 'memory')
    memories   = card_memories(tool_llm, directory = directory, memory_dir = memory_dir, writer = {'max_turns' : 1})
    tool_llm.model.reply_text = [NOTHING] * 2
    _play(memories, ['message 0', 'message 1', 'message 2'])
    u1, u2 = [record['id'] for record in memories['cards'].unit_log][: 2]
    assert 'passes' not in list(memories['cards'].unit_log)[0]

    try:
        # the lens configured afterwards : the units already written are not caught up
        rebuilt = _rebuild(memories, tool_llm, memory_dir, writer = {'max_turns' : 1}, lenses = LENSES)
        cards   = rebuilt['cards']
        assert not cards._queue and cards.pending == 0

        tool_llm.model.reply_text = [program('edit("lens-x", old=None, new="- Un moment.", evidence=[T1])'), REVIEW]
        tool_llm.model.calls.clear()
        assert cards.backfill([u2, 'inconnue', u1 + 'x'], 'x') == [u2 + '~x']
        assert [d['unit'] for d in cards.decisions][-1] == u2 + '~x' and cards.store.get('lens-x').lines == ['- Un moment.']
        assert cards.backfill([u2], 'x') == []                         # already written
        with pytest.raises(ValueError): cards.backfill([u1], 'y')
        cards.save()

        # asked, never written (a failure) : resumed at the next load ; written : never again
        again = _rebuild(memories, tool_llm, memory_dir, writer = {'max_turns' : 1}, lenses = LENSES)
        assert not again['cards']._queue
        tool_llm.model.calls.clear()
        again['cards'].lenses['x'].run = lambda context, model: (_ for _ in ()).throw(RuntimeError('lens failure (test)'))
        assert again['cards'].backfill([u1], 'x') == [u1 + '~x']
        again['cards'].save()
        last = _rebuild(memories, tool_llm, memory_dir, writer = {'max_turns' : 1}, lenses = LENSES)
        assert [(record['id'], lens) for record, lens in last['cards']._queue] == [(u1, 'x')]
    finally:
        CardStore.release(directory)

##############################
#    Options and surface     #
##############################

def test_the_configuration_of_the_lenses(tool_llm):
    memories = _memories(tool_llm)
    cards    = memories['cards']
    config   = cards.get_config()
    assert list(config['lenses']) == ['x'] and config['lenses']['x']['family']['name'] == 'lens-x'
    assert config['lenses']['x']['max_turn_chars'] == config['writer']['max_turn_chars']    # the writer's by default
    assert cards.writer.hidden == (cards.families['x'], ) and cards.lenses['x'].hidden == ()
    assert 'lenses' not in card_memories(tool_llm)['cards'].get_config()

    # the kwargs of the writer, overridden by those of a lens ; two lenses never see each other
    two = card_memories(tool_llm, writer = {'max_shown' : 4}, lenses = {
        'x' : LENSES['x'], 'y' : {'template' : LENS_TEMPLATE, 'family' : 'lens-y', 'max_shown' : 2}
    })['cards']
    assert two.lenses['x'].max_shown == 4 and two.lenses['y'].max_shown == 2
    assert two.lenses['x'].hidden == (two.families['y'], ) and set(two.writer.hidden) == set(two.families.values())

    # read only : the families are kept (the reader, the cap), nothing is written
    read_only = card_memories(tool_llm, writer = False, lenses = LENSES)['cards']
    assert read_only.lenses == {} and read_only.families['x'].name == 'lens-x'
    assert read_only.get_config()['lenses'] == LENSES and read_only.surface()['cards_write_x'] is None

    with pytest.raises(ValueError): card_memories(tool_llm, lenses = {'x' : {'template' : LENS_TEMPLATE}})
    # the families of the passes are disjoint
    with pytest.raises(ValueError):
        card_memories(tool_llm, lenses = {'x' : LENSES['x'], 'y' : {'template' : LENS_TEMPLATE, 'family' : 'lens-x-y'}})

def test_the_cards_of_a_family_written_before_it(tool_llm, tmp_path, caplog):
    """ A card written by the main pass in the namespace of a family declared afterwards : warned at the load (the
        lens owns it now, the main pass no longer sees it) """
    directory  = str(tmp_path / 'agent')
    memory_dir = str(tmp_path / 'memory')
    memories   = card_memories(tool_llm, directory = directory, memory_dir = memory_dir, writer = {'max_turns' : 1})
    tool_llm.model.reply_text = [program('write("lens-x-films", "Les films", "- Un film.", evidence=[T1])'), REVIEW]
    _play(memories, ['message 0', 'message 1'])
    assert memories['cards'].store.get('lens-x-films') is not None
    try:
        with caplog.at_level(logging.WARNING):
            _rebuild(memories, tool_llm, memory_dir, writer = {'max_turns' : 1}, lenses = LENSES)
        assert 'lens-x-films' in caplog.text and 'created by the main pass' in caplog.text
    finally:
        CardStore.release(directory)

def test_the_cap_of_the_root_of_a_family(tool_llm):
    cards = _memories(tool_llm, card_max_tokens = 500)['cards']
    assert cards.card_cap(Card('lens-x')) == 500 and cards.card_cap(Card('lens-x-velo', parent = 'lens-x')) == 500
    lenses = {'x' : {** LENSES['x'], 'family' : {** FAMILY, 'cap' : 80}}}
    cards  = _memories(tool_llm, lenses = lenses)['cards']
    assert cards.card_cap(Card('lens-x')) == 80 and cards.card_cap(Card('velo')) == cards.card_max_tokens

##############################
#          Prefetch          #
##############################

SEED = {'cards' : [
    {'name' : 'lens-x', 'kind' : 'relation', 'description' : 'nous deux', 'content' : '- Un moment ensemble.'},
    {'name' : 'velo', 'kind' : 'object', 'description' : 'Le velo', 'content' : '- Velo bleu.'}
]}

def _prefetched(memories, text):
    session = memories.session
    turn    = SimpleNamespace(session = session, message = None, pred = None, now = T0, query = text, kwargs = {'lang' : 'fr'})
    memories.emit('turn_begin', turn)
    selectors = memories.get_selectors(turn)
    return [item['title'] for item in selectors['cards_selector']['items']] if 'cards_selector' in selectors else []

def test_a_family_never_linked_by_its_name(tool_llm):
    """ The root of the family named in the window (« lens x ») : linked by the prefetch, unless its family has a
        `name_bonus` of 0 """
    linked = card_memories(tool_llm, seed = SEED, writer = False, lenses = {'x' : {** LENSES['x'], 'family' : 'lens-x'}})
    assert _prefetched(linked, 'lens x et mon velo') == ['lens-x', 'velo']
    never  = card_memories(tool_llm, seed = SEED, writer = False, lenses = LENSES)
    assert _prefetched(never, 'lens x et mon velo') == ['velo']
    bonus  = card_memories(tool_llm, seed = SEED, writer = False, lenses = {'x' : {** LENSES['x'], 'family' : {** FAMILY, 'name_bonus' : 0.3}}})
    assert bonus['cards'].name_bonus('lens-x') == 0.3 and bonus['cards'].name_bonus('velo') == 0.1

def test_a_card_of_a_family_written_by_the_main_pass_is_logged_not_its_children(tool_llm, caplog):
    """ A card of the family created by the main pass (before the family was declared) is logged at the load, never a
        child of a card of the family (a sub-card made by the grouping or the rethemer) """
    cards = _memories(tool_llm)['cards']
    def write(name, unit, parent = None):
        op = Operation(op = 'write', target = name, rank = 0, data = {
            'name' : name, 'description' : name, 'content' : '- Ligne. #' + name, 'kind' : 'topic', 'aliases' : [], 'parent' : parent
        })
        cards.store.commit([op], unit = unit, t = T0, base = cards.store.state, prompts = get_prompts('fr'))
    write('lens-x', 'u1')
    write('lens-x-souvenirs', 'theme:lens-x@1', parent = 'lens-x')
    with caplog.at_level('WARNING'):
        cards._warn_captured()
    (record, ) = [r for r in caplog.records if 'lens-x' in r.getMessage()]
    assert "['lens-x']" in record.getMessage()


def test_a_unit_of_heard_messages_only_is_skipped_by_the_lens(tool_llm):
    """ The heard messages ending a session are a unit of their own (main pass), without message of the agent : the
        lens (`agent_only`) skips it """
    from models.nlu.memory.cards.writer import pass_key

    memories = _memories(tool_llm)
    cards    = memories['cards']
    tool_llm.model.reply_text = [NOTHING]

    _play(memories, ['Mon velo est bleu'])
    heard = hear(memories, 'Le mien est vert', T0 + 30)
    close_session(memories.conv, memories, now = T0 + 60)

    u1, u2 = [record['id'] for record in cards.unit_log]
    assert list(cards.unit_log)[1]['turns'] == [str(heard.id)]
    assert pass_key(u1, 'x') in cards._decided and pass_key(u2, None) in cards._decided
    assert pass_key(u2, 'x') not in cards._decided
