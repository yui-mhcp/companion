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

""" Tests for ``models.nlu.memory.episodic_memory.EpisodicMemory`` — the recall of the past
exchanges of a conversation — with its
selector configuration (the ``rag`` selector without embedder, tested in the ``context`` suite).

One instance per conversation (scope ``conversation``) : it indexes the raw turns (``turn_end``)
and the summaries it receives (``summary``), its logs being the truth and its vector index a
derived artefact (saved at the session close only). ``load`` never calls the embedder : the
units to (re-)embed form a backlog submitted at the first event, the catch-up only scanning the
sessions without watermark. The embedder is a :class:`FakeEmbedder` (hashed bag of words :
texts sharing words are close) ; the lists run inline.
"""

import os
import logging

from types import SimpleNamespace

import pytest

from utils.text import format_text
from models.nlu.context import get_context
from models.nlu.memory import (
    CONVERSATION_SCOPE, EpisodicMemory, Memory, MemoryList, MemoryManager, SummaryMemory,
    get_memory_class, get_memory_dir
)
from models.nlu.dates import relative_time
from models.nlu.prompts.templates import fr, en

from ._helpers import T0, FakeEmbedder, FakeSummarizer, FakeTokenizer, close_session, open_session, play_turn

DAY = 24 * 3600


class _Emitter(Memory):
    """ Emits the `summary` records it is given (stands for the `summaries` memory) """
    name    = '_emitter'

    def send(self, record):
        self.emit('summary', record)


def _build(conv, session, embedder = None, *, directory = None, load = True, ** kwargs):
    """ A `MemoryList` [episodic, emitter] (inline) """
    embedder = embedder or FakeEmbedder()
    mem_dir  = get_memory_dir(conv, scope = CONVERSATION_SCOPE) if directory else None
    memory   = EpisodicMemory(
        conv, session, embedder = embedder, directory = os.path.join(mem_dir, 'episodic') if mem_dir else None, ** kwargs
    )
    emitter  = _Emitter(conv, session)
    memories = MemoryList([memory, emitter], conv = conv, session = session, directory = directory)
    if load: memories.load()
    return memories, memory, emitter

def _persist(conv, session):
    session.save(conv.get_session_dir(session.id))
    conv.save()

def _turn(text, now = T0, ** kwargs):
    """ A turn of the current query `text` (for `get_selectors`) """
    return SimpleNamespace(query = text, now = now, kwargs = {}, ** kwargs)

def _summary(id, messages, text, t = T0):
    return {'id' : id, 'messages' : messages, 'text' : text, 't_start' : t, 't_end' : t, 'session' : 's', 'copied_from' : None}

def _unit(id, score, * , kind = 'turn', t = T0, messages = None, text = 'x', ** kwargs):
    return {
        'id' : id, 'kind' : kind, 'score' : score, 't_start' : t, 'text' : text,
        'messages' : messages if messages is not None else [id, id + '-a'], ** kwargs
    }


# --- configuration -----------------------------------------------------------------

def test_registered_with_conversation_scope():
    assert get_memory_class('episodic') is EpisodicMemory
    assert EpisodicMemory.scope == CONVERSATION_SCOPE

@pytest.mark.parametrize('kwargs', [{'query_turns' : -1}, {'k' : 0}, {'alpha' : 0}, {'alpha' : 1.5}])
def test_invalid_configuration(kwargs):
    conv, session = open_session()
    with pytest.raises(ValueError):
        EpisodicMemory(conv, session, embedder = FakeEmbedder(), ** kwargs)

def test_config_references_the_embedder_by_name():
    conv, session = open_session()
    assert EpisodicMemory(conv, session, embedder = 'bge-m3').get_config()['embedder'] == 'bge-m3'
    assert EpisodicMemory(conv, session, embedder = FakeEmbedder()).get_config()['embedder'] == 'fake-embedder'


# --- write -------------------------------------------------------------------------

def test_turns_are_indexed():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    turn = play_turn(memories, 'mon code est JC-215', T0, answer = 'noté')

    [unit] = memory.units()
    answer = session.messages[1]
    assert unit == {
        'id' : str(turn.message.id), 'kind' : 'turn', 'messages' : [str(turn.message.id), str(answer.id)],
        'text' : 'mon code est JC-215\nnoté', 'user' : 'anna', 'user_text' : 'mon code est JC-215',
        'answer_text' : 'noté', 'session' : session.id, 't_start' : T0, 't_end' : T0
    }
    assert len(memory) == 1 and memory.embedder.calls == [['mon code est JC-215\nnoté']]

def test_a_turn_is_indexed_once():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    turn = play_turn(memories, 'a', T0)
    memories.emit('turn_end', turn)
    assert len(memory.units()) == 1 and memory.embedder.n_texts == 1

def test_summaries_are_copied_and_indexed():
    conv, session = open_session()
    memories, memory, emitter = _build(conv, session)
    record = {** _summary('summary:1', ['1', '2'], 'Anna a parlé de son vélo'), 'cut' : 'fixed', 'model' : 'm'}
    for _ in range(2): emitter.send(record)

    [unit] = memory.units('summary')
    assert unit == {
        'id' : 'summary:1', 'kind' : 'summary', 'messages' : ['1', '2'], 'text' : 'Anna a parlé de son vélo',
        'session' : 's', 't_start' : T0, 't_end' : T0, 'copied_from' : None
    }
    assert len(memory) == 1 and memory.embedder.n_texts == 1

def test_summaries_of_the_summary_memory_reach_the_episodic_memory():
    conv, session = open_session()
    summaries = SummaryMemory(conv, session, max_messages = 1, slack = 0)
    summaries.summarizer = FakeSummarizer()
    episodic  = EpisodicMemory(conv, session, embedder = FakeEmbedder())
    memories  = MemoryList([summaries, episodic], conv = conv, session = session)
    for i in range(3): play_turn(memories, 't{}'.format(i), T0 + i)

    assert [u['id'] for u in episodic.units('summary')] == summaries.ids()
    assert len(episodic.units('turn')) == 3

def test_a_failed_embedding_is_not_logged(caplog):
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, FakeEmbedder(fail = True))
    with caplog.at_level(logging.WARNING):
        play_turn(memories, 'a', T0)

    assert memory.units() == [] and len(memory) == 0 and not memory._pending
    assert 'not indexed' in caplog.text


# --- read face ---------------------------------------------------------------------

def test_no_selector_on_an_empty_index():
    conv, session = open_session()
    _, memory, _ = _build(conv, session)
    assert memory.get_selectors(_turn('a', session = session)) == {}

def test_query_text():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, query_turns = 2)
    for text in ('a', 'b', 'c'): play_turn(memories, text, T0)
    assert memory.query_text(_turn('d', session = session)) == 'b\nc\nd'

    memory.query_turns = 0
    assert memory.query_text(_turn('d', session = session)) == 'd'

def test_selector_candidates():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, query_turns = 0, k = 2, alpha = 0.5, max_items = 3, max_length = 100)
    for text in ('le vélo de Anna est rouge', 'la recette des crêpes', 'le train de 8h'):
        play_turn(memories, text, T0)

    # the `rag` selector without embedder (the candidates are already retrieved), see the
    # `context` suite for its selection stage
    selector = memory.get_selectors(_turn('quelle couleur le vélo', session = session))['episodic']
    assert {k : v for k, v in selector.items() if k != 'items'} == {
        'name' : 'rag', 'dedup' : True, 'order' : 'time', 'alpha' : 0.5, 'threshold' : None,
        'max_items' : 3, 'max_length' : 100
    }
    items = selector['items']
    assert len(items) == 2 and items[0]['user_text'] == 'le vélo de Anna est rouge'
    assert items[0]['score'] >= items[1]['score']
    # copies : the selection never reaches the units
    items[0]['length'] = 3
    assert 'length' not in memory.units()[0]

def test_a_short_message_searches_nothing():
    """ `min_query_words` : the words of the message itself (the window excluded) """
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, query_turns = 1, min_query_words = 3)
    for text in ('le vélo de Anna est rouge', 'la recette des crêpes'): play_turn(memories, text, T0)

    turn = _turn('Super !', session = session)
    memories.emit('turn_begin', turn)
    assert 'episodic_selector' not in memories.get_selectors(turn)
    assert memories.surface()['episodic_skipped'] is True and memories.surface()['episodic_candidates'] == []

    turn = _turn('et le vélo alors', session = session)
    memories.emit('turn_begin', turn)
    assert 'episodic_selector' in memories.get_selectors(turn) and memories.surface()['episodic_skipped'] is False
    assert memory.get_config()['min_query_words'] == 3

def test_the_summaries_get_a_quota():
    """ `summary_items` : each kind searched on its own, the summaries selected apart (the
        `quotas` of the `rag` selector, see the `context` suite) """
    conv, session = open_session()
    memories, memory, emitter = _build(conv, session, query_turns = 0, k = 1, summary_items = 1)
    for text in ('le vélo de Anna est rouge', 'la recette des crêpes'): play_turn(memories, text, T0)
    emitter.send(_summary('summary:s1', ['m1'], 'Anna a un vélo'))

    selector = memory.get_selectors(_turn('le vélo de Anna est rouge', session = session))['episodic']
    assert selector['quotas'] == {'summary' : 1}
    # `k` per kind : the summary is a candidate though a turn is nearer
    assert sorted(u['kind'] for u in selector['items']) == ['summary', 'turn']
    assert memory.get_config()['summary_items'] == 1

    # without quota : a single pool of both kinds, no `quotas`
    memory.summary_items = None
    selector = memory.get_selectors(_turn('le vélo de Anna est rouge', session = session))['episodic']
    assert 'quotas' not in selector and [u['kind'] for u in selector['items']] == ['turn']

@pytest.mark.parametrize('summary_items', [None, 1])
def test_the_opening_of_a_session_recalls_summaries_only(summary_items):
    conv, first = open_session()
    memories, memory, emitter = _build(conv, first, query_turns = 0, opening_turns = 2, summary_items = summary_items)
    play_turn(memories, 'coucou comment tu vas', T0)
    emitter.send(_summary('summary:s1', ['m1'], 'Anna raconte son vélo'))
    close_session(conv, memories)

    second, _ = conv.resolve_session(T0 + DAY)
    memories  = MemoryList([memory], conv = conv, session = second)
    for i in range(3):
        turn = _turn('coucou comment tu vas', session = second)
        memories.emit('turn_begin', turn)
        kinds = {u['kind'] for u in memories.get_selectors(turn)['episodic_selector']['items']}
        # the first `opening_turns` turns of the session : no raw turn (the past greetings)
        assert memories.surface()['episodic_opening'] is (i < 2)
        assert kinds == ({'summary'} if i < 2 else {'summary', 'turn'})
        play_turn(memories, 'coucou', T0 + DAY + i)

    assert memory.get_config()['opening_turns'] == 2

def test_surface_exposes_the_candidates_of_the_last_search():
    # the candidates before the de-duplication / selection (Plan 1 : offline calibration)
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, query_turns = 0, k = 2)
    assert memories.surface()['episodic_candidates'] == []
    for text in ('le vélo de Anna est rouge', 'la recette des crêpes', 'le train de 8h'):
        play_turn(memories, text, T0)

    turn = _turn('quelle couleur le vélo', session = session)
    memories.emit('turn_begin', turn)
    items = memories.get_selectors(turn)['episodic_selector']['items']

    candidates = memories.surface()['episodic_candidates']
    assert [c['id'] for c in candidates] == [u['id'] for u in items] and len(candidates) == 2
    assert all(c['kind'] == 'turn' and c['score'] == round(u['score'], 4) for c, u in zip(candidates, items))
    # a copy : the surface never exposes the live state
    candidates[0]['score'] = -1
    assert memories.surface()['episodic_candidates'][0]['score'] != -1

    # the next turn forgets them (a scripted turn has no context selection)
    memories.emit('turn_begin', _turn('suite', session = session))
    assert memories.surface()['episodic_candidates'] == []

def test_a_turn_covered_by_a_displayed_summary_is_recalled():
    # the folded turn keeps the detail its (displayed) summary lost
    conv, session = open_session()
    summaries = SummaryMemory(conv, session, max_messages = 1, slack = 0)
    summaries.summarizer = FakeSummarizer()
    episodic  = EpisodicMemory(conv, session, embedder = FakeEmbedder(), query_turns = 0, alpha = 0.1)
    memories  = MemoryList([summaries, episodic], conv = conv, session = session)
    first = play_turn(memories, 'mon code est JC-215', T0)
    play_turn(memories, 'il pleut', T0 + 60)

    query = _turn('quel est mon code JC-215', session = session)
    ctx   = get_context(conv, session, query.query, tokenizer = FakeTokenizer(), ** memories.get_selectors(query))
    assert [s['id'] for s in ctx['summaries']] == ['summary:{}'.format(first.message.id)]
    recalled = {u['id'] for u in ctx['episodic']}
    assert str(first.message.id) in recalled and 'summary:{}'.format(first.message.id) not in recalled
    # a summary candidate exposes its coverage (a recall scorer relates it to the covered turns)
    summary = next(c for c in memories.surface()['episodic_candidates'] if c['kind'] == 'summary')
    assert summary['messages'] == summaries.summaries()[0]['messages']


def test_get_context_integration():
    conv, first = open_session()
    memories, memory, _ = _build(conv, first, alpha = 0.1)
    play_turn(memories, 'le vélo de Anna est rouge', T0)
    close_session(conv, memories)

    # the next session list holds the same instance (as the `MemoryManager` does)
    second, _ = conv.resolve_session(T0 + DAY)
    memories  = MemoryList([memory], conv = conv, session = second)
    turn = play_turn(memories, 'le vélo de Pazu est bleu', T0 + DAY)

    query = _turn('de quelle couleur est le vélo', session = second)
    ctx   = get_context(conv, second, query.query, tokenizer = FakeTokenizer(), ** memories.get_selectors(query))
    # the turn of the current session is in the raw history : only the previous one is recalled
    assert [str(m.id) for m in ctx['messages']] == [str(m.id) for m in second.messages]
    assert [u['user_text'] for u in ctx['episodic']] == ['le vélo de Anna est rouge']
    assert list(ctx)[-1] == 'episodic' and str(turn.message.id) in {u['id'] for u in memory.units()}


# --- manager / sharing -------------------------------------------------------------

def test_shared_between_the_sessions_of_a_conversation():
    embedder = FakeEmbedder()
    config   = {'episodic' : {'embedder' : embedder}, 'memory_workers' : 0}
    manager  = MemoryManager()
    conv, first = open_session()

    memories = manager.get(conv, first, config)
    play_turn(memories, 'a', T0, is_new_session = True)
    memory   = memories['episodic']

    conv.close_session()
    manager.close_session(conv, first)
    second, _ = conv.resolve_session(T0 + DAY)
    later  = manager.get(conv, second, config)
    play_turn(later, 'b', T0 + DAY, is_new_session = True)

    assert later['episodic'] is memory and memory.session is second
    assert [u['session'] for u in memory.units()] == [first.id, second.id]
    assert memory.indexed_sessions() == {first.id}

    manager.pop(conv)
    assert manager.shared_memories(conv) == {}


# --- storage -----------------------------------------------------------------------

def _closed_conversation(tmp_path, texts = ('a', 'b'), embedder = None):
    """ A persisted conversation whose first session (with `texts`) is closed """
    conv, session = open_session(directory = str(tmp_path))
    memories, memory, emitter = _build(conv, session, embedder, directory = get_memory_dir(conv, session))
    _persist(conv, session)
    for i, text in enumerate(texts): play_turn(memories, text, T0 + i)
    emitter.send(_summary('summary:x', [], 'un résumé'))
    close_session(conv, memories)
    _persist(conv, session)
    return conv, session, memory

def test_the_index_is_saved_at_the_session_close_only(tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    memories, memory, _ = _build(conv, session, directory = get_memory_dir(conv, session))
    _persist(conv, session)
    play_turn(memories, 'a', T0)

    index_dir = os.path.join(memory.directory, 'index')
    assert os.path.isfile(os.path.join(memory.directory, 'turns', 'data.jsonl'))
    assert not os.path.exists(index_dir)

    close_session(conv, memories)
    assert os.path.isdir(index_dir)

def test_reload_without_embedder_call(tmp_path):
    conv, session, memory = _closed_conversation(tmp_path)
    embedder = FakeEmbedder()
    memories, again, _ = _build(conv, conv.get_session(session.id), embedder, directory = get_memory_dir(conv, session))

    assert again.units() == memory.units() and len(again) == 3
    assert again._backlog == [] and embedder.calls == []
    assert again.indexed_sessions() == {session.id}
    # a search embeds the query only
    assert again.search('a', k = 1)[0]['id'] == memory.units()[0]['id']

def test_missing_vectors_are_embedded_again_at_the_next_event(tmp_path):
    # the process died before the session close : the logs are saved, not the index
    conv, session = open_session(directory = str(tmp_path))
    memories, memory, _ = _build(conv, session, directory = get_memory_dir(conv, session))
    _persist(conv, session)
    for text in ('a', 'b'): play_turn(memories, text, T0)

    embedder = FakeEmbedder()
    memories, again, _ = _build(conv, session, embedder, directory = get_memory_dir(conv, session))
    assert len(again) == 0 and len(again._backlog) == 2 and embedder.calls == []

    memories.emit('turn_begin', _turn('c', session = session))
    assert len(again) == 2 and embedder.n_texts == 2 and len(again.units()) == 2

def test_another_embedder_reembeds_everything(tmp_path):
    conv, session, memory = _closed_conversation(tmp_path)
    other = FakeEmbedder()
    other.name = 'other-embedder'
    _, again, _ = _build(conv, conv.get_session(session.id), other, directory = get_memory_dir(conv, session))
    assert sorted(u['id'] for u in again._backlog) == sorted(u['id'] for u in memory.units())

def test_catch_up_of_the_turns_missing_from_the_log(tmp_path):
    # a first session without episodic memory
    conv, first = open_session(directory = str(tmp_path))
    for text in ('a', 'b'):
        first.add_message(text = text, role = 'user', time = T0)
        first.add_message(text = 'answer', role = 'assistant', time = T0)
    conv.close_session()
    _persist(conv, first)

    second, _ = conv.resolve_session(T0 + DAY)
    _persist(conv, second)
    memories, memory, _ = _build(conv, second, directory = get_memory_dir(conv, second))
    assert [u['user_text'] for u in memory._backlog] == ['a', 'b'] and memory.units() == []

    play_turn(memories, 'c', T0 + DAY)
    assert [u['user_text'] for u in memory.units()] == ['a', 'b', 'c']
    # the closed session is complete : it is never scanned again
    assert memory.indexed_sessions() == {first.id}
    memories.save()

    # no turn is missing from the log : the backlog only re-embeds the logged units (the index
    # is saved at the session close only)
    _, again, _ = _build(conv, second, directory = get_memory_dir(conv, second))
    assert again.indexed_sessions() == {first.id}
    assert sorted(u['id'] for u in again._backlog) == sorted(u['id'] for u in again.units())

def test_the_copies_of_a_resumed_session_are_never_indexed(tmp_path):
    conv, first, memory = _closed_conversation(tmp_path)
    resumed, _ = conv.resolve_session(T0 + DAY, session_id = first.id)
    _persist(conv, resumed)

    memories, again, _ = _build(conv, resumed, directory = get_memory_dir(conv, resumed))
    assert again._backlog == []
    play_turn(memories, 'c', T0 + DAY)
    assert [u['user_text'] for u in again.units('turn')] == ['a', 'b', 'c']


# --- end to end (`BaseLLM.infer`, fake runtime) ------------------------------------

def test_infer_recalls_a_previous_session(make_llm):
    from models.nlu.conversations import Conversation

    llm    = make_llm(lang = 'fr')
    conv   = Conversation(id = 'c')
    config = {'episodic' : {'embedder' : FakeEmbedder(), 'alpha' : 0.1}, 'memory_workers' : 0}

    llm.infer('le numéro de ma place est JC-215', now = T0, conv = conv, save = False, memory = config, lang = 'fr')
    output = llm.infer(
        'quel est le numéro de ma place ?', now = T0 + DAY, conv = conv, save = False, memory = config,
        new_session = True, lang = 'fr'
    )

    assert 'Souvenirs :' in output['prompt'] and 'hier] Utilisateur : le numéro de ma place est JC-215' in output['prompt']
    first = conv.get_session(conv.session_ids[0])
    # the recalled unit is recorded in the context digest of the answer (Plan 1 observability)
    assert output['session'].messages[-1].metadata['context']['episodic'] == [str(first.messages[0].id)]
    llm.memory_manager.pop(conv)


# --- rendering ---------------------------------------------------------------------

def _render(templates, episodic, ** kwargs):
    """ The last message : the `episodic` block (`episodic_format`, rendered in the last message), then the query """
    block = format_text(
        templates.prompts_default['episodic_format'], episodic = episodic, in_last_message = True,
        now = T0 + 2 * DAY, timestamp_to_str = lambda t: 'DATE', relative_time = relative_time, ** kwargs
    )
    return (block + '\n\n' if block else '') + 'question'

def test_rendering():
    units = [
        _unit('m1', 0.9, user = None, user_text = 'mon code est JC-215', answer_text = 'Noté !'),
        _unit('s1', 0.8, kind = 'summary', text = 'Anna a parlé de son vélo rouge.')
    ]
    assert _render(fr, units) == (
        "Souvenirs :\nDes extraits de vos échanges passés qui pourraient concerner ce message. "
        "Appuie-toi dessus s'ils sont pertinents, ignore-les sinon."
        "\n- [DATE, il y a 2 jours] Utilisateur : mon code est JC-215\n  (ta réponse : Noté !)"
        "\n- [DATE, il y a 2 jours] Anna a parlé de son vélo rouge.\n\nquestion"
    )
    assert '\n- [DATE, 2 days ago] User: mon code est JC-215\n  (your answer: Noté !)' in _render(en, units)
    assert _render(fr, []) == 'question'


# --- the parent of an inner conversation (`parent_summaries`) -----------------------------------------

def test_an_inner_conversation_recalls_the_summaries_of_its_parent(tmp_path):
    """ The summaries of the parent are copied into the episodic memory of its inner conversation (never its turns,
        never the summaries the parent received from this very inner conversation) """
    from models.nlu.conversations import DM, ConversationManager, InnerPolicy

    directory = str(tmp_path)
    manager = ConversationManager()
    dm = manager.get_conv(conv_id = 'claude', directory = directory, kind = DM)
    dm.add_participant('Claude')
    session, _ = manager.resolve_session(dm, T0)
    memories, parent, emitter = _build(dm, session, directory = directory)
    _persist(dm, session)
    play_turn(memories, 'Bonjour, il pleut à Namur', T0)
    emitter.send(_summary('summary:a', ['m1'], 'Claude parle de la pluie à Namur.'))
    emitter.send(_summary('skill-x/summary:b', ['m2'], 'Un atelier précédent du même fil.'))
    memories.flush()
    memories.save()
    _persist(dm, session)

    inner = manager.create_inner(dm, 'skill-x', policy = InnerPolicy().resolve(caller = 'Claude'), status = 'open')
    opened, _ = manager.open_inner_session(dm, inner, T0 + 3600, anchor = 'call_1')
    built, memory, _ = _build(inner, opened, directory = directory, parent_summaries = True)
    built.emit('session_open', opened)
    built.flush()

    summaries = memory.units('summary')
    assert [unit['id'] for unit in summaries] == ['summary:a'] and summaries[0]['parent'] is True
    assert memory.units('turn') == []
    assert memory.search('pluie Namur', kind = 'summary')[0]['id'] == 'summary:a'
    assert memory.get_config()['parent_summaries'] is True

    # nothing without the option
    other = manager.create_inner(dm, 'post-1', policy = InnerPolicy().resolve(caller = 'Claude'), status = 'open')
    opened, _ = manager.open_inner_session(dm, other, T0 + 7200, anchor = 'call_2')
    built, memory, _ = _build(other, opened, directory = directory)
    built.emit('session_open', opened)
    built.flush()
    assert memory.units('summary') == []
