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

""" The ``cards`` memory, prefetch by lines : the lines of the readable cards — and those of the pinned cards out of
the frozen section — scored against the query window (cosine of the query vector shared with the other memories, or of
the embeddings of its messages mixed : ``query_weight``, and of the indexed line, ``index.line_text`` ; + ``name_bonus``
when a name / an alias of their card is in the window ;
without embedder, the first lines of the named cards), selected by ``reader.prefetch.select_lines`` (``threshold``,
``margin``, a copy skipped, ``per_card``, ``max_lines``) and rendered as one extract per card for the ``rag``
selector without embedder (``max_length``) ; the special cards are never candidates ; the lines without vector
embedded inline ; the surface (``cards_candidates``, ``cards_prefetch_ms``, ``cards_embedded``) ; ``read`` of a
prefetched card (a reminder when whole, the card when an extract) ; end to end through ``BaseLLM.infer`` (the block
in the prompt, the context digest). The embedder is a hashed bag of words. """

from types import SimpleNamespace
from concurrent.futures import Future

import pytest

from models.nlu.conversations import Conversation
from models.nlu.memory.cards import AGENT, PREFETCH, Operation, get_prompts, reader
from models.nlu.memory.cards.reader import face as reader_face
from models.nlu.memory.cards.store.index import line_text

from ._helpers import T0, FakeEmbedder, call_xml, card_memories

CARDS = [
    {'name' : AGENT, 'kind' : 'agent', 'description' : 'Totoro, la compagne IA', 'content' : '- Aime le vélo.'},
    {'name' : 'user', 'kind' : 'user', 'description' : "anna, l'utilisatrice", 'content' : '- A un vélo bleu.'},
    {'name' : 'nausicaa', 'kind' : 'person', 'description' : 'Nausicaä, la sœur', 'content' : '- Vit à Rennes.', 'aliases' : ['Nausicaä']},
    {'name' : 'velo', 'kind' : 'object', 'description' : 'Le vélo bleu de anna',
     'content' : '- Vélo de course bleu, acheté à Rennes.\n- Pneu arrière crevé en mars.\n- Rangé dans le garage.'},
    {'name' : 'jardin', 'kind' : 'topic', 'description' : 'Le potager de anna', 'content' : '- Tomates et courgettes.'}
]
READABLE = {'nausicaa', 'velo', 'jardin'}
# no threshold, no margin : every line of the readable cards is a candidate
EVERY_LINE  = {'threshold' : None, 'margin' : None}
FR       = reader.get_texts('fr')

def _memories(model, embedder = None, *, executor = None, cards = CARDS, ** kwargs):
    return card_memories(model, seed = {'cards' : cards}, executor = executor, writer = False, embedder = embedder, ** kwargs)

def query_turn(memories, text, now, *, lang = 'fr'):
    """ `play_turn` with the query of the turn set (`turn.query`, what `BaseLLM._add_query` fills) :
        the selectors see the query window (the previous user messages, then the query) """
    session = memories.session
    turn    = SimpleNamespace(session = session, message = None, pred = None, now = now, query = text, kwargs = {'lang' : lang})
    memories.emit('turn_begin', turn)
    turn.selectors  = memories.get_selectors(turn)
    turn.message    = session.add_message(text = text, role = 'user', user = 'anna', time = now)
    turn.pred       = 'ok'
    session.add_message(text = 'ok', role = 'assistant', time = now)
    memories.emit('turn_end', turn)
    return turn

def _cosine(embedder, query, name, line):
    return float(FakeEmbedder.embed(embedder, [query])[0] @ FakeEmbedder.embed(embedder, [line_text(name, line)])[0])

def _items(turn):
    return {item['title'] : item for item in turn.selectors['cards_selector']['items']}


def test_defaults():
    assert PREFETCH == {
        'query_turns' : 1, 'threshold' : 0.45, 'margin' : 0.08, 'max_lines' : 10, 'per_card' : 4, 'name_bonus' : 0.1,
        'max_length' : 400, 'min_query_words' : None, 'query_weight' : None
    }

def test_prefetch_scores_the_lines_by_embedding_plus_the_name_bonus(tool_llm):
    embedder = FakeEmbedder()
    memories = _memories(tool_llm, embedder, prefetch = EVERY_LINE)
    query    = 'mon vélo bleu est crevé'
    turn     = query_turn(memories, query, T0)

    selector = turn.selectors['cards_selector']
    assert {k : v for k, v in selector.items() if k != 'items'} == {'name' : 'rag', 'order' : 'score', 'max_length' : 400}
    items = _items(turn)
    # every line of the readable cards, scored by embedding ; `velo` is named in the query (+ 0.1)
    assert set(items) == READABLE
    lines = memories['cards'].store.get('velo').lines
    best  = max(_cosine(embedder, query, 'velo', line) for line in lines) + 0.1
    assert items['velo']['score'] == pytest.approx(best) and items['velo']['lexical'] and not items['nausicaa']['lexical']
    assert items['velo']['complete'] and items['velo']['version'] == 1
    assert items['velo']['text'] == reader.render_read(memories['cards'].store.get('velo'), FR, lang = 'fr')
    assert set(items['velo']) == {'title', 'version', 'score', 'lexical', 'complete', 'lines', 'text'}

    # the surface : the candidate lines (rounded scores, best first), the duration of the prefetch
    surface = memories.surface()
    assert len(surface['cards_candidates']) == 5 and surface['cards_candidates'][0]['name'] == 'velo'
    assert set(surface['cards_candidates'][0]) == {'name', 'line', 'score', 'lexical'}
    assert surface['cards_candidates'][0]['score'] == round(items['velo']['score'], 4)
    assert isinstance(surface['cards_prefetch_ms'], float) and surface['cards_prefetch_ms'] >= 0.

def test_the_threshold_and_the_caps_make_extracts(tool_llm):
    embedder = FakeEmbedder()
    query    = 'pneu arrière crevé'
    memories = _memories(tool_llm, embedder, prefetch = {'threshold' : 0.3, 'name_bonus' : None})
    scores   = {line : _cosine(embedder, query, 'velo', line) for line in memories['cards'].store.get('velo').lines}
    assert scores['- Pneu arrière crevé en mars.'] > 0.3 > max(scores['- Rangé dans le garage.'], scores['- Vélo de course bleu, acheté à Rennes.'])

    items = _items(query_turn(memories, query, T0))
    velo  = memories['cards'].store.get('velo')
    assert set(items) == {'velo'} and not items['velo']['complete']
    assert items['velo']['text'] == reader.render_read(velo, FR, lines = [velo.lines.index('- Pneu arrière crevé en mars.')], lang = 'fr')
    # nothing above the threshold : no block (the candidates are still observed)
    memories = _memories(tool_llm, embedder, prefetch = {'threshold' : 0.3, 'name_bonus' : None})
    turn = query_turn(memories, 'quel temps fait-il ?', T0)
    assert 'cards_selector' not in turn.selectors and memories.surface()['cards_candidates']

    # `per_card` / `max_lines`
    memories = _memories(tool_llm, embedder, prefetch = {** EVERY_LINE, 'per_card' : 2})
    assert len(_items(query_turn(memories, query, T0))['velo']['text'].split('\n- ')) == 3       # header + 2 lines
    memories = _memories(tool_llm, embedder, prefetch = {** EVERY_LINE, 'max_lines' : 1})
    assert len(_items(query_turn(memories, query, T0))) == 1

def test_the_margin_keeps_the_cards_close_to_the_best_line(tool_llm):
    """ `margin` (relative per card) : the cards far below the best line are not injected, the lines of an
        injected card only need the threshold """
    embedder = FakeEmbedder()
    query    = 'mon vélo bleu est crevé'
    items    = _items(query_turn(_memories(tool_llm, embedder, prefetch = {'threshold' : None}), query, T0))
    assert set(items) == {'velo'} and items['velo']['text'].count('\n- ') == 3      # its 3 lines, `velo` named (+ 0.1)
    items    = _items(query_turn(_memories(tool_llm, embedder, prefetch = {'threshold' : None, 'margin' : 1.}), query, T0))
    assert set(items) == READABLE

def test_a_copy_of_a_line_is_prefetched_once(tool_llm):
    cards = CARDS + [{'name' : 'garage', 'kind' : 'place', 'description' : 'Le garage', 'content' : '- Rangé dans le garage.'}]
    memories = _memories(tool_llm, FakeEmbedder(), cards = cards, prefetch = EVERY_LINE)
    items = _items(query_turn(memories, 'rangé dans le garage', T0))
    texts = '\n'.join(item['text'] for item in items.values())
    assert texts.count('- Rangé dans le garage.') == 1

class _StalledExecutor:
    """ An executor whose jobs never finish : the embedding job of the seed (submitted at the first
        event) is still running when the first turn is prefetched """
    def __init__(self):
        self.submitted = []

    def submit(self, fn, * args, ** kwargs):
        self.submitted.append(fn)
        return Future()

def test_prefetch_embeds_the_lines_without_vector_inline(tool_llm):
    """ The first prefetch after a seed scores the lines by embedding : the eligible lines without
        vector are embedded inline, the job claimed on the side is left alone """
    embedder, executor = FakeEmbedder(), _StalledExecutor()
    memories = _memories(tool_llm, embedder, executor = executor, prefetch = EVERY_LINE)
    query    = 'des tomates et des courgettes'                  # no card named : the embedding only
    turn     = query_turn(memories, query, T0)

    assert executor.submitted                                   # the embedding job of the seed, stalled
    items = _items(turn)
    assert not items['jardin']['lexical']
    assert items['jardin']['score'] == pytest.approx(_cosine(embedder, query, 'jardin', '- Tomates et courgettes.'))
    # the 5 lines of `nausicaa`, `velo`, `jardin` (the pinned ones are in the frozen section)
    assert memories.surface()['cards_embedded'] == 5

    # the vectors are in the index : nothing embedded inline at the next turn
    query_turn(memories, 'et les tomates ?', T0 + 60)
    assert memories.surface()['cards_embedded'] == 0

def test_prefetch_leaves_many_missing_lines_to_the_jobs(tool_llm, monkeypatch):
    """ More than `_SYNC_EMBED` lines without vector : nothing inline (the hot path stays short), the
        lines are prefetched once the job is done """
    monkeypatch.setattr(reader_face, '_SYNC_EMBED', 2)
    memories = _memories(tool_llm, FakeEmbedder(), executor = _StalledExecutor())
    turn = query_turn(memories, 'des tomates et des courgettes', T0)
    assert 'cards_selector' not in turn.selectors
    assert memories.surface()['cards_embedded'] == 0

def test_the_query_vector_is_shared(tool_llm):
    """ The query is embedded once per turn through the list (`embed_query`), keyed by the embedder """
    embedder = FakeEmbedder()
    memories = _memories(tool_llm, embedder)
    query_turn(memories, 'mon vélo', T0)
    queries  = [call for call in embedder.calls if call == ['mon vélo']]
    assert len(queries) == 1
    assert memories._query_vectors and all(key[0] == 'fake-embedder' for key in memories._query_vectors)

def test_special_cards_are_never_candidates(tool_llm):
    query = 'agent user agenda : le vélo bleu volé'
    for embedder in (FakeEmbedder(), None):
        memories = _memories(tool_llm, embedder, prefetch = EVERY_LINE)
        query_turn(memories, query, T0)
        names = {c['name'] for c in memories.surface()['cards_candidates']}
        assert names <= READABLE and 'velo' in names, embedder

def test_the_pinned_lines_out_of_the_frozen_section(tool_llm):
    """ The lines of a pinned card hidden by its cap, or written since the rendering of the section, are
        prefetched (under the displayed name) ; `read` gives the whole card """
    lines = ['- Ligne {}.'.format(i) for i in range(8)]
    user  = {** CARDS[1], 'content' : '\n'.join(lines[: 4] + ['- Fait du vélo le dimanche.'] + lines[4 :])}
    cards = [CARDS[0], user] + CARDS[2 :]
    embedder = FakeEmbedder()
    memories = _memories(tool_llm, embedder, cards = cards, pinned_max_tokens = {'user' : 4})
    turn     = query_turn(memories, 'le vélo du dimanche', T0)
    assert memories.surface()['cards_index']['pinned_truncated']['user'] > 0
    item = _items(turn)['user']
    assert item['text'].startswith('### user (user) — ') and '- Fait du vélo le dimanche.' in item['text']
    assert '- Ligne 0.' not in item['text'] and not item['complete']          # a visible line is never prefetched

    # a line written since the rendering of the frozen section (no cap)
    memories = _memories(tool_llm, embedder, cards = cards)
    query_turn(memories, 'bonjour', T0)
    store = memories['cards'].store
    edit  = Operation(op = 'edit', target = 'user', rank = 0, messages = ['m'], evidence = ['T1'], data = {
        'name' : 'user', 'old' : None, 'new' : '- Joue du piano le soir.', 'description' : None
    })
    store.commit([edit], unit = 'u', t = T0 + 30, base = store.state, prompts = get_prompts('fr'))
    turn  = query_turn(memories, 'le piano du soir', T0 + 60)
    item  = _items(turn)['user']
    assert '- Joue du piano le soir.' in item['text'] and '- Ligne 0.' not in item['text']

    (tool, ) = memories.get_tools(turn)
    turn.context = {'cards' : [{'title' : 'user', 'complete' : False, 'text' : item['text']}]}
    assert '- Joue du piano le soir.' in tool(name = 'user') and '- Ligne 0.' in tool(name = 'user')

def test_prefetch_without_embedder_links_the_names_only(tool_llm):
    memories = _memories(tool_llm, prefetch = {'per_card' : 2})
    turn = query_turn(memories, 'Nausicaä a emprunté mon vélo', T0)
    items = _items(turn)
    assert [(item['title'], item['score'], item['lexical']) for item in turn.selectors['cards_selector']['items']] == [
        ('nausicaa', 0.1, True), ('velo', 0.1, True)
    ]
    # the first `per_card` lines of a named card
    assert '- Rangé dans le garage.' not in items['velo']['text'] and not items['velo']['complete']

    # no card named (in the window : a new conversation) : no candidate, no selector (the duration
    # is still observed)
    memories = _memories(tool_llm)
    turn = query_turn(memories, 'quel temps fait-il ?', T0 + 60)
    assert 'cards_selector' not in turn.selectors
    surface = memories.surface()
    assert surface['cards_candidates'] == [] and surface['cards_prefetch_ms'] is not None

def test_the_query_window(tool_llm):
    """ `query_turns` previous user messages then the query : « elle » is resolved by the window """
    memories = _memories(tool_llm)
    query_turn(memories, 'Je pense à Nausicaä', T0)
    turn = query_turn(memories, 'comment va-t-elle ?', T0 + 60)
    assert [item['title'] for item in turn.selectors['cards_selector']['items']] == ['nausicaa']

    memories = _memories(tool_llm, prefetch = {'query_turns' : 0})
    query_turn(memories, 'Je pense à Nausicaä', T0)
    assert 'cards_selector' not in query_turn(memories, 'comment va-t-elle ?', T0 + 60).selectors

def test_a_mixed_query_window(tool_llm):
    """ `query_weight` : the messages of the window embedded on their own and mixed, the message of the turn weighing
        it — after a change of topic the card of the previous message is no longer the best (it is with the joined
        text), an elliptic follow-up keeps the card of its previous message ; the embeddings shared through the list,
        the window observed (`cards_query`) """
    shift    = ('Mon vélo de course bleu est crevé, le pneu arrière du vélo', 'Tomates et courgettes.')
    follow   = ('Mes tomates et courgettes.', 'Elles poussent bien ?')
    def best(weight, previous, query):
        embedder = FakeEmbedder()
        memories = _memories(tool_llm, embedder, prefetch = {** EVERY_LINE, 'name_bonus' : None, 'query_weight' : weight})
        query_turn(memories, previous, T0)
        query_turn(memories, query, T0 + 60)
        surface  = memories.surface()
        return surface['cards_candidates'][0]['name'], surface, embedder

    assert best(None, * shift)[0] == 'velo'
    name, surface, embedder = best(0.75, * shift)
    assert name == 'jardin' and surface['cards_query'] == {'weight' : 0.75, 'messages' : 2}
    assert embedder.calls.count([shift[1]]) == 1 and [shift[0]] in embedder.calls      # each message embedded once
    assert '\n'.join(shift) not in [text for call in embedder.calls for text in call]

    assert best(0.75, * follow)[0] == 'jardin' and best(1., * follow)[0] != 'jardin'    # the message alone : lost
    assert 'cards_query' not in best(None, * follow)[1]                                 # the joined text : not observed

def test_prefetch_options(tool_llm):
    memories = _memories(tool_llm, prefetch = {'max_lines' : 1, 'threshold' : 0.2, 'max_length' : None})
    selector = query_turn(memories, 'Nausicaä', T0).selectors['cards_selector']
    assert 'max_length' not in selector
    assert memories['cards'].get_config()['prefetch'] == {** PREFETCH, 'max_lines' : 1, 'threshold' : 0.2, 'max_length' : None}

    # an unknown option is refused, a weight of the query window out of ]0, 1] too
    with pytest.raises(ValueError):
        _memories(tool_llm, prefetch = {'max_card' : 2})
    for weight in (0, 1.5):
        with pytest.raises(ValueError): _memories(tool_llm, prefetch = {'query_weight' : weight})
    assert memories['cards'].get_config()['prefetch']['query_weight'] is None

    # no name bonus : no lexical link (nothing without embedder)
    memories = _memories(tool_llm, prefetch = {'name_bonus' : None})
    assert 'cards_selector' not in query_turn(memories, 'Nausicaä', T0).selectors

def test_a_short_message_prefetches_nothing(tool_llm):
    """ `min_query_words` : the words of the message itself (the window excluded) """
    memories = _memories(tool_llm, FakeEmbedder(), prefetch = {** EVERY_LINE, 'min_query_words' : 3})
    query_turn(memories, 'Je pense à Nausicaä et à son vélo', T0)
    turn = query_turn(memories, 'Nausicaä ?!', T0 + 60)
    assert 'cards_selector' not in turn.selectors
    surface = memories.surface()
    assert surface['cards_prefetch_skipped'] is True and surface['cards_candidates'] == []

    turn = query_turn(memories, 'Et Nausicaä, ça va ?', T0 + 120)
    assert 'cards_selector' in turn.selectors and memories.surface()['cards_prefetch_skipped'] is False
    assert memories['cards'].get_config()['prefetch']['min_query_words'] == 3

def test_prefetch_can_be_disabled(tool_llm):
    memories = _memories(tool_llm, FakeEmbedder(), prefetch = False)
    turn = query_turn(memories, 'Nausicaä et le vélo', T0)
    assert 'cards_selector' not in turn.selectors
    surface = memories.surface()
    assert surface['cards_candidates'] == [] and surface['cards_prefetch_ms'] is None
    assert memories['cards'].get_config()['prefetch'] is False

def test_read_of_a_prefetched_card(tool_llm):
    """ A card prefetched whole : a reminder ; an extract : the whole card """
    memories = _memories(tool_llm)
    turn = query_turn(memories, 'Nausicaä', T0)
    (tool, ) = memories.get_tools(turn)

    # the closure reads the turn at the call : the context is known after the selection
    turn.context = {'cards' : [{'title' : 'nausicaa', 'complete' : True, 'text' : '...'}, {'title' : 'velo', 'complete' : False, 'text' : '...'}]}
    assert tool(name = 'Nausicaä') == FR['in_context_prefetched'].format(name = 'Nausicaä')
    assert tool(name = 'velo').startswith('### velo (object)')          # an extract : the whole card
    assert tool(name = 'jardin').startswith('### jardin (topic)')       # not prefetched : read
    assert [read['outcome'] for read in memories.surface()['cards_reads']] == ['in_context', 'found', 'found']


# --- end to end (`BaseLLM.infer`, fake runtime) ------------------------------------

def _memory(** kwargs):
    return {'cards' : {'writer' : False, 'seed' : {'cards' : CARDS}, ** kwargs}, 'memory_workers' : 0}

def test_infer_prefetches_the_named_card(tool_llm):
    tool_llm.model.reply_text = 'Elle va bien.'
    out = tool_llm.infer('Que devient Nausicaä ?', conv = Conversation(id = 'c'), now = T0, save = False, memory = _memory(), lang = 'fr')

    prompt = out['prompt']
    cards  = out['memories']['cards']
    assert reader.render_read(cards.store.get('nausicaa'), FR, lines = [0], lang = 'fr', tz = cards.tz) in prompt
    assert '### velo' not in prompt
    # observable : the injected cards in the context digest, the candidate lines in the surface
    digest = out['session'].messages[-1].metadata['context']['cards']
    assert [item['title'] for item in digest] == ['nausicaa']
    assert out['memories'].surface()['cards_candidates'] == [{'name' : 'nausicaa', 'line' : 0, 'score' : 0.1, 'lexical' : True}]

def test_infer_max_lines(tool_llm):
    tool_llm.model.reply_text = 'Ok.'
    out = tool_llm.infer(
        'Nausicaä a emprunté mon vélo', conv = Conversation(id = 'c'), now = T0, save = False,
        memory = _memory(prefetch = {'max_lines' : 1}), lang = 'fr'
    )
    assert '### nausicaa (person)' in out['prompt'] and '### velo (object)' not in out['prompt']
    assert len(out['memories'].surface()['cards_candidates']) == 4             # nausicaa : 1 line, velo : 3

def test_infer_read_of_a_prefetched_card(tool_llm):
    """ The native `read` of a card already prefetched whole in the last message gets the reminder """
    tool_llm.model.reply_text = [call_xml('read', name = 'nausicaa'), 'Elle vit a Rennes.']
    out = tool_llm.infer('Que devient Nausicaä ?', conv = Conversation(id = 'c'), now = T0, save = False, memory = _memory(), lang = 'fr')
    (call, ) = out['tool_rounds'][0]['calls']
    assert call['output'] == FR['in_context_prefetched'].format(name = 'nausicaa')
    assert out['memories'].surface()['cards_reads'] == [{'name' : 'nausicaa', 'card' : 'nausicaa', 'outcome' : 'in_context'}]

def test_infer_with_embedder(tool_llm):
    embedder = FakeEmbedder()
    tool_llm.model.reply_text = 'Ok.'
    out = tool_llm.infer(
        'mon vélo bleu est crevé', conv = Conversation(id = 'c'), now = T0, save = False,
        memory = _memory(embedder = embedder, prefetch = {'threshold' : 0.2}), lang = 'fr'
    )
    assert '### velo (object) — Le vélo bleu de anna' in out['prompt']
    candidates = out['memories'].surface()['cards_candidates']
    assert candidates[0]['name'] == 'velo' and candidates[0]['score'] > 0.2

def test_a_failed_prefetch_never_fails_the_turn(tool_llm, monkeypatch):
    """ The block is optional : the message is answered and kept without it, the failure observed """
    def fail(* args, ** kwargs): raise IndexError('list index out of range')
    monkeypatch.setattr(reader_face, 'extracts', fail)
    tool_llm.model.reply_text = 'Elle va bien.'
    out = tool_llm.infer('Que devient Nausicaä ?', conv = Conversation(id = 'c'), now = T0, save = False, memory = _memory(), lang = 'fr')

    assert out['predicted'] == 'Elle va bien.'
    assert [message.role for message in out['session'].messages] == ['user', 'assistant']
    assert 'IndexError' in out['memories'].surface()['cards_prefetch_failed']
    assert '### nausicaa (person)' not in out['prompt'] and 'nausicaa' in out['prompt']
