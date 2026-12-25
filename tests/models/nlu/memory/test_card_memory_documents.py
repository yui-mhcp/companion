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

""" The documents of the ``cards`` memory (its face ``CardMemoryDocuments``) : inert without configuration ; an attachment
copied into the tree of the agent, mentioned in its message, read in the background (the documents of the chat before the
units of the conversation, those of the disk after them) into the cards of its document (its root imposed), hidden to the
main pass ; the cards of a document readable only once it is opened (the index lists the documents, never their cards),
`open` finishing the reading itself within its wait, `search` in the passages (a new document included, never opened by
it), a new version hiding the cards of the old one, the prefetch quota, a restart without LLM call, and the mention of an
attachment in the prompt of `infer` """

import os

from types import SimpleNamespace

import pytest

from models.nlu.conversations import Conversation
from models.nlu.memory import build_memories
from models.nlu.memory.cards import Card, CardScope, DOCUMENT_FAMILY, CardStore, documents_options, reader
from models.nlu.memory.cards.documents import DOCUMENTS_PASS, DocumentReading, render, root_description
from models.nlu.memory.cards.scheduler import CONVERSATION_PRIORITY, DOCUMENTS_CHAT_PRIORITY as CHAT_PRIORITY, DOCUMENTS_DISK_PRIORITY as DISK_PRIORITY, THEMER_PRIORITY
from models.nlu.memory.cards.documents.face import READING
from models.nlu.memory.library import DocumentLibrary, file_sha, parse_file

from ._helpers import REVIEW, T0, FakeEmbedder, card_memories, program
from .cards.documents._helpers import DOC_TEMPLATE, half_tokens

ROOT    = 'doc-rapport-annuel'
FR      = render.get_texts('fr')

# four passages (each long enough to stay one)
PARAGRAPHS = [
    'Le chat dort sur le canapé du salon tout l\'après-midi sans bouger une moustache. ' * 4,
    'Le jardin est plein de tomates et de courgettes cette année et la récolte sera bonne. ' * 4,
    'Le vélo rouge est rangé dans le garage et ses freins doivent être réglés avant l\'été. ' * 4,
    'La maison a été repeinte en bleu au printemps par toute la famille réunie pour l\'occasion. ' * 4
]

UNIT_1  = program('write("{}", "un rapport", "- Le chat dort. #sujet", evidence=[P1])'.format(ROOT))
UNIT_2  = program('edit("{}", old=None, new="- Le jardin est plein de tomates. #jardin", evidence=[P1])'.format(ROOT))

def _upload(tmp_path, name = 'Rapport annuel.txt', paragraphs = PARAGRAPHS):
    path = tmp_path / 'uploads' / name
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text('\n\n'.join(paragraphs), encoding = 'utf-8')
    return str(path)

def _options(tmp_path, ** kwargs):
    """ The `documents` option : two units for the upload of the tests """
    upload = _upload(tmp_path)
    tokens = half_tokens(parse_file(upload, sha = file_sha(upload)))
    return {'template' : DOC_TEMPLATE, 'unit_tokens' : tokens, 'max_wait' : 5, ** kwargs}

def _memories(model, tmp_path, documents = None, ** cards):
    """ A `cards` memory of the agent `tmp_path/agent` (its units of conversation closed with the session only) """
    return card_memories(
        model, directory = str(tmp_path / 'agent'), memory_dir = str(tmp_path / 'memory'), store = 'agent',
        writer = {'max_turns' : 50}, documents = documents if documents is not None else _options(tmp_path), ** cards
    )

def _turn(memories, text, now, *, attachments = None, ** kwargs):
    """ One turn, the events in the order of `BaseLLM` : `turn_begin` -> tools, selectors -> the user message (with the
        content of the memories) -> answer -> `turn_end` """
    session = memories.session
    turn    = SimpleNamespace(session = session, message = None, pred = None, now = now, kwargs = {
        'user' : 'anna', 'lang' : 'fr', 'agent' : 'Totoro', ** ({'attachments' : attachments} if attachments else {}), ** kwargs
    })
    memories.emit('turn_begin', turn)
    turn.tools      = memories.get_tools(turn)
    turn.selectors  = memories.get_selectors(turn)
    turn.content    = memories.get_content(turn)
    turn.message    = session.add_message(text = text, role = 'user', user = 'anna', time = now, document = turn.content or None)
    turn.pred       = 'ok'
    session.add_message(text = turn.pred, role = 'assistant', time = now)
    memories.emit('turn_end', turn)
    memories.save()
    return turn

def _index(turn):
    return turn.selectors['memory_index_selector']['items'][0]['text']

##############################
#           Inert            #
##############################

def test_inert_without_documents(tool_llm):
    memories = card_memories(tool_llm, writer = {'max_turns' : 50})
    cards    = memories['cards']
    turn     = SimpleNamespace(session = memories.session, now = T0, kwargs = {'attachments' : ['/nowhere/x.pdf']}, message = None, pred = None)
    memories.emit('turn_begin', turn)
    assert cards.documents is None and cards.library is None and 'documents' not in cards.get_config()
    assert memories.get_content(turn) == [] and [tool.name for tool in memories.get_tools(turn)] == []
    assert DOCUMENTS_PASS not in cards.families and 'cards_documents' not in memories.surface()
    with pytest.raises(ValueError): documents_options({'unknown' : 1})

##############################
#   Arrival and the reading  #
##############################

def test_an_attachment_is_read_in_the_background(tool_llm, tmp_path):
    memories = _memories(tool_llm, tmp_path)
    cards    = memories['cards']
    tool_llm.model.reply_text = [UNIT_1, REVIEW, UNIT_2, REVIEW]
    upload   = _upload(tmp_path)
    turn     = _turn(memories, 'Voici mon rapport', T0, attachments = [upload])

    # copied into the tree of the agent, recorded with its provenance, mentioned in its message
    (entry, ) = cards.library.entries()
    assert entry.path == 'c1/Rapport annuel.txt' and entry.t == T0 and entry.source['user'] == 'anna'
    assert os.path.isfile(os.path.join(str(tmp_path / 'agent'), 'documents', 'c1', 'Rapport annuel.txt'))
    (item, ) = turn.content
    assert item == {'type' : 'document', 'document' : entry.path, 'file' : upload, 'text' : render.notification(entry.name, FR)}
    assert turn.message.text.startswith(item['text'])

    # its two units read in order, in the background (inline), into its own cards : the root imposed
    plan = cards.reading.plan(entry.sha)
    assert plan['root'] == ROOT and plan['n'] == 2 and plan['status'] == 'cards' and plan['agent'] == 'Totoro'
    root = cards.store.get(ROOT)
    assert root.kind == 'document' and root.description == root_description('Rapport annuel', 'un rapport', 'fr')
    assert [line.split(' #')[0] for line in root.lines] == ['- Le chat dort.', '- Le jardin est plein de tomates.']
    records = cards.reading.decision_records()
    assert [(r['k'], r['pass_name'], r['unit']) for r in records] == [
        (1, DOCUMENTS_PASS, 'doc:{}/1~{}'.format(entry.sha, DOCUMENTS_PASS)), (2, DOCUMENTS_PASS, 'doc:{}/2~{}'.format(entry.sha, DOCUMENTS_PASS))
    ]
    assert memories.surface()['cards_write_documents']['unit'] == records[-1]['unit']
    assert 'DOCUMENT' in tool_llm.tokenizer.decode(list(tool_llm.model.calls[0]['inputs'][0]))   # the template of the pass

    # the main pass never sees the family : hidden from its scope, its snapshot, its writes
    scope = CardScope.of(cards.families)
    assert DOCUMENT_FAMILY in [family.name for family in scope.hidden] and not scope.writable(ROOT)
    assert ROOT not in cards.writer.base(cards.store, 'anna', cards.writer.get_prompts('fr', 'Totoro')).cards

    # never opened : neither in the index, nor readable (the index has one entry for the documents)
    assert [tool.name for tool in turn.tools] == ['open', 'read']                           # no embedder : no search
    turn  = _turn(memories, 'Merci', T0 + 60)
    cards._stale = True
    index = _index(_turn(memories, 'Et alors', T0 + 120))
    assert render.index_line(1, 1, FR) in index and ROOT not in index
    assert cards.read_card(turn, ROOT).startswith(reader.get_texts('fr')['unknown'].format(name = ROOT)[: 10])
    listing = cards.read_card(turn, 'Documents')
    assert listing == cards.render_listing() and FR['new_tag'] in listing

    # opened : its root, readable since, no longer new
    text = cards.open_document(turn, 'rapport annuel')
    assert '### {} (document)'.format(ROOT) in text and '- Le chat dort.' in text and '#' not in text.split('\n', 3)[-1]
    assert cards.read_card(turn, ROOT).startswith('### {} (document)'.format(ROOT))
    assert FR['new_tag'] not in cards.read_card(turn, 'documents')
    assert memories.surface()['cards_documents']['opened'][-1]['done'] == 2

def test_open_finishes_the_reading_itself(tool_llm, tmp_path):
    memories = _memories(tool_llm, tmp_path)
    cards    = memories['cards']
    cards.scheduler.inflight = 'busy'           # the background is busy : nothing of the document is read by it
    tool_llm.model.reply_text = [UNIT_1, REVIEW, UNIT_2, REVIEW]
    turn     = _turn(memories, 'Voici mon rapport', T0, attachments = [_upload(tmp_path)])
    (entry, ) = cards.library.entries()
    assert cards.reading.decided_units(entry.sha, cards._key_of(entry.sha)) == 0 and cards.store.get(ROOT) is None

    # a wait of zero : the root as it is (nothing), and how much is read
    turn.kwargs['documents_max_wait'] = 0
    text = cards.open_document(turn, 'Rapport annuel.txt')
    assert FR['no_cards'] in text and FR['partial'].format(done = 0, total = 2, pages = '', path = entry.path) in text

    # then within its wait : the units written and committed on the thread of `open`, its progress told before each
    events = []
    turn.notify = events.append
    turn.kwargs['documents_max_wait'] = None
    text = cards.open_document(turn, 'rapport')
    assert '- Le jardin est plein de tomates.' in text and FR['searchable'].format(path = entry.path) in text
    assert cards.reading.decided_units(entry.sha, cards._key_of(entry.sha)) == 2
    assert [(p['done'], p['total']) for p in memories.surface()['cards_documents']['progress']] == [(0, 2), (1, 2)]
    assert events == [
        {'action' : READING, 'target' : entry.path, 'done' : 0, 'total' : 2},
        {'action' : READING, 'target' : entry.path, 'done' : 1, 'total' : 2}
    ]

    # read : opened again, nothing to tell
    del events[:]
    cards.open_document(turn, 'rapport')
    assert events == []

    # the tool resolves tolerantly, and says what it cannot
    assert cards.open_document(turn, 'inconnu') == render.render_unknown('inconnu', FR)
    assert cards.open_document(turn, 'c1/').startswith(FR['folder_title'].format(folder = 'c1', files = FR['files_one'].format(n = 1)))

def test_the_sources_of_units(tool_llm, tmp_path):
    """ The documents of the chat before the units of the conversation (the rethemer between them), those of the disk
        after them """
    memories = _memories(tool_llm, tmp_path)
    priorities = sorted(priority for priority, _ in memories['cards'].unit_sources())
    assert priorities == [CHAT_PRIORITY, THEMER_PRIORITY, CONVERSATION_PRIORITY, DISK_PRIORITY]
    assert CHAT_PRIORITY < THEMER_PRIORITY < CONVERSATION_PRIORITY < DISK_PRIORITY

def test_a_document_of_the_disk(tool_llm, tmp_path):
    """ A file dropped in the tree : found at the first turn after the load (its time), read, listed without mention """
    folder = tmp_path / 'agent' / 'documents' / 'projets'
    folder.mkdir(parents = True)
    (folder / 'Rapport annuel.txt').write_text('\n\n'.join(PARAGRAPHS), encoding = 'utf-8')
    memories = _memories(tool_llm, tmp_path)
    tool_llm.model.reply_text = [UNIT_1, REVIEW, UNIT_2, REVIEW]
    turn = _turn(memories, 'Bonjour', T0 + 5)

    (entry, ) = memories['cards'].library.entries()
    assert entry.path == 'projets/Rapport annuel.txt' and entry.origin == 'disk' and entry.t == T0 + 5
    assert turn.content == [] and memories['cards'].store.get(ROOT) is not None
    assert memories['cards'].reading.plan(entry.sha)['origin'] == 'disk'

def test_the_tree_walked_again(tool_llm, tmp_path):
    """ The tree walked again by the listing, by an `open` of an unknown name and at the first turn of a session """
    folder   = tmp_path / 'agent' / 'documents' / 'notes'
    memories = _memories(tool_llm, tmp_path, documents = _options(tmp_path, cards = False))
    cards    = memories['cards']
    turn     = _turn(memories, 'Bonjour', T0)
    assert cards.library.entries() == []

    folder.mkdir(parents = True)
    (folder / 'Liste.txt').write_text(PARAGRAPHS[0], encoding = 'utf-8')
    turn = _turn(memories, 'Encore', T0 + 10)
    assert cards.library.entries() == []                                                   # not walked at each turn
    assert 'Liste.txt' in cards.read_card(turn, 'documents') and cards.library.entries()[0].t == T0 + 10

    (folder / 'Courses.txt').write_text(PARAGRAPHS[1], encoding = 'utf-8')
    assert cards.open_document(turn, 'courses').startswith(FR['open_title'][: 9])

    (folder / 'Liste.txt').unlink()
    memories.emit('session_open', memories.session)
    _turn(memories, 'Une nouvelle session', T0 + 20)
    assert [entry.path for entry in cards.library.entries()] == ['notes/Courses.txt']

##############################
#   Search, versions, quota  #
##############################

def test_search_without_cards(tool_llm, tmp_path):
    embedder = FakeEmbedder()
    memories = _memories(tool_llm, tmp_path, documents = _options(tmp_path, cards = False), embedder = embedder)
    cards    = memories['cards']
    turn     = _turn(memories, 'Voici mon rapport', T0, attachments = [_upload(tmp_path)])
    (entry, ) = cards.library.entries()
    assert cards.plan_status(cards.reading.plan(entry.sha)) == 'search' and DOCUMENTS_PASS not in cards.families
    assert [tool.name for tool in turn.tools] == ['open', 'search', 'read']
    assert cards.library.is_indexed(entry.sha, cards.embedding_model)                      # embedded by a job

    text = cards.search_documents(turn, 'le jardin plein de tomates', 'rapport*')
    assert text.startswith(FR['search_title'].format(query = 'le jardin plein de tomates'))
    assert text.split('\n\n')[1] == '[{}] {}'.format(entry.path, PARAGRAPHS[1].strip())
    assert cards.library.catalog.is_new(entry)                                             # never opened by a search
    assert cards.search_documents(turn, 'x', 'inconnu') == FR['search_no_doc'].format(documents = 'inconnu')

    # the name of a card of the document stands for it : its root, a sub-card (even one never written), quoted or in a list
    for name in (ROOT, '"{}"'.format(ROOT), ROOT + '-jardin', [ROOT + '-jardin-legumes', 'inconnu']):
        assert cards.search_documents(turn, 'le jardin plein de tomates', name) == text, name
    assert cards.search_documents(turn, 'x', 'doc-autre') == FR['search_no_doc'].format(documents = 'doc-autre')

    # beyond the limit (here : no cards) `open` gives the way to search
    assert FR['too_long'].format(path = entry.path) in cards.open_document(turn, 'rapport annuel')

def test_read_into_cards_once_the_pass_is_back(tool_llm, tmp_path):
    """ Whether a document is read into cards is decided at use : a plan recorded without the pass (even without its
        units) is read once the pass is configured again """
    agent    = str(tmp_path / 'agent')
    memories = _memories(tool_llm, tmp_path, documents = _options(tmp_path, cards = False))
    _turn(memories, 'Voici mon rapport', T0, attachments = [_upload(tmp_path)])
    (entry, ) = memories['cards'].library.entries()
    memories['cards'].reading.update_plan(entry.sha, n = 0, status = 'search')              # a plan without its units
    memories.save()

    DocumentReading.release(memories['cards'].store)
    DocumentLibrary.release(agent)
    CardStore.release(agent)
    tool_llm.model.reply_text = [UNIT_1, REVIEW, UNIT_2, REVIEW]
    rebuilt = build_memories(memories.conv, memories.session, {'cards' : {
        'store' : 'agent', 'writer' : {'max_turns' : 50}, 'documents' : _options(tmp_path)
    }}, model = tool_llm, directory = str(tmp_path / 'memory'))
    rebuilt.load()
    cards = rebuilt['cards']
    _turn(rebuilt, 'Bonjour', T0 + 60)
    plan  = cards.reading.plan(entry.sha)
    assert cards.plan_status(plan) == 'cards' and plan['n'] == 2 and cards.store.get(ROOT) is not None
    assert cards.reading.decided_units(entry.sha, cards._key_of(entry.sha)) == 2

def test_a_new_version_hides_the_old_cards(tool_llm, tmp_path):
    memories = _memories(tool_llm, tmp_path)
    cards    = memories['cards']
    new_root = 'doc-rapportannuel'          # the root of the old version holds the name : the words joined
    tool_llm.model.reply_text = [
        UNIT_1, REVIEW, UNIT_2, REVIEW, program('write("{}", "v2", "- Version deux. #sujet", evidence=[P1])'.format(new_root)), REVIEW
    ]
    turn     = _turn(memories, 'Voici mon rapport', T0, attachments = [_upload(tmp_path)])
    cards.open_document(turn, 'rapport annuel')
    assert ROOT in cards.readable_state(cards.store.state).cards

    # the same name, another content : a new version, `new` again, read into a new root ; the old cards hidden
    _turn(memories, 'La version corrigée', T0 + 60, attachments = [_upload(tmp_path, paragraphs = PARAGRAPHS[: 1])])
    (entry, ) = cards.library.entries()
    assert entry.version == 2 and cards.library.catalog.is_new(entry)
    assert cards.reading.plan(entry.sha)['root'] == new_root and cards.store.get(new_root) is not None
    readable = cards.readable_state(cards.store.state).cards
    assert ROOT not in readable and new_root not in readable                               # the new one not opened yet

def test_the_prefetch_quota(tool_llm, tmp_path):
    """ The lines of the documents enter the prefetch within their quota """
    embedder = FakeEmbedder()
    memories = _memories(tool_llm, tmp_path, embedder = embedder, prefetch = {'threshold' : 0.1, 'margin' : None, 'per_card' : 10, 'min_query_words' : None})
    cards    = memories['cards']
    lines    = '\n'.join('- Le chat noir dort ici numero {}. #chat'.format(i) for i in range(4))     # the tokenizer is ascii
    tool_llm.model.reply_text = [program('write("{}", "un rapport", """{}""", evidence=[P1])'.format(ROOT, lines)), REVIEW, program('# rien'), REVIEW]
    turn = _turn(memories, 'Voici mon rapport', T0, attachments = [_upload(tmp_path)])
    cards.open_document(turn, 'rapport annuel')

    turn = _turn(memories, 'Le chat noir dort ici', T0 + 60)
    items = turn.selectors['cards_selector']['items']
    assert [item['title'] for item in items] == [ROOT]
    shown = [line for line in items[0]['text'].split('\n') if line.startswith('- ')]
    assert len(shown) == 2 and all(line.startswith('- Le chat noir dort ici numero') for line in shown)

##############################
#          Restart           #
##############################

def test_a_restart(tool_llm, tmp_path):
    memories = _memories(tool_llm, tmp_path)
    tool_llm.model.reply_text = [UNIT_1, REVIEW, UNIT_2, REVIEW]
    turn     = _turn(memories, 'Voici mon rapport', T0, attachments = [_upload(tmp_path)])
    memories['cards'].open_document(turn, 'rapport annuel')
    memories.save()
    calls    = len(tool_llm.model.calls)

    agent = str(tmp_path / 'agent')
    DocumentReading.release(memories['cards'].store)
    DocumentLibrary.release(agent)
    CardStore.release(agent)
    rebuilt = build_memories(memories.conv, memories.session, {'cards' : {
        'store' : 'agent', 'writer' : {'max_turns' : 50}, 'documents' : _options(tmp_path)
    }}, model = tool_llm, directory = str(tmp_path / 'memory'))
    rebuilt.load()
    cards = rebuilt['cards']
    turn  = _turn(rebuilt, 'Bonjour', T0 + 60)
    assert len(tool_llm.model.calls) == calls                                              # nothing written again
    (entry, ) = cards.library.entries()
    assert not cards.library.catalog.is_new(entry) and cards.read_card(turn, ROOT).startswith('### {}'.format(ROOT))

##############################
#   End to end (`infer`)     #
##############################

def test_the_mention_through_infer(tool_llm, tmp_path):
    agent  = str(tmp_path / 'agent')
    memory = {'cards' : {'writer' : False, 'documents' : {'cards' : False}}, 'memory_workers' : 0}
    tool_llm.model.reply_text = 'Merci !'
    out = tool_llm.infer(
        'Voici mon rapport', conv = Conversation(id = 'c', directory = agent), now = T0, save = False, memory = memory,
        lang = 'fr', agent = 'Totoro', attachments = [_upload(tmp_path)]
    )
    mention = render.notification('Rapport annuel.txt', FR)
    assert mention in out['prompt'] and out['prompt'].index(mention) < out['prompt'].index('Voici mon rapport')
    assert '"name": "open"' in out['prompt']
    message = out['memories'].session.messages[0]
    assert message.content[0] == {'type' : 'document', 'document' : 'c/Rapport annuel.txt', 'file' : _upload(tmp_path), 'text' : mention}
    # the attachment rendered by the memory is not listed again (nor its path shown to the model)
    assert message.attachments == [] and _upload(tmp_path) not in out['prompt']

def test_the_cap_of_the_root_of_a_document(tool_llm, tmp_path):
    """ The root of a document has the cap of every card by default (a short document stays one card), else its own """
    memories = _memories(tool_llm, tmp_path)
    cards    = memories['cards']
    tool_llm.model.reply_text = [UNIT_1, REVIEW, UNIT_2, REVIEW]
    _turn(memories, 'Voici mon rapport', T0, attachments = [_upload(tmp_path)])
    root = cards.store.get(ROOT)
    assert documents_options(True)['root_cap'] is None and cards.card_cap(root) == cards.card_max_tokens

    capped = _memories(tool_llm, tmp_path / 'capped', documents = _options(tmp_path, root_cap = 300))['cards']
    assert capped.card_cap(root) == 300 and capped.card_cap(Card(ROOT + '-jardin', parent = ROOT)) == capped.card_max_tokens

def test_the_sub_cards_of_a_document_at_any_depth_belong_to_its_pass(tool_llm, tmp_path):
    """ The children made by the grouping or the rethemer in a card of a document (a grandchild of the root included)
        are written by the documents pass only : hidden to the main pass """
    families = _memories(tool_llm, tmp_path)['cards'].families
    deep     = ROOT + '-jardin-legumes'
    CardScope.of(families, DOCUMENTS_PASS).check(deep)
    assert CardScope.of(families).error(deep).code == 'owned'

def test_the_cards_of_a_document_are_not_rethemed_while_it_is_read(tool_llm, tmp_path):
    """ Between two units of a document (a unit still to write), its cards are not rethemed, whatever its origin : they
        are once it is read """
    folder = tmp_path / 'agent' / 'documents' / 'projets'
    folder.mkdir(parents = True)
    (folder / 'Rapport annuel.txt').write_text('\n\n'.join(PARAGRAPHS), encoding = 'utf-8')
    memories = _memories(tool_llm, tmp_path)
    cards    = memories['cards']
    tool_llm.model.reply_text = [UNIT_1, REVIEW, UNIT_2, REVIEW]

    # one unit only at the first turn
    original, written = cards._next_document_job, []
    def one_unit(origin):
        if written: return None
        job = original(origin)
        if job is not None: written.append(job[0])
        return job
    cards._next_document_job = one_unit
    _turn(memories, 'Bonjour', T0 + 5)
    assert len(written) == 1 and cards.store.get(ROOT) is not None and cards.theme_blocked(ROOT)

    cards._next_document_job = original
    _turn(memories, 'Suite', T0 + 10)
    assert not cards.theme_blocked(ROOT)
