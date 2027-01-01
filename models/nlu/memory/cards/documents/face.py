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

"""
    `CardMemoryDocuments` : the **documents face** of the `cards` memory — the documents of the owner of the store (its
    library, `memory/library/`), read into reading cards in the background, opened and searched by the agent. Inert
    without `documents` (everything is then byte-identical to a memory without it).

    **Arrivals** : a document attached to a message is copied into the tree of the library and mentioned in its message
    (`get_content` : an item `document`). The tree is walked at the first turn after a `load` or of a session, by
    `read('documents')` and by an `open` of an unknown name. Each content is analysed in a job, then planned
    (`planning.py`).

    **The reading** : the documents pass (`DocumentWriter`) owns the family `doc` of several roots, hidden to the other
    passes. The units of a document are written in its order, one at a time whatever the conversation (the slots of
    `DocumentReading`), as sources of the scheduler : the documents received in the chat, then those found on disk. Its
    decisions are journaled by `DocumentReading`.

    **The agent** :
        - `read('documents')` : the listing (the index of the memory has one entry `documents`, never the cards `doc-*`) ;
        - `open(document)` : finishes the reading on the thread of the turn (`write_now`) within `max_wait`, its
          progress told to the consumer of the request (`Turn.notify` : `{action : 'reading', target, done, total}`),
          then the root card and the sub-cards it does not name ;
        - `search(query, documents)` : the passages of every document, or of those named ;
        - the cards of a document are readable once it is opened (`readable_state`), its lines entering the prefetch
          within a quota (`prefetch_quota`).

    Observability (`surface`) : `cards_documents` (the arrivals, openings, searches and listings of the turn, the plans)
    and `cards_write_documents` (the last decision of the pass).
"""

import os
import time
import logging

from functools import partial

from ...library import DISK, UPLOAD, DocumentLibrary
from ...library.files import is_document
from ...utils import embed_texts, turn_user
from ..base import CardMemoryBase, owner_directories
from ..card import DOCUMENTS
from ..decisions import decision_record, needs_commit
from ..family import CardFamily
from ..observation import write_surface
from ..reader.render import FOUND
from ..options import resolve_options
from ..scheduler import DOCUMENTS_CHAT_PRIORITY, DOCUMENTS_DISK_PRIORITY
from ..scope import CardScope
from ..store.store import CardStore
from ..themes import normalize
from ..writer.writer import WriteResult
from . import render
from .lookup import close_paths, match_documents
from .planning import DOCUMENT_FAMILY, is_document_card, is_incomplete, new_plan, plan_status
from .reading import CARDS, EMPTY, DocumentReading
from .tools import OpenTool, SearchTool
from .units import UNIT_PREFIX, document_units, unit_bounds, unit_id
from .writer import DOCUMENTS_PASS, DOCUMENT_KIND, DocumentWriter, owner_title, write_unit

logger = logging.getLogger(__name__)

# the defaults of the `documents` option :
#   - max_tokens    : beyond (estimated tokens of its passages), a document is not read into cards (search only)
#   - unit_tokens   : the passages of a unit
#   - root_cap      : the cap of the root of a document, `None` : `card_max_tokens`
#   - name_length   : the longest name of a card of a document
#   - max_wait      : the seconds `open` / `search` wait for the reading / the embedding of a document (the turn kwarg
#                     `documents_max_wait` overrides it)
#   - prefetch      : `{max_lines}`, the quota of the lines of the documents in the prefetch
#   - search        : `{max_results, max_per_doc}`, the passages returned by `search`
#   - listing_tokens    : the budget of the listing (its largest folders collapsed beyond)
#   - template      : the texts of the pass (`None` : the default ones)
#   - writer        : the kwargs of the `DocumentWriter` (default : those of the writer)
#   - cards         : `False` : the library and the search only
DOCUMENTS_OPTIONS   = {
    'max_tokens' : 30000, 'unit_tokens' : 2048, 'root_cap' : None, 'name_length' : 64, 'max_wait' : 120,
    'prefetch' : {'max_lines' : 2}, 'search' : {'max_results' : 8, 'max_per_doc' : 3}, 'listing_tokens' : 800,
    'template' : None, 'writer' : {}, 'cards' : True
}

# the action of the event of the reading of a document by `open` (`Turn.notify`)
READING     = 'reading'

class CardMemoryDocuments(CardMemoryBase):
    """
        Arguments :
            - documents : the documents of the agent (`dict` overriding `DOCUMENTS_OPTIONS`, `True` : the defaults),
              `None` / `False` : none (the face is inert)
            - kwargs    : see `CardMemoryBase`
    """
    def __init__(self, conv, session, *, documents = None, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.documents  = documents_options(documents)
        self.library    = DocumentLibrary.open(self.store_dir) if self.documents else None
        self.reading    = DocumentReading.open(self.store.own) if self.documents else None

        self._document_writer   = None
        self._scan_due  = True          # the tree is walked at the next turn
        self._arrivals  = []            # `(entry, file)` : the entries attached to the message of the turn, their file
        self._indexed   = set()         # the contents whose passages are embedded (with the embedder of the memory)
        self._units     = {}            # `{sha : [DocumentUnit]}`
        self._last_document = None      # the last decision of the pass
        self._doc_observed  = _new_observed()

    @property
    def document_writer(self):
        """ The `DocumentWriter` of the pass (`None` : no writer, or no cards) """
        if self._document_writer is None and DOCUMENTS_PASS in self.families and self.writer_kwargs is not None:
            scope  = CardScope.of(self.families, DOCUMENTS_PASS)
            # the texts of the main pass (`writer.template`) are never those of the documents
            kwargs = {** {k : v for k, v in self.writer_kwargs.items() if k != 'template'}, ** self.documents['writer']}
            self._document_writer = DocumentWriter(
                family = scope.family, hidden = scope.hidden, template = self.documents['template'],
                name_length = self.documents['name_length'], ** kwargs
            )
        return self._document_writer

    @property
    def _doc_texts(self):
        return render.get_texts(self.text_lang)

    ##############################
    #      Extension points      #
    ##############################

    def pass_families(self):
        """ The family `doc` of several roots, owned by the documents pass """
        families = super().pass_families()
        if self.documents and self.documents['cards']:
            families[DOCUMENTS_PASS] = CardFamily(
                name = DOCUMENT_FAMILY, kind = DOCUMENT_KIND, cap = self.documents['root_cap'], name_bonus = 0, roots = True
            )
        return families

    def job_failed(self, key):
        """ A unit of a document failed : skipped until the next load, the next units of its document waiting """
        super().job_failed(key)
        if self.documents and str(key).startswith(UNIT_PREFIX): self.reading.fail(key)

    def unit_sources(self):
        """ The documents received in a conversation first, those found on disk last """
        sources = super().unit_sources()
        if self.documents and self.document_writer is not None:
            sources = sources + [
                (DOCUMENTS_CHAT_PRIORITY, partial(self._next_document_job, UPLOAD)),
                (DOCUMENTS_DISK_PRIORITY, partial(self._next_document_job, DISK))
            ]
        return sources

    def readable_state(self, state):
        """ The cards of the documents never opened, removed or replaced hidden """
        state = super().readable_state(state)
        if not self.documents: return state
        return _without(state, [
            name for name, card in state.cards.items() if is_document_card(name) and not self.is_readable_document(card, state)
        ])

    def index_state(self, state):
        """ The cards of the documents never listed by the index (its entry `documents` stands for them) """
        state = super().index_state(state)
        if not self.documents: return state
        return _without(state, [name for name in state.cards if is_document_card(name)])

    def index_extras(self, turn):
        extras = super().index_extras(turn)
        if not self.documents: return extras
        entries = self.library.entries()
        line    = render.index_line(len(entries), sum(1 for entry in entries if self.library.catalog.is_new(entry)), self._doc_texts)
        return extras + ([(DOCUMENTS, line)] if line else [])

    def read_special(self, turn, name):
        """ `read('documents')` : the listing """
        special = super().read_special(turn, name)
        if special is not None or not self.documents or normalize(str(name)) != DOCUMENTS: return special
        self._doc_observed['listed'] = True
        self._scan_now(turn)
        return FOUND, self.render_listing()

    def theme_blocked(self, name):
        """ A card of a document is not rethemed while its document is being read into cards (a unit in flight, or a
            unit still to write) """
        blocked = super().theme_blocked(name)
        if blocked or not self.documents or not is_document_card(name): return blocked
        sha = self.reading.sha_of_root(self.store.state.root_of(name))
        if sha is None: return False
        if self.reading.slot(sha) is not None: return True
        if self.plan_status(self.reading.plan(sha)) != CARDS: return False
        return bool(self.reading.next_k(sha, self._key_of(sha)))

    def reorganize_blocked(self, name):
        """ The cards of the documents are never reorganized : their passages follow the plan of their document """
        return is_document_card(name) or super().reorganize_blocked(name)

    def prefetch_quota(self, name):
        quota = super().prefetch_quota(name)
        if quota is not None or not self.documents or not is_document_card(name): return quota
        return (DOCUMENTS, self.documents['prefetch']['max_lines'])

    def is_readable_document(self, card, state = None):
        """ Whether the card `card` of a document (of `state`, default : the store's) is readable : its document
            opened and current """
        state = state if state is not None else self.store.state
        sha = self.reading.sha_of_root(state.root_of(card.name))
        return sha is not None and self.library.is_opened(sha) and self.library.is_current(sha)

    ##############################
    #           Events           #
    ##############################

    def on_session_open(self, session):
        """ The tree walked at the first turn of the session """
        super().on_session_open(session)
        if self.documents: self._scan_due = True

    def on_turn_begin(self, turn):
        """ The tree walked when due, the attachments of the message received, the jobs of the documents asked """
        super().on_turn_begin(turn)
        if not self.documents: return
        self._doc_observed = _new_observed()
        self._arrivals = []
        now = getattr(turn, 'now', None)
        if self._scan_due and now is not None: self.scan_documents(now)
        self._receive_attachments(turn)
        self._prepare()
        self.scheduler.pump()

    def get_content(self, turn):
        """ The mention of each document attached to the message of the turn (an item `document`) """
        items = super().get_content(turn)
        if not self.documents or not self._arrivals: return items
        texts = self._doc_texts
        return items + [{
            'type' : 'document', 'document' : entry.path, 'file' : file,
            'text' : render.notification(entry.name, texts, pages = self._pages(entry.sha))
        } for entry, file in self._arrivals]

    def get_tools(self, turn):
        """ `open` (and `search` with an embedder) while the agent has documents — `open` only when the documents are
            the only things it opens (`open_kinds`), else it is the `open` of every face (see `open_special`) """
        tools = super().get_tools(turn)
        if not self.documents or not len(self.library.catalog): return tools
        if tuple(self.open_kinds()) == (DOCUMENTS, ): tools = tools + [OpenTool(self, turn)]
        if self._embedder is not None: tools.append(SearchTool(self, turn))
        return tools

    def open_kinds(self):
        kinds = tuple(super().open_kinds())
        return kinds + ((DOCUMENTS, ) if self.documents and DOCUMENTS not in kinds else ())

    def opens(self, turn):
        return super().opens(turn) or bool(self.documents and len(self.library.catalog))

    def open_special(self, turn, name):
        """ Any name the other faces do not open : a document, a folder, or why it cannot be opened """
        text = super().open_special(turn, name)
        if text is not None or not self.documents: return text
        return self.open_document(turn, name)

    ##############################
    #          Arrivals          #
    ##############################

    def scan_documents(self, now):
        """ Walks the tree at the time `now` (the files added, changed or removed), then asks their jobs : `(added,
            removed)` """
        if not self.documents: return [], []
        self._scan_due = False
        added, removed = self.library.scan(t = now)
        if added or removed:
            self._doc_observed['scanned'] = {'added' : list(added), 'removed' : list(removed)}
            self._prepare()
            self.scheduler.pump()
        return added, removed

    def _scan_now(self, turn):
        """ Walks the tree at the time of `turn` (a tool of the agent : the listing, an unknown name) """
        now = getattr(turn, 'now', None)
        if now is not None: self.scan_documents(now)

    def _receive_attachments(self, turn):
        """ The documents attached to the message of `turn` : copied, recorded, analysed and planned """
        attachments = (getattr(turn, 'kwargs', None) or {}).get('attachments', None) or []
        if isinstance(attachments, str): attachments = [attachments]
        session = getattr(turn, 'session', None)
        for path in attachments:
            if not isinstance(path, str) or not is_document(path): continue
            entry = self.library.add_attachment(
                path, name = os.path.basename(path), conv = self.conv.id, session = getattr(session, 'id', None),
                user = turn_user(turn), t = turn.now
            )
            if entry is None: continue
            document = self.library.document(entry.sha)
            if document is not None: self._plan(entry.sha, document)
            self._arrivals.append((entry, path))
            self._doc_observed['arrived'].append(entry.path)

    def _prepare(self):
        """ The jobs of the documents : the analysis of the contents not planned yet, the embedding of the passages not
            indexed yet """
        for entry in self.library.entries():
            plan = self.reading.plan(entry.sha)
            if plan is not None:
                if is_incomplete(plan): self._complete_plan(plan)
                continue
            document = self.library.document(entry.sha, parse = False)
            if document is not None:
                self._plan(entry.sha, document)
            elif self.reading.claim_parsing(entry.sha):
                self.submit(partial(self.library.document, entry.sha), partial(self._parsed, entry.sha))

        if self._embedder is None: return
        for plan in self.reading.all_plans():
            sha = plan['id']
            if sha in self._indexed or plan.get('status', None) == EMPTY or not self.library.is_current(sha): continue
            claimed = self.library.claim_passages(sha, self.embedding_model)
            if claimed is None:
                if self.library.is_indexed(sha, self.embedding_model): self._indexed.add(sha)
                continue
            document, passages = claimed
            self.submit(
                partial(embed_texts, self.embedder, [passage.text for passage in passages]),
                partial(self._add_passage_vectors, document, passages)
            )

    def _parsed(self, sha, document):
        """ The analysis of `sha` : planned, then the jobs it unblocks """
        self.reading.release_parsing(sha)
        if document is None: return
        self._plan(sha, document)
        self._prepare()
        self.scheduler.pump()

    def _add_passage_vectors(self, document, passages, vectors):
        self.library.add_vectors(document, passages, vectors, self.embedding_model)
        if vectors is not None: self._indexed.add(document.sha)
        else: logger.warning('[cards] The passages of {} are not indexed : retried later'.format(document.title))

    def _plan(self, sha, document):
        """ The plan of the reading of `sha` (recorded once, see `DocumentReading`) """
        plan = self.reading.plan(sha)
        if plan is not None: return plan
        entries = sorted(
            (entry for entry in self.library.entries() if entry.sha == sha), key = lambda entry: (entry.t or 0., entry.path)
        )
        taken   = self.reading.roots() | {name for name in self.store.state.cards if is_document_card(name)}
        return self.reading.add_plan(new_plan(
            sha, document, entries[0] if entries else None, taken = taken, unit_tokens = self.documents['unit_tokens'],
            lang = self.lang, tz = self.tz, agent = self.agent
        ))

    def _complete_plan(self, plan):
        """ The units of a plan recorded without them """
        document = self.library.document(plan['id'], parse = False)
        if document is None or document.is_empty: return
        unit_tokens = plan.get('unit_tokens', None) or self.documents['unit_tokens']
        self.reading.update_plan(
            plan['id'], n = len(unit_bounds(document, unit_tokens)), unit_tokens = unit_tokens, status = CARDS
        )

    def plan_status(self, plan):
        """ Whether the document of `plan` is read into cards now (see `planning.plan_status`) """
        return plan_status(plan, readable = self.document_writer is not None, max_tokens = self.documents['max_tokens'])

    ##############################
    #         The reading        #
    ##############################

    def _document_unit(self, plan, k):
        """ The `k`-th `DocumentUnit` of the document of `plan` (`None` : its analysis is gone) """
        sha = plan['id']
        if sha not in self._units:
            document = self.library.document(sha)
            if document is None: return None
            self._units[sha] = document_units(
                document, root = plan['root'], unit_tokens = plan.get('unit_tokens', None) or self.documents['unit_tokens'],
                t = plan.get('t', None), lang = plan.get('lang', None) or self.lang, tz = plan.get('tz', None) or self.tz,
                agent = plan.get('agent', None) or self.agent
            )
        units = self._units[sha]
        return units[k - 1] if 1 <= k <= len(units) else None

    def _key_of(self, sha):
        """ `k -> the key of the pass on the unit k of sha` """
        writer = self.document_writer
        return lambda k: writer.key(unit_id(sha, k))

    def _embedder_or_none(self):
        return self.embedder if self._embedder is not None else None

    def _next_document_job(self, origin):
        """ `(key, job, callback)` of the next unit of the documents of `origin` (`None` : none) : the first document,
            by arrival, whose next unit is free """
        writer = self.document_writer
        for plan in self.reading.all_plans():
            if self.plan_status(plan) != CARDS or (plan.get('origin', None) or UPLOAD) != origin: continue
            sha = plan['id']
            if not self.library.is_current(sha): continue
            k = self.reading.next_k(sha, self._key_of(sha))
            if not k: continue
            unit = self._document_unit(plan, k)
            if unit is None: continue
            slot = self.reading.start(sha, k, writer.key(unit.id), owner = self)
            if slot is None: continue
            logger.info('[cards] Reading {} : part {}/{}'.format(plan.get('path', None) or plan['title'], k, unit.n))
            job = partial(write_unit, writer, unit, self.store, self.model, slot, embedder = self._embedder_or_none())
            return slot.key, job, partial(self._receive_unit, unit, slot)
        return None

    def _receive_unit(self, unit, slot, result):
        """ The job of a unit is done : its result committed by the first one who takes it (this callback or `open`) """
        if self.reading.take(slot): self._apply_unit(unit, slot.result)

    def _apply_unit(self, unit, result):
        """ Commits the `WriteResult` of `unit`, then journals its decision (`None` : the unit failed) """
        if result is None:
            logger.error('[cards] The documents pass of the unit {} failed : skipped until the next load'.format(unit.id))
            return
        rejected, grouped = self._commit_unit(unit, result)
        record = decision_record(result, rejected, grouped, t = unit.t, sha = unit.sha, k = unit.k, n = unit.n)
        if self.reading.journal(record): self._last_document = record
        self.embed_missing()

    def _commit_unit(self, unit, result):
        """ The commit of a unit in the scope of its document, then the grouping of its root (the short title of the
            document as the owner of a new sub-card) """
        writer  = self.document_writer
        prompts = result.prompts if result.prompts is not None else writer.prompts_for(result.lang, result.agent)
        base    = result.base if result.base is not None else writer.unit_base(unit, self.store, result.user_name, prompts)
        owner   = owner_title(unit.title, prompts.lang)
        return self.store.commit(
            result.operations, unit = result.unit, t = unit.t, base = base, shown = result.shown, prompts = prompts,
            scope = writer.unit_scope(unit.root, unit.title, prompts.lang),
            grouping = self.grouping(result.user_name, owner = lambda root: owner if root == unit.root else None)
        )

    def write_now(self, plan, max_wait = None, progress = None):
        """ Finishes the reading of the document of `plan` on the calling thread (`open`) within `max_wait` seconds : the
            unit in flight awaited and taken, the next ones written and committed here, `progress(done, total)` called
            before each of them. Returns `(done, total)` """
        writer, sha = self.document_writer, plan['id']
        key_of  = self._key_of(sha)
        total   = plan.get('n', 0)
        if self.plan_status(plan) != CARDS: return (self.reading.decided_units(sha, key_of) if writer is not None else 0), total

        deadline = time.monotonic() + max_wait if max_wait is not None else None
        while True:
            k = self.reading.next_k(sha, key_of)
            remaining = deadline - time.monotonic() if deadline is not None else None
            if not k or (remaining is not None and remaining <= 0): break

            if progress is not None: progress(self.reading.decided_units(sha, key_of), total)
            slot = self.reading.slot(sha)
            if slot is not None:
                if not slot.wait(remaining): break
                if self.reading.take(slot): self._apply_unit(self._document_unit(plan, slot.k), slot.result)
                continue

            unit = self._document_unit(plan, k)
            if unit is None: break
            slot = self.reading.start(sha, k, writer.key(unit.id), owner = None)
            if slot is None: continue
            logger.info('[cards] Reading {} : part {}/{} (open)'.format(plan.get('path', None) or plan['title'], k, unit.n))
            write_unit(writer, unit, self.store, self.model, slot, raises = False, embedder = self._embedder_or_none())
            if self.reading.take(slot): self._apply_unit(unit, slot.result)
            if slot.result is None: break
        return self.reading.decided_units(sha, key_of), total

    ##############################
    #       Agent's tools        #
    ##############################

    def max_wait(self, turn):
        """ The seconds `open` / `search` may wait : the `documents_max_wait` of the turn, else `max_wait` """
        value = (getattr(turn, 'kwargs', None) or {}).get('documents_max_wait', None)
        return value if value is not None else self.documents['max_wait']

    def render_listing(self, folder = None):
        """ The listing of the documents (`read('documents')`), or of a folder """
        return render.render_listing(
            self.library.entries(), self._doc_texts, folder = folder, pages = self._pages,
            is_new = self.library.catalog.is_new, max_tokens = self.documents['listing_tokens'],
            count = self.token_counter().count_text, lang = self.text_lang, tz = self.tz
        )

    def open_document(self, turn, name):
        """ The `open(document)` tool (see the module docstring) """
        texts = self._doc_texts
        start = time.perf_counter()
        name  = str(name).strip()
        entries, folder = self.library.resolve(name)
        if not entries and folder is None:
            self._scan_now(turn)
            entries, folder = self.library.resolve(name)
        if folder is not None:
            self._doc_observed['opened'].append({'name' : name, 'folder' : folder})
            return self.render_listing(folder)
        if not entries:
            self._doc_observed['opened'].append({'name' : name, 'outcome' : 'unknown'})
            return render.render_unknown(name, texts, close = close_paths(self.library, name))
        if len({entry.sha for entry in entries}) > 1:
            self._doc_observed['opened'].append({'name' : name, 'outcome' : 'ambiguous'})
            return render.render_candidates(name, entries, texts)

        entry    = entries[0]
        document = self.library.document(entry.sha)
        plan     = self._plan(entry.sha, document) if document is not None else None
        if plan is not None and is_incomplete(plan):
            self._complete_plan(plan)
            plan = self.reading.plan(entry.sha)
        status   = self.plan_status(plan)
        done, total = 0, 0
        if plan is not None:
            done, total = self.write_now(plan, self.max_wait(turn), progress = partial(self._reading_progress, turn, entry.path))
        self.library.mark_opened(entry, t = turn.now, conv = self.conv.id, session = getattr(turn.session, 'id', None))

        root     = self.store.get(plan['root']) if plan is not None else None
        subcards = self.store.state.children(plan['root']) if plan is not None else []
        self._doc_observed['opened'].append({
            'name' : name, 'path' : entry.path, 'sha' : entry.sha, 'status' : status,
            'done' : done, 'total' : total, 'wait_ms' : round(1000. * (time.perf_counter() - start), 1)
        })
        return render.render_open(
            entry, texts, root = root, subcards = subcards, document = document, done = done, total = total,
            status = status, lang = self.text_lang, tz = self.tz
        )

    def _reading_progress(self, turn, path, done, total):
        """ The progress of the reading of `path` by `open` : observed, and told to the consumer of the request """
        self._doc_observed['progress'].append({'path' : path, 'done' : done, 'total' : total})
        notify = getattr(turn, 'notify', None)
        if notify is not None: notify({'action' : READING, 'target' : path, 'done' : done, 'total' : total})

    def search_documents(self, turn, query, documents = None):
        """ The `search(query, documents)` tool : the passages not embedded yet embedded on the spot within `max_wait` """
        texts   = self._doc_texts
        start   = time.perf_counter()
        entries = self.library.entries() if documents is None else match_documents(self.library, self.reading, documents)
        if not entries: return texts['search_no_doc'].format(documents = documents)

        names = {}
        for entry in entries: names.setdefault(entry.sha, entry.path)
        deadline  = time.monotonic() + self.max_wait(turn)
        unindexed = []
        for sha, path in names.items():
            if sha in self._indexed: continue
            if time.monotonic() > deadline:
                unindexed.append(path)
                continue
            try:
                indexed = self.library.index(sha, self.embedder, self.embedding_model)
            except Exception:
                logger.warning('[cards] The passages of {} could not be indexed'.format(path), exc_info = True)
                indexed = False
            if indexed: self._indexed.add(sha)
            else: unindexed.append(path)

        config  = self.documents['search']
        shas    = [sha for sha, path in names.items() if path not in unindexed]
        results = self.library.search(
            query, shas, embedder = self.embedder, model = self.embedding_model, max_results = config['max_results'],
            max_per_doc = config['max_per_doc']
        ) if shas else []
        self._doc_observed['searches'].append({
            'query' : query, 'documents' : documents, 'results' : [[names[sha], passage.index, round(score, 4)] for sha, passage, score in results],
            'unindexed' : unindexed, 'ms' : round(1000. * (time.perf_counter() - start), 1)
        })
        return render.render_search(query, results, texts, names = names, unindexed = unindexed)

    def _pages(self, sha):
        document = self.library.document(sha, parse = False)
        return document.pages if document is not None else None

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        """ The failed units written again, the decisions missing from the store committed again (no LLM call, once per
            store), the tree walked at the next turn """
        super().load()
        if not self.documents: return
        self.reading.clear_failed()
        self._scan_due = True
        if self.reading.resumed or self.document_writer is None: return
        self.reading.resumed = True
        for record in self.reading.decision_records():
            if not needs_commit(record, self.store): continue
            plan = self.reading.plan(record.get('sha', None))
            unit = self._document_unit(plan, record.get('k', 0)) if plan is not None else None
            if unit is None: continue
            logger.info('[cards] The decision of {} is committed again (no LLM call)'.format(record['unit']))
            self._commit_unit(unit, WriteResult.from_record(record))

    def save(self):
        super().save()
        if not self.documents: return
        self.library.save()
        self.reading.save()

    def surface(self):
        surface = super().surface()
        if DOCUMENTS_PASS in self.families: surface['cards_write_documents'] = write_surface(self._last_document)
        if not self.documents: return surface
        return {** surface, 'cards_documents' : {
            ** {k : (list(v) if isinstance(v, list) else v) for k, v in self._doc_observed.items()},
            'documents' : len(self.library.catalog), 'new' : sum(1 for e in self.library.entries() if self.library.catalog.is_new(e)),
            'plans' : {
                plan['id'][:12] : {
                    'root' : plan['root'], 'status' : self.plan_status(plan), 'n' : plan['n'],
                    'read' : self.reading.decided_units(plan['id'], self._key_of(plan['id'])) if self.document_writer is not None else 0
                } for plan in self.reading.all_plans()
            }
        }}

    def get_config(self):
        config = super().get_config()
        if not self.documents: return config
        return {** config, 'documents' : _jsonable(self.documents)}

    @classmethod
    def release_directory(cls, directory):
        """ Forgets the reading and the libraries of the stores of `directory` """
        for owner in owner_directories(directory):
            store = CardStore.opened(owner)
            if store is not None: DocumentReading.release(store)
            DocumentLibrary.release(owner)
        super().release_directory(directory)

def documents_options(value):
    """ The resolved `documents` option (`DOCUMENTS_OPTIONS` overridden by `value`, `prefetch` / `search` merged key by
        key), `None` for `None` / `False` """
    if value is None: return None
    options = resolve_options('documents', value, DOCUMENTS_OPTIONS, nested = ('prefetch', 'search'), optional = True)
    if options is not None: options['writer'] = dict(options['writer'] or {})
    return options

def _without(state, names):
    """ `state` without the cards `names` (itself when none) """
    if not names: return state
    state = state.copy()
    for name in names: del state.cards[name]
    return state

def _jsonable(value):
    if isinstance(value, dict): return {k : _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    if hasattr(value, 'to_dict'): return value.to_dict()
    return value

def _new_observed():
    return {'arrived' : [], 'opened' : [], 'searches' : [], 'progress' : [], 'listed' : False}
