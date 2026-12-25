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
    `DocumentLibrary` : the documents of an **agent** — generic, it knows nothing of the memory cards (it serves
    alone : a search without cards) :

        {directory}/documents/              the tree (`files.py`) : the attachments, and what the owner drops
        {directory}/memory/library/
            catalog/data.jsonl              the journal of the catalog (`catalog.py`) : arrivals, versions,
                                            openings, removals, with their provenance
            parsed/{sha}.json               the analysis of each content (`parsing.DocumentText`), derived
            passages/                       the passages index (`passages.py`), derived

    The data are keyed by **content** (SHA-256) : a content is parsed once and indexed once, whatever its paths.
    The time of an event is the one of the turn (or of the command) that made it, never the clock.

    `DocumentLibrary.open(directory)` : one instance per agent directory (a registry of the module, like the
    `CardStore`), shared by the memories of every conversation of the agent — its methods take its lock ; an
    in-memory agent (`directory = None`) gets a new library, without tree (an attachment stays at its own path).

    The passages of a document are embedded **on demand** (`index`, idempotent, callable from any thread) or by
    a background job (`claim_passages` -> the job embeds them -> `add_vectors`).
"""

import os
import json
import logging
import threading

from ..utils import MEMORY_DIR, embed_query, embed_texts, get_memory_log
from .catalog import DISK, UPLOAD, Catalog
from .files import absolute, copy_into, file_sha, is_document, safe_name, tree_root, walk
from .parsing import DocumentText, parse_file
from .passages import PassageIndex

logger = logging.getLogger(__name__)

# `{directory}/memory/{LIBRARY_DIR}`
LIBRARY_DIR = 'library'

_libraries      = {}
_libraries_lock = threading.Lock()

class DocumentLibrary:
    """
        Arguments :
            - directory : the agent directory (`None` : in memory, no tree)
    """
    def __init__(self, directory = None):
        self.directory  = directory
        self.root       = tree_root(directory)
        self.path       = os.path.join(directory, MEMORY_DIR, LIBRARY_DIR) if directory else None
        self.lock       = threading.RLock()

        self.catalog    = Catalog(get_memory_log(self._sub('catalog')))
        self.passages   = PassageIndex(self._sub('passages'))

        self._sources   = {}        # `{sha : path}` of an attachment kept outside of the tree (in-memory agent)
        self._parsed    = {}        # `{sha : DocumentText}`
        self._failed    = set()     # the contents whose analysis failed
        self._embedding = set()     # the contents whose passages are claimed by an embedding job
        self._stats     = {}        # `{path : (mtime_ns, size, sha)}` : a file unchanged since its last walk is not hashed again

    def __repr__(self):
        return '<DocumentLibrary root={} entries={} passages={}>'.format(self.root, len(self.catalog), len(self.passages))

    ##############################
    #          Arrivals          #
    ##############################

    def add_attachment(self, source, *, name = None, conv = None, session = None, user = None, t = None):
        """
            An attachment of a message : copied into the tree under `{conv}/{name}` (`name` : the name of the file,
            default : the basename of `source`) — the same name sent again with another content is a new version —
            and recorded with its provenance. Returns the `Entry` (`None` : not a document, or unreadable)
        """
        if not is_document(name or source) or not os.path.isfile(source): return None
        sha  = file_sha(source)
        name = safe_name(name or os.path.basename(source))
        with self.lock:
            if self.root is None:
                path = name
                self._sources[sha] = source
            else:
                path = '{}/{}'.format(safe_name(conv or 'cli'), name)
                target = absolute(self.root, path)
                if not (os.path.isfile(target) and file_sha(target) == sha): copy_into(source, self.root, path)
            entry, changed = self.catalog.add(path, sha, t = t, source = {
                'origin' : UPLOAD, 'conv' : _str(conv), 'session' : _str(session), 'user' : user
            })
            if changed: logger.info('[library] {} : {} (version {})'.format(path, sha[:12], entry.version))
            return entry

    def scan(self, *, t):
        """ Walks the tree : the new files and the changed ones recorded (`disk`, at the time `t`), the vanished ones
            removed — a file whose modification time and size are those of its last walk is not hashed again.
            Returns `(added, removed)` (paths) """
        if self.root is None: return [], []
        with self.lock:
            paths = walk(self.root)
            added, removed = [], []
            for path in paths:
                current = self.catalog.entry(path)
                try:
                    sha = self._file_sha(path)
                except OSError:
                    continue
                if current is not None and current.sha == sha: continue
                source = dict(current.source) if current is not None and current.origin == UPLOAD else {'origin' : DISK}
                self.catalog.add(path, sha, t = t, source = source)
                added.append(path)
            present = set(paths)
            for path in set(self._stats) - present: del self._stats[path]
            for entry in self.catalog.entries():
                if entry.path not in present and self.catalog.remove(entry.path, t = t): removed.append(entry.path)
        if added or removed: logger.info('[library] scan : {} added / changed, {} removed'.format(len(added), len(removed)))
        return added, removed

    def _file_sha(self, path):
        """ The SHA-256 of the file `path` of the tree, cached by its modification time and size """
        stat   = os.stat(absolute(self.root, path))
        cached = self._stats.get(path, None)
        if cached is not None and cached[:2] == (stat.st_mtime_ns, stat.st_size): return cached[2]
        sha = file_sha(absolute(self.root, path))
        self._stats[path] = (stat.st_mtime_ns, stat.st_size, sha)
        return sha

    ##############################
    #          Catalog           #
    ##############################

    def entries(self):
        with self.lock:
            return self.catalog.entries()

    def resolve(self, name):
        """ `(entries, folder)` : see `Catalog.resolve` """
        with self.lock:
            return self.catalog.resolve(name)

    def match(self, patterns):
        with self.lock:
            return self.catalog.match(patterns)

    def is_opened(self, sha):
        with self.lock:
            return self.catalog.is_opened(sha)

    def is_current(self, sha):
        with self.lock:
            return self.catalog.is_current(sha)

    def mark_opened(self, entry, *, t, conv = None, session = None):
        """ Records the opening of the content of `entry` : `False` when already opened """
        with self.lock:
            return self.catalog.opened(entry.sha, entry.path, t = t, conv = _str(conv), session = _str(session))

    def file_of(self, sha):
        """ The file of the content `sha` (`None` : none) """
        with self.lock:
            if sha in self._sources: return self._sources[sha]
            for entry in self.catalog.entries_of(sha):
                path = absolute(self.root, entry.path) if self.root else None
                if path and os.path.isfile(path): return path
        return None

    ##############################
    #          Analysis          #
    ##############################

    def document(self, sha, *, parse = True):
        """ The `DocumentText` of the content `sha` : cached, else parsed from its file (`parse`) — `None` when it
            cannot be (no file, a failed analysis : not retried before a restart) """
        with self.lock:
            if sha in self._parsed: return self._parsed[sha]
            cached = self._sub('parsed', '{}.json'.format(sha))
            if cached and os.path.isfile(cached):
                try:
                    with open(cached, 'r', encoding = 'utf-8') as f: self._parsed[sha] = DocumentText.from_dict(json.load(f))
                    return self._parsed[sha]
                except Exception:
                    logger.warning('[library] The analysis {} is unreadable : parsed again'.format(cached))
            if not parse or sha in self._failed: return None
            source = self.file_of(sha)
            names  = [entry.name for entry in self.catalog.entries_of(sha)]

        if source is None: return None
        try:
            document = parse_file(source, sha = sha, name = names[0] if names else os.path.basename(source))
        except Exception:
            logger.error('[library] The analysis of {} failed'.format(source), exc_info = True)
            with self.lock: self._failed.add(sha)
            return None

        with self.lock:
            if sha in self._parsed: return self._parsed[sha]
            self._parsed[sha] = document
            if cached:
                os.makedirs(os.path.dirname(cached), exist_ok = True)
                with open(cached + '.part', 'w', encoding = 'utf-8') as f: json.dump(document.to_dict(), f, ensure_ascii = False)
                os.replace(cached + '.part', cached)
            return document

    def is_parsed(self, sha):
        with self.lock:
            return sha in self._parsed or (self.path is not None and os.path.isfile(self._sub('parsed', '{}.json'.format(sha))))

    ##############################
    #          Passages          #
    ##############################

    def is_indexed(self, sha, model):
        document = self.document(sha, parse = False)
        if document is None: return False
        with self.lock:
            return self.passages.is_indexed(document, model)

    def claim_passages(self, sha, model):
        """ `(document, passages)` : the passages of `sha` to embed by a job (claimed : one job per content), `None`
            when there are none or another job claimed them """
        document = self.document(sha)
        with self.lock:
            if document is None or sha in self._embedding: return None
            missing = self.passages.missing(document, model)
            if not missing: return None
            self._embedding.add(sha)
            return document, missing

    def add_vectors(self, document, passages, vectors, model):
        """ Inserts the vectors of a claimed embedding (`vectors = None` : the job failed, released) """
        with self.lock:
            self._embedding.discard(document.sha)
            if vectors is not None: self.passages.insert(document, passages, vectors, model)

    def index(self, sha, embedder, model):
        """ Embeds now the passages of `sha` without a vector (idempotent) : whether it is indexed """
        document = self.document(sha)
        if document is None: return False
        with self.lock:
            missing = self.passages.missing(document, model)
        if missing:
            vectors = embed_texts(embedder, [passage.text for passage in missing])
            with self.lock: self.passages.insert(document, missing, vectors, model)
        return True

    def search(self, query, shas, *, embedder, model, max_results = 8, max_per_doc = 3):
        """ `[(sha, Passage, score)]` : the passages of `shas` nearest to the text `query` (see `PassageIndex.search`) """
        vector = embed_query(embedder, query)
        with self.lock:
            hits = self.passages.search(vector, shas, model = model, max_results = max_results, max_per_doc = max_per_doc)
        results = []
        for sha, index, score in hits:
            document = self.document(sha, parse = False)
            passage  = document.passage(index) if document is not None else None
            if passage is not None: results.append((sha, passage, score))
        return results

    ##############################
    #           Storage          #
    ##############################

    def save(self):
        with self.lock:
            self.catalog.log.save_data()
            self.passages.save()

    def _sub(self, * names):
        return os.path.join(self.path, * names) if self.path else None

    @classmethod
    def open(cls, directory):
        """ The library of the agent `directory` (one instance per directory), a new in-memory library when
            `directory` is `None` """
        if directory is None: return cls(None)
        key = os.path.abspath(directory)
        with _libraries_lock:
            if key not in _libraries: _libraries[key] = cls(directory)
            return _libraries[key]

    @classmethod
    def release(cls, directory):
        """ Forgets the library of `directory` (persisted first) : the next `open` reloads it """
        if directory is None: return
        with _libraries_lock:
            library = _libraries.pop(os.path.abspath(directory), None)
        if library is not None: library.save()

def _str(value):
    return str(value) if value is not None else None
