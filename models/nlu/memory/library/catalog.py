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
    The **catalog** of the documents of an agent : what is in its tree, deduced from an append-only journal of
    events (never the clock : the time of an event is the time of the turn or of the command that made it) —

        add     {id, event, path, sha, t, source : {origin, conv, session, user}}   a document arrives at `path`
                (an attachment `upload`, a file found on disk `disk`), or a new content at a known path (a new
                **version** : the entry points to the new hash, `new` again)
        open    {id, event, path, sha, t, conv, session}    the agent opened the content `sha` (at `path`)
        remove  {id, event, path, sha, t}   the file is gone from the tree

    An **entry** (`Entry`) is a path of the tree and its current content : `{path, sha, version, source, t,
    first_t}` (`t` : the arrival of its current version, `first_t` : of its first one). The data are keyed by
    content (`sha`) : two paths of the same content are two entries, one content ; the same name in two
    conversations, two paths. An **opening** is per content : once opened (at any of its paths), a content is
    no longer `new` (`is_new`). A removed entry and the previous versions of an entry are out of the catalog
    (`entries`), their contents `retired` unless another entry holds them.

    The names are resolved tolerantly (`resolve` : the case, the accents, without extension, the basename), the
    patterns are globs on the paths (`match`, `fnmatch` on the normalized forms).
"""

import os
import fnmatch
import unicodedata

from dataclasses import dataclass, field

ADD     = 'add'
OPEN    = 'open'
REMOVE  = 'remove'

# the origins of a document
UPLOAD  = 'upload'
DISK    = 'disk'

@dataclass
class Entry:
    """ A document of the tree : its path (relative, `/`-separated), its content, its version (1 = the first
        content at this path), its provenance (`source`), the arrival of its current / first version """
    path    : str
    sha     : str
    version : int   = 1
    source  : dict  = field(default_factory = dict)
    t       : float = None
    first_t : float = None

    @property
    def name(self):
        return self.path.rsplit('/', 1)[-1]

    @property
    def folder(self):
        """ Its folder (`''` : the root of the tree) """
        return self.path.rsplit('/', 1)[0] if '/' in self.path else ''

    @property
    def origin(self):
        return self.source.get('origin', None)

class Catalog:
    """
        Arguments :
            - log   : the append-only journal of the events (a `get_memory_log`, see the module docstring)
    """
    def __init__(self, log):
        self.log    = log
        self._entries   = {}        # `{path : Entry}` : the current entries
        self._opened    = {}        # `{sha : the first open record}`
        self._retired   = set()     # the contents of a removed entry or of a previous version
        self._n         = 0         # the number of records (their ids : `{n}:{event}`)
        for record in log: self._apply(record)

    def __len__(self):
        return len(self._entries)

    def __contains__(self, path):
        return path in self._entries

    def __repr__(self):
        return '<Catalog entries={} opened={}>'.format(len(self._entries), len(self._opened))

    ##############################
    #            Read            #
    ##############################

    def entries(self):
        """ The current entries, by path """
        return [self._entries[path] for path in sorted(self._entries)]

    def entry(self, path):
        return self._entries.get(path, None)

    def entries_of(self, sha):
        """ The current entries of the content `sha` """
        return [entry for entry in self.entries() if entry.sha == sha]

    def is_current(self, sha):
        """ Whether a current entry holds the content `sha` """
        return any(entry.sha == sha for entry in self._entries.values())

    def is_opened(self, sha):
        return sha in self._opened

    def is_new(self, entry):
        """ Whether the content of `entry` was never opened """
        return entry.sha not in self._opened

    def opening(self, sha):
        """ The first `open` record of the content `sha` (`None` : never opened) """
        return self._opened.get(sha, None)

    def folders(self):
        """ The folders of the tree holding a current entry (their parents included), sorted """
        folders = set()
        for entry in self._entries.values():
            parts = entry.path.split('/')[:-1]
            for i in range(1, len(parts) + 1): folders.add('/'.join(parts[: i]))
        return sorted(folders)

    def resolve(self, name):
        """ `(entries, folder)` : the entries named `name` — its exact path, else the paths or basenames equal to it
            when normalized (case, accents, separators), with or without extension, else those whose path holds all
            its words — or the folder `name` (`None` : not a folder) """
        is_folder = (name or '').strip().endswith('/')
        name = (name or '').strip().strip('/')
        if not name: return [], None
        if name in self._entries: return [self._entries[name]], None

        key = _form(name)
        if key in {_form(folder) for folder in self.folders()}:
            folder = next(folder for folder in self.folders() if _form(folder) == key)
            if is_folder or not any(_form(entry.path) == key for entry in self._entries.values()):
                return [], folder

        stem    = _form(os.path.splitext(name)[0])
        matches = []
        for entry in self.entries():
            forms = {_form(entry.path), _form(entry.name)}
            stems = {_form(os.path.splitext(entry.path)[0]), _form(os.path.splitext(entry.name)[0])}
            if key in forms or key in stems or stem in stems: matches.append(entry)
        if matches: return matches, None

        # else the entries whose name holds every word of `name` (« rapport » -> `Rapport annuel.pdf`)
        words = set(stem.replace('/', ' ').split())
        if not words: return [], None
        return [
            entry for entry in self.entries() if words <= set(_form(os.path.splitext(entry.path)[0]).replace('/', ' ').split())
        ], None

    def match(self, patterns):
        """ The entries matching one of `patterns` (names or globs on the paths, tolerant : see `resolve`), in
            path order """
        if isinstance(patterns, str): patterns = [patterns]
        found = {}
        for pattern in patterns or []:
            if not isinstance(pattern, str) or not pattern.strip(): continue
            if any(c in pattern for c in '*?['):
                glob = _form(pattern.strip(), keep_glob = True)
                for entry in self.entries():
                    if fnmatch.fnmatchcase(_form(entry.path), glob) or fnmatch.fnmatchcase(_form(entry.name), glob):
                        found[entry.path] = entry
            else:
                entries, folder = self.resolve(pattern)
                if folder is not None:
                    entries = [entry for entry in self.entries() if entry.path.startswith(folder + '/')]
                for entry in entries: found[entry.path] = entry
        return [found[path] for path in sorted(found)]

    ##############################
    #           Write            #
    ##############################

    def add(self, path, sha, *, t, source):
        """ Records the content `sha` at `path` (see the module docstring) : `(entry, changed)` — `changed` : a new
            entry or a new version (the same content at the same path changes nothing) """
        current = self._entries.get(path, None)
        if current is not None and current.sha == sha: return current, False
        version = current.version + 1 if current is not None else 1
        record  = {
            'id' : self._next_id(ADD), 'event' : ADD, 'path' : path, 'sha' : sha,
            'version' : version, 't' : t, 'source' : dict(source or {})
        }
        self._append(record)
        return self._entries[path], True

    def opened(self, sha, path, *, t, conv = None, session = None):
        """ Records the opening of the content `sha` (at `path`) : `False` when already opened """
        if sha in self._opened: return False
        self._append({
            'id' : self._next_id(OPEN), 'event' : OPEN, 'path' : path, 'sha' : sha, 't' : t,
            'conv' : conv, 'session' : session
        })
        return True

    def remove(self, path, *, t):
        """ Records that `path` is gone from the tree : `False` when it was not an entry """
        entry = self._entries.get(path, None)
        if entry is None: return False
        self._append({
            'id' : self._next_id(REMOVE), 'event' : REMOVE, 'path' : path,
            'sha' : entry.sha, 't' : t
        })
        return True

    def retired(self, sha):
        """ Whether the content `sha` is no longer held by a current entry (removed, or a previous version) """
        return sha in self._retired and not self.is_current(sha)

    def _next_id(self, event):
        return '{}:{}'.format(self._n, event)

    def _append(self, record):
        self.log.append([record])
        self._apply(record)

    def _apply(self, record):
        self._n += 1
        event, path = record.get('event', None), record.get('path', None)
        if event == ADD:
            previous = self._entries.get(path, None)
            if previous is not None and previous.sha != record['sha']: self._retired.add(previous.sha)
            self._entries[path] = Entry(
                path = path, sha = record['sha'], version = record.get('version', 1), source = dict(record.get('source', None) or {}),
                t = record.get('t', None),
                first_t = previous.first_t if previous is not None else record.get('t', None)
            )
        elif event == OPEN:
            self._opened.setdefault(record['sha'], dict(record))
        elif event == REMOVE:
            entry = self._entries.pop(path, None)
            if entry is not None: self._retired.add(entry.sha)

def _form(text, keep_glob = False):
    """ The tolerant form of a path or a name : lowercase, no accent, the separators (spaces, `_`, `-`) as one
        space ; `keep_glob` : the wildcards kept """
    text = unicodedata.normalize('NFKD', str(text).lower())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    allowed = set('/.') | (set('*?[]!') if keep_glob else set())
    text = ''.join(c if c.isalnum() or c in allowed else ' ' for c in text)
    return '/'.join(' '.join(part.split()) for part in text.split('/'))
