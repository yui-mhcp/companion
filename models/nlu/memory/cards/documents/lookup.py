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
    The documents named by the agent (pure code over the library and the state of the reading) : the content a name of
    a card of a document stands for (`document_of_card`), the entries of names or patterns (`match_documents`), the
    paths close to an unknown name (`close_paths`).
"""

import difflib

from .planning import is_document_card

def document_of_card(reading, name):
    """ The content (`sha`) of the document whose cards `name` names (its root, or a name in its namespace, even one that
        does not exist), `None` : not the name of a card of a document """
    name = str(name).strip().strip('\'"`').strip()
    if not is_document_card(name): return None
    for root in reading.roots():
        if name == root or name.startswith(root + '-'): return reading.sha_of_root(root)
    return None

def match_documents(library, reading, documents):
    """ The entries of `documents` (names, patterns : `DocumentCatalog.match`, the name of a card of a document standing
        for its document), sorted by path """
    names = [documents] if isinstance(documents, str) else list(documents or [])
    found, rest = {}, []
    for name in names:
        sha = document_of_card(reading, name)
        if sha is None:
            rest.append(name)
            continue
        for entry in library.entries():
            if entry.sha == sha: found[entry.path] = entry
    if rest:
        for entry in library.match(rest): found[entry.path] = entry
    return [found[path] for path in sorted(found)]

def close_paths(library, name, n = 3):
    """ The `n` paths of the library closest to `name` (by path or by file name) """
    paths = {entry.path : entry.path for entry in library.entries()}
    paths.update({entry.name : entry.path for entry in library.entries()})
    matches = difflib.get_close_matches(name, list(paths), n = n * 2, cutoff = 0.5)
    return list(dict.fromkeys(paths[match] for match in matches))[: n]
