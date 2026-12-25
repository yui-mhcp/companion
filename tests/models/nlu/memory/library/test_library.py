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

""" The library of an agent (`library/library.py`) : one instance per agent directory, the attachments copied into its
tree (`documents/<conversation>/<name>`, a new version under the same name), the walk of the tree (at the time of the
walk), the analysis cached by content, the passages embedded on demand or by a claimed job, and the search (every
document or some of them, a cap per document) ; an in-memory agent keeps the attachments where they are """

import os

import pytest

from models.nlu.memory.library import DISK, UPLOAD, DocumentLibrary

from .._helpers import FakeEmbedder

# three passages (each over the length from which a fragment is merged with the next one)
PARAGRAPHS = [
    'Le chat dort sur le canapé du salon tout l\'après-midi, sans bouger une moustache. ' * 4,
    'Le jardin est plein de tomates et de courgettes cette année, la récolte sera bonne. ' * 4,
    'Le vélo rouge est rangé dans le garage, ses freins doivent être réglés avant l\'été. ' * 4
]

def _write(path, paragraphs = PARAGRAPHS):
    os.makedirs(os.path.dirname(path), exist_ok = True)
    with open(path, 'w', encoding = 'utf-8') as f: f.write('\n\n'.join(paragraphs))
    return path

def test_one_library_per_agent(tmp_path):
    agent = str(tmp_path / 'agent')
    assert DocumentLibrary.open(agent) is DocumentLibrary.open(agent)
    assert DocumentLibrary.open(None) is not DocumentLibrary.open(None)
    DocumentLibrary.release(agent)

def test_attachments_are_copied_into_the_tree(tmp_path):
    agent   = str(tmp_path / 'agent')
    library = DocumentLibrary(agent)
    upload  = _write(str(tmp_path / 'uploads' / 'Rapport.txt'))

    entry = library.add_attachment(upload, conv = 'c1', session = 's1', user = 'anna', t = 10.)
    assert entry.path == 'c1/Rapport.txt' and entry.t == 10. and entry.version == 1
    assert entry.source == {'origin' : UPLOAD, 'conv' : 'c1', 'session' : 's1', 'user' : 'anna'}
    assert os.path.isfile(os.path.join(agent, 'documents', 'c1', 'Rapport.txt'))
    assert library.add_attachment(upload, conv = 'c1', t = 11.) == entry                 # the same content : no change
    assert library.add_attachment(str(tmp_path / 'image.png'), conv = 'c1', t = 11.) is None   # not a document

    # the same name with another content : a new version, the file replaced ; another conversation : another path
    _write(upload, PARAGRAPHS[: 1])
    again = library.add_attachment(upload, conv = 'c1', t = 12.)
    assert again.path == entry.path and again.version == 2 and again.sha != entry.sha
    assert library.add_attachment(upload, conv = 'c2', t = 13.).path == 'c2/Rapport.txt'

def test_the_walk_of_the_tree(tmp_path):
    agent   = str(tmp_path / 'agent')
    library = DocumentLibrary(agent)
    _write(os.path.join(agent, 'documents', 'projets', 'plan.md'))
    _write(os.path.join(agent, 'documents', 'notes.txt'))
    _write(os.path.join(agent, 'documents', '.cache', 'hidden.txt'))
    with open(os.path.join(agent, 'documents', 'photo.png'), 'wb') as f: f.write(b'png')

    assert library.scan(t = 20.) == (['notes.txt', 'projets/plan.md'], [])
    assert [(e.path, e.origin, e.t) for e in library.entries()] == [('notes.txt', DISK, 20.), ('projets/plan.md', DISK, 20.)]
    assert library.scan(t = 21.) == ([], [])

    os.remove(os.path.join(agent, 'documents', 'notes.txt'))
    _write(os.path.join(agent, 'documents', 'projets', 'plan.md'), PARAGRAPHS[: 2])
    assert library.scan(t = 22.) == (['projets/plan.md'], ['notes.txt'])
    assert [(e.path, e.version, e.t) for e in library.entries()] == [('projets/plan.md', 2, 22.)]

def test_an_unchanged_file_is_not_hashed_again(tmp_path, monkeypatch):
    """ The walk hashes a file again only when its modification time or its size changed """
    from models.nlu.memory.library import library as library_module
    agent   = str(tmp_path / 'agent')
    path    = os.path.join(agent, 'documents', 'notes.txt')
    library = DocumentLibrary(agent)
    _write(path)
    hashed  = []
    real    = library_module.file_sha
    monkeypatch.setattr(library_module, 'file_sha', lambda p, ** kwargs: hashed.append(p) or real(p, ** kwargs))

    library.scan(t = 1.)
    library.scan(t = 2.)
    assert hashed == [path]
    _write(path, PARAGRAPHS[: 1])
    os.utime(path, ns = (1, 1))
    assert library.scan(t = 3.) == (['notes.txt'], []) and len(hashed) == 2

def test_the_analysis_is_cached_by_content(tmp_path):
    agent   = str(tmp_path / 'agent')
    library = DocumentLibrary(agent)
    entry   = library.add_attachment(_write(str(tmp_path / 'notes.txt')), conv = 'c1', t = 1.)
    assert library.document(entry.sha, parse = False) is None
    document = library.document(entry.sha)
    assert document.sha == entry.sha and document.title == 'notes' and len(document.passages) == 3
    assert library.document(entry.sha) is document and library.is_parsed(entry.sha)
    library.save()

    # a restart : the analysis read from its cache, the catalog from its journal
    again = DocumentLibrary(agent)
    assert again.document(entry.sha, parse = False) == document and again.entries() == library.entries()

def test_passages_and_search(tmp_path):
    library  = DocumentLibrary(None)
    embedder = FakeEmbedder()
    first    = library.add_attachment(_write(str(tmp_path / 'maison.txt')), conv = 'c1', t = 1.)
    second   = library.add_attachment(_write(str(tmp_path / 'autre.txt'), ['Le chat du voisin dort aussi.']), conv = 'c1', t = 1.)
    assert first.path == 'maison.txt'                                                     # in memory : no tree

    # a claimed job (one at a time), then the direct indexation (idempotent)
    document, passages = library.claim_passages(first.sha, 'fake')
    assert len(passages) == 3 and library.claim_passages(first.sha, 'fake') is None
    library.add_vectors(document, passages, embedder.embed([p.text for p in passages]), 'fake')
    assert library.is_indexed(first.sha, 'fake') and library.claim_passages(first.sha, 'fake') is None
    assert library.index(second.sha, embedder, 'fake') and library.index(second.sha, embedder, 'fake')

    results = library.search('le chat dort', [first.sha, second.sha], embedder = embedder, model = 'fake', max_results = 3, max_per_doc = 1)
    assert [sha for sha, _, _ in results] in ([first.sha, second.sha], [second.sha, first.sha])
    assert {passage.text for _, passage, _ in results} == {PARAGRAPHS[0].strip(), 'Le chat du voisin dort aussi.'}
    assert [sha for sha, _, _ in library.search('vélo', [first.sha], embedder = embedder, model = 'fake', max_results = 5)] == [first.sha] * 3
    assert library.search('chat', [first.sha], embedder = embedder, model = 'other', max_results = 5) == []
