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

""" The catalog of the documents (`library/catalog.py`) : the arrivals and their versions, the openings per content,
the removals, the tolerant resolution of a name or a folder, the patterns, and the reconstruction from its journal """

from models.nlu.memory.library import DISK, UPLOAD, Catalog
from models.nlu.memory.utils import get_memory_log

def _catalog(path = None):
    return Catalog(get_memory_log(path))

def test_arrivals_versions_and_removals():
    catalog = _catalog()
    entry, changed = catalog.add('c1/Rapport Été.pdf', 'aaa', t = 1., source = {'origin' : UPLOAD, 'user' : 'anna'})
    assert changed and entry.version == 1 and entry.folder == 'c1' and entry.name == 'Rapport Été.pdf' and entry.origin == UPLOAD

    # the same content again : nothing ; another content at the same path : a new version, new again
    assert catalog.add('c1/Rapport Été.pdf', 'aaa', t = 2., source = {}) == (entry, False)
    assert catalog.opened('aaa', entry.path, t = 3.) and not catalog.opened('aaa', entry.path, t = 4.)
    assert not catalog.is_new(entry)
    entry, changed = catalog.add('c1/Rapport Été.pdf', 'bbb', t = 5., source = {'origin' : UPLOAD})
    assert changed and entry.version == 2 and entry.first_t == 1. and entry.t == 5. and catalog.is_new(entry)
    assert catalog.retired('aaa') and not catalog.is_current('aaa')

    # the same content at two paths : two entries, one opening
    catalog.add('notes.txt', 'ccc', t = 6., source = {'origin' : DISK})
    catalog.add('copie/notes.txt', 'ccc', t = 6., source = {'origin' : DISK})
    catalog.opened('ccc', 'notes.txt', t = 7.)
    assert [e.path for e in catalog.entries_of('ccc')] == ['copie/notes.txt', 'notes.txt']
    assert not any(catalog.is_new(e) for e in catalog.entries_of('ccc'))

    assert catalog.remove('notes.txt', t = 8.) and not catalog.remove('notes.txt', t = 9.)
    assert catalog.is_current('ccc') and not catalog.retired('ccc')     # still at its other path
    assert [e.path for e in catalog.entries()] == ['c1/Rapport Été.pdf', 'copie/notes.txt']

def test_resolution():
    catalog = _catalog()
    for path, sha in (('c1/Rapport Été.pdf', 'a'), ('projets/plan.docx', 'b'), ('projets/notes.txt', 'c'), ('notes.md', 'd')):
        catalog.add(path, sha, t = 1., source = {})

    for name in ('c1/Rapport Été.pdf', 'rapport été.pdf', 'RAPPORT ETE', 'rapport_ete', 'Rapport-Été'):
        assert [e.sha for e in catalog.resolve(name)[0]] == ['a'], name
    assert catalog.resolve('projets/') == ([], 'projets') and catalog.resolve('Projets') == ([], 'projets')
    assert sorted(e.sha for e in catalog.resolve('notes')[0]) == ['c', 'd']             # ambiguous
    assert catalog.resolve('inconnu') == ([], None) and catalog.folders() == ['c1', 'projets']
    assert [e.sha for e in catalog.resolve('rapport')[0]] == ['a'] and [e.sha for e in catalog.resolve('ete RAPPORT')[0]] == ['a']

    assert [e.sha for e in catalog.match('projets/*')] == ['c', 'b']
    assert [e.sha for e in catalog.match(['plan', 'notes*'])] == ['d', 'c', 'b']
    assert [e.sha for e in catalog.match('Rapport *')] == ['a'] and catalog.match('rien*') == []
    assert [e.sha for e in catalog.match('projets')] == ['c', 'b']                      # a folder

def test_reconstruction(tmp_path):
    path    = str(tmp_path / 'catalog')
    catalog = _catalog(path)
    catalog.add('a.pdf', 'aaa', t = 1., source = {'origin' : UPLOAD})
    catalog.add('a.pdf', 'bbb', t = 2., source = {'origin' : UPLOAD})
    catalog.opened('bbb', 'a.pdf', t = 3., conv = 'c1')
    catalog.add('b.pdf', 'ccc', t = 4., source = {'origin' : DISK})
    catalog.remove('b.pdf', t = 5.)
    catalog.log.save_data()

    again = _catalog(path)
    assert [(e.path, e.sha, e.version) for e in again.entries()] == [('a.pdf', 'bbb', 2)]
    assert again.opening('bbb')['conv'] == 'c1' and again.retired('aaa') and again.retired('ccc')
    again.add('b.pdf', 'ccc', t = 6., source = {})                                         # ids stay unique
    assert len({record['id'] for record in again.log}) == len(again.log)
