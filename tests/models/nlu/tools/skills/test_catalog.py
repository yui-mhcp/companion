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

""" The catalog of the skills of a folder : the skills (a sub-folder with a ``SKILL.md``, the hidden ones and ``beta``
excepted), their version (the hash of their content, unchanged by a cache), read again only when their files change,
their description cached by version (in memory and on disk), the unusable ones kept with their error, the skills of
another folder (a workshop) marked as being written, the vectors of their texts computed once. """

import os
import sys

import numpy as np

from models.nlu.tools.skills import SkillCatalog, SkillRunner, content_version

from ._helpers import write_skill

class CountingRunner(SkillRunner):
    def __init__(self):
        super().__init__(sys.executable, timeout = 10)
        self.described = []

    def describe(self, folder, entry, ** kwargs):
        self.described.append(os.path.basename(folder))
        return super().describe(folder, entry, ** kwargs)

def _catalog(tmp_path, ** kwargs):
    return SkillCatalog(str(tmp_path / 'skills'), runner = CountingRunner(), ** kwargs)

def test_skills_of_a_folder(tmp_path):
    root = tmp_path / 'skills'
    write_skill(root, 'echo')
    write_skill(root / 'beta' / 'w1', 'echo')
    write_skill(root, '_archived')
    (root / 'notes').mkdir()
    catalog = _catalog(tmp_path)
    skills  = catalog.skills()
    assert list(skills) == ['echo'] and skills['echo'].usable and not skills['echo'].beta
    assert skills['echo'].description['name'] == 'echo' and len(skills['echo'].version) == 12

    beta = catalog.skills(str(root / 'beta' / 'w1'))
    assert list(beta) == ['echo'] and beta['echo'].beta
    assert catalog.skills(str(root / 'beta' / 'missing')) == {}

def test_scan_reads_again_a_changed_skill_only(tmp_path):
    folder  = write_skill(tmp_path / 'skills', 'echo')
    catalog = _catalog(tmp_path)
    first   = catalog.skills()['echo']
    assert catalog.skills()['echo'] is first and catalog.runner.described == ['echo']

    (folder / '__pycache__').mkdir()
    (folder / '__pycache__' / 'skill.cpython-312.pyc').write_bytes(b'x')
    assert catalog.skills()['echo'].version == first.version

    (folder / 'SKILL.md').write_text((folder / 'SKILL.md').read_text() + '\nMore.\n', encoding = 'utf-8')
    second = catalog.skills()['echo']
    assert second is not first and second.version != first.version and second.manifest.body.endswith('More.')
    assert catalog.runner.described == ['echo', 'echo']
    assert second.version == content_version(str(folder))

def test_descriptions_are_cached_by_version_on_disk(tmp_path):
    write_skill(tmp_path / 'skills', 'echo')
    cache = str(tmp_path / 'cache')
    _catalog(tmp_path, cache_dir = cache).skills()
    assert os.path.isfile(os.path.join(cache, 'describe.json'))

    again = _catalog(tmp_path, cache_dir = cache)
    assert again.skills()['echo'].usable and again.runner.described == []

def test_unusable_skills_keep_their_error(tmp_path):
    root = tmp_path / 'skills'
    write_skill(root, 'broken', code = 'def echo(*args):\n    return 1\n')
    write_skill(root, 'misnamed', text = '---\nname: other\ndescription: d\n---\n')
    catalog = _catalog(tmp_path)
    skills  = catalog.skills()
    assert set(skills) == {'broken', 'misnamed'} and not any(entry.usable for entry in skills.values())
    assert skills['broken'].error.startswith('describe') and skills['misnamed'].error.startswith('name')

def test_vectors_once_per_version(tmp_path):
    write_skill(tmp_path / 'skills', 'echo')
    catalog = _catalog(tmp_path)
    entry   = catalog.skills()['echo']
    calls   = []
    embed   = lambda texts: calls.append(texts) or np.ones((len(texts), 4), dtype = 'float32')
    first   = catalog.vectors(entry, ['a', 'b'], 'm', embed)
    assert first.shape == (2, 4) and catalog.vectors(entry, ['a', 'b'], 'm', embed) is first and len(calls) == 1
    assert catalog.vectors(entry, ['a'], 'm', lambda texts: 1 / 0) is None

def test_the_folder_excluded(tmp_path):
    """ The folder `exclude` is never a skill : a skill named like a folder excluded elsewhere is one (refused by its
        name) """
    write_skill(tmp_path / 'skills', 'echo')
    write_skill(tmp_path / 'skills', 'beta', metadata = {'description_fr' : 'Un nom réservé.'})
    skills = _catalog(tmp_path, exclude = str(tmp_path / 'beta')).skills()
    assert sorted(skills) == ['beta', 'echo'] and skills['beta'].error and skills['echo'].usable
    assert list(_catalog(tmp_path, exclude = str(tmp_path / 'skills' / 'beta')).skills()) == ['echo']
