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

""" The files of a skill : its files (the caches and the hidden files left out), its version, the skills of a folder,
a folder replaced at once, the difference of two folders. """

import os

from models.nlu.tools.skills import content_version, copy_skill, folder_diff, replace_folder, skill_files, skill_names
from models.nlu.tools.skills.files import manifest_names

from ._helpers import write_skill

def test_the_files_of_a_skill(tmp_path):
    folder = write_skill(tmp_path, 'echo')
    (folder / '__pycache__').mkdir()
    (folder / '__pycache__' / 'skill.cpython-312.pyc').write_bytes(b'x')
    (folder / '.env').write_text('KEY=1')
    assert [rel for rel, _ in skill_files(str(folder))] == ['SKILL.md', 'skill.py', os.path.join('tests', 'test_skill.py')]
    version = content_version(str(folder))
    assert len(version) == 12 and version == content_version(str(folder), [rel for rel, _ in skill_files(str(folder))])

def test_the_skills_of_a_folder(tmp_path):
    for name in ('echo', '_archived', 'beta', 'shout'): write_skill(tmp_path, name)
    (tmp_path / 'notes').mkdir()
    assert skill_names(str(tmp_path), exclude = str(tmp_path / 'beta')) == ['echo', 'shout']
    assert skill_names(str(tmp_path / 'missing')) == [] and skill_names(None) == []

def test_replace_folder_and_folder_diff(tmp_path):
    source = write_skill(tmp_path / 'a', 'echo')
    target = tmp_path / 'b' / 'echo'
    target.parent.mkdir()
    replace_folder(str(source), str(target))
    assert (target / 'skill.py').read_text() == (source / 'skill.py').read_text()
    (source / 'skill.py').write_text('x = 1\n')
    diff = folder_diff(str(target), str(source))
    assert '--- a/skill.py' in diff and '+x = 1' in diff
    replace_folder(str(source), str(target))
    assert (target / 'skill.py').read_text() == 'x = 1\n' and sorted(os.listdir(tmp_path / 'b')) == ['echo']
    assert folder_diff(None, str(source), max_chars = 10).endswith('[…]\n')

def test_a_copy_holds_the_files_of_the_skill_only(tmp_path):
    """ A copy is what `skill_files` lists (what a review shows, what its version hashes) : never a cache nor a hidden
        file or folder """
    source = write_skill(tmp_path / 'a', 'echo')
    (source / '__pycache__').mkdir()
    (source / '__pycache__' / 'skill.cpython-312.pyc').write_bytes(b'x')
    (source / 'tests' / 'old.pyc').write_bytes(b'x')
    (source / '.env').write_text('KEY=secret')
    (source / '.venv' / 'lib').mkdir(parents = True)
    (source / '.venv' / 'lib' / 'x.py').write_text('x = 1')
    copy_skill(str(source), str(tmp_path / 'b'))
    copied = [rel for rel, _ in skill_files(str(tmp_path / 'b'))]
    assert copied == [rel for rel, _ in skill_files(str(source))] and 'skill.py' in copied
    assert sorted(os.listdir(tmp_path / 'b')) == ['SKILL.md', 'skill.py', 'tests']
    assert content_version(str(tmp_path / 'b')) == content_version(str(source))

def test_the_names_given_by_the_manifests(tmp_path):
    """ The name of each valid `SKILL.md` (the name of its folder), the others left out """
    write_skill(tmp_path, 'echo')
    write_skill(tmp_path, 'shout', text = '---\nname: other\ndescription: x\n---\n')
    (tmp_path / 'bad').mkdir()
    (tmp_path / 'bad' / 'SKILL.md').write_text('no front matter', encoding = 'utf-8')
    assert manifest_names(str(tmp_path)) == ['echo'] and manifest_names(str(tmp_path / 'missing')) == []
