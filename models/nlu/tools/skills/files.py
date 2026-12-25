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
    The **files of a skill** : what belongs to it (`skill_files` : the caches of python and pytest never, nor a hidden
    file), its version (`content_version`), the skills of a folder (`skill_names`, `manifest_names`), a skill copied
    with its files only (`copy_skill`) or a folder replaced at once (`replace_folder`), the difference of two folders
    (`folder_diff`) — what is installed is what was reviewed.
"""

import os
import shutil
import difflib
import hashlib
import tempfile

from .manifest import MANIFEST, SkillError, read_manifest

# the files never part of a skill : the caches of python and pytest
IGNORED_DIRS    = ('__pycache__', '.pytest_cache')
IGNORED_EXT     = ('.pyc', '.pyo')

def skill_files(folder):
    """ `[(relative path, stat)]` of the files of the skill in `folder`, in order """
    files = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not d.startswith('.'))
        for name in sorted(names):
            if name.startswith('.') or name.endswith(IGNORED_EXT): continue
            path = os.path.join(root, name)
            try:
                files.append((os.path.relpath(path, folder), os.stat(path)))
            except OSError:
                continue
    return files

def content_version(folder, files = None):
    """ The version of the skill in `folder` : the hash of its files (their paths and contents), 12 hex digits """
    digest = hashlib.sha256()
    for rel in files if files is not None else [rel for rel, _ in skill_files(folder)]:
        digest.update(rel.encode('utf-8') + b'\0')
        with open(os.path.join(folder, rel), 'rb') as file:
            digest.update(file.read())
        digest.update(b'\0')
    return digest.hexdigest()[: 12]

def skill_names(root, *, exclude = None):
    """ The names of the skills of the folder `root` (its sub-folders holding a `SKILL.md`, the hidden ones, those
        starting with `_` and the folder `exclude` left out), in order — never read """
    if not root or not os.path.isdir(root): return []
    return sorted(
        name for name in os.listdir(root)
        if not name.startswith(('.', '_')) and os.path.join(root, name) != exclude
        and os.path.isfile(os.path.join(root, name, MANIFEST))
    )

def manifest_names(root):
    """ The names the `SKILL.md` of the skills of the folder `root` give (an unreadable one left out), read without
        describing them """
    names = []
    for folder in skill_names(root):
        try:
            names.append(read_manifest(os.path.join(root, folder)).name)
        except SkillError:
            continue
    return names

def copy_skill(source, target):
    """ The skill of `source` copied to `target` (a new folder) : its files only (`skill_files`), never its caches
        nor a hidden file """
    shutil.copytree(source, target, ignore = _not_skill_files)

def replace_folder(source, target):
    """ `target` replaced by a copy of `source` : the copy made beside it, then renamed (the previous one moved aside
        first, then removed) — a reader sees the old skill or the new one, never a part """
    parent = os.path.dirname(os.path.abspath(target))
    base   = os.path.basename(target)
    staged = tempfile.mkdtemp(prefix = '.{}.new-'.format(base), dir = parent)
    os.rmdir(staged)
    copy_skill(source, staged)
    previous = None
    if os.path.exists(target):
        previous = tempfile.mkdtemp(prefix = '.{}.old-'.format(base), dir = parent)
        os.rmdir(previous)
        os.rename(target, previous)
    os.rename(staged, target)
    if previous is not None: shutil.rmtree(previous, ignore_errors = True)

def folder_diff(before, after, *, max_chars = None):
    """ The unified difference of the files of the skills in `before` (`None` : none, a new skill) and `after`, bounded
        to `max_chars` (cut with a note) """
    def files(folder):
        if not folder or not os.path.isdir(folder): return {}
        return {rel : os.path.join(folder, rel) for rel, _ in skill_files(folder)}

    old, new = files(before), files(after)
    chunks = []
    for rel in sorted(set(old) | set(new)):
        a, b = read_text(old.get(rel, None)), read_text(new.get(rel, None))
        if a == b: continue
        chunks.extend(difflib.unified_diff(
            a.splitlines(keepends = True), b.splitlines(keepends = True),
            fromfile = 'a/' + rel if rel in old else '/dev/null', tofile = 'b/' + rel if rel in new else '/dev/null'
        ))
    text = ''.join(line if line.endswith('\n') else line + '\n' for line in chunks)
    if max_chars and len(text) > max_chars: text = text[: max_chars] + '\n[…]\n'
    return text

def _not_skill_files(folder, names):
    """ The entries of `folder` a copy of a skill leaves out (the `ignore` of `shutil.copytree`) : those `skill_files`
        never lists """
    return {
        name for name in names if name.startswith('.') or name in IGNORED_DIRS or (
            name.endswith(IGNORED_EXT) and not os.path.isdir(os.path.join(folder, name))
        )
    }

def read_text(path):
    """ The text of the file `path` (`''` : none, `[binary]` : not a text) """
    if path is None: return ''
    try:
        with open(path, encoding = 'utf-8') as file:
            return file.read()
    except (OSError, UnicodeDecodeError):
        return '[binary]\n'
