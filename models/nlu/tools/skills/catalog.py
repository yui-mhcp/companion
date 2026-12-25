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
    `SkillCatalog` : the skills of a folder — a skill is a sub-folder holding a `SKILL.md` (see `manifest.py`), the
    sub-folders whose name starts with `.` or `_` and the folder `exclude` (e.g. the folder of the workshops, when it
    lies inside) excepted. The skills of another folder (`skills(folder)`, e.g. the folder of a workshop) are marked as
    being written (`SkillEntry.beta`).

    **The scan** (`skills`) walks the files of each skill (a handful) : a skill whose files did not change (their paths,
    sizes and modification times) is kept as is. A changed one is read again : its manifest, its **version** (a hash of
    its content : what a turn records, valid before any commit) and its description by the runner (cached by version,
    in memory and in `{cache_dir}/describe.json`). A skill that cannot be used (an invalid manifest, a function the
    runner cannot describe) is kept with its `error` : it is never offered.

    **The vectors** of the texts of a skill (`vectors`) are computed once per version and embedding model.
"""

import os
import json
import logging
import threading

from dataclasses import dataclass, field

from .execution import SkillRunner
from .files import content_version, skill_files, skill_names
from .manifest import SkillError, read_manifest

logger = logging.getLogger(__name__)

DESCRIBE_FILE   = 'describe.json'

@dataclass
class SkillEntry:
    """ A skill of a catalog : its `folder`, its `manifest`, its `version`, its `description` by the runner, its `error`
        (`None` : usable), whether it is being written (`beta`) """
    name    : str
    folder  : str
    manifest    : object    = None
    version : str   = None
    description : dict  = None
    error   : str   = None
    beta    : bool  = False
    fingerprint : tuple = field(default = (), repr = False)

    @property
    def usable(self):
        return self.error is None and self.manifest is not None and self.description is not None

class SkillCatalog:
    """
        Arguments :
            - directory : the folder of the skills
            - runner    : the `SkillRunner` describing them (default : one with the python of this process)
            - cache_dir : where the descriptions are cached (`None` : in memory only)
            - exclude   : a folder of `directory` never scanned as a skill (`None` : none)
    """
    def __init__(self, directory, *, runner = None, cache_dir = None, exclude = None):
        self.directory  = os.path.abspath(os.path.expanduser(directory))
        self.runner     = runner or SkillRunner()
        self.cache_dir  = cache_dir
        self.exclude    = os.path.abspath(exclude) if exclude else None

        self._entries   = {}        # `{folder : SkillEntry}` : the last scan of each folder
        self._described = None      # `{version : description}` (read from the cache at the first use)
        self._vectors   = {}        # `{(version, model, texts) : vectors}`
        self._lock      = threading.RLock()

    def __repr__(self):
        return '<SkillCatalog {}>'.format(self.directory)

    def skills(self, folder = None):
        """ `{name : SkillEntry}` of the skills of `folder` (default : the folder of the catalog, its active skills, else
            skills being written), in the order of their names — the unusable ones included (`SkillEntry.error`) """
        root = os.path.abspath(folder) if folder else self.directory
        beta = root != self.directory
        with self._lock:
            return {
                name : self._entry(os.path.join(root, name), beta = beta)
                for name in skill_names(root, exclude = self.exclude)
            }

    def vectors(self, entry, texts, model, embed):
        """ The vectors of `texts` (the texts of `entry`) for the embedding `model`, computed by `embed(texts)` once per
            version (`None` when the embedding fails) """
        key = (entry.version, model, tuple(texts))
        with self._lock:
            if key in self._vectors: return self._vectors[key]
        try:
            vectors = embed(list(texts))
        except Exception:
            logger.warning('[skills] The texts of {} are not embedded'.format(entry.name), exc_info = True)
            return None
        with self._lock:
            self._vectors[key] = vectors
        return vectors

    def _entry(self, folder, *, beta):
        """ The `SkillEntry` of `folder`, read again when its files changed """
        files = skill_files(folder)
        fingerprint = tuple((rel, stat.st_size, stat.st_mtime_ns) for rel, stat in files)
        entry = self._entries.get(folder, None)
        if entry is not None and entry.fingerprint == fingerprint: return entry

        entry = SkillEntry(name = os.path.basename(folder), folder = folder, beta = beta, fingerprint = fingerprint)
        try:
            entry.manifest = read_manifest(folder)
            entry.version  = content_version(folder, [rel for rel, _ in files])
            entry.description = self._describe(entry)
        except SkillError as e:
            entry.error = str(e)
            logger.warning('[skills] The skill {} is not usable : {}'.format(folder, e))
        self._entries[folder] = entry
        return entry

    def _describe(self, entry):
        """ The description of the function of `entry` by the runner, cached by version """
        described = self._load_described()
        if entry.version in described: return described[entry.version]
        result = self.runner.describe(entry.folder, entry.manifest.entry, display = entry.manifest.display)
        if result.error is not None:
            raise SkillError('describe', '{} : {}'.format(result.error.get('type', None), result.error.get('message', '')))
        description = result.output
        if description.get('name', None) != entry.manifest.entry.split(':', 1)[1]:
            raise SkillError('describe', 'the runner described {!r}'.format(description.get('name', None)))
        described[entry.version] = description
        self._save_described()
        return description

    def _load_described(self):
        if self._described is None:
            self._described = {}
            path = self._described_path()
            if path and os.path.isfile(path):
                try:
                    with open(path, encoding = 'utf-8') as file:
                        self._described = json.load(file) or {}
                except (OSError, ValueError):
                    logger.warning('[skills] The cache {} cannot be read : described again'.format(path))
        return self._described

    def _save_described(self):
        path = self._described_path()
        if not path: return
        try:
            os.makedirs(os.path.dirname(path), exist_ok = True)
            tmp = path + '.tmp'
            with open(tmp, 'w', encoding = 'utf-8') as file:
                json.dump(self._described, file, ensure_ascii = False, indent = 1)
            os.replace(tmp, path)
        except OSError:
            logger.warning('[skills] The cache {} cannot be written'.format(path), exc_info = True)

    def _described_path(self):
        return os.path.join(self.cache_dir, DESCRIBE_FILE) if self.cache_dir else None
