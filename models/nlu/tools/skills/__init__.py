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
    The **skills** of an agent : small Python functions written outside of the engine, in a folder of their own (a
    `SKILL.md` manifest, a `skill.py`, its tests), offered to the model as tools and run in an environment of their
    own, never in the process of the model.

        - `manifest.py`     : the `SKILL.md` of a skill (`SkillManifest`), its name (a Python identifier)
        - `files.py`        : the files of a skill, its version, the difference of two folders
        - `runner.py`       : the code run in the environment of the skills (standard library only, launched by its
                              path) : `describe`, `call`, `test`
        - `execution.py`    : `SkillRunner`, the processes of the runner (isolated, bounded, the declared secrets only)
        - `catalog.py`      : `SkillCatalog`, the skills of a folder, their versions and descriptions
        - `dates.py`        : the days and periods of the skills, written by the model as spoken
        - `tool.py`         : `SkillTool`, a skill as a versioned `Tool`
        - `library.py`      : `SkillLibrary`, the skills of an agent (their folders, their runner, their catalog, the
                              installation of a skill, the folders of the workshops), and `SkillOffer`, the skills of a
                              turn

    The atelier writing the skills (e.g. `create_skill`) is not part of the runtime : a tool of the application, named by
    its configuration (see `tools.registry`).
"""

from .manifest import (
    MANIFEST, NAME_RE, RESERVED, SkillError, SkillManifest, check_name, parse_manifest, read_manifest, reserved_names
)
from .files import content_version, copy_skill, folder_diff, replace_folder, skill_files, skill_names
from .execution import RUNNER, SkillRunner
from .dates import types_note
from .catalog import SkillCatalog, SkillEntry
from .tool import SkillTool, annotation_of, call_text, date_kinds, signature_of
from .library import (
    ACTIVE, BETA, CACHE_DIR, SKILL_FAMILY, SOURCE_OPTIONS, SkillLibrary, SkillOffer, beta_key, relocated_source, skills_folders, source_options
)
