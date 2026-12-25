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
    The **manifest** of a skill : the YAML front matter of its `SKILL.md` (the format of the Agent Skills, our fields
    under `metadata`), then its documentation :

    ```yaml
    ---
    name: get_weather
    description: Current weather and forecast for a place.
    metadata:
      kind: native
      description_fr: La météo actuelle et les prévisions d'un lieu.
      entry: skill.py:get_weather
      display: skill.py:display
      examples: [Il fera beau demain à Lyon ?]
      permissions: {network: [api.open-meteo.com], secrets: []}
      dependencies: [requests>=2.31]
    ---
    ```

    The name of a skill is a Python identifier in lowercase (`NAME_RE`), the name of its folder and of the tool the agent
    calls ; the names of the tools of the agent are refused (`reserved_names` : `RESERVED`, and the names of the registered
    tools). `display` (optional) is the function giving the view of a result, shown to the people beside the conversation
    (`View.from_dict` of `tools/views.py`). The other keys of `metadata` are ignored.
"""

import os
import re

from dataclasses import dataclass
from typing import Optional, Tuple

MANIFEST    = 'SKILL.md'
NATIVE      = 'native'
KINDS       = (NATIVE, )

NAME_RE     = re.compile(r'^[a-z][a-z0-9_]{0,63}$')
ENTRY_RE    = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*\.py:[A-Za-z_][A-Za-z0-9_]*$')
# the names of the tools of the memories and of the inner conversations, and the folder of the workshops : never the
# name of a skill (the atelier of the skills refuses them when its skill is written, where the model would only leave
# out the skill a tool shadows) — nor the name of a registered tool (`reserved_names`)
RESERVED    = frozenset((
    'read', 'open', 'search', 'write', 'edit', 'finish', 'abandon', 'before', 'after', 'plan', 'reschedule', 'cancel',
    'theme', 'beta'
))

class SkillError(Exception):
    """ A skill that cannot be used or installed : `code` (e.g. `name`, `manifest`, `tests`), its `message`, and the
        json-able `details` of the failure (e.g. `{skill, output}` of failed tests) """
    def __init__(self, code, message, ** details):
        super().__init__(code, message)
        self.code       = code
        self.message    = message
        self.details    = details

    def __str__(self):
        return '{} : {}'.format(self.code, self.message)

@dataclass(frozen = True)
class SkillManifest:
    """ The manifest of a skill (see the module docstring) : `body` is the documentation after the front matter """
    name    : str
    description : str
    description_fr  : Optional[str]     = None
    kind    : str   = NATIVE
    entry   : str   = None
    display : Optional[str]     = None
    examples    : Tuple[str, ...]   = ()
    network : Tuple[str, ...]   = ()
    secrets : Tuple[str, ...]   = ()
    dependencies    : Tuple[str, ...]   = ()
    body    : str   = ''

    def get_description(self, lang = 'en'):
        """ Its description in `lang` (the French one when given, else the standard one) """
        return self.description_fr if lang == 'fr' and self.description_fr else self.description

def check_name(name):
    """ Raises a `SkillError` (`name`) for a name that is not the name of a skill """
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise SkillError('name', 'the name of a skill is a Python identifier in lowercase (`{}`), got {!r}'.format(
            NAME_RE.pattern, name
        ))
    if name in reserved_names():
        raise SkillError('name', '{!r} is the name of a tool of the agent'.format(name))

def reserved_names():
    """ The names no skill may take : `RESERVED` and the names of the registered tools (see `tools.registry`) """
    from ..registry import registered_names
    return RESERVED | registered_names()

def read_manifest(folder):
    """ The `SkillManifest` of the skill in `folder` — a `SkillError` when it is missing or invalid """
    path = os.path.join(folder, MANIFEST)
    try:
        with open(path, encoding = 'utf-8') as file:
            text = file.read()
    except OSError as e:
        raise SkillError('manifest', 'cannot read {} : {}'.format(MANIFEST, e))
    return parse_manifest(text, folder = os.path.basename(os.path.normpath(folder)))

def parse_manifest(text, *, folder = None):
    """ The `SkillManifest` of the text of a `SKILL.md` (its name must be `folder`, when given) """
    import yaml

    header, body = split_front_matter(text)
    try:
        data = yaml.safe_load(header) if header is not None else None
    except yaml.YAMLError as e:
        raise SkillError('manifest', 'the front matter is not valid YAML : {}'.format(e))
    if not isinstance(data, dict): raise SkillError('manifest', 'the front matter is missing')

    name = data.get('name', None)
    check_name(name)
    if folder is not None and name != folder:
        raise SkillError('name', 'the name {!r} is not the name of its folder {!r}'.format(name, folder))
    description = _text(data.get('description', None))
    if not description: raise SkillError('manifest', 'the `description` is missing')

    metadata = data.get('metadata', None) or {}
    if not isinstance(metadata, dict): raise SkillError('manifest', '`metadata` is a mapping')
    kind = metadata.get('kind', NATIVE)
    if kind not in KINDS: raise SkillError('kind', 'the kind {!r} is not supported (one of {})'.format(kind, KINDS))
    entry = metadata.get('entry', None) or 'skill.py:{}'.format(name)
    if not isinstance(entry, str) or not ENTRY_RE.match(entry):
        raise SkillError('manifest', 'the `entry` is `file.py:function`, got {!r}'.format(entry))
    display = metadata.get('display', None)
    if display is not None and (not isinstance(display, str) or not ENTRY_RE.match(display)):
        raise SkillError('manifest', 'the `display` is `file.py:function`, got {!r}'.format(display))
    permissions = metadata.get('permissions', None) or {}
    if not isinstance(permissions, dict): raise SkillError('manifest', '`permissions` is a mapping')

    return SkillManifest(
        name    = name,
        description = description,
        description_fr  = _text(metadata.get('description_fr', None)),
        kind    = kind,
        entry   = entry,
        display = display,
        examples    = _texts(metadata.get('examples', None), 'examples'),
        network = _texts(permissions.get('network', None), 'permissions.network'),
        secrets = _texts(permissions.get('secrets', None), 'permissions.secrets'),
        dependencies    = _texts(metadata.get('dependencies', None), 'dependencies'),
        body    = body.strip()
    )

def split_front_matter(text):
    """ `(front matter, body)` of a markdown text (`None` : no front matter) """
    lines = text.lstrip('﻿').split('\n')
    if not lines or lines[0].strip() != '---': return None, text
    for i, line in enumerate(lines[1 :], start = 1):
        if line.strip() == '---': return '\n'.join(lines[1 : i]), '\n'.join(lines[i + 1 :])
    return None, text

def _text(value):
    return ' '.join(str(value).split()) if value is not None and str(value).strip() else None

def _texts(value, key):
    if value is None: return ()
    if isinstance(value, str): value = [value]
    if not isinstance(value, (list, tuple)): raise SkillError('manifest', '`{}` is a list'.format(key))
    return tuple(text for text in (_text(item) for item in value) if text)
