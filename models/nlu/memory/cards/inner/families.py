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
    The families of cards of the inner conversations of an agent (the inner conversations opened by its tools) : each
    tool opening an inner conversation declares its family (`InnerPolicy.family` : `{name, kind, description, cap,
    name_bonus, index}`), a namespace of roots (`{family}-{inner_id}`, one root per inner conversation), and the agent keeps
    every family declared so far — an agent level registry, persisted in `{directory}/memory/inner_families.json` (in
    memory for an agent without directory) :

        - `declare_families(directory, families)` : adds or describes again the families (a family is never removed :
          its cards stay in the stores), whether the registry changed ;
        - `declared_families(directory)` : the declared families, in the order of their names.

    The memory of the cards reads them : its writing passes never write them (the root of an inner conversation
    excepted, by its own pass), its reader reads them like any card.
"""

import os
import threading

from utils import dump_json, load_json

FAMILIES_FILE   = 'inner_families.json'
MEMORY_DIR      = 'memory'

# the label of the single entry of the index standing for the cards of a family (a `str` or `{lang : text}`), else they
# are listed like any card
INDEX_KEY   = 'index'

# the keys of the description of a family (`INDEX_KEY` aside, see `CardFamily`)
SPEC_KEYS   = ('name', 'kind', 'description', 'cap', 'name_bonus', INDEX_KEY)

_families   = {}
_lock       = threading.Lock()

def declare_families(directory, families):
    """ Declares `families` (`[{name, ...}]`) to the agent `directory` : whether the registry changed (then persisted) """
    if not families: return False
    with _lock:
        declared = _load(directory)
        changed  = False
        for spec in families:
            spec = check_spec(spec)
            if declared.get(spec['name'], None) != spec:
                declared[spec['name']] = spec
                changed = True
        if changed and directory:
            os.makedirs(os.path.dirname(_path(directory)), exist_ok = True)
            dump_json(_path(directory), {'families' : [declared[name] for name in sorted(declared)]}, atomic = True)
        return changed

def declared_families(directory):
    """ `[{name, ...}]` : the families declared to the agent `directory`, in the order of their names """
    with _lock:
        declared = _load(directory)
        return [dict(declared[name]) for name in sorted(declared)]

def release_families(directory):
    """ Forgets the registry of `directory` (read again from the disk at its next use) """
    with _lock:
        _families.pop(_key(directory), None)

def check_spec(spec):
    """ The description of a family (a name, or `{name, ...}`), its unknown keys refused (`ValueError`) """
    if isinstance(spec, str): spec = {'name' : spec}
    if not isinstance(spec, dict) or not isinstance(spec.get('name', None), str):
        raise ValueError('A family of an inner conversation is a name or `{{name, ...}}`, got {!r}'.format(spec))
    unknown = set(spec) - set(SPEC_KEYS)
    if unknown: raise ValueError('Unknown key(s) of a family of an inner conversation : {}'.format(sorted(unknown)))
    return {key : spec[key] for key in SPEC_KEYS if spec.get(key, None) is not None}

def _load(directory):
    """ The registry of `directory` (under the lock), read from the disk at its first use """
    key = _key(directory)
    if key not in _families:
        data = load_json(_path(directory), default = {}) if directory else {}
        _families[key] = {spec['name'] : spec for spec in (data or {}).get('families', None) or []}
    return _families[key]

def _key(directory):
    return os.path.abspath(directory) if directory else None

def _path(directory):
    return os.path.join(directory, MEMORY_DIR, FAMILIES_FILE)
