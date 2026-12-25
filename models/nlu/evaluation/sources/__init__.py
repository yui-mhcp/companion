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
    Scenario sources and selection.

    - the **hand-authored corpus** (`DirectorySource`) : a YAML tree whose path is the id
      (`{root}/en/qa/name.yaml` -> `en.qa.name`) ;
    - **registered sources** (external benchmark adapters) : any non-`_` module of this package
      defining a `Source` subclass with a `name` — auto-registered, like axes / scorers.

    `load_scenarios` resolves a selection : a selector whose first segment names a registered
    source goes to it, every other one to the corpus tree.
"""

import os

from utils.generic_utils import import_submodules

from ..scenario import Scenario, parse_scenario, normalize_selectors, match_selectors
from .source import Source
from .directory import DirectorySource

DEFAULT_SCENARIOS_DIR   = os.path.join('benchmarks', 'scenarios')

_sources = {}

for module in import_submodules(__package__):
    for v in vars(module).values():
        if isinstance(v, type) and issubclass(v, Source) and v.name:
            _sources[v.name] = v


def get_source(name):
    if name not in _sources:
        raise KeyError('The source {} does not exist. Available sources : {}'.format(
            name, tuple(sorted(_sources))
        ))
    return _sources[name]


def get_sources():
    return dict(_sources)


def load_scenarios(scenarios = None, *, root = DEFAULT_SCENARIOS_DIR, source_options = None):
    """
        Resolves a scenario selection and returns the scenarios **sorted by id**.

        Arguments :
            - scenarios : what to load
                - `None` (default)  : every hand-authored scenario of `root`
                - a selector (`str`) or a `list` of selectors (union) : `'en'`, `'en.qa'`,
                  `['en.qa', 'fr.chat']`, `'longmemeval'` (a registered source)
                - `Scenario`s / raw scenario `dict`s (possibly mixed with selectors in a `list`)
                  are taken as is (programmatic use, tests)
            - root  : the hand-authored corpus directory
            - source_options    : `{source_name : kwargs}` given to the registered sources
        Return :
            - scenarios : `list` of `Scenario`, sorted by id

        A selector matching no scenario raises (most likely a typo), as do duplicate ids.
    """
    if isinstance(scenarios, (Scenario, dict)): scenarios = [scenarios]

    loaded, selectors = [], scenarios
    if isinstance(scenarios, (list, tuple)):
        loaded = [
            s if isinstance(s, Scenario) else parse_scenario(s)
            for s in scenarios if isinstance(s, (Scenario, dict))
        ]
        selectors = [s for s in scenarios if not isinstance(s, (Scenario, dict))]
        # only already-built scenarios : nothing to select
        if loaded and not selectors: return _finalize(loaded)

    selectors = normalize_selectors(selectors)
    if selectors is None:
        loaded.extend(DirectorySource(root).load(None))
    else:
        by_source, tree = {}, []
        for selector in selectors:
            name = selector.split('.', 1)[0]
            if name in _sources:    by_source.setdefault(name, []).append(selector)
            else:                   tree.append(selector)

        selected = []
        for name, source_selectors in sorted(by_source.items()):
            source = _sources[name](** ((source_options or {}).get(name, None) or {}))
            selected.extend(source.load(tuple(source_selectors)))
        if tree:
            selected.extend(DirectorySource(root).load(tuple(tree)))

        unmatched = [
            selector for selector in selectors
            if not any(match_selectors(s.id, (selector, )) for s in selected)
        ]
        if unmatched:
            raise ValueError('These selectors match no scenario : {} (root : {})'.format(unmatched, root))

        loaded.extend(selected)

    return _finalize(loaded)


def _finalize(scenarios):
    """ Sorts by id (deterministic play order) and rejects duplicate ids """
    scenarios = sorted(scenarios, key = lambda s: s.id)

    ids = [s.id for s in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate scenario ids : {}'.format(
            sorted(i for i in set(ids) if ids.count(i) > 1)
        ))
    return scenarios
