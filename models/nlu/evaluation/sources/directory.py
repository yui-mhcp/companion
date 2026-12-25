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

import os
import logging

from ..scenario import load_scenario, match_selectors, is_lang
from .source import Source

logger = logging.getLogger(__name__)

_EXTENSIONS = ('.yaml', '.yml')


class DirectorySource(Source):
    """
        The hand-authored corpus : a tree of YAML scenarios whose **path is the id** —
        `{root}/en/qa/name.yaml` -> `en.qa.name` — and whose first
        directory, when it is a language code, is the scenario `lang`.

        Entries starting with `_` or `.` are skipped (drafts, templates). Only the selected
        files are parsed : a selection never pays (nor fails on) the rest of the corpus.

        Not registered (no `name`) : it is the default source of `load_scenarios`, which
        routes every selector not naming a registered source to it
    """

    def __init__(self, root, ** options):
        super().__init__(** options)
        self.root = root

    def iter_files(self):
        """ Yields `(scenario_id, filename)` for every scenario file of the tree, sorted """
        if not os.path.isdir(self.root):
            raise ValueError('The scenario directory {} does not exist'.format(self.root))

        for directory, subdirs, files in os.walk(self.root):
            subdirs[:] = sorted(d for d in subdirs if not d.startswith(('_', '.')))
            for f in sorted(files):
                if f.startswith(('_', '.')) or not f.endswith(_EXTENSIONS): continue

                path = os.path.join(directory, f)
                rel  = os.path.relpath(path, self.root)
                yield os.path.splitext(rel)[0].replace(os.path.sep, '.'), path

    def iter_scenarios(self):
        for scenario_id, path in self.iter_files():
            yield self._load(scenario_id, path)

    def load(self, selectors = None):
        return [
            self._load(scenario_id, path) for scenario_id, path in self.iter_files()
            if match_selectors(scenario_id, selectors)
        ]

    @staticmethod
    def _load(scenario_id, path):
        first = scenario_id.split('.', 1)[0]
        return load_scenario(
            path, scenario_id = scenario_id, lang = first if is_lang(first) else None
        )
