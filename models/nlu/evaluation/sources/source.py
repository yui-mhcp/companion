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

import logging

from ..scenario import Scenario, parse_scenario, match_selectors

logger = logging.getLogger(__name__)


class Source:
    """
        A provider of scenarios — the extension point for external benchmarks (LongMemEval,
        LoCoMo, ...) : an adapter converts its dataset into the scenario format (multi-session
        timestamped history, possibly `scripted`, + anchored evaluations), so the runner and the
        scorers never know where a scenario comes from.

        Sources are auto-registered by package scan (see `sources/__init__.py`) under their
        `name`, which is also the **namespace** of the scenarios they produce : every id is
        `{name}.{...}`, so that `run(scenarios = 'longmemeval')` (or `'longmemeval.temporal'`)
        routes to it. A registered source is only loaded when a selector names it explicitly —
        never by the default "everything" selection (external benchmarks are large).

        `options` are the per-source keyword arguments given to `run(source_options = {name :
        {...}})` (dataset path, variant, sampling, ...).

        Subclasses implement `iter_scenarios` (raw `dict`s or `Scenario`s) and set `lang` when
        the whole dataset shares one language (applied to the scenarios that declare none) ;
        they may override `load` to avoid building unselected scenarios.
    """

    name    = None
    lang    = None

    def __init__(self, ** options):
        self.options = options

    def iter_scenarios(self):
        """ Yields every scenario of the source, as `Scenario` or raw scenario `dict` """
        raise NotImplementedError()

    def load(self, selectors = None):
        """ The source scenarios matching `selectors` (normalized, see `normalize_selectors`) """
        scenarios = []
        for item in self.iter_scenarios():
            scenario = item if isinstance(item, Scenario) else parse_scenario(
                item, lang = None if item.get('lang', None) else self.lang
            )
            if self.name and not match_selectors(scenario.id, (self.name, )):
                raise ValueError('Source {} produced the scenario {} outside of its namespace'.format(
                    self.name, scenario.id
                ))
            if match_selectors(scenario.id, selectors):
                scenarios.append(scenario)
        return scenarios
