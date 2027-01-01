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
    `CardMemoryReorganizer` : the **reorganizer face** of the `cards` memory — the third and last step of a card over its
    cap, after the grouping without LLM and the rethemer (`themer/face.py`) : its lines spread among the cards of its
    family (`CardReorganizer`, about a hundred short questions). Off by default (`reorganizer = False`), inert without
    rethemer, without writer or without embedder.

    **The queue is derived from the stores**, one scope at a time like the one of the rethemer (`write_scopes`), as a source
    of the scheduler (`REORGANIZER_PRIORITY` : once every unit of the conversation is written, before the gate). A card is
    due once the rethemer has nothing left to do for it : a pinned card (never rethemed), or a card its last decision left
    over its cap. The cards of the documents and those of an inner conversation are left out (`reorganize_blocked`). A card
    decided is tried again as an `unthemable` one is (`ThemeLog.due`, its own log : `ReorganizeLog`).

    **It never makes anyone wait** : the job runs between the turns only (a card due during a turn waits for its end,
    `MemoryList.after_turn`), it stops between two questions when a turn starts,
    when the session closes or when the agent is handed over (`_must_stop`), and goes on later with the answers it already
    has. Without executor the jobs run inline : never stopped.

    **The commit** is the one of the rethemer (`commit_themes`), under the unit `reorganize:{name}@{version}`. A card brought
    back under its cap may be rethemed again at its next overflow (`relieved`).

    Observability (`surface`) : `cards_reorganize` (the last decision of the memory).
"""

import logging

from functools import partial

from ..base import CardMemoryBase, owner_directories
from ..options import task_kwargs
from ..scheduler import REORGANIZER_PRIORITY
from ..space import LayerSet
from ..special import pinned_names
from ..store.store import CardStore
from ..themer.log import GROWTH, THEMED
from ..themer.task import theme_key
from .log import ReorganizeLog
from .task import CardReorganizer, ReorganizeResult, reorganize_key

logger = logging.getLogger(__name__)

# the kwargs of the writer the reorganizer takes by default
_INHERITED  = ('model', 'lang', 'agent_name')

class CardMemoryReorganizer(CardMemoryBase):
    """
        Arguments :
            - reorganizer   : the kwargs of the `CardReorganizer` (`k`, `k_all`, `examples`, `max_new_tokens`, `max_rounds`,
              and by default the `model`, `lang` and `agent_name` of the writer), `False` : no reorganizer
            - kwargs    : see `CardMemoryBase`
    """
    def __init__(self, conv, session, *, reorganizer = False, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.reorganizer_options    = task_kwargs(reorganizer if reorganizer is not None else False)
        self._reorganizer   = None
        self._reorganize_logs   = {}    # `{id(store) : ReorganizeLog}` of the stores written
        self._last_reorganize   = None

    @property
    def reorganizer(self):
        """ The `CardReorganizer` (`None` : off, or inert) """
        if self._reorganizer is None and self.reorganizer_options is not None and self.themer is not None and self._embedder is not None:
            inherited = {key : self.writer_kwargs[key] for key in _INHERITED if key in self.writer_kwargs}
            self._reorganizer = CardReorganizer(** {
                ** inherited, 'slug_length' : self.grouping_options['slug_length'], 'min_lines' : self.grouping_options['min_lines'],
                ** self.reorganizer_options
            })
        return self._reorganizer

    ##############################
    #           Events           #
    ##############################

    def on_turn_end(self, turn):
        super().on_turn_end(turn)
        # what a close interrupted goes on after the first turn of the next session
        if self.reorganizer is not None: self.scheduler.pump()

    ##############################
    #            Jobs            #
    ##############################

    def unit_sources(self):
        sources = super().unit_sources()
        if self.reorganizer is not None and self.card_max_tokens is not None:
            sources = sources + [(REORGANIZER_PRIORITY, self._next_reorganize_job)]
        return sources

    def reorganize_log_of(self, store):
        """ The `ReorganizeLog` of a store the conversation writes (its own, or the one of a layer) """
        store = store.own
        if id(store) not in self._reorganize_logs: self._reorganize_logs[id(store)] = ReorganizeLog.open(store)
        return self._reorganize_logs[id(store)]

    def relieved(self, name, store):
        if self.reorganizer_options is None: return super().relieved(name, store)
        last = self.reorganize_log_of(store).last(name)
        return (last.get('t', None) or 0.) if last is not None and last['outcome'] == THEMED else None

    def _next_reorganize_job(self):
        """ `(key, job, callback)` of the next card to reorganize (`None` : none), see the module docstring """
        if self.handing_over or (self.memories is not None and self.memories.hurried): return None
        for scope in self.write_scopes():
            log = self.reorganize_log_of(scope.store)
            for name, tokens in scope.over().items():
                key = reorganize_key(name, scope.version(name))
                if key in self.scheduler.failed or self.reorganize_blocked(name) or not self._themer_done(scope, name, tokens): continue
                if not log.due(name, key, tokens, GROWTH): continue
                if self._must_stop():
                    # a turn is in progress : the job would stop at once, it is launched at the end of the turn
                    self.memories.after_turn(self.scheduler.pump)
                    return None
                if not log.claim(name, key): continue
                logger.debug('[cards] Reorganizing {} in {} ({} tokens, over its cap)'.format(name, scope, tokens))
                job = self.reorganizer.job(
                    name, scope.view, model = self.model, embedder = self.embedder, lang = self.lang, agent = self.agent,
                    holder = scope.store, stop = self._must_stop
                )
                return key, job, partial(self._receive_reorganize, scope, name, key)
        return None

    def _themer_done(self, scope, name, tokens):
        """ Whether the rethemer has nothing left to do for the card `name` : pinned, or its last decision left it over its cap """
        if name in pinned_names(): return True
        log = self.theme_log_of(scope.store)
        if log.last(name) is None or log.in_flight(name): return False
        return not log.due(name, theme_key(name, scope.version(name)), tokens, GROWTH, relieved = self.relieved(name, scope.store))

    def _must_stop(self):
        """ Whether the job in progress has to stop (read by its worker) """
        memories = self.memories
        if memories is None or memories.executor is None: return False
        return memories.in_turn or memories.hurried or self.handing_over

    def _receive_reorganize(self, scope, name, key, result):
        """ The job of the card `name` is done : committed then journaled (`None` : it failed ; interrupted : it goes on
            later) """
        log = self.reorganize_log_of(scope.store)
        log.release(name, key)
        if result is None:
            logger.error('[cards] The reorganizer of {} failed : skipped until the next load'.format(key))
        elif not result.interrupted:
            self._last_reorganize = self.commit_themes(scope, result, log) or self._last_reorganize

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        """ The decisions missing from the store committed again (no LLM call, once per log) """
        super().load()
        if self.reorganizer_options is None: return
        for scope in self.write_scopes(): self.recommit_themes(self.reorganize_log_of(scope.store), scope, ReorganizeResult)

    def save(self):
        super().save()
        for log in self._reorganize_logs.values(): log.save()

    def surface(self):
        surface = super().surface()
        if self.reorganizer_options is None: return surface
        last = self._last_reorganize
        return {** surface, 'cards_reorganize' : {
            'card' : last['card'], 'version' : last['version'], 'outcome' : last['outcome'], 'tokens_after' : last['tokens_after'],
            'numbered' : last['numbered'], 'moved' : len(last['operation']['data']['lines']) if last['operation'] else 0,
            'questions' : len(last['asked']), 'latency' : last['latency']
        } if last is not None else None}

    def get_config(self):
        return {
            ** super().get_config(), 'reorganizer' : dict(self.reorganizer_options) if self.reorganizer_options is not None else False
        }

    @classmethod
    def release_directory(cls, directory):
        """ Forgets the logs of the reorganizer of the stores of `directory` """
        stores = [store for owner in owner_directories(directory) if (store := CardStore.opened(owner)) is not None]
        for store in stores + LayerSet.opened_stores(directory): ReorganizeLog.release_store(store)
        super().release_directory(directory)
