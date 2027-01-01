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
    `CardMemoryThemer` : the **rethemer face** of the `cards` memory — the cards still over their cap once grouped get
    finer themes from a background task (`CardThemer`), then the grouping of the commit makes their sub-cards. Inert
    with `themer = False` or without writer.

    **The queue is derived from the stores** : the cards over their cap as the conversation reads them (`over_cap`), one
    scope at a time (`CardMemoryBase.write_scopes` : the lines of the layers the conversation may write, each layer
    alone, then its own lines), as a source of the scheduler (`THEMER_PRIORITY`). A card due is first grouped without LLM
    (`regroup`, the unit `group:{name}@{version}`, tried once per version), the pinned cards too. A card still over its
    cap, but a pinned one (its core stays), is rethemed by one job at a time whatever the conversation
    (`ThemeLog.claim`). It is skipped while `unthemable` (until it grows by `GROWTH`, or until another pass brought it
    back under its cap), while blocked by a face (`theme_blocked`), and once its job failed (until the next `load`). The
    commit of a job takes the next card at once : the queue empties in the background, between the turns too.

    **The commit** : the `theme` operation (`tools/theme.py` : only the themes of the lines change), then the grouping
    of the card, under the unit `theme:{name}@{version}`, in the store of the scope (the version of the card in this
    store). Its decision is journaled at the level of the store (`ThemeLog`) with its `outcome` (`themed` /
    `unthemable`).

    Observability (`surface`) : `cards_theme` (the last decision of the memory).
"""

import logging

from functools import partial

from ..base import CardMemoryBase, owner_directories
from ..decisions import decision_record, needs_commit
from ..options import task_kwargs
from ..scheduler import THEMER_PRIORITY
from ..space import LayerSet
from ..special import pinned_names
from ..store.store import CardStore
from ..writer.prompts import get_prompts as get_writer_prompts
from .log import GROWTH, THEMED, UNTHEMABLE, ThemeLog
from .task import CardThemer, ThemeResult, theme_key

logger = logging.getLogger(__name__)

# the prefix of the unit of a grouping without LLM of a card over its cap : `group:{name}@{version}`
GROUP_PREFIX    = 'group:'

# the kwargs of the writer the rethemer takes by default
_INHERITED  = ('model', 'lang', 'agent_name')

class CardMemoryThemer(CardMemoryBase):
    """
        Arguments :
            - themer    : the kwargs of the `CardThemer` (`max_new_tokens`, `max_rounds`, and by default the `model`, `lang`
              and `agent_name` of the writer), `False` : no rethemer
            - kwargs    : see `CardMemoryBase`
    """
    def __init__(self, conv, session, *, themer = None, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.themer_options = task_kwargs(themer)
        self._themer    = None
        self._theme_logs    = {}    # `{id(store) : ThemeLog}` of the stores written
        self._last_theme    = None
        self._regrouped = set()     # `(scope, unit)` : the units `group:{name}@{version}` already tried

    @property
    def theme_log(self):
        """ The `ThemeLog` of the conversation's own lines """
        return self.theme_log_of(self.store)

    @property
    def themer(self):
        """ The `CardThemer` (`None` : no rethemer, or no writer) """
        if self._themer is None and self.themer_options is not None and self.writer_kwargs is not None:
            inherited = {key : self.writer_kwargs[key] for key in _INHERITED if key in self.writer_kwargs}
            self._themer = CardThemer(** {
                ** inherited, 'slug_length' : self.grouping_options['slug_length'], ** self.themer_options
            })
        return self._themer

    ##############################
    #            Jobs            #
    ##############################

    def unit_sources(self):
        sources = super().unit_sources()
        if self.themer is not None and self.card_max_tokens is not None:
            sources = sources + [(THEMER_PRIORITY, self._next_theme_job)]
        return sources

    def theme_log_of(self, store):
        """ The `ThemeLog` of a store the conversation writes (its own, or the one of a layer) """
        store = store.own
        if id(store) not in self._theme_logs: self._theme_logs[id(store)] = ThemeLog.open(store)
        return self._theme_logs[id(store)]

    def _next_theme_job(self):
        """ `(key, job, callback)` of the next card to retheme (`None` : none), see the module docstring """
        scopes = self.write_scopes()
        if [name for scope in scopes for name in scope.over() if not self.theme_blocked(name) and self._regroup(name, scope)]:
            self.embed_missing()
        for scope in scopes:
            log = self.theme_log_of(scope.store)
            for name, tokens in scope.over().items():
                key = theme_key(name, scope.version(name))
                if name in pinned_names() or key in self.scheduler.failed or self.theme_blocked(name): continue
                if not log.due(name, key, tokens, GROWTH, relieved = self.relieved(name, scope.store)) or not log.claim(name, key): continue
                logger.info('[cards] Retheming {} in {} ({} tokens, over its cap)'.format(name, scope, tokens))
                job = self.themer.job(
                    name, scope.view, model = self.model, lang = self.lang, agent = self.agent, holder = scope.store
                )
                return key, job, partial(self._receive_theme, scope, name, key)
        return None

    def _regroup(self, name, scope):
        """ Groups the card `name` without LLM, as a commit would (e.g. after a change of the caps) : whether it changed.
            Tried once per version of the card """
        card = scope.store.state.cards[name]
        unit = '{}{}@{}'.format(GROUP_PREFIX, name, card.version)
        if (scope.name, unit) in self._regrouped: return False
        self._regrouped.add((scope.name, unit))
        return bool(scope.view.regroup(
            [name], unit = unit, t = card.updated if card.updated is not None else 0.,
            prompts = get_writer_prompts(self.lang, agent = self.themer.agent_name or self.agent), grouping = scope.grouping()
        ))

    def _receive_theme(self, scope, name, key, result):
        """ The job of the card `name` is done : committed then journaled (`None` : it failed) """
        log = self.theme_log_of(scope.store)
        log.release(name, key)
        if result is None:
            logger.error('[cards] The rethemer of {} failed : skipped until the next load'.format(key))
            return
        self._last_theme = self.commit_themes(scope, result, log) or self._last_theme

    def commit_themes(self, scope, result, log):
        """ The `theme` operation of `result` committed in `scope`, then its decision journaled in `log` with its outcome :
            the record (`None` : already journaled) """
        rejected, grouped = self._commit_theme(scope, result)
        card    = scope.view.state.cards.get(result.card, None)
        tokens  = scope.over().get(result.card, None)
        outcome = THEMED if tokens is None else UNTHEMABLE
        if outcome == UNTHEMABLE: logger.warning('[cards] {} stays over its cap ({} tokens) after {}'.format(result.card, tokens, result.unit))
        if tokens is None: tokens = self.card_tokens(card, scope.view.state) if card is not None else 0
        record  = decision_record(result, rejected, grouped, tokens_after = tokens, outcome = outcome)
        self.embed_missing()
        return record if log.journal(record) else None

    def _commit_theme(self, scope, result):
        """ The commit of a decision : its operation, then the grouping of the card (`([], [])` : nothing to commit) """
        if result.operation is None: return [], []
        prompts = get_writer_prompts(result.lang, agent = result.agent)
        state   = scope.view.state
        current = scope.store.state.cards.get(result.card, None)
        t       = max(t for t in (result.t, current.updated if current is not None else None, 0.) if t is not None)
        return scope.view.commit(
            [scope.held(result.operation)], unit = result.unit, t = t, base = state, prompts = prompts, shown = {},
            grouping = scope.grouping()
        )

    def recommit_themes(self, log, scope, result_class):
        """ The decisions of `log` missing from the store of `scope` committed again (no LLM call, once per log) """
        if log.resumed: return
        log.resumed = True
        for record in log.records():
            if not needs_commit(record, scope.store): continue
            logger.info('[cards] The decision of {} is committed again (no LLM call)'.format(record['unit']))
            self._commit_theme(scope, result_class.from_record(record))

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        """ The decisions missing from the store committed again (no LLM call, once per log) """
        super().load()
        for scope in self.write_scopes(): self.recommit_themes(self.theme_log_of(scope.store), scope, ThemeResult)

    def save(self):
        super().save()
        for log in self._theme_logs.values(): log.save()

    def surface(self):
        surface = super().surface()
        if self.themer_options is None: return surface
        last = self._last_theme
        return {** surface, 'cards_theme' : {
            'card' : last['card'], 'version' : last['version'], 'outcome' : last['outcome'],
            'tokens_after' : last['tokens_after'], 'grouped' : [g['target'] for g in last.get('grouped', []) if not g.get('pointer')],
            'problems' : len(last['problems']), 'latency' : last['latency']
        } if last is not None else None}

    def get_config(self):
        return {** super().get_config(), 'themer' : dict(self.themer_options) if self.themer_options is not None else False}

    @classmethod
    def release_directory(cls, directory):
        """ Forgets the logs of the rethemer of the stores of `directory` """
        for owner in owner_directories(directory):
            store = CardStore.opened(owner)
            if store is not None: ThemeLog.release_store(store)
        for store in LayerSet.opened_stores(directory): ThemeLog.release_store(store)
        super().release_directory(directory)
