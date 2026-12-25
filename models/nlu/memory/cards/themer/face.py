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

    **The queue is derived from the store** the conversation writes (`store.own` : a line of a shared layer is never
    rethemed) : the cards over their cap (`over_cap`), in the order of the store, as a source of the scheduler
    (`THEMER_PRIORITY`). A card due is first grouped without LLM (`CardStore.regroup`, the unit
    `group:{name}@{version}`, tried once per version). A card still over its cap is rethemed by one job at a time
    whatever the conversation (`ThemeLog.claim`). It is skipped while `unthemable` (until it grows by `GROWTH`), while
    blocked by a face (`theme_blocked`), and once its job failed (until the next `load`). The commit of a job takes the
    next card at once : the queue empties in the background, between the turns too.

    **The commit** : the `theme` operation (`tools/theme.py` : only the themes of the lines change), then the grouping
    of the card, under the unit `theme:{name}@{version}`. Its decision is journaled at the level of the store
    (`ThemeLog`) with its `outcome` (`themed` / `unthemable`).

    Observability (`surface`) : `cards_theme` (the last decision of the memory).
"""

import logging

from functools import partial

from ..base import CardMemoryBase, owner_directories
from ..decisions import decision_record, needs_commit
from ..options import task_kwargs
from ..scheduler import THEMER_PRIORITY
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
            - themer    : the kwargs of the `CardThemer` (`max_new_tokens`, `max_rounds`, `merge`, and by default the
              `model`, `lang` and `agent_name` of the writer, the `min_lines` of the grouping), `False` : no rethemer
            - kwargs    : see `CardMemoryBase`
    """
    def __init__(self, conv, session, *, themer = None, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.themer_options = task_kwargs(themer)
        self.theme_log  = ThemeLog.open(self.store.own)
        self._themer    = None
        self._last_theme    = None
        self._regrouped = set()     # the units `group:{name}@{version}` already tried

    @property
    def themer(self):
        """ The `CardThemer` (`None` : no rethemer, or no writer) """
        if self._themer is None and self.themer_options is not None and self.writer_kwargs is not None:
            inherited = {key : self.writer_kwargs[key] for key in _INHERITED if key in self.writer_kwargs}
            self._themer = CardThemer(** {
                ** inherited, 'slug_length' : self.grouping_options['slug_length'],
                'min_lines' : self.grouping_options['min_lines'], ** self.themer_options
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

    def _next_theme_job(self):
        """ `(key, job, callback)` of the next card to retheme (`None` : none), see the module docstring """
        state = self.store.own.state
        over  = self.over_cap(state)
        if [name for name in over if not self.theme_blocked(name) and self._regroup(name, state)]:
            self.embed_missing()
            state = self.store.own.state
            over  = self.over_cap(state)
        for name, tokens in over.items():
            key = theme_key(name, state.cards[name].version)
            if key in self.scheduler.failed or not self.theme_log.due(name, key, tokens, GROWTH) or self.theme_blocked(name):
                continue
            if not self.theme_log.claim(name, key): continue
            logger.info('[cards] Retheming {} ({} tokens, over its cap of {})'.format(name, tokens, self.card_cap(state.cards[name])))
            job = self.themer.job(name, self.store.own, model = self.model, lang = self.lang, agent = self.agent)
            return key, job, partial(self._receive_theme, name, key)
        return None

    def _regroup(self, name, state):
        """ Groups the card `name` of `state` without LLM, as a commit would (e.g. after a change of the caps) : whether
            it changed. Tried once per version of the card """
        card = state.cards[name]
        unit = '{}{}@{}'.format(GROUP_PREFIX, name, card.version)
        if unit in self._regrouped: return False
        self._regrouped.add(unit)
        return bool(self.store.own.regroup(
            [name], unit = unit, t = card.updated if card.updated is not None else 0.,
            prompts = get_writer_prompts(self.lang, agent = self.themer.agent_name or self.agent), grouping = self.grouping()
        ))

    def _receive_theme(self, name, key, result):
        """ The job of the card `name` is done : committed then journaled (`None` : it failed) """
        self.theme_log.release(name, key)
        if result is None:
            logger.error('[cards] The rethemer of {} failed : skipped until the next load'.format(key))
            return
        rejected, grouped = self._commit_theme(result)
        card    = self.store.own.get(result.card)
        tokens  = self.card_tokens(card) if card is not None else 0
        cap     = self.card_cap(card) if card is not None else None
        outcome = UNTHEMABLE if cap is not None and tokens > cap else THEMED
        if outcome == UNTHEMABLE:
            logger.warning('[cards] {} stays over its cap once rethemed ({} tokens)'.format(result.card, tokens))
        record  = decision_record(result, rejected, grouped, tokens_after = tokens, outcome = outcome)
        if self.theme_log.journal(record): self._last_theme = record
        self.embed_missing()

    def _commit_theme(self, result):
        """ The commit of a decision : its operation, then the grouping of the card (`([], [])` : nothing to commit) """
        if result.operation is None: return [], []
        prompts = get_writer_prompts(result.lang, agent = result.agent)
        state   = self.store.own.state
        current = state.cards.get(result.card, None)
        t       = max(t for t in (result.t, current.updated if current is not None else None, 0.) if t is not None)
        return self.store.own.commit(
            [result.operation], unit = result.unit, t = t, base = state, prompts = prompts, shown = {},
            grouping = self.grouping()
        )

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        """ The decisions missing from the store committed again (no LLM call, once per log) """
        super().load()
        if self.theme_log.resumed: return
        self.theme_log.resumed = True
        for record in self.theme_log.records():
            if not needs_commit(record, self.store.own): continue
            logger.info('[cards] The decision of {} is committed again (no LLM call)'.format(record['unit']))
            self._commit_theme(ThemeResult.from_record(record))

    def save(self):
        super().save()
        self.theme_log.save()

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
        super().release_directory(directory)
