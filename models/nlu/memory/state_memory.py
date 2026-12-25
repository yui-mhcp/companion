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
    `StateMemory` : the current state of the conversation — "where are we, what is everyone doing,
    right now ?".

    The state is a few **slots** (`StateSlot`, `utils/state.py`), each a short free text where the
    last value wins, by default `agent` and `user` : where each person is and what they are doing right
    now (a shared activity in both, an announced absence in `user` only). It is
    what the other memories do not hold : neither a durable fact (the cards) nor an account of
    the past (the summaries), but a situation that holds **until it changes**, across the sessions
    of the conversation (scope `conversation`) — a session closed by inactivity while the user is
    away does not end the absence.

    Write path : at `turn_end`, the `StateTracker` reads the latest exchange (the user message and
    the agent's answer) and the current state, in a background job, and answers the changed slots
    (most turns : none). Each `StateUpdate` is recorded (`updates` log, one record per turn, the
    empty ones included), then applied : a slot set to a new value takes the time of its turn, a
    value written again keeps its age, `None` clears it. A job of the next turn may start before
    the previous update is applied : the updates are applied in submission order, so the state stays
    the one of the last turn.

    Read path : the `state` block, one line per non-empty slot with its label (the name of its person)
    and its age (« Anna (il y a 25 min) : … », « hier à 22 h 10 » the next morning : a value is always shown, its age
    tells how much it still holds), pre-rendered in the language and the time zone of the turn
    (`state_format` in `models/nlu/prompts/templates`). An empty state renders no block (baseline
    unchanged).

    Events : consumes `turn_end` ; emits `state` (`{'message', 'changes', 'state'}`) when an update
    changes a slot.

    Storage (`{conv_dir}/memory/state/`) :
        updates/data.jsonl      the `StateUpdate`s, in order : `id` (`state:{message}`), `message`,
                                `changes`, `time`, `session`, `raw`, `parsed`, `model`, `prompt_version`
    `load` replays them (no LLM).

    An **inner conversation** (a conversation of kind `inner`) has no state of its own : it reads the state of its
    parent, as it was when the inner conversation was loaded, and never updates it.
"""

import os

from .base_memory import Memory
from .utils import (
    CONVERSATION_SCOPE, DEFAULT_AGENT, StateTracker, StateUpdate, dates, get_slots, turn_agent, turn_user
)
from .utils.state import user_name
from .utils.storage import MEMORY_DIR
from ..conversations.storage import conversation_dir

_UPDATES    = 'updates'

class StateMemory(Memory):
    """
        Arguments :
            - slots : the slots of the state (`StateSlot`s or their configs `{name, label,
              description}`, `None` = `DEFAULT_SLOTS` : `agent` and `user`)
            - tracker   : the `StateTracker` kwargs (`context_turns`, `max_new_tokens`, `model`, `lang`,
              `agent_name`), or `False` to never update the state (the recorded updates are still
              read back)
            - tool_outputs  : whether the tracker reads the outputs of the tools given back to the memories (e.g.
              the outcome of an inner conversation) in the previous turns it is shown
            - kwargs    : see `Memory` (`directory`)
    """
    name    = 'state'
    scope   = CONVERSATION_SCOPE

    def __init__(self, conv, session, *, slots = None, tracker = None, tool_outputs = False, ** kwargs):
        # an inner conversation reads the state of its parent, never written
        self.read_only  = bool(getattr(conv, 'is_inner', False))
        if self.read_only: kwargs['directory'] = _parent_path(conv, self.name)
        super().__init__(conv, session, ** kwargs)
        self.slots      = get_slots(slots)
        self.tool_outputs   = tool_outputs
        self.tracker    = None
        if tracker is not False and not self.read_only:
            self.tracker = StateTracker(self.slots, tool_outputs = tool_outputs, ** (tracker or {}))
        self._tracker_config    = tracker

        self.updates    = self.open_log(_UPDATES)

        self._state     = {}        # {slot : {'value', 't', 'message'}} : the non-empty slots
        self.last_update    = None  # the last `StateUpdate` applied
        self.last_applied   = {}    # the slots it actually changed

    def __repr__(self):
        return '<StateMemory {}>'.format({name : entry['value'] for name, entry in self._state.items()})

    def state(self):
        """ The non-empty slots, `{slot : {'value', 't', 'message'}}` (copies), in the order of the slots """
        return {slot.name : dict(self._state[slot.name]) for slot in self.slots if slot.name in self._state}

    ##############################
    #           Events           #
    ##############################

    def on_turn_end(self, turn):
        """ Asks the tracker how the completed turn changes the state (applied later, see `_receive`) """
        super().on_turn_end(turn)
        if self.tracker is not None:
            job = self.tracker.job(turn, model = self.model, state = self.state(), tz = self._timezone(turn))
            self.submit(job, self._receive)

    def _receive(self, update):
        """ The `StateUpdate` of a completed turn (applied by the `MemoryList`) : recorded, then applied
            (`None` : the job failed, the state does not change) """
        if update is None or update.record_id in self.updates: return

        self.updates.append([update.to_record()])
        changes = self._apply(update)
        if changes: self.emit('state', {'message' : update.message, 'changes' : changes, 'state' : self.state()})

    def _apply(self, update):
        """ Applies `update` to the state : the slots it actually changes, `{slot : value | None}` """
        self.last_update = update

        names, changes = {slot.name for slot in self.slots}, {}
        for name, value in (update.changes or {}).items():
            if name not in names: continue

            current = self._state.get(name, None)
            if value is None:
                if current is None: continue
                del self._state[name]
            elif current is not None and current['value'] == value:
                continue
            else:
                self._state[name] = {'value' : value, 't' : update.time, 'message' : update.message}
            changes[name] = value
        self.last_applied = changes
        return changes

    ##############################
    #          Read face         #
    ##############################

    def get_selectors(self, turn):
        """ The `state` block (when a slot is set) """
        selectors = super().get_selectors(turn)
        item = self.render(turn)
        if item is not None: selectors['state'] = {'name' : 'last', 'items' : [item], 'max_items' : 1}
        return selectors

    def render(self, turn):
        """ The item of the `state` block (`{'text'}` : one line per non-empty slot, with its age), `None` if empty """
        if not self._state: return None

        kwargs  = getattr(turn, 'kwargs', None) or {}
        lang    = kwargs.get('lang', None) or getattr(self.model, 'lang', None) or 'en'
        agent   = turn_agent(turn) or DEFAULT_AGENT
        user    = user_name(turn_user(turn), lang)
        tz      = self._timezone(turn)

        sep, lines = ' : ' if lang == 'fr' else ': ', []
        for slot in self.slots:
            entry = self._state.get(slot.name, None)
            if entry is None: continue

            age = dates.elapsed_time(entry['t'], turn.now, lang, tz)
            lines.append('- {} ({}){}{}'.format(slot.get_label(lang, agent = agent, user = user), age, sep, entry['value']))
        return {'text' : '\n'.join(lines)}

    def _timezone(self, turn):
        """ The calendar the ages are read in : the turn's time zone, else the conversation's """
        return getattr(turn, 'tz', None) or getattr(self.conv, 'timezone', None)

    ##############################
    #    State / storage / misc  #
    ##############################

    def save(self):
        """ Persists the updates (never those of the parent of an inner conversation : read only) """
        if not self.read_only: super().save()

    def load(self):
        """ Replays the recorded updates (no LLM) """
        super().load()
        self._state, self.last_update, self.last_applied = {}, None, {}
        for record in self.updates: self._apply(StateUpdate.from_record(record))

    def surface(self):
        """ The state (`state` : `{slot : {'value', 't'}}`) and the last update applied (`state_update` :
            `{'message', 'changes', 'applied', 'parsed'}`, `None` before any : `changes` as the tracker answered,
            `applied` the slots it actually changed — a value written again or a cleared empty slot is not) """
        update = self.last_update
        return {
            ** super().surface(),
            'state' : {name : {'value' : entry['value'], 't' : entry['t']} for name, entry in self.state().items()},
            'state_update'  : None if update is None else {
                'message' : update.message, 'changes' : dict(update.changes or {}), 'applied' : dict(self.last_applied),
                'parsed' : update.parsed
            }
        }

    def get_config(self):
        return {
            ** super().get_config(),
            'slots'     : [slot.get_config() for slot in self.slots],
            'tracker'   : self._persisted_tracker(),
            'tool_outputs'  : self.tool_outputs
        }

    def _persisted_tracker(self):
        """ The tracker as configured (an inner conversation keeps the configuration of the agent, without using it) """
        if self.tracker is not None: return self.tracker.get_config()
        if self.read_only and self._tracker_config is not False: return self._tracker_config
        return False

def _parent_path(conv, name):
    """ The storage of the memory `name` of the parent of the inner conversation `conv` (`None` : in memory) """
    if not conv.directory or getattr(conv, 'parent', None) is None: return None
    return os.path.join(conversation_dir(conv.directory, conv.parent), MEMORY_DIR, name)
