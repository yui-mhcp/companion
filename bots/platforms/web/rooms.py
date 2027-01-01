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
    `WebRooms` : the rooms of an agent on the web, conversations of several accounts of the `WebPlatform` with the
    agent, administered by the admins (the `room` messages of the protocol), and **locked** until an admin unlocks them.

    A room (`Room`) has a stable id (`room-<slug>`, the id of its conversation), a name (« PWA / #name » in the names of
    the conversations), its members (account ids : the admin who creates it always is one, an admin is never removed)
    and a description (its entry of the table `channels` of the agent, told at each change and at each unlock). The
    rooms are a json table `{room_id : {name, members, description, created}}`, written at each change.

    **The lock**, a state of the process (never persisted) :
        - a room is locked by default : its inputs are refused (`locked`) before anything is done for them ;
        - `unlock` : the language model loaded, then the agent claimed for the room (the `claim` hook) ;
        - `lock` (and before a `delete`) : its open exchanges aborted, then the agent handed over (the `hand_over`
          hook). A room locked while being unlocked hands its claim over once done ;
        - a room is locked again once it lost the agent (the `handed_over` hook : another conversation took it), and
          once the language model is not loaded anymore (told by a `State` event, else noticed by the first refused
          input) : an input never loads the model by itself.

    A provider of the bot, registered by its `WebPlatform`. The callers check that the author is an admin.
"""

import re
import time
import logging

from dataclasses import dataclass, field

from ...core.events import UNAVAILABLE, State
from ...core.exchange import ExchangeError
from ...core.files import read_json, write_json
from ...core.names import normalize
from ...core.resources import OFF, READY
from .protocol import INVALID_MESSAGE, ROOM_ID_RE, ROOM_PREFIX

logger = logging.getLogger(__name__)

# the place of the rooms in the readable name of their conversation (« PWA / #salon »)
DEFAULT_SERVER  = 'PWA'
# the model whose loading a room needs
DEFAULT_MODEL   = 'llm'
MAX_SLUG_LENGTH = 40

# the codes of a refused operation (besides `unauthorized`)
UNKNOWN_ROOM    = 'unknown_room'
UNKNOWN_ACCOUNT = 'unknown_account'

@dataclass
class Room:
    """ A room : its `id` (`room-<slug>`), its `name`, its `members` (account ids), its `description`, its creation """
    id      : str
    name    : str
    members : list  = field(default_factory = list)
    description : str   = None
    created : float = None

    def to_json(self):
        content = {'name' : self.name, 'members' : list(self.members), 'created' : self.created}
        if self.description: content['description'] = self.description
        return content

class WebRooms:
    """
        Arguments :
            - path  : the json file of the rooms (created at the first change), `None` : in memory only
            - server    : the place of the rooms in the readable names of their conversations
            - model : the model a room needs loaded (its state in the `ResourceManager` locks the rooms again)
    """
    def __init__(self, path = None, *, server = DEFAULT_SERVER, model = DEFAULT_MODEL):
        self.path   = path
        self.server = server
        self.model  = model

        self.bot    = None
        self.platform   = None

        self.rooms  = _load(path)
        self.unlocked   = set()
        self.unlocking  = set()
        self._cancelled = set()     # the rooms locked while being unlocked

    def __contains__(self, room_id):
        return room_id in self.rooms

    def __len__(self):
        return len(self.rooms)

    def __repr__(self):
        return '<WebRooms rooms={} unlocked={}>'.format(len(self.rooms), sorted(self.unlocked))

    def set_bot(self, bot):
        if self.bot is bot: return self
        self.bot = bot
        bot.add_listener(self._on_event)
        return self

    """ Reads """

    def get(self, room_id):
        """ The `Room` of `room_id`, `None` when unknown """
        return self.rooms.get(room_id, None) if room_id is not None else None

    def rooms_of(self, user_id):
        """ The ids of the rooms `user_id` is a member of, by name """
        user_id = str(user_id)
        rooms   = [room for room in self.rooms.values() if user_id in room.members]
        return [room.id for room in sorted(rooms, key = lambda room: (normalize(room.name), room.id))]

    def members(self, room_id):
        """ The account ids of the members of `room_id` (`None` : not a room) """
        room = self.get(room_id)
        return list(room.members) if room is not None else None

    def is_locked(self, room_id):
        """ Whether the room `room_id` is locked : not unlocked, or its model is not loaded (anymore) """
        return room_id not in self.unlocked or self._model_state() != READY

    def state(self, room_id):
        """ `locked`, `unlocking` or `unlocked` """
        if room_id in self.unlocking: return 'unlocking'
        return 'locked' if self.is_locked(room_id) else 'unlocked'

    def refuses_input(self, room_id):
        """ Whether an input of the room `room_id` is refused (locked). A model that stopped without an event (its
            process died) is noticed here : the members of the rooms it locks are told """
        self._check_model(self._model_state())
        return self.is_locked(room_id)

    """ The administration (the admins : checked by the caller) """

    async def create(self, author, name, members = (), description = None):
        """
            A new room named `name`, of `author` (an account id : always a member) and of `members` — unknown accounts
            refused (`unknown_account`) — described by `description`. Its id : `room-` + the slug of its name, made
            unique. Return the `Room`
        """
        name = (name or '').strip()
        if not name: raise ExchangeError(INVALID_MESSAGE, 'A room needs a name')
        members = self._check_accounts([author, * (members or ())])

        room = Room(self._new_id(name), name, members, (description or '').strip() or None, time.time())
        self.rooms[room.id] = room
        self._save()
        logger.info('[rooms] {} created by {} with {}'.format(room.id, author, members))
        if room.description: await self._describe(room)
        await self._changed()
        return room

    async def update(self, room_id, *, name = None, description = None):
        """ Rename the room `room_id`, or change its description (`''` : none) """
        room = self._room(room_id)
        if name is not None and name.strip(): room.name = name.strip()
        if description is not None:
            room.description = description.strip() or None
            await self._describe(room)
        self._save()
        await self._changed()
        return room

    async def invite(self, room_id, members):
        """ Add `members` (known accounts) to the room `room_id` """
        room = self._room(room_id)
        room.members = self._check_accounts(list(room.members) + list(members or ()))
        self._save()
        logger.info('[rooms] {} : invited {}'.format(room_id, members))
        await self._changed()
        return room

    async def remove(self, room_id, members):
        """ Take the access of `members` to the room `room_id` back, never of an admin (kept in it) """
        room = self._room(room_id)
        members = {str(member) for member in members or ()}
        kept    = [member for member in room.members if member in members and self._is_admin(member)]
        room.members = [member for member in room.members if member not in members or member in kept]
        self._save()
        logger.info('[rooms] {} : removed {} (kept {})'.format(room_id, sorted(members), kept))
        await self._changed()
        return room

    async def delete(self, room_id, origin = None):
        """ Delete the room `room_id` : locked first (its exchanges aborted, the agent handed over), its conversation
            kept by the agent """
        room = self._room(room_id)
        await self.lock(room.id, origin)
        self.rooms.pop(room.id)
        self._save()
        logger.info('[rooms] {} deleted'.format(room_id))
        await self._changed()
        return room

    async def unlock(self, room_id, origin = None):
        """
            Unlock the room `room_id` (`origin` : the message of the admin) : the model loaded, then the agent claimed
            for the room (the `claim` hook). Its members see it `unlocking` meanwhile. A failure leaves it locked
            (raised : an `ExchangeError` of the loading, else as it is)
        """
        room = self._room(room_id)
        if room.id in self.unlocking or not self.is_locked(room.id): return room
        if self.bot is None or self.bot.resources is None:
            raise ExchangeError(UNAVAILABLE, 'No model to unlock a room with')

        # the rooms unlocked with a model that is gone stay locked once it is loaded again
        self._check_model(self._model_state())
        self.unlocking.add(room.id)
        self._cancelled.discard(room.id)
        await self._changed()
        try:
            await self.bot.resources.ensure_model(self.model, origin)
            # told again : the table `channels` of the agent may live in memory only (no file to write it to)
            if room.description: await self._describe(room)
            claim = self.bot._hook('claim')
            if claim is not None: await claim(self.platform.room_origin(room.id, origin))
            if room.id in self._cancelled:
                # locked meanwhile : the agent it just claimed is handed over
                logger.info('[rooms] {} was locked while being unlocked'.format(room.id))
                await self._hand_over(room, origin)
            else:
                self.unlocked.add(room.id)
                logger.info('[rooms] {} unlocked by {}'.format(room.id, getattr(origin, 'user_id', None)))
        finally:
            self.unlocking.discard(room.id)
            self._cancelled.discard(room.id)
            await self._changed()
        return room

    async def lock(self, room_id, origin = None):
        """
            Lock the room `room_id` (`origin` : the message of the admin) : its inputs refused from now on, its open
            exchanges aborted, then the agent handed over (see `_hand_over`). A room being unlocked stays locked (its
            claim handed over once done). Return the `Room`
        """
        room = self._room(room_id)
        if room.id in self.unlocking:
            self._cancelled.add(room.id)
            return room
        if room.id not in self.unlocked: return room
        self.unlocked.discard(room.id)

        logger.info('[rooms] {} locked'.format(room.id))
        await self._changed()
        await self._hand_over(room, origin)
        return room

    def handed_over(self, conv_ids):
        """ The conversations `conv_ids` lost the agent to another one (the `Bot.handed_over` hook) : their rooms are
            locked again — nothing else to do, the handover is done """
        rooms = [room_id for room_id in map(str, conv_ids or ()) if room_id in self.unlocked]
        if not rooms: return
        self.unlocked.difference_update(rooms)
        logger.info('[rooms] {} lost the agent : locked'.format(rooms))
        self._schedule_changed()

    """ Helpers """

    def _room(self, room_id):
        room = self.get(room_id)
        if room is None: raise ExchangeError(UNKNOWN_ROOM, 'No room {!r}'.format(room_id))
        return room

    def _check_accounts(self, members):
        """ `members` as known account ids, once each (`unknown_account` for an unknown one) """
        members = list(dict.fromkeys(str(member) for member in members))
        known   = set(self.platform.accounts()) if self.platform is not None else None
        unknown = [member for member in members if known is not None and member not in known]
        if unknown: raise ExchangeError(UNKNOWN_ACCOUNT, 'Unknown accounts : {}'.format(unknown))
        return members

    def _is_admin(self, user_id):
        return self.bot is not None and self.bot.is_admin_account(self.platform.name, user_id)

    def _new_id(self, name):
        slug = re.sub(r'[^a-z0-9]+', '-', normalize(name)).strip('-')[: MAX_SLUG_LENGTH].strip('-') or 'room'
        room_id, n = ROOM_PREFIX + slug, 2
        while room_id in self.rooms:
            room_id, n = '{}{}-{}'.format(ROOM_PREFIX, slug, n), n + 1
        return room_id

    async def _hand_over(self, room, origin = None):
        """ The open exchanges of `room` aborted, then its conversation hands the agent over now (the `hand_over`
            hook, under the lock of the conversation), when the model is loaded. Return its result (`None` : none) """
        if self.bot is None: return None
        await self.bot.exchanges.abort_all(where = lambda exchange: exchange.channel_id == room.id)
        hand_over = self.bot._hook('hand_over')
        if hand_over is None or self._model_state() != READY: return None

        message = self.platform.room_origin(room.id, origin)
        async with self.bot.conversation_lock(message):
            result = await hand_over(message)
        logger.info('[rooms] {} handed the agent over : {}'.format(room.id, result))
        return result

    def _model_state(self):
        resources = getattr(self.bot, 'resources', None)
        if resources is None or self.model not in resources.models: return None
        return resources.states.get(self.model, None)

    async def _describe(self, room):
        """ The description of `room` told to the agent (its entry of the table `channels`), when the bot has one """
        try:
            await self.bot.update_tables(channels = {room.id : room.description or ''})
        except ExchangeError as e:
            if e.code != UNAVAILABLE: raise
        except Exception as e:
            logger.error('[rooms] The description of {} was not saved : {}'.format(room.id, repr(e)))

    async def _changed(self):
        """ Tell the sessions of the platform what changed """
        if self.platform is not None: await self.platform.rooms_changed()

    def _schedule_changed(self):
        """ `_changed`, from a synchronous method """
        if self.bot is not None and self.platform is not None: self.bot.schedule(self.platform.rooms_changed())

    def _on_event(self, origin, event, payload):
        if isinstance(event, State): self._check_model((event.models or {}).get(self.model, OFF))

    def _check_model(self, state):
        """ Lock every room again when the model, in the state `state`, is not loaded : their members are told """
        if state == READY or not self.unlocked: return
        logger.info('[rooms] The model `{}` is not loaded : the rooms {} are locked'.format(self.model, sorted(self.unlocked)))
        self.unlocked.clear()
        self._schedule_changed()

    def _save(self):
        if self.path: write_json(self.path, {room.id : room.to_json() for room in self.rooms.values()})

def _load(path):
    """ The rooms of the json file `path` (`{}` when it does not exist), validated """
    if not path: return {}
    table = read_json(path, 'rooms', default = {})
    if not isinstance(table, dict):
        raise ValueError('The rooms file {} is a `{{room_id : {{name, members}}}}` mapping'.format(path))

    rooms = {}
    for room_id, infos in table.items():
        if not isinstance(room_id, str) or not ROOM_ID_RE.match(room_id):
            raise ValueError('Invalid room id in {} : {!r}'.format(path, room_id))
        if not isinstance(infos, dict) or not isinstance(infos.get('name', None), str):
            raise ValueError('The room {} of {} has no name'.format(room_id, path))
        members = infos.get('members', None) or []
        if not isinstance(members, list) or not all(isinstance(member, str) for member in members):
            raise ValueError('The members of the room {} of {} are a list of account ids'.format(room_id, path))
        rooms[room_id] = Room(
            room_id, infos['name'], list(dict.fromkeys(members)), infos.get('description', None) or None,
            infos.get('created', None)
        )
    return rooms
