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

""" Tests for :class:`bots.platforms.web.rooms.WebRooms` : the rooms of the web, their table, their administration, their
lock (unlocked with the model loaded and the agent claimed, locked again without the model). """

import json
import asyncio

import pytest

from bots.core.bot import Bot
from bots.core.events import LOCKED, State
from bots.core.exchange import ExchangeError
from bots.core.message import Message
from bots.platforms.web import WebPlatform
from bots.platforms.web.rooms import UNKNOWN_ACCOUNT, UNKNOWN_ROOM, WebRooms
from tests.bots._helpers import make_resources

TOKENS = {
    'secret-admin'  : {'user_id' : 'root', 'user' : 'Root', 'is_admin' : True},
    'secret-nausicaa'    : {'user_id' : 'nausicaa', 'user' : 'Nausicaä'},
    'secret-pazu'    : {'user_id' : 'pazu', 'user' : 'Pazu'}
}

class _Claim:
    """ A provider of the `claim` and `hand_over` hooks : records the rooms it claims the agent for, and hands over """
    def __init__(self, error = None):
        self.bot, self.claimed, self.handed, self.error = None, [], [], error
        self.gate = None

    def set_bot(self, bot):
        self.bot = bot
        return self

    async def claim(self, origin):
        if self.gate is not None: await self.gate.wait()
        if self.error is not None: raise self.error
        self.claimed.append((origin.channel_id, origin.is_dm, origin.user_id))

    async def hand_over(self, origin):
        # under the lock of the conversation of the room
        assert self.bot.conversation_lock(origin).locked()
        self.handed.append(origin.channel_id)
        return {'conv_id' : origin.channel_id}

def _bot(tmp_path, *, resources = True, claim = None, path = True):
    rooms = WebRooms(str(tmp_path / 'rooms.json') if path else None)
    platform = WebPlatform(tokens = TOKENS, rooms = rooms)
    bot = Bot(
        name = 'test', directory = str(tmp_path), platforms = [platform], features = [claim] if claim else [],
        resources = make_resources() if resources else None
    )
    return bot, rooms

def _admin(channel_id = 'root', is_dm = True):
    return Message(context = None, text = '', user = 'Root', user_id = 'root', channel_id = channel_id, is_dm = is_dm, platform = 'web')

def test_a_room_and_its_table(tmp_path):
    bot, rooms = _bot(tmp_path)
    room = asyncio.run(rooms.create('root', 'Salon d\'été', ['nausicaa', 'nausicaa'], ' Les vacances '))

    assert (room.id, room.name, room.members, room.description) == ('room-salon-d-ete', 'Salon d\'été', ['root', 'nausicaa'], 'Les vacances')
    assert rooms.rooms_of('nausicaa') == ['room-salon-d-ete'] and rooms.rooms_of('pazu') == []
    assert rooms.is_locked(room.id) and rooms.state(room.id) == 'locked'
    # a second room of the same name : its own id
    assert asyncio.run(rooms.create('root', 'Salon d\'ete')).id == 'room-salon-d-ete-2'

    table = json.load(open(tmp_path / 'rooms.json', encoding = 'utf-8'))
    assert table['room-salon-d-ete']['members'] == ['root', 'nausicaa'] and 'description' not in table['room-salon-d-ete-2']
    # read again by a new provider
    assert WebRooms(str(tmp_path / 'rooms.json')).get('room-salon-d-ete').members == ['root', 'nausicaa']

def test_an_unknown_account_is_refused(tmp_path):
    _, rooms = _bot(tmp_path)
    with pytest.raises(ExchangeError) as error:
        asyncio.run(rooms.create('root', 'Salon', ['nobody']))
    assert error.value.code == UNKNOWN_ACCOUNT and len(rooms) == 0

def test_the_members_of_a_room(tmp_path):
    _, rooms = _bot(tmp_path)
    room = asyncio.run(rooms.create('root', 'Salon', ['nausicaa']))
    asyncio.run(rooms.invite(room.id, ['pazu']))
    assert rooms.members(room.id) == ['root', 'nausicaa', 'pazu']

    # an admin is never removed
    room = asyncio.run(rooms.remove(room.id, ['root', 'nausicaa']))
    assert room.members == ['root', 'pazu']

    asyncio.run(rooms.update(room.id, name = 'Le salon', description = 'Un salon'))
    assert (rooms.get(room.id).name, rooms.get(room.id).description) == ('Le salon', 'Un salon')

    asyncio.run(rooms.delete(room.id))
    assert room.id not in rooms
    with pytest.raises(ExchangeError) as error: asyncio.run(rooms.invite(room.id, ['nausicaa']))
    assert error.value.code == UNKNOWN_ROOM

def test_a_room_is_unlocked_with_the_model_and_the_agent(tmp_path):
    claim = _Claim()
    bot, rooms = _bot(tmp_path, claim = claim)
    room = asyncio.run(rooms.create('root', 'Salon', ['nausicaa']))

    asyncio.run(rooms.unlock(room.id, _admin()))
    assert not rooms.is_locked(room.id) and rooms.state(room.id) == 'unlocked'
    assert bot.resources.states['llm'] == 'ready'
    # the agent claimed for the room, by the admin
    assert claim.claimed == [(room.id, False, 'root')]

    asyncio.run(rooms.lock(room.id, _admin()))
    assert rooms.is_locked(room.id)
    # locked : the agent handed over by the room
    assert claim.handed == [room.id]
    # locked already : nothing more
    asyncio.run(rooms.lock(room.id))
    assert claim.handed == [room.id]

def test_a_lock_aborts_the_exchanges_of_the_room_first(tmp_path):
    claim = _Claim()
    bot, rooms = _bot(tmp_path, claim = claim)
    room = asyncio.run(rooms.create('root', 'Salon', ['nausicaa']))

    async def main():
        await rooms.unlock(room.id, _admin())
        origin = bot.platforms['web'].room_origin(room.id)
        exchange = await bot.exchanges.open(origin, 'text')
        await rooms.lock(room.id)
        return exchange
    assert asyncio.run(main()).status == 'aborted'
    assert claim.handed == [room.id]

def test_a_room_locked_while_being_unlocked_stays_locked(tmp_path):
    claim = _Claim()
    bot, rooms = _bot(tmp_path, claim = claim)
    room = asyncio.run(rooms.create('root', 'Salon', ['nausicaa']))

    async def main():
        claim.gate = asyncio.Event()
        unlocking = asyncio.ensure_future(rooms.unlock(room.id, _admin()))
        while not claim.gate._waiters: await asyncio.sleep(0)
        await rooms.lock(room.id)
        claim.gate.set()
        await unlocking
    asyncio.run(main())
    assert rooms.is_locked(room.id) and room.id not in rooms.unlocking
    # its claim is handed over
    assert claim.claimed == [(room.id, False, 'root')] and claim.handed == [room.id]

def test_a_room_that_lost_the_agent_is_locked_again(tmp_path):
    bot, rooms = _bot(tmp_path, claim = _Claim())
    salon = asyncio.run(rooms.create('root', 'Salon'))
    other = asyncio.run(rooms.create('root', 'Autre'))

    async def main():
        await rooms.unlock(salon.id, _admin())
        await rooms.unlock(other.id, _admin())
        # the hook of the bot : the conversations handed over to another one
        for hook in bot.hooks('handed_over'): hook([salon.id, 'root'])
    asyncio.run(main())
    assert rooms.is_locked(salon.id) and not rooms.is_locked(other.id)

def test_a_deleted_room_is_locked_first(tmp_path):
    claim = _Claim()
    _, rooms = _bot(tmp_path, claim = claim)
    room = asyncio.run(rooms.create('root', 'Salon'))
    asyncio.run(rooms.unlock(room.id, _admin()))
    asyncio.run(rooms.delete(room.id))
    assert room.id not in rooms and claim.handed == [room.id]

def test_a_failed_unlock_keeps_the_room_locked(tmp_path):
    claim = _Claim(RuntimeError('boom'))
    _, rooms = _bot(tmp_path, claim = claim)
    room = asyncio.run(rooms.create('root', 'Salon'))
    with pytest.raises(RuntimeError): asyncio.run(rooms.unlock(room.id, _admin()))
    assert rooms.is_locked(room.id) and room.id not in rooms.unlocking

    _, alone = _bot(tmp_path / 'other', resources = False)
    other = asyncio.run(alone.create('root', 'Salon'))
    with pytest.raises(ExchangeError): asyncio.run(alone.unlock(other.id, _admin()))

def test_the_rooms_are_locked_again_without_the_model(tmp_path):
    bot, rooms = _bot(tmp_path, claim = _Claim())
    room = asyncio.run(rooms.create('root', 'Salon'))

    async def main():
        await rooms.unlock(room.id, _admin())
        await bot.emit(None, State(models = {'llm' : 'ready'}))
        assert not rooms.is_locked(room.id)
        await bot.emit(None, State(models = {'llm' : 'off'}))
        assert rooms.is_locked(room.id)

        # the model stopped without an event (`kill`) : locked as well
        await rooms.unlock(room.id, _admin())
        bot.resources._states['llm'] = 'off'
        assert rooms.is_locked(room.id)
    asyncio.run(main())

def test_the_room_of_a_message(tmp_path):
    """ What the platform tells of a room : its members, its scopes, its origin, the known origins """
    bot, rooms = _bot(tmp_path)
    room = asyncio.run(rooms.create('root', 'Salon', ['nausicaa']))
    platform = bot.platforms['web']
    origin = platform.room_origin(room.id)

    assert (origin.channel_id, origin.is_dm, origin.user_id, origin.server, origin.channel) == (room.id, False, 'root', 'PWA', 'Salon')
    assert platform.channel_members(origin) == ['root', 'nausicaa']
    assert platform.room_scopes(origin) == ['web:rooms', 'web:room:' + room.id]
    assert platform.channel_members(_admin()) is None and platform.room_scopes(_admin()) == []
    assert room.id in [o.channel_id for o in platform.known_origins()]

def test_a_table_is_validated(tmp_path):
    path = tmp_path / 'rooms.json'
    path.write_text(json.dumps({'salon' : {'name' : 'Salon', 'members' : []}}))
    with pytest.raises(ValueError): WebRooms(str(path))
    path.write_text(json.dumps({'room-salon' : {'members' : []}}))
    with pytest.raises(ValueError): WebRooms(str(path))
    assert len(WebRooms(str(tmp_path / 'missing.json'))) == 0

def test_locked_is_an_exchange_error_code():
    assert LOCKED == 'locked'

def test_an_input_without_the_model_locks_the_rooms_and_tells_their_members(tmp_path):
    """ A model whose process died emits nothing by itself : the first refused input tells the clients """
    bot, rooms = _bot(tmp_path, claim = _Claim())
    platform, told = bot.platforms['web'], []
    room = asyncio.run(rooms.create('root', 'Salon'))

    async def rooms_changed(): told.append(rooms.state(room.id))

    async def main():
        await rooms.unlock(room.id, _admin())
        platform.rooms_changed = rooms_changed
        assert bot.input_refusal(platform.room_origin(room.id)) is None

        bot.resources._states['llm'] = 'off'
        # a read changes nothing : it would hide the change from the clients
        assert rooms.is_locked(room.id) and room.id in rooms.unlocked
        for _ in range(2): assert bot.input_refusal(platform.room_origin(room.id)) == LOCKED
        await asyncio.sleep(0.01)
        # the model loaded again does not unlock the room
        bot.resources._states['llm'] = 'ready'
        assert rooms.is_locked(room.id)
    asyncio.run(main())
    assert told == ['locked']

def _slow_history(bot, change):
    """ Run `change()` while the first history of a room is read """
    changes = [change]
    async def get_history(origin):
        if not origin.is_dm and changes: await changes.pop()()
        return []
    bot.get_history = get_history

@pytest.mark.parametrize('change', ['delete', 'remove', 'create'])
def test_a_room_changed_while_a_session_opens(tmp_path, change):
    """ The `hello` tells the rooms of the moment it is sent, whatever changed while the histories were read """
    bot, rooms = _bot(tmp_path)
    platform = bot.platforms['web']
    room = asyncio.run(rooms.create('root', 'Salon', ['nausicaa']))

    async def changed():
        if change == 'delete':   await rooms.delete(room.id)
        elif change == 'remove': await rooms.remove(room.id, ['nausicaa'])
        else:                    await rooms.create('root', 'Autre', ['nausicaa'])

    async def main():
        _slow_history(bot, changed)
        session = platform.open_session('secret-nausicaa', ws = None)
        return session, await platform.hello(session)

    session, hello = asyncio.run(main())
    expected = [room.id, 'room-autre'] if change == 'create' else []
    assert sorted(view['id'] for view in hello['rooms']) == sorted(expected) == session.rooms
    assert all('exchanges' in view for view in hello['rooms'])

def test_a_room_deleted_while_its_members_are_told(tmp_path):
    bot, rooms = _bot(tmp_path)
    platform = bot.platforms['web']

    async def main():
        session = platform.open_session('secret-nausicaa', ws = None)
        platform.sessions.add(session)
        _slow_history(bot, lambda: rooms.delete('room-salon'))
        await rooms.create('root', 'Salon', ['nausicaa'])
        return session, [session.queue.get_nowait()[0] for _ in range(session.queue.qsize())]

    session, messages = asyncio.run(main())
    assert session.rooms == [] and messages and all(message['rooms'] == [] for message in messages)
