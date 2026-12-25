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

""" The people a bot knows (`bots.core.people`) : the accounts of a person, the person of an account, the DM of a person
its conversation whatever the platform, a DM of an unknown account refused, a room keeping its channel (its known members
named by their person), the rules of presence and of the rooms, the admins. """

import json

import pytest

from bots.core.message import Message
from bots.core.people import ACCOUNT, PRESENCE, ROOM, Accounts, People, Refused, account_key

TABLE   = {'anna' : ['web:anna', 'discord:123456789012345678'], 'pazu' : ['discord:42']}

def _message(user_id, channel_id, *, platform = 'discord', is_dm = True):
    return Message(context = None, text = 'Salut', user = 'pseudo', user_id = user_id, channel_id = channel_id,
                   is_dm = is_dm, platform = platform)

def _identity(people, origin, * , members = None, scopes = None):
    return people.identity(
        origin, platform = origin.platform, room_scopes = lambda _: list(scopes or []), channel_members = lambda _: members
    )

def _refusal(people, origin, ** kwargs):
    with pytest.raises(Refused) as error: _identity(people, origin, ** kwargs)
    return error.value.code

##############################
#         The table          #
##############################

def test_an_account_is_found_by_its_platform_and_its_id():
    accounts = Accounts(TABLE)
    assert accounts.person_of('discord', '123456789012345678') == 'anna' and accounts.person_of('web', 'anna') == 'anna'
    assert accounts.person_of('discord', 42) == 'pazu'                       # the key of an account is a string
    assert accounts.person_of('telegram', '42') is None and accounts.person_of(None, 'anna') is None
    assert accounts.accounts_of('anna', 'discord') == ['123456789012345678'] and len(accounts) == 2
    assert account_key('web', 'anna') == 'web:anna' and account_key('web', None) is None
    assert not Accounts() and Accounts.load(None).people == {}

def test_an_account_of_two_people_is_refused():
    with pytest.raises(ValueError, match = 'belongs'): Accounts({'anna' : ['discord:1'], 'pazu' : ['discord:1']})

@pytest.mark.parametrize('table', [
    {'anna' : 'discord:1'}, {'anna' : [123]}, {'anna' : ['discord']}, {'anna' : ['Discord:1']}, {'anna' : ['discord: ']},
    {'a/b' : ['discord:1']}, {'' : ['discord:1']}
])
def test_an_invalid_table_is_refused(table):
    with pytest.raises(ValueError): Accounts(table)

def test_the_table_is_read_from_a_file(tmp_path):
    path = tmp_path / 'accounts.json'
    path.write_text(json.dumps(TABLE))
    assert Accounts.load(str(path)).person_of('discord', '42') == 'pazu'
    with pytest.raises(FileNotFoundError): Accounts.load(str(tmp_path / 'missing.json'))

##############################
#        The identity        #
##############################

def test_without_accounts_a_user_is_its_platform_id():
    assert _identity(People(), _message('42', 'c1')) == ('c1', '42')

def test_the_dm_of_a_person_is_its_conversation_on_every_platform():
    people = People(TABLE)
    assert _identity(people, _message('123456789012345678', 'dm-77')) == ('anna', 'anna')
    assert _identity(people, _message('anna', 'anna', platform = 'web')) == ('anna', 'anna')

def test_a_dm_of_an_unknown_account_is_refused():
    assert _refusal(People(TABLE), _message('999', 'dm-99')) == ACCOUNT

def test_a_room_keeps_its_channel_and_names_its_known_members():
    people = People(TABLE)
    assert _identity(people, _message('42', 'room', is_dm = False)) == ('room', 'pazu')
    assert _identity(people, _message('7', 'room', is_dm = False)) == ('room', '7')

def test_the_presence_of_a_person_in_a_room():
    room, people = _message('7', 'room', is_dm = False), People(TABLE, presence = ['anna'])
    assert _identity(people, room, members = ['7', '123456789012345678']) == ('room', '7')
    for members in (['7'], None):
        assert _refusal(people, room, members = members) == PRESENCE
    # a DM is the conversation of its person : the DM of a person of the presence only
    assert _identity(people, _message('anna', 'anna', platform = 'web')) == ('anna', 'anna')
    assert _refusal(people, _message('42', 'dm')) == PRESENCE

def test_the_rooms_of_the_bot():
    room, rooms = _message('7', 'room', is_dm = False), ['discord:private:1']
    assert _identity(People(rooms = rooms), room, scopes = ['discord:guild:1', 'discord:private:1']) == ('room', '7')
    for scopes in (['discord:guild:1'], []):
        assert _refusal(People(rooms = rooms), room, scopes = scopes) == ROOM
    # a DM has no room, and `rooms = None` admits every room
    assert _identity(People(TABLE, rooms = rooms), _message('42', 'dm')) == ('pazu', 'pazu')
    assert _identity(People(), room) == ('room', '7')
    # the rooms come before the presence : a room out of them is refused as such
    people = People(TABLE, presence = ['anna'], rooms = rooms)
    assert _refusal(people, room, scopes = [], members = ['123456789012345678']) == ROOM

def test_the_audience_of_a_dm_and_of_a_room():
    people = People(TABLE)
    assert people.audience(_message('123456789012345678', 'dm-77'), platform = 'discord') == ['anna']
    assert People().audience(_message('42', 'dm-1'), platform = 'discord') == ['42']
    # a room : its members, named by their person when known (a member once), `None` without members
    room = _message('7', 'room', is_dm = False)
    members = ['7', '123456789012345678', '42', '42']
    assert people.audience(room, platform = 'discord', channel_members = lambda _: members) == ['7', 'anna', 'pazu']
    assert people.audience(room, platform = 'discord', channel_members = lambda _: None) is None
    assert people.audience(room, platform = 'discord') is None

def test_the_presence_names_known_people():
    with pytest.raises(ValueError, match = 'presence'): People(TABLE, presence = ['sophie'])

def test_the_admins_are_the_people_of_the_admin_accounts():
    people = People(TABLE, admin_accounts = ['web:anna', 'web:unknown'])
    assert people.admins == ['anna']
    assert people.is_admin('discord', '123456789012345678') and not people.is_admin('discord', '42')

def test_the_accounts_are_reloaded_from_their_file(tmp_path):
    path = tmp_path / 'accounts.json'
    path.write_text(json.dumps(TABLE))
    people = People(str(path), admin_accounts = ['discord:5'])
    path.write_text(json.dumps({** TABLE, 'sophie' : ['discord:5']}))
    assert people.reload().person_of('discord', '5') == 'sophie' and people.admins == ['sophie']
    path.write_text(json.dumps({'anna' : ['discord:5'], 'sophie' : ['discord:5']}))
    with pytest.raises(ValueError): people.reload()
    # an invalid table keeps the previous one
    assert people.person_of('discord', '5') == 'sophie'
