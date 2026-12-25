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
    The people a bot knows across its platforms, and what they decide for a message (`People`) :
        - `accounts` : `{person : ['platform:id', ...]}` — each person (a stable id : the user given to the agent, the
          id of its DM) and its accounts on the platforms (`web:alice`, `discord:123456789012345678`). An account
          belongs to one person at most ;
        - `presence` : the people every conversation requires ;
        - `rooms` : the scopes of the rooms of the bot (`Platform.room_scopes`) ;
        - the admins : the people of the admin accounts, admins on every platform ;
        - the audience of a conversation (`People.audience`) : the people who may read it, given to the agent (the
          rule of a conversation reading another one, `models.nlu.conversations.audience`).

    The table of the accounts is a `dict`, the path of a json file (reloaded by `People.reload`), or `None`.
"""

import re

from .files import read_json, write_json
from .message import DM_KIND, conversation_kind

# why a message is refused (see `People.identity`)
ACCOUNT     = 'account'
PRESENCE    = 'presence'
ROOM        = 'room'

# a person id (the id of its conversation of DM) and the platform of an account
_PERSON     = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.@-]*$')
_PLATFORM   = re.compile(r'^[a-z][a-z0-9_]*$')

class Refused(Exception):
    """ A message the people refuse : its `code` (`ACCOUNT`, `PRESENCE`, `ROOM`) and why """
    def __init__(self, code, message = None):
        super().__init__('{} : {}'.format(code, message) if message else code)
        self.code   = code
        self.message    = message

def account_key(platform, user_id):
    """ The key `platform:id` of an account (`None` : an unknown platform or user) """
    if not platform or user_id is None or user_id == '': return None
    return '{}:{}'.format(platform, user_id)

class Accounts:
    """
        The accounts of the known people, validated : a person id is a slug, an account `platform:id` with a slug
        platform (its id always a string), an account belongs to one person at most

        Arguments :
            - table : `{person : ['platform:id', ...]}` (`None` / `{}` : no table)
    """
    def __init__(self, table = None):
        self.people = {}            # `{person : [account, ...]}`
        self._index = {}            # `{account : person}`
        for person, accounts in (table or {}).items():
            if not isinstance(person, str) or not _PERSON.match(person):
                raise ValueError('A person of `accounts` is a slug (letters, digits, `_.@-`), got {!r}'.format(person))
            if isinstance(accounts, str) or not isinstance(accounts, (list, tuple)):
                raise ValueError('The accounts of {!r} are a list of `platform:id`, got {!r}'.format(person, accounts))
            keys = []
            for account in accounts:
                key = _parse_account(account, person)
                if key in self._index and self._index[key] != person:
                    raise ValueError('The account {!r} belongs to {!r} and {!r}'.format(key, self._index[key], person))
                self._index[key] = person
                if key not in keys: keys.append(key)
            self.people[person] = keys

    def __bool__(self):
        return bool(self.people)

    def __len__(self):
        return len(self.people)

    def __contains__(self, person):
        return person in self.people

    def __repr__(self):
        return '<Accounts people={} accounts={}>'.format(len(self.people), len(self._index))

    def person_of(self, platform, user_id):
        """ The person of the account `user_id` of `platform` (`None` : unknown) """
        key = account_key(platform, user_id)
        return self._index.get(key, None) if key is not None else None

    def accounts_of(self, person, platform = None):
        """ The ids of the accounts of `person` (on `platform` only, without its prefix, when given) """
        accounts = self.people.get(person, [])
        if platform is None: return list(accounts)
        prefix = platform + ':'
        return [key[len(prefix) :] for key in accounts if key.startswith(prefix)]

    @classmethod
    def load(cls, table):
        """ The `Accounts` of `table` : an `Accounts`, a `dict`, the path of a json file, or `None` (no table) """
        if isinstance(table, cls): return table
        if table is None: return cls()
        if isinstance(table, str): table = read_json(table, 'accounts')
        if not isinstance(table, dict):
            raise ValueError('`accounts` is `{{person : [platform:id, ...]}}`, got {!r}'.format(table))
        return cls(table)

class People:
    """
        Arguments :
            - accounts  : the table of the accounts (see the module docstring)
            - presence  : `[person, ...]`, of `accounts` : a room whose members are unknown or miss one of them is
              refused (`PRESENCE`), so is the DM of another person
            - rooms     : the scopes of the rooms of the bot : a room matching none of them is refused (`ROOM`). `None` :
              every room
            - admin_accounts    : `['platform:id', ...]`, the accounts of the admins : their people are admins on every
              platform
    """
    def __init__(self, accounts = None, *, presence = None, rooms = None, admin_accounts = None):
        self.presence   = list(presence or [])
        self.rooms  = None if rooms is None else [str(scope) for scope in rooms]
        self.admin_accounts = [str(account) for account in admin_accounts or ()]

        self._source    = accounts
        self.accounts   = self._load(accounts)

    @property
    def admins(self):
        """ The people of the admin accounts """
        return list(dict.fromkeys(person for person in map(self._person_of_key, self.admin_accounts) if person))

    def __repr__(self):
        return '<People accounts={} presence={} rooms={}>'.format(len(self.accounts), self.presence, self.rooms)

    def person_of(self, platform, user_id):
        """ The person of the account `user_id` of `platform` (`None` : unknown) """
        return self.accounts.person_of(platform, user_id)

    def is_admin(self, platform, user_id):
        """ Whether the account `user_id` of `platform` is the one of an admin person """
        person = self.person_of(platform, user_id)
        return person is not None and person in self.admins

    def identity(self, origin, *, platform, room_scopes = None, channel_members = None):
        """
            `(conv_id, user_id)` of a message `origin` of `platform` : its conversation and the stable id of its author.
            Without accounts : its channel and the id of its platform. A DM of a known person is the conversation
            `{person}` on every platform. Raises a `Refused` : a DM of an unknown account (`ACCOUNT`) or of a person out
            of `presence` (`PRESENCE`), a room out of `rooms` (`ROOM`, its scopes given by `room_scopes(origin)`) or
            missing a person of `presence` among its members (`PRESENCE`, given by `channel_members(origin)`)
        """
        user_id, channel_id = getattr(origin, 'user_id', None), origin.channel_id
        person = self.person_of(platform, user_id) if self.accounts else None
        if conversation_kind(origin) == DM_KIND:
            if not self.accounts: return channel_id, user_id
            if person is None: raise Refused(ACCOUNT, 'the account {} is unknown'.format(user_id))
            if self.presence and person not in self.presence:
                raise Refused(PRESENCE, 'the DM of {} misses {}'.format(person, self.presence))
            return person, person
        if self.rooms is not None:
            scopes = room_scopes(origin) if room_scopes is not None else []
            if not set(scopes or ()) & set(self.rooms):
                raise Refused(ROOM, 'the room {} is not one of the bot'.format(channel_id))
        if self.presence:
            members = channel_members(origin) if channel_members is not None else None
            present = {self.person_of(platform, member) for member in members or ()}
            missing = [person for person in self.presence if person not in present]
            if members is None or missing:
                raise Refused(PRESENCE, 'the room {} misses {}'.format(channel_id, missing or 'its members'))
        return channel_id, person or user_id

    def audience(self, origin, *, platform, channel_members = None):
        """
            The stable ids of the people who may read the conversation of a message `origin` of `platform` (see
            `Conversation.audience`) : the person of a DM (its platform id without accounts), the members of a room
            (`channel_members(origin)`, each named by its person when known, else its platform id) — `None` : unknown
        """
        user_id = getattr(origin, 'user_id', None)
        if conversation_kind(origin) == DM_KIND:
            person = self.person_of(platform, user_id) if self.accounts else None
            person = person or user_id
            return [str(person)] if person is not None else None

        members = channel_members(origin) if channel_members is not None else None
        if members is None: return None
        audience = [self.person_of(platform, member) or member for member in members]
        return list(dict.fromkeys(str(person) for person in audience if person is not None))

    def reload(self):
        """ Load the accounts again from their source : a failure keeps the current ones """
        self.accounts = self._load(self._source)
        return self

    def add_accounts(self, additions):
        """
            Add `{person : ['platform:id', ...]}` to the table (a new person, or new accounts of a person) : validated
            (an account belongs to one person at most), written to its file (atomically) when it is one, the people
            known again. The table is read from its source first : what was edited by hand is kept. Blocking
        """
        if not additions: return self
        source = self._source
        table  = read_json(source, 'accounts') if isinstance(source, str) else dict(source or {})
        table  = {person : list(accounts) for person, accounts in table.items()}
        for person, accounts in additions.items():
            current = table.setdefault(person, [])
            current.extend(account for account in accounts if account not in current)
        accounts = self._load(table)
        if isinstance(source, str): write_json(source, table)
        else: self._source = table
        self.accounts = accounts
        return self

    def _load(self, accounts):
        """ The `Accounts` of `accounts`, validated against `presence` (`ValueError`) """
        accounts = Accounts.load(accounts)
        unknown = [person for person in self.presence if person not in accounts]
        if unknown: raise ValueError('`presence` names people without accounts : {}'.format(unknown))
        return accounts

    def _person_of_key(self, key):
        platform, _, user_id = key.partition(':')
        return self.person_of(platform, user_id)

def _parse_account(account, person):
    """ The key of `account` (`platform:id`, split at its first `:`) — `ValueError` for another form """
    if not isinstance(account, str) or ':' not in account:
        raise ValueError('An account of {!r} is a `platform:id` string, got {!r}'.format(person, account))
    platform, user_id = account.split(':', 1)
    if not _PLATFORM.match(platform) or not user_id.strip():
        raise ValueError('An account of {!r} is a `platform:id` string, got {!r}'.format(person, account))
    return '{}:{}'.format(platform, user_id.strip())
