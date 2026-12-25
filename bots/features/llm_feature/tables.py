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
    The tables an agent reads about its speakers and its channels (`AgentTables`) :
        - `names` : `{user_id : name}` — the known name of a speaker (by its person, else by the id of its account) ;
        - `channels` : `{channel_id : description}` — what a channel is (the `description` of its conversation).

    Each table is a `dict`, the path of a json file (written back by `update`, reloaded by `reload`), or `None`. The
    people and their accounts are the ones of the bot (`bots.core.people`).
"""

from ...core.files import read_json, write_json
from ...core.names import name_key

class AgentTables:
    """
        Arguments :
            - names / channels  : the tables (see the module docstring)
            - agent / user  : the name of the agent and the default speaker of its configuration (reserved names)
    """
    def __init__(self, names = None, channels = None, *, agent = None, user = None):
        self.agent  = agent
        self.user   = user
        # the people of the bot (`bind`) : a person is never the id of a channel
        self.people = None

        self._sources   = {'names' : names, 'channels' : channels}
        self.names, self.channels = self._load(names, channels)

    def bind(self, people):
        """ Validate the tables against the people of the bot (`ValueError`), kept for the next updates """
        self._check(self.channels, people)
        self.people = people
        return self

    def speaker_name(self, user_id):
        """ The known name of the speaker `user_id`, `None` if unknown """
        if user_id is None: return None
        return self.names.get(str(user_id), None)

    def speaker_label(self, origin, person = None, *, default = None, user_id = None):
        """
            The name given to the model for the author of `origin` : its known name (by its `person`, else by the id
            of its account), else `default` (the name its platform gives). An unknown speaker with a reserved name
            (`is_reserved_name`) gets its handle as well (« Totoro (@pseudo) »)
        """
        user_id = user_id if user_id is not None else getattr(origin, 'user_id', None)
        name = self.speaker_name(person) or self.speaker_name(user_id)
        if name: return name
        name = default if default is not None else getattr(origin, 'user', None)
        if name and self.is_reserved_name(name):
            return '{} (@{})'.format(name, getattr(origin, 'username', None) or user_id)
        return name

    def is_reserved_name(self, name):
        """ Whether `name` is a known name, the name of the agent or the default speaker (see `name_key`) """
        key = name_key(name)
        if not key: return False
        reserved = list(self.names.values()) + [self.agent, self.user]
        return any(name_key(other) == key for other in reserved if other)

    def known_names(self, participants):
        """ `{participant : name}` of the `participants` with a known name """
        return {str(p) : self.names[str(p)] for p in participants or () if str(p) in self.names}

    def description(self, channel_id):
        """ The description of the channel `channel_id`, `None` if unknown """
        return self.channels.get(str(channel_id), None)

    def reload(self):
        """ Load the tables again from their sources, validated together : a failure keeps the current ones """
        self.names, self.channels = self._load(** self._sources)
        return self

    def update(self, names = None, channels = None, *, overwrite = True):
        """
            Add entries to `names` (`{user_id : name}`) and `channels` (`{channel_id : description}`), validated
            together, then written to their files (atomically : a table given as a `dict` is updated in memory). A name
            of another speaker or of the agent is refused (`ValueError`) ; with `overwrite = False`, an existing entry
            is kept and a reserved name skipped. Blocking

            Return :
                - result    : `{added : {table : [id, ...]}, skipped : {user_id : name}}`
        """
        new_names, new_channels = dict(self.names), dict(self.channels)
        added, skipped = {'names' : [], 'channels' : []}, {}
        for user_id, name in (names or {}).items():
            user_id, name = str(user_id), str(name or '').strip()
            if not name: raise ValueError('The name of {} is empty'.format(user_id))
            if not overwrite and user_id in new_names: continue
            if self._name_taken(name, user_id, new_names):
                if not overwrite:
                    skipped[user_id] = name
                    continue
                raise ValueError('The name {!r} is already the one of another speaker or of the agent'.format(name))
            new_names[user_id] = name
            added['names'].append(user_id)
        for channel_id, description in (channels or {}).items():
            channel_id, description = str(channel_id), str(description or '').strip()
            if not description or (not overwrite and channel_id in new_channels): continue
            new_channels[channel_id] = description
            added['channels'].append(channel_id)

        self._load(new_names, new_channels)
        if added['names']:      self._write('names', new_names)
        if added['channels']:   self._write('channels', new_channels)
        self.names, self.channels = new_names, new_channels
        return {'added' : added, 'skipped' : skipped}

    def _name_taken(self, name, user_id, names):
        """ Whether `name` is the name of another speaker of `names` or of the agent """
        key = name_key(name)
        if key and key == name_key(self.agent): return True
        return any(name_key(other) == key for other_id, other in names.items() if other_id != user_id)

    def _write(self, table, data):
        """ Write the table `table` to its file (atomically, readable : the tables are also edited by hand), or keep it
            in memory when its source is not a file """
        source = self._sources[table]
        if not isinstance(source, str):
            self._sources[table] = dict(data)
            return
        write_json(source, data, indent = 2)

    def _load(self, names, channels):
        """ `(names, channels)` loaded from their sources, validated against the people (`ValueError`) """
        names    = load_names(names)
        channels = load_table(channels, 'channels', '{channel_id : description}')
        if self.people is not None: self._check(channels, self.people)
        return names, channels

    @staticmethod
    def _check(channels, people):
        clash = [person for person in people.accounts.people if person in channels]
        if clash: raise ValueError('The people {} of `accounts` are also channels of `channels`'.format(clash))

def load_names(names):
    """ The names of the speakers `{user_id : name}` : a `dict`, the path of a json file, or `None` """
    return load_table(names, 'names', '{user_id : name}')

def load_table(table, what, shape):
    """ A table `{id : text}` (`what`, of `shape`) : a `dict`, the path of a json file, or `None` (`{}`), its ids as
        strings, its texts non-empty """
    if table is None: return {}
    if isinstance(table, str): table = read_json(table, what)
    if not isinstance(table, dict) or not all(isinstance(text, str) and text for text in table.values()):
        raise ValueError('`{}` is `{}`, got {!r}'.format(what, shape, table))
    return {str(key) : text for key, text in table.items()}
