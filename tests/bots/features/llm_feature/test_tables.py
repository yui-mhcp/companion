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

""" The tables of the agent (`bots.features.llm_feature.tables`) and the people of the bot as `LLMFeature` uses them : the
person of an account is the user given to the model, the DM of a person its conversation whatever the platform, a refused
message a refused turn, the names of the speakers, the description of the channels. """

import json
import asyncio

import pytest

from bots.core.message import Message
from models.nlu.conversations import TurnRefused

from .test_feature import _feature

TABLE   = {'anna' : ['web:anna', 'discord:123456789012345678'], 'pazu' : ['discord:42']}

def _message(user_id, channel_id, *, platform = 'discord', is_dm = True):
    return Message(context = None, text = 'Salut', user = 'pseudo', user_id = user_id, channel_id = channel_id,
                   is_dm = is_dm, platform = platform)

##############################
#        `LLMFeature`        #
##############################

def test_without_accounts_a_user_is_its_platform_id():
    feature = _feature()
    assert feature.identity(_message('42', 'c1')) == ('c1', '42')
    config = feature.prepare_config('hi', '42', 'c1', attachments = {}, origin = _message('42', 'c1'))
    # the stable id of the speaker reaches the model (the participants, the people of the memories)
    assert config['user_id'] == '42' and config['conv_id'] == 'c1'

def test_the_dm_of_a_person_is_its_conversation_on_every_platform():
    feature = _feature(accounts = TABLE)
    assert feature.identity(_message('123456789012345678', 'dm-77')) == ('anna', 'anna')
    assert feature.identity(_message('anna', 'anna', platform = 'web')) == ('anna', 'anna')
    config = feature.prepare_config('hi', '123456789012345678', 'dm-77', attachments = {}, origin = _message('123456789012345678', 'dm-77'))
    assert (config['conv_id'], config['user_id']) == ('anna', 'anna')
    assert feature.conversation_of(_message('123456789012345678', 'dm-77')) == 'anna'

def test_a_dm_of_an_unknown_account_is_refused():
    feature = _feature(accounts = TABLE)
    with pytest.raises(TurnRefused) as error: feature.identity(_message('999', 'dm-99'))
    assert error.value.code == 'account'
    with pytest.raises(TurnRefused): feature.prepare_config('hi', '999', 'dm-99', attachments = {}, origin = _message('999', 'dm-99'))
    # its lock and its commands keep its channel
    assert feature.conversation_of(_message('999', 'dm-99')) == 'dm-99'

def test_the_channels_are_validated_against_the_people():
    with pytest.raises(ValueError, match = 'channels'): _feature(accounts = TABLE, channels = {'anna' : 'un salon'})

def test_the_tables_are_reloaded_from_their_files(tmp_path):
    path, names = tmp_path / 'accounts.json', tmp_path / 'names.json'
    path.write_text(json.dumps(TABLE))
    names.write_text(json.dumps({'anna' : 'Anna'}))
    feature = _feature(accounts = str(path), names = str(names))
    path.write_text(json.dumps({** TABLE, 'sophie' : ['discord:5']}))
    names.write_text(json.dumps({'anna' : 'Anna', '5' : 'Sophie'}))
    answer = asyncio.run(feature.accounts(_message('anna', 'anna')))
    assert '3' in answer['en'] and feature.bot.people.person_of('discord', '5') == 'sophie' and feature.tables.names['5'] == 'Sophie'
    # an invalid table keeps the previous ones, all of them
    path.write_text(json.dumps({'anna' : ['discord:5'], 'sophie' : ['discord:5']}))
    names.write_text(json.dumps({}))
    asyncio.run(feature.accounts(_message('anna', 'anna')))
    assert feature.bot.people.person_of('discord', '5') == 'sophie' and feature.tables.names['5'] == 'Sophie'
    # people clashing with the channels : the people are kept as well
    path.write_text(json.dumps({** TABLE, 'c9' : ['discord:9']}))
    feature.tables.channels = {'c9' : 'un salon'}
    feature.tables._sources['channels'] = {'c9' : 'un salon'}
    asyncio.run(feature.accounts(_message('anna', 'anna')))
    assert feature.bot.people.person_of('discord', '9') is None

def test_a_guest_does_not_pass_for_a_known_speaker():
    feature = _feature(accounts = TABLE, names = {'anna' : 'Anna'}, agent = 'Totoro')
    guest = Message(context = None, text = 'Salut', user = 'Anna', user_id = '7', username = 'mallory', channel_id = 'room',
                    is_dm = False, platform = 'discord')
    assert feature.tables.speaker_label(guest) == 'Anna (@mallory)'
    assert feature.tables.speaker_label(guest, default = 'totoro !') == 'totoro ! (@mallory)'
    assert feature.tables.speaker_label(guest, default = 'Nausicaä') == 'Nausicaä'
    # a known speaker keeps its known name
    assert feature.tables.speaker_label(_message('123456789012345678', 'room', is_dm = False), 'anna') == 'Anna'
    config = feature.prepare_config('hi', '7', 'room', attachments = {}, user = 'Anna', origin = guest)
    assert config['user'] == 'Anna (@mallory)'

def test_the_tables_are_updated_and_written(tmp_path):
    names = tmp_path / 'names.json'
    names.write_text(json.dumps({'anna' : 'Anna'}))
    feature = _feature(accounts = TABLE, names = str(names), agent = 'Totoro')

    result = asyncio.run(feature.update_tables(names = {'7' : 'Nausicaä', 'anna' : 'Marnie'}, overwrite = False))
    # an existing entry is kept without `overwrite`, the file written readable
    assert result == {'added' : {'names' : ['7'], 'channels' : []}, 'skipped' : {}}
    assert json.loads(names.read_text(encoding = 'utf-8')) == {'anna' : 'Anna', '7' : 'Nausicaä'} and 'Nausicaä' in names.read_text(encoding = 'utf-8')
    # a reserved name is skipped without `overwrite`, refused with it
    assert asyncio.run(feature.update_tables(names = {'8' : 'totoro'}, overwrite = False))['skipped'] == {'8' : 'totoro'}
    with pytest.raises(ValueError): asyncio.run(feature.update_tables(names = {'8' : 'ANNA'}))
    assert asyncio.run(feature.update_tables(names = {'anna' : 'Marnie'}))['added']['names'] == ['anna']
    # a table without file is updated in memory
    asyncio.run(feature.update_tables(channels = {'c9' : 'un salon de révisions'}))
    assert feature.tables.channels == {'c9' : 'un salon de révisions'} and feature.tables.names['anna'] == 'Marnie'

def test_an_invalid_update_writes_nothing(tmp_path):
    names = tmp_path / 'names.json'
    names.write_text(json.dumps({}))
    feature = _feature(accounts = TABLE, names = str(names))
    # a channel named like a person : refused by the validation of the tables
    with pytest.raises(ValueError): asyncio.run(feature.update_tables(names = {'7' : 'Nausicaä'}, channels = {'anna' : 'un salon'}))
    assert json.loads(names.read_text()) == {} and feature.tables.names == {} and feature.tables.channels == {}

def test_the_known_names_are_a_hook_of_the_bot(tmp_path):
    """ What the accounts of the web read to name the people an account may be created for """
    names = tmp_path / 'names.json'
    names.write_text(json.dumps({'anna' : 'Anna', '42' : 'Pazu'}))
    feature = _feature(accounts = TABLE, names = str(names))
    assert feature.known_names(['anna', '42', 'nobody']) == {'anna' : 'Anna', '42' : 'Pazu'}
