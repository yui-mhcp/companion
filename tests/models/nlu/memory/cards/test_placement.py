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

""" The placement of the ``cards`` memory (`CardPlacement`) : its options validated together, analysed once per
configuration, the order of the layers kept, the caps of the gate (by layer), the publishers and the exclusivity, its persisted options. """

from types import SimpleNamespace

import pytest

from models.nlu.memory.cards.placement import CardPlacement

LAYERS  = {'public' : {'access' : 'open'}, 'protected' : {'access' : 'announced'}}

def _conv(conv_id = 'a', directory = '/agent'):
    return SimpleNamespace(id = conv_id, directory = directory)

def test_a_configuration_is_analysed_once():
    config = {'store' : 'conversation', 'layers' : LAYERS, 'writer' : {'max_turns' : 2}}
    placement = CardPlacement.of(config)
    # the other options of the memory are ignored
    assert CardPlacement.of({** config, 'writer' : False}) is placement
    assert CardPlacement.of({}).store == 'conversation' and not CardPlacement.of({}).layers

def test_the_order_of_the_layers_is_kept():
    assert [layer.name for layer in CardPlacement.of({'layers' : LAYERS}).layers] == ['public', 'protected']
    reverse = {'protected' : LAYERS['protected'], 'public' : LAYERS['public']}
    assert [layer.name for layer in CardPlacement.of({'layers' : reverse}).layers] == ['protected', 'public']

def test_an_invalid_placement_is_refused():
    for config in (
        {'store' : 'user'},
        {'store' : 'conversation', 'owner' : ['anna']},
        {'store' : 'agent', 'layers' : LAYERS},
        {'publish' : {'publishers' : 'all', 'concurrency' : 'exclusive'}},
        {'layers' : LAYERS, 'publish' : {'publishers' : 'all'}},
        {'layers' : LAYERS, 'publish' : {'publishers' : 'all', 'concurrency' : 'exclusive', 'gate' : {'unknown' : 1}}},
        {'layers' : LAYERS, 'publish' : {'publishers' : ['a'], 'gate' : {'caps' : {'secret' : ['x']}}}},
        {'layers' : LAYERS, 'publish' : {'publishers' : ['a'], 'gate' : {'caps' : {'private' : 'anna'}}}}
    ):
        with pytest.raises(ValueError): CardPlacement.of(config)

def test_the_caps_of_the_gate():
    caps = {'private' : ['*intim*'], 'protected' : ('anna', )}
    placement = CardPlacement.of({'layers' : LAYERS, 'publish' : {'publishers' : ['a'], 'gate' : {'caps' : caps}}})
    assert placement.publish['gate']['caps'] == {'private' : ['*intim*'], 'protected' : ['anna']}

def test_the_publishers_and_the_exclusivity():
    exclusive = CardPlacement.of({'layers' : LAYERS, 'publish' : {'publishers' : 'all', 'concurrency' : 'exclusive'}})
    assert exclusive.is_publisher(_conv()) and exclusive.is_exclusive(_conv())
    # an in-memory agent has no occupant
    assert not exclusive.is_exclusive(_conv(directory = None))

    leader = CardPlacement.of({'layers' : LAYERS, 'publish' : {'publishers' : ['admin']}})
    assert leader.is_publisher(_conv('admin')) and not leader.is_publisher(_conv('b'))
    assert not leader.is_exclusive(_conv('admin'))
    assert not CardPlacement.of({'layers' : LAYERS}).is_publisher(_conv())

def test_the_persisted_options():
    assert CardPlacement.of({}).get_config() == {'store' : 'conversation'}
    config = CardPlacement.of({'store' : 'agent', 'owner' : ['anna'], 'groups' : True}).get_config()
    assert config == {'store' : 'agent', 'owner' : ['anna'], 'groups' : True}
    config = CardPlacement.of({'layers' : LAYERS, 'publish' : {'publishers' : 'all', 'concurrency' : 'exclusive'}}).get_config()
    assert list(config['layers']) == ['public', 'protected'] and config['publish']['publishers'] == 'all'
    assert CardPlacement.of(config) is CardPlacement.of(config)
