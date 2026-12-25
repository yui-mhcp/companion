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

""" The layers of an agent (`Layer`, `LayerSet`) : the policy of the agent — fixed by its first declaration (persisted),
a part of the layers and no publication accepted, a contradiction refused (`PolicyMismatch`), changed by an admin
(`configure_policy`), nothing fixed in memory ; the occupant, persisted. """

import os

import pytest

from models.nlu.memory.cards.space import Layer, LayerSet, PolicyMismatch

PUBLIC      = Layer('public')
PROTECTED   = Layer('protected', access = 'announced')
PUBLISH     = {'publishers' : 'all', 'concurrency' : 'exclusive', 'gate' : {}}

def _reopen(directory):
    LayerSet.release(directory)
    return LayerSet.open(directory)

def test_the_first_declaration_fixes_the_policy(tmp_path):
    directory = str(tmp_path)
    try:
        LayerSet.open(directory).declare([PUBLIC, PROTECTED], publish = PUBLISH)
        assert os.path.isfile(os.path.join(directory, 'memory', 'layers', 'policy.json'))

        policy = _reopen(directory).policy
        assert policy['layers'] == {'public' : PUBLIC.get_config(), 'protected' : PROTECTED.get_config()}
        # the options of the gate are not a part of the policy
        assert policy['publish'] == {'publishers' : 'all', 'concurrency' : 'exclusive'}
    finally:
        LayerSet.release(directory)

def test_a_part_of_the_layers_and_no_publication_are_accepted(tmp_path):
    directory = str(tmp_path)
    try:
        layers = LayerSet.open(directory)
        layers.declare([PUBLIC, PROTECTED], publish = PUBLISH)
        layers.declare([PUBLIC])
        layers.declare([PROTECTED], publish = {** PUBLISH, 'gate' : {'dry_run' : True}})
        # a new layer is added
        layers.declare([Layer('friends')])
        assert set(layers.policy['layers']) == {'public', 'protected', 'friends'}
    finally:
        LayerSet.release(directory)

def test_a_contradiction_is_refused(tmp_path):
    directory = str(tmp_path)
    try:
        layers = LayerSet.open(directory)
        layers.declare([PUBLIC, PROTECTED], publish = PUBLISH)
        with pytest.raises(PolicyMismatch): layers.declare([Layer('protected', access = 'open')])
        with pytest.raises(PolicyMismatch): layers.declare([Layer('public', roots = ['agent', 'topic'])])
        with pytest.raises(PolicyMismatch):
            layers.declare(publish = {'publishers' : ['a'], 'concurrency' : 'parallel', 'gate' : {}})
        # nothing changed
        assert _reopen(directory).policy['layers']['protected'] == PROTECTED.get_config()
    finally:
        LayerSet.release(directory)

def test_an_admin_changes_the_policy(tmp_path):
    directory = str(tmp_path)
    try:
        LayerSet.open(directory).declare([PUBLIC, PROTECTED], publish = PUBLISH)
        LayerSet.configure_policy(directory, layers = {'protected' : {'access' : 'open'}, 'public' : None}, publish = None)
        policy = _reopen(directory).policy
        assert policy == {'layers' : {'protected' : {'access' : 'open', 'roots' : ['agent']}}, 'publish' : None}
        LayerSet.open(directory).declare([Layer('protected')], publish = {'publishers' : ['a'], 'concurrency' : 'parallel'})
    finally:
        LayerSet.release(directory)

def test_nothing_is_fixed_in_memory():
    layers = LayerSet.open(None)
    layers.declare([PUBLIC], publish = PUBLISH)
    layers.declare([Layer('public', access = 'announced')])
    assert layers.policy == {'layers' : {}, 'publish' : None}

def test_the_occupant_is_persisted(tmp_path):
    directory = str(tmp_path)
    try:
        LayerSet.open(directory).occupy('a')
        assert _reopen(directory).occupant == 'a'
        assert not LayerSet.open(directory).vacate('b') and LayerSet.open(directory).vacate('a')
        assert _reopen(directory).occupant is None
    finally:
        LayerSet.release(directory)
