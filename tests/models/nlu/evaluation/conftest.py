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

""" Fixtures for the ``models.nlu.evaluation`` test-suite (keras-free, see `_base.py`). """

import os

import pytest

from ._base import EchoTarget, syco_scenario, natural_scenario, write_scenario


@pytest.fixture
def scenario_root(tmp_path):
    """ A scenario tree holding the two builder scenarios (`en.chat.demo` + `en.qa.demo`) """
    directory = str(tmp_path / 'scenarios')
    write_scenario(directory, syco_scenario())
    write_scenario(directory, natural_scenario())
    return directory


@pytest.fixture
def run_dir(tmp_path):
    """ A fresh (not yet created) artifact directory """
    return str(tmp_path / 'run')


@pytest.fixture
def experiment():
    """ A minimal experiment config (the target is always injected in the tests) """
    return {'name' : 'test-exp'}


@pytest.fixture
def echo_target():
    return EchoTarget()
