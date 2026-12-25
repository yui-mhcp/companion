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

""" The options of the `cards` memory (`options.py`) : a `dict` over defaults, nested defaults, switched off, the kwargs
of a task. """

import pytest

from models.nlu.memory.cards.options import resolve_options, task_kwargs

DEFAULTS = {'a' : 1, 'b' : 2, 'nested' : {'x' : 1, 'y' : 2}}

def test_a_dict_overrides_the_defaults():
    assert resolve_options('o', None, DEFAULTS) == DEFAULTS and resolve_options('o', True, DEFAULTS) == DEFAULTS
    assert resolve_options('o', {'a' : 3}, DEFAULTS) == {** DEFAULTS, 'a' : 3}
    with pytest.raises(ValueError, match = 'Unknown'): resolve_options('o', {'c' : 3}, DEFAULTS)

def test_a_nested_option_is_merged_key_by_key():
    options = resolve_options('o', {'nested' : {'y' : 5}}, DEFAULTS, nested = ('nested', ))
    assert options['nested'] == {'x' : 1, 'y' : 5} and DEFAULTS['nested'] == {'x' : 1, 'y' : 2}

def test_false_switches_an_optional_option_off():
    assert resolve_options('o', False, DEFAULTS, optional = True) is None
    with pytest.raises(ValueError): resolve_options('o', False, DEFAULTS)

def test_task_kwargs():
    assert task_kwargs(None) == {} and task_kwargs(True) == {} and task_kwargs(False) is None
    kwargs = {'model' : 'm'}
    assert task_kwargs(kwargs) == kwargs and task_kwargs(kwargs) is not kwargs
