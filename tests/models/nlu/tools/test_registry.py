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

""" The registry of the configured tools (`models.nlu.tools.registry`) : the tools of the mechanism, of a registered
package, of a dotted path ; the names no skill may take. """

import sys
import types

import pytest

from models.nlu.tools import Tool, registry, tool_from_spec
from models.nlu.tools.skills import SkillError, check_name


class Hello(Tool):
    """ A tool of a package of the tests """
    name    = 'hello_from_tests'

    def __init__(self, greeting = 'hi', ** kwargs):
        super().__init__(** kwargs)
        self.greeting = greeting

    def call(self):
        return self.greeting

@pytest.fixture
def package(monkeypatch):
    """ A package of tools (`tests_tools_package`), registered for the test only """
    module = types.ModuleType('tests_tools_package')
    module.Hello = Hello
    module.wave  = Tool(lambda: 'wave', name = 'wave_from_tests')
    monkeypatch.setitem(sys.modules, 'tests_tools_package', module)
    monkeypatch.setattr(registry, '_packages', [])
    registry.register_packages('tests_tools_package')
    return module

def test_the_tools_of_the_mechanism():
    assert {'finish', 'abandon'} <= registry.registered_names()
    with pytest.raises(ValueError):
        registry.resolve('hello_from_tests')

def test_the_tools_of_a_registered_package(package):
    assert registry.registered_packages() == ['tests_tools_package']
    assert registry.resolve('hello_from_tests') is Hello and 'hello_from_tests' in registry.registered_names()
    tool = tool_from_spec({'tool' : 'hello_from_tests', 'greeting' : 'salut'})
    assert isinstance(tool, Hello) and tool() == 'salut'
    # a registered tool is a name no skill may take
    with pytest.raises(SkillError):
        check_name('hello_from_tests')

def test_a_dotted_path():
    assert registry.resolve('{}:Hello'.format(__name__)) is Hello
    for name in ('{}:nothing'.format(__name__), 'no_such_module:Hello', '{}:pytest'.format(__name__)):
        with pytest.raises(ValueError):
            registry.resolve(name)

def test_an_instance_takes_no_argument(package):
    assert tool_from_spec('wave_from_tests') is package.wave
    with pytest.raises(ValueError):
        tool_from_spec({'tool' : 'wave_from_tests', 'unexpected' : 1})
