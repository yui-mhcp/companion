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

""" The manifest of a skill (``SKILL.md``) : its name (a Python identifier, the name of its folder, never a tool of the
agent), its description in two languages, its entry, its examples, permissions and dependencies, its documentation. """

import pytest

from models.nlu.tools.skills import RESERVED, SkillError, check_name, parse_manifest, read_manifest, reserved_names

from ._helpers import manifest, write_skill

def test_parse_manifest():
    text = manifest('get_weather', metadata = {
        'version' : 2, 'entry' : 'skill.py:get_weather', 'permissions' : '{network: [api.open-meteo.com], secrets: [KEY]}',
        'dependencies' : ['requests>=2.31']
    })
    parsed = parse_manifest(text, folder = 'get_weather')
    # the other keys of `metadata` (its `version`) are ignored
    assert parsed.name == 'get_weather' and parsed.entry == 'skill.py:get_weather'
    assert parsed.get_description('fr') == 'Répète un texte.' and parsed.get_description('en') == 'Repeats a text.'
    assert parsed.network == ('api.open-meteo.com', ) and parsed.secrets == ('KEY', )
    assert parsed.dependencies == ('requests>=2.31', ) and parsed.examples == ('répète bonjour trois fois', )
    assert parsed.body == 'Use it to repeat a text.'

def test_default_entry_and_kind():
    parsed = parse_manifest('---\nname: echo\ndescription: d\n---\n')
    assert parsed.entry == 'skill.py:echo' and parsed.kind == 'native' and parsed.description_fr is None
    assert parsed.get_description('fr') == 'd'

@pytest.mark.parametrize('name', ['Get_weather', 'get-weather', '1st', '', 'x' * 65, None])
def test_invalid_names(name):
    with pytest.raises(SkillError) as error: check_name(name)
    assert error.value.code == 'name'

def test_reserved_names():
    """ The tools of the memories, and the registered tools (e.g. those of the inner conversations) """
    for name in ('read', 'open', 'finish', 'abandon'):
        assert name in reserved_names()
        with pytest.raises(SkillError): check_name(name)
    assert 'read' in RESERVED and 'finish' in RESERVED

@pytest.mark.parametrize('text, code', [
    ('no front matter', 'manifest'),
    ('---\nname: echo\n---\n', 'manifest'),
    ('---\nname: other\ndescription: d\n---\n', 'name'),
    ('---\nname: echo\ndescription: d\nmetadata:\n  kind: mcp\n---\n', 'kind'),
    ('---\nname: echo\ndescription: d\nmetadata:\n  entry: ../x.py:f\n---\n', 'manifest'),
    ('---\nname: [echo\n---\n', 'manifest')
])
def test_invalid_manifests(text, code):
    with pytest.raises(SkillError) as error: parse_manifest(text, folder = 'echo')
    assert error.value.code == code

def test_read_manifest(tmp_path):
    folder = write_skill(tmp_path)
    assert read_manifest(folder).name == 'echo'
    with pytest.raises(SkillError): read_manifest(tmp_path / 'missing')

def test_the_function_of_the_view():
    text = '---\nname: echo\ndescription: d\nmetadata:\n  display: {}\n---\n'
    assert parse_manifest(text.format('skill.py:display')).display == 'skill.py:display'
    assert parse_manifest('---\nname: echo\ndescription: d\n---\n').display is None
    for value in ('display', 'true', '../skill.py:display'):
        with pytest.raises(SkillError): parse_manifest(text.format(value))
