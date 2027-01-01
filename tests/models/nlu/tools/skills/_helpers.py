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

""" A skill written in a folder of the tests (``write_skill``) : its ``SKILL.md``, its ``skill.py``, its tests. """

import sys
import textwrap

import pytest

# a test which runs the tests of a skill, or stops a skill at its timeout
runs_skills = pytest.mark.skipif(sys.platform == 'win32', reason = 'the skills in python are not supported on Windows yet')

ECHO_CODE = '''
from typing import Annotated, Literal, Optional

def echo(text: Annotated[str, "the text to repeat"], times: Annotated[int, "how many times"] = 2,
         sep: Literal['-', ' '] = ' ', tags: Optional[list[str]] = None) -> dict:
    """ Repeats `text` """
    print('noise on stdout')
    if times < 0: raise ValueError('times is positive')
    if times > 100:
        import time
        time.sleep(times)
    return {'text' : sep.join([text] * times), 'tags' : tags or []}
'''

ECHO_TEST = '''
from skill import echo

def test_echo():
    assert echo('a', 3, '-')['text'] == 'a-a-a'
'''

def manifest(name, *, description = 'Repeats a text.', metadata = None):
    lines = ['---', 'name: {}'.format(name), 'description: {}'.format(description)]
    metadata = {'description_fr' : 'Répète un texte.', 'examples' : ['répète bonjour trois fois'], ** (metadata or {})}
    lines.append('metadata:')
    for key, value in metadata.items():
        lines.append('  {}: {}'.format(key, value if not isinstance(value, list) else '[{}]'.format(', '.join(value))))
    return '\n'.join(lines + ['---', 'Use it to repeat a text.', ''])

def write_skill(root, name = 'echo', *, code = ECHO_CODE, test = ECHO_TEST, entry = None, metadata = None, text = None):
    """ The skill `name` in `root` (a `pathlib.Path`) : its folder """
    folder = root / name
    (folder / 'tests').mkdir(parents = True, exist_ok = True)
    metadata = dict(metadata or {})
    metadata.setdefault('entry', entry or 'skill.py:echo')
    (folder / 'SKILL.md').write_text(text if text is not None else manifest(name, metadata = metadata), encoding = 'utf-8')
    (folder / 'skill.py').write_text(textwrap.dedent(code), encoding = 'utf-8')
    if test is not None: (folder / 'tests' / 'test_skill.py').write_text(textwrap.dedent(test), encoding = 'utf-8')
    return folder
