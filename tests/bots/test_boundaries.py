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

import sys
import subprocess

import pytest

# the packages of the repository `bots.core` and the web platform never import (they run without them)
FORBIDDEN   = ('utils', 'models', 'loggers', 'architectures', 'runtimes', 'web')
MODULES     = (
    'bots.core.bot', 'bots.core.people', 'bots.core.state', 'bots.core.commands', 'bots.core.audio',
    'bots.core.document_manager', 'bots.core.resources', 'bots.core.exchange', 'bots.core.events',
    'bots.platforms.platform', 'bots.platforms.web.platform', 'bots.platforms.web.protocol',
    'bots.platforms.web.rooms', 'bots.platforms.web.sessions', 'bots.platforms.web.requests',
    'bots.platforms.web.accounts'
)

def _imports_without(modules, forbidden):
    """ Import `modules` in a fresh interpreter where the packages `forbidden` cannot be imported """
    code = 'import sys\nfor name in {!r}: sys.modules[name] = None\n'.format(forbidden) + ''.join(
        'import {}\n'.format(module) for module in modules
    )
    return subprocess.run([sys.executable, '-c', code], capture_output = True, text = True)

def test_the_core_and_the_web_platform_never_import_the_rest_of_the_repository():
    result = _imports_without(MODULES, FORBIDDEN)
    assert result.returncode == 0, result.stderr

def test_the_web_platform_is_imported_without_its_server():
    result = _imports_without(('bots.platforms.web.platform', ), FORBIDDEN + ('fastapi', 'uvicorn'))
    assert result.returncode == 0, result.stderr

def test_the_web_application_never_imports_the_rest_of_the_repository():
    pytest.importorskip('fastapi')
    result = _imports_without(('bots.platforms.web.api', ), FORBIDDEN)
    assert result.returncode == 0, result.stderr

def test_the_wire_format_only_needs_the_standard_library():
    result = _imports_without(('bots.platforms.web.protocol', ), FORBIDDEN + ('numpy', 'fastapi', 'uvicorn'))
    assert result.returncode == 0, result.stderr
