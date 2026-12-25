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

# the gateway runs on a small machine with `fastapi` / `uvicorn` only : nothing else of the repository
FORBIDDEN   = ('bots', 'utils', 'models', 'loggers', 'architectures', 'runtimes', 'numpy')

def test_the_gateway_never_imports_the_rest_of_the_repository():
    code = 'import sys\nfor name in {!r}: sys.modules[name] = None\n'.format(FORBIDDEN) + (
        'import web, web.auth, web.users, web.sync, web.gateway, web.local\n'
        'web.gateway.create_gateway({}, cookie_secret = "s", bot_url = "http://bot")\n'
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output = True, text = True)
    assert result.returncode == 0, result.stderr
