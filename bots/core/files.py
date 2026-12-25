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

"""
    The json files of the bots (their tables, their rooms, their states), standard library only : `bots.core` never
    imports the root `utils` package.
"""

import os
import json

def read_json(path, what = 'json', *, default = None):
    """ The content of the json file `path` (the table `what`) : `default` when it does not exist, else a
        `FileNotFoundError` when `default` is `None` """
    if not os.path.exists(path):
        if default is not None: return default
        raise FileNotFoundError('The {} file {} does not exist'.format(what, path))
    with open(path, 'r', encoding = 'utf-8') as file:
        return json.load(file)

def write_json(path, data, *, indent = 4):
    """ Write `data` to `path`, readable (the tables are also edited by hand) and atomically : written aside, synced,
        then moved onto `path` (a crash never leaves a partial file) """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok = True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding = 'utf-8') as file:
        file.write(json.dumps(data, ensure_ascii = False, indent = indent) + '\n')
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)
