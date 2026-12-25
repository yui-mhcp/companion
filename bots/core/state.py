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

import os

from .files import read_json, write_json

class PersistentState(dict):
    """ A `dict` persisted as json in `filename` : loaded over the `defaults`, saved at each change of a key """
    def __init__(self, filename, ** defaults):
        super().__init__(defaults)
        self.filename = filename
        if os.path.exists(filename): super().update(read_json(filename, 'state', default = {}))

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.save()

    def __delitem__(self, key):
        super().__delitem__(key)
        self.save()

    def update(self, * args, ** kwargs):
        super().update(* args, ** kwargs)
        self.save()

    def save(self):
        write_json(self.filename, dict(self))
