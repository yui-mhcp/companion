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
    The comparison of the names of people : without case nor accents (`normalize`), nor punctuation (`name_key`).
"""

import re
import unicodedata

def normalize(text):
    """ `text` in lower case, without accents """
    text = unicodedata.normalize('NFKD', text.lower())
    return ''.join(c for c in text if not unicodedata.combining(c))

def name_key(name):
    """ `name` without case, accents nor punctuation : two names of the same key are the same name """
    return re.sub(r'[\W_]+', '', normalize(str(name or '')))
