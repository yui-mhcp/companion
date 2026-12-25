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
    **The review of a delivery** : what its approvers read before deciding it (`InnerTool.review` : its
    `preview`, its `editable` texts and a `version`, a hash of both), and the generic checks of their edits
    (`check_edits`) before the tool writes them (`InnerTool.edit`).
"""

import json
import difflib
import hashlib

from utils.translation import Translation, get_translation
from ...conversations.refusal import EDITS_INVALID, TurnRefused
from .results import EditableChoice, EditableText

_TEXTS  = {
    'too_long'  : Translation(
        fr = '{key} dépasse {max_length} caractères.', en = '{key} exceeds {max_length} characters.'
    ),
    'not_a_choice'  : Translation(
        fr = '{value} n\'est pas un choix de {key} ({choices}).', en = '{value} is not a choice of {key} ({choices}).'
    )
}

def check_edits(fields, edits, lang = 'en'):
    """
        The `edits` of an approver (`{key : text}`) checked against the editable texts of a delivery (`fields`,
        `EditableText`s) : each key one of them, each text a string within its `max_length` (one of its values for an
        `EditableChoice`) — `TurnRefused`
        (`edits_invalid`, its reason in `lang`) otherwise. Returns the edits that change their text (`{key : text}`, the
        line ends normalized)
    """
    if not isinstance(edits, dict):
        raise TurnRefused(EDITS_INVALID, 'the edits are a mapping {{key : text}}, got {!r}'.format(type(edits)))
    fields  = {field.key : field for field in fields}
    changed = {}
    for key, text in edits.items():
        field = fields.get(key, None)
        if field is None: raise TurnRefused(EDITS_INVALID, '{!r} is not an editable text'.format(key))
        if not isinstance(text, str):
            raise TurnRefused(EDITS_INVALID, 'the edited text of {!r} is not a string'.format(key))
        text = text.replace('\r\n', '\n')
        if isinstance(field, EditableChoice) and text not in field.values:
            raise TurnRefused(EDITS_INVALID, get_translation(_TEXTS['not_a_choice'], lang).format(
                value = repr(text), key = field.label or field.key, choices = ', '.join(field.values)
            ))
        if field.max_length and len(text) > field.max_length:
            raise TurnRefused(EDITS_INVALID, get_translation(_TEXTS['too_long'], lang).format(
                key = field.label or field.key, max_length = field.max_length
            ))
        if text != field.text: changed[key] = text
    return changed

def editable_texts(values):
    """ The editable texts returned by a hook (`EditableText`s, a `TypeError` otherwise) """
    values = list(values or ())
    for value in values:
        if not isinstance(value, EditableText):
            raise TypeError('An editable text is an `EditableText`, got {!r}'.format(value))
    return values

def review_version(review):
    """ The version of a review (see `InnerTool.review`) : a hash of what it shows, its `version` excluded """
    content = {key : value for key, value in (review or {}).items() if key != 'version'}
    data    = json.dumps(content, ensure_ascii = False, sort_keys = True, default = str)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()[: 16]

def text_diff(before, after, name = 'text'):
    """ The unified difference between two versions of the text `name` """
    lines = difflib.unified_diff(
        (before or '').splitlines(keepends = True), (after or '').splitlines(keepends = True),
        fromfile = 'a/' + name, tofile = 'b/' + name
    )
    return ''.join(line if line.endswith('\n') else line + '\n' for line in lines)
