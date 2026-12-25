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
    What the hooks of an `InnerTool` return, typed : a client renders their `to_dict()` (json-able), whatever the
    tool.

        - `Notice`      : what the agent of an inner conversation hears once, as soon as it is true (`notices`)
        - `EditableText`: a text of a delivery its approvers may edit (`editable`)
        - `EditableChoice` : a value of a delivery its approvers choose among a few (`editable`, e.g. an image joined or
                          removed), edited as a text : its value
        - `Closing`     : how an inner conversation ended, given to the tool formatting its outcome (`output`)

    What the clients show of an inner conversation while it lives (`display`) and what the approvers of its delivery read
    before deciding it (`preview`) are `View`s of `tools/views.py`.
"""

from typing import Any, Optional, Sequence
from dataclasses import dataclass

from ..views import TEXT

# the format of an editable value chosen among a few (the formats of an editable text : `TEXT`, `MARKDOWN` of `views.py`)
CHOICE      = 'choice'

@dataclass(frozen = True)
class Notice:
    """ What the agent of an inner conversation hears as soon as it is true : its `key` (heard once per opening of the
        inner conversation) and its `text` """
    key     : str
    text    : str

@dataclass
class EditableText:
    """ A text of a delivery its approvers may edit : its `key` (what the tool writes), its `text`, its `label`
        (default : its key), its `format` (`text` / `markdown`) and its `max_length` (`None` : unbounded) """
    key     : str
    text    : str   = ''
    label   : Optional[str] = None
    format  : str   = TEXT
    max_length  : Optional[int] = None

    def __post_init__(self):
        if not self.key: raise ValueError('An editable text needs its `key`')
        self.key, self.text = str(self.key), str(self.text or '')

    def to_dict(self):
        return {
            'key' : self.key, 'label' : str(self.label or self.key), 'text' : self.text, 'format' : self.format or TEXT,
            'max_length' : self.max_length
        }

@dataclass
class EditableChoice(EditableText):
    """ A value of a delivery its approvers choose among its `choices` (`[(value, label)]`, at least two) : its `text` is
        the value chosen, edited as a text (`{key : value}`), its format `choice` """
    choices : Sequence[Any] = ()
    format  : str   = CHOICE

    def __post_init__(self):
        super().__post_init__()
        self.format  = CHOICE
        self.choices = [(str(value), str(label)) for value, label in self.choices or ()]
        values = [value for value, _ in self.choices]
        if len(set(values)) < 2 or len(set(values)) != len(values):
            raise ValueError('An editable choice has at least two distinct values, got {}'.format(values))
        if self.text not in values:
            raise ValueError('The value {!r} of {!r} is not among its choices {}'.format(self.text, self.key, values))

    @property
    def values(self):
        """ The values it may take """
        return [value for value, _ in self.choices]

    def to_dict(self):
        return {
            ** super().to_dict(), 'choices' : [{'value' : value, 'label' : label} for value, label in self.choices]
        }

@dataclass
class Closing:
    """ How an inner conversation ended, for the text given back to its parent : its `status`, its `result` (its
        delivery, else the `outcome` of its tool), the `reason` of the decision that closed it (`None` : none, or
        delivered), its last `summaries` (their texts) and how long its last opening lasted (`duration`, in seconds,
        `None` : unknown) """
    status  : str
    result  : Any   = None
    reason  : Optional[str] = None
    summaries   : Sequence[str] = ()
    duration    : Optional[float]   = None
