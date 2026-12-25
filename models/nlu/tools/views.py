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
    The **views** : what a client shows of a tool beside the conversation, made of generic blocks any client renders,
    whatever the tool — a `View` : its `title`, its `summary` and its blocks (`BLOCKS` : `Text`, `Media`, `Facts`, `Note`,
    `Grid`, `Tiles`, `Diff`).

    Three sources :
        - an **inner conversation** : its current state, told again when it changes (`InnerTool.display`) ;
        - the **review** of its delivery : what its approvers read before deciding it (`InnerTool.preview`) ;
        - a **call** of any tool : what it found, fixed (`show_view`, `Tool.show`, the function `display` of a skill).
          The call emits a `Display` (an effect, see `effects.py`) : the turn tells it to its caller at once, and records it
          with its answer when it is committed. Only where the caller shows them (`BaseLLM.infer(host_display = True)`).

    A view is given to every reader of the conversation : what one of them may not know is never in it.

    The JSON of a view (`to_dict`) leaves out the keys at their default value, and writes a neutral cell of a grid as its
    text. `View.from_dict` reads a view written out of the engine (a skill) : every key and every value checked, its size
    bounded (`MAX_VIEW_LENGTH`), the blocks of the engine (`ENGINE_BLOCKS`) refused unless `trusted`.
"""

import json
import logging

from typing import Any, List, Optional, Sequence
from dataclasses import MISSING, dataclass, field, fields

from .effects import capturing, emit_effect

logger = logging.getLogger(__name__)

# the formats of a text
TEXT        = 'text'
MARKDOWN    = 'markdown'
# a text of fixed width
MONO        = 'mono'
# the tones of a cell of a grid, of a tile
TONES       = ('accent', 'agent', 'ok', 'warn', 'danger')
# the icons of a tile, drawn by the clients
ICONS       = (
    'sun', 'moon', 'partly', 'cloud', 'fog', 'drizzle', 'rain', 'snow', 'storm', 'wind', 'drop', 'temperature', 'clock',
    'calendar', 'place', 'star', 'check', 'alert', 'info'
)

# the longest view of a call (the characters of its JSON) : it is kept with the message of the turn and by the clients
MAX_VIEW_LENGTH = 16 * 1024

def _written(item, ** values):
    """ The JSON of `item` (a dataclass of this module) : its `values`, without those at their default """
    defaults = {f.name : f.default for f in fields(item)}
    return {key : value for key, value in values.items() if value != defaults.get(key, MISSING)}

@dataclass
class Fact:
    """ A line of values : its `label`, its `values`, `warn` : flagged to who reads it (e.g. a secret) """
    label   : str
    values  : List[Any] = field(default_factory = list)
    warn    : bool  = False

    def to_dict(self):
        return _written(self, label = self.label, values = list(self.values), warn = bool(self.warn))

@dataclass
class Text:
    """ A block of a view : a `text` in its `format` (`text` : as written, `markdown`, `mono` : fixed width, its spaces
        kept, e.g. a drawing), under a `label` """
    text    : str
    format  : str   = TEXT
    label   : Optional[str] = None

    def __post_init__(self):
        if self.format not in (TEXT, MARKDOWN, MONO): raise ValueError('Unknown format of a text : {!r}'.format(self.format))
        self.text = str(self.text or '')

    def to_dict(self):
        return _written(self, type = 'text', text = self.text, format = self.format, label = self.label)

@dataclass
class Media:
    """ A block of a view : the file `path` (an upload, e.g. an image a person sent), its description `alt` under a
        `label` — the caller replaces the path by what its clients can read """
    path    : str
    alt     : Optional[str] = None
    label   : Optional[str] = None

    def to_dict(self):
        return _written(self, type = 'media', path = self.path, alt = self.alt or None, label = self.label)

@dataclass
class Facts:
    """ A block of a view : lines of values (`Fact`s) """
    facts   : Sequence[Fact]    = ()

    def to_dict(self):
        return _written(self, type = 'facts', facts = [fact.to_dict() for fact in self.facts])

@dataclass
class Note:
    """ A block of a view : a sentence on its state (e.g. whose turn it is), flagged when it needs attention (`warn`) """
    text    : str
    warn    : bool  = False

    def to_dict(self):
        return _written(self, type = 'note', text = str(self.text), warn = bool(self.warn))

@dataclass
class Cell:
    """ A cell of a `Grid` : its `text` (`''` : empty), its `tone` (one of `TONES`, `None` : neutral), whether it is
        marked (`mark`, e.g. the last move) """
    text    : str   = ''
    tone    : Optional[str] = None
    mark    : bool  = False

    def __post_init__(self):
        if self.tone is not None and self.tone not in TONES: raise ValueError('Unknown tone of a cell : {!r}'.format(self.tone))
        self.text = str(self.text or '')

    def to_dict(self):
        """ Its text alone when it is neutral : a board is mostly made of such cells """
        if self.tone is None and not self.mark: return self.text
        return _written(self, text = self.text, tone = self.tone, mark = bool(self.mark))

@dataclass
class Grid:
    """ A block of a view : `rows` of cells (`Cell`s, or their texts), all of the same length (e.g. a board, the letters
        of a word), told by its `label` to who does not see it """
    rows    : Sequence[Sequence[Any]]
    label   : Optional[str] = None

    def __post_init__(self):
        self.rows = [[cell if isinstance(cell, Cell) else Cell(cell) for cell in row] for row in self.rows]
        if not self.rows or not self.rows[0] or len({len(row) for row in self.rows}) != 1:
            raise ValueError('The rows of a grid have the same length, at least one cell')

    def to_dict(self):
        return _written(self, type = 'grid', rows = [[cell.to_dict() for cell in row] for row in self.rows], label = self.label)

@dataclass
class Tile:
    """ A tile of `Tiles` : its `title` (e.g. a day), its `icon` (one of `ICONS`, `None` : none) told by its `alt` to who
        does not see it, its main `value`, a `detail` under it and its `tone` (one of `TONES`, `None` : neutral) """
    title   : str   = ''
    icon    : Optional[str] = None
    alt     : Optional[str] = None
    value   : str   = ''
    detail  : str   = ''
    tone    : Optional[str] = None

    def __post_init__(self):
        if self.icon is not None and self.icon not in ICONS:
            raise ValueError('Unknown icon of a tile : {!r} (one of {})'.format(self.icon, ', '.join(ICONS)))
        if self.tone is not None and self.tone not in TONES: raise ValueError('Unknown tone of a tile : {!r}'.format(self.tone))
        for key in ('title', 'value', 'detail'):
            value = getattr(self, key)
            setattr(self, key, '' if value is None else str(value))

    def to_dict(self):
        return _written(
            self, title = self.title, icon = self.icon, alt = self.alt, value = self.value, detail = self.detail,
            tone = self.tone
        )

@dataclass
class Tiles:
    """ A block of a view : small `Tile`s side by side, at least one (e.g. the days of a forecast), under a `label` """
    tiles   : Sequence[Tile]
    label   : Optional[str] = None

    def __post_init__(self):
        self.tiles = list(self.tiles or ())
        if not self.tiles: raise ValueError('Tiles hold at least one tile')

    def to_dict(self):
        return _written(self, type = 'tiles', tiles = [tile.to_dict() for tile in self.tiles], label = self.label)

@dataclass
class Diff:
    """ A block of a view : a unified difference (`text`, of one file or more, `''` : no change), e.g. the work a delivery
        would replace """
    text    : str

    def __post_init__(self):
        self.text = str(self.text or '')

    def to_dict(self):
        return _written(self, type = 'diff', text = self.text)

BLOCKS  = (Text, Media, Facts, Note, Grid, Tiles, Diff)
# the `type` of each block, as written in its `to_dict`
BLOCK_TYPES = {cls.__name__.lower() : cls for cls in BLOCKS}
# the blocks only the engine and its tools make, never a view written out of it (a `Media` names a file of the server)
ENGINE_BLOCKS   = ('media', 'diff')

@dataclass
class View:
    """
        What the clients show of a tool (see the module docstring) : its `title`, its `blocks` (`BLOCKS`, in order, a `str` :
        a `Text`) and its `summary`, the line standing for it where it is folded
    """
    title   : str
    blocks  : Sequence[Any] = ()
    summary : Optional[str] = None

    def __post_init__(self):
        self.blocks = [Text(block) if isinstance(block, str) else block for block in self.blocks or ()]
        for block in self.blocks:
            if not isinstance(block, BLOCKS): raise TypeError('Not a block of a view : {!r}'.format(block))

    def to_dict(self):
        return _written(self, title = str(self.title), summary = self.summary, blocks = [block.to_dict() for block in self.blocks])

    @classmethod
    def from_dict(cls, data, *, trusted = False):
        """ The view written as `data` (the format of `to_dict`, the optional keys left out), a `ValueError` telling what is
            wrong otherwise. `trusted` : whether it may hold the blocks of the engine (`ENGINE_BLOCKS`) """
        data   = _checked(cls, data, 'a view')
        blocks = data.pop('blocks', None)
        if not _is_text(data.get('title', None)) or not str(data['title']).strip(): raise ValueError('a view needs a `title`')
        if not isinstance(blocks, list) or not blocks: raise ValueError('a view needs `blocks`, a list')
        view = cls(blocks = [_read_block(block, trusted = trusted) for block in blocks], ** data)
        _check_length(view)
        return view

@dataclass
class Display:
    """ The view a call shows (an effect, applied by the turn as soon as its round is executed) : its `view`, the `tool`
        showing it (its name) and the id of the call (`call_id`, set by the executor) """
    view    : View
    tool    : Optional[str] = None
    call_id : Optional[str] = None

    def to_record(self):
        return {'call_id' : self.call_id, 'tool' : self.tool, 'display' : self.view.to_dict()}

def show_view(view, *, tool = None):
    """ Shows `view` beside the conversation, for the current call of `tool` (its name). Never fails the call : whether it
        is shown (`False` : out of a turn, nothing in it, too long or not json-able, logged) """
    if view is None or not capturing(): return False
    try:
        if not view.blocks: return False
        _check_length(view)
    except (TypeError, ValueError) as e:
        logger.warning('[tools] The view of {} is not shown : {}'.format(tool, e))
        return False
    emit_effect(Display(view, tool = tool))
    return True

##############################
#          Helpers           #
##############################

def _check_length(view):
    # `NaN` is not JSON : a client could not read it
    length = len(json.dumps(view.to_dict(), ensure_ascii = False, allow_nan = False))
    if length > MAX_VIEW_LENGTH:
        raise ValueError('the view is too long ({} characters, at most {})'.format(length, MAX_VIEW_LENGTH))

def _is_text(value):
    """ Whether `value` is a text, or a number written as one """
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)

def _checked(cls, data, what):
    """ A copy of `data`, the keys of the dataclass `cls` only : its scalars checked by their annotation (a flag, else a
        text), its lists left to the caller """
    if not isinstance(data, dict): raise ValueError('{} is an object, got {!r}'.format(what, data))
    known   = {f.name : f.type for f in fields(cls)}
    unknown = sorted(str(key) for key in data if key not in known)
    if unknown: raise ValueError('{} has no key {} (its keys : {})'.format(what, ', '.join(unknown), ', '.join(known)))
    for key, value in data.items():
        if known[key] is bool:
            if not isinstance(value, bool): raise ValueError('`{}` of {} is a boolean, got {!r}'.format(key, what, value))
        elif known[key] in (str, Optional[str]) and value is not None and not _is_text(value):
            raise ValueError('`{}` of {} is a text, got {!r}'.format(key, what, value))
    return dict(data)

def _read(cls, data, what):
    try:
        return cls(** _checked(cls, data, what))
    except TypeError as e:
        raise ValueError('{} is not complete : {}'.format(what, e)) from None

def _read_list(value, what):
    if not isinstance(value, list): raise ValueError('{} are a list, got {!r}'.format(what, value))
    return value

def _read_fact(data):
    fact = _read(Fact, data, 'a fact')
    for value in _read_list(fact.values, 'the `values` of a fact'):
        if not _is_text(value): raise ValueError('a value of a fact is a text, got {!r}'.format(value))
    return fact

def _read_cell(data):
    return Cell(str(data)) if _is_text(data) else _read(Cell, data, 'a cell')

def _read_block(data, *, trusted = False):
    """ The block written as `data` (`{type, …}`, a text : a `Text`) """
    if isinstance(data, str): return Text(data)
    if not isinstance(data, dict): raise ValueError('a block is an object, got {!r}'.format(data))
    data  = dict(data)
    kind  = data.pop('type', None)
    kinds = [name for name in BLOCK_TYPES if trusted or name not in ENGINE_BLOCKS]
    if kind not in kinds: raise ValueError('unknown block {!r} (one of {})'.format(kind, ', '.join(kinds)))

    what = 'the block `{}`'.format(kind)
    if kind == 'facts':
        data['facts'] = [_read_fact(fact) for fact in _read_list(data.get('facts', None), 'the `facts`')]
    elif kind == 'grid':
        data['rows'] = [
            [_read_cell(cell) for cell in _read_list(row, 'the cells of a row')]
            for row in _read_list(data.get('rows', None), 'the `rows` of a grid')
        ]
    elif kind == 'tiles':
        data['tiles'] = [_read(Tile, tile, 'a tile') for tile in _read_list(data.get('tiles', None), 'the `tiles`')]
    return _read(BLOCK_TYPES[kind], data, what)
