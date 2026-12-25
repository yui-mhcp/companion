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
    The **lineage** of the lines of a conversation (pure code) : which line a line of its store replaced — derived from
    the journal of the store, never recorded apart.

    A record of a write of the conversation (neither a `group`, nor a `put` — a publication, a retract —, nor a `seed`)
    whose card gains a single line (by its normalized form : a change of theme is no change) and loses a single one
    links them : the new line **succeeds** the old one — a line of the store (`LINE`), or a line of a layer the
    conversation hid by this write (`SHARED` : its override key, a new `hide`). Any other write links nothing (several
    lines rewritten at once : new lines, the hidden lines of the layers being **deletions**).

    `previous` walks the links of a line back to the first line whose status is known : a decision of the gate (its
    layer, or `private`), or a line of a layer still hidden by the conversation (its layer, and its key : the line the
    new one replaces). The gate asks a confirmation when the status of a line changes (see `face.py`).
"""

from ..card import Card
from ..space.merge import HIDE, layer_of
from ..store.grouping import GROUP
from ..store.store import PUT, SEED
from .log import line_key

# the kinds of a link
LINE    = 'line'
SHARED  = 'shared'

_NO_LINK    = (GROUP, PUT, SEED)

def lineage(records, covers = None, texts = None):
    """ `{line key : (LINE, line key) | (SHARED, override key)}` : the links of the records `records` of the journal of
        a store (see the module docstring), the cards `covers(name)` only (`None` : every card) — `texts` (a `dict`) :
        filled with `{line key : line}` of the lines of the store succeeded by another """
    current, links = {}, {}
    for record in records:
        if record.get('entry', None): continue
        name   = record['card']
        before = current.get(name, None)
        card   = current[name] = Card.from_journal(before, record, name = name)
        if record.get('op', None) in _NO_LINK or (covers is not None and not covers(name)): continue

        old     = {line_key(line) : line for line in before.lines} if before is not None else {}
        new     = {line_key(line) for line in card.lines}
        added   = [key for key in dict.fromkeys(line_key(line) for line in card.lines) if key not in old]
        removed = [key for key in old if key not in new]
        hidden  = [
            key for key, (mode, _) in card.overrides.items()
            if mode == HIDE and (before is None or (before.overrides.get(key, None) or [None])[0] != HIDE)
        ]
        if len(added) == 1 and len(removed) + len(hidden) == 1:
            links[added[0]] = (LINE, removed[0]) if removed else (SHARED, hidden[0])
            if removed and texts is not None: texts[removed[0]] = old[removed[0]]
    return links

def previous(key, links, statuses, hidden):
    """
        `(status, replaces, ancestor)` of the line of key `key` before the conversation changed it (`None` : a new line)
        : the status of its first known ancestor (`ancestor` : its key) — `statuses` : `{line key : layer | PRIVATE}`
        (the decisions of the gate), `hidden` : the override keys of the lines of the layers still hidden by the
        conversation (`replaces` : the key of such a line, `None` for a line of the store)
    """
    seen = {key}
    while key in links:
        kind, ref = links[key]
        if kind == SHARED: return (layer_of(ref), ref, ref) if ref in hidden else None
        if ref in seen: return None
        if ref in statuses: return statuses[ref], None, ref
        seen.add(ref)
        key = ref
    return None

def reached(keys, links, statuses):
    """ The override keys of the lines of the layers succeeded by the lines `keys` (through ancestors without status) """
    found = set()
    for key in keys:
        seen = {key}
        while key in links:
            kind, ref = links[key]
            if kind == SHARED:
                found.add(ref)
                break
            if ref in seen or ref in statuses: break
            seen.add(ref)
            key = ref
    return found
