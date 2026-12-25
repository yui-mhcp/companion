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
    `edit(name, old, new, *, description, evidence, reason)` : replaces the passage `old` of a card
    by `new`, or appends `new` (`old = None`) ; `description` replaces its index entry. A card neither
    shown nor written by the program is accepted with a warning (`unseen_card`), a card shown by a view too
    (`partial_card`). The themes of `new` are
    canonical (`CardToolkit.canonical_text`) ; an `old` not found in a card is searched in its
    descendants (a line moved by `store/grouping.py`), the passage being replaced there.

    The **tolerant passage replacement** (`apply_edit`) is shared by the working copy of the writer
    (during its review loop) and by the commit (on the current state of the store) — a single semantics.
    Match of `old` : exact (substring) -> normalized (`themes.normalize` : case, accents, bullets, the
    theme of a line, punctuation and spaces ignored, on a window of whole lines) -> fuzzy (`difflib`
    ratio >= `FUZZY_RATIO`, a **single** candidate window) ; otherwise no match, with the best candidate
    (the error shown to the model). A short line copied without its theme would not even reach
    `FUZZY_RATIO` (« - Habite à Rennes. » vs « - Habite à Rennes. #logement » : 0.77), hence the theme
    ignored by the match ; the theme left after an exact match on the line without it is absorbed by
    the replacement (`_trailing_theme`), and the new lines without theme inherit the theme of the
    replaced passage.
"""

import re
import difflib

from dataclasses import dataclass, field
from typing import Optional

from utils.translation import Translation
from ..card import CardError
from ..themes import THEME_RE, line_theme, normalize, set_theme
from .base import CardTool

EDIT    = 'edit'

# the fuzzy match of `edit(old = ...)` : a single window with a ratio >= this one
FUZZY_RATIO = 0.9

# `EditResult.how`
APPEND      = 'append'
EXACT       = 'exact'
NORMALIZED  = 'normalized'
FUZZY       = 'fuzzy'

@dataclass
class EditResult:
    """
        The result of `apply_edit` :
            - content   : the new content (`None` when `old` is not found)
            - how       : `append` (`old = None`), `exact`, `normalized`, `fuzzy`, `None` (no match)
            - ratio     : the similarity of the matched passage (of the best candidate, without match)
            - passage   : the replaced passage (the best candidate, without match)
            - dropped   : the lines of the passage whose information vanishes from `new` (`dropped_lines`)
            - new       : the inserted text (stripped, with the bullet of the passage restored)
    """
    content : str
    how     : str
    ratio   : float = 1.
    passage : str   = None
    dropped : list  = field(default_factory = list)
    new     : str   = ''

    @property
    def matched(self):
        return self.how is not None

    @property
    def deleted(self):
        """ Whether the passage was erased (an empty `new`) """
        return self.matched and self.how != APPEND and not self.new


class Edit(CardTool):
    name    = EDIT
    order   = 20
    target  = 'name'
    description = Translation(
        fr = "Modifie la fiche `name` : remplace le passage `old`, recopié mot pour mot depuis la fiche, par `new`. Ce qui est dans `old` et pas dans `new` est effacé, donc `old` = seulement les lignes à changer, et `new` garde l'ancien état d'un changement (« avant : … »). `old` se recopie depuis la fiche montrée, jamais depuis un appel précédent du programme : pour compléter ce que tu viens d'écrire, mets tout dans le même `new`.\n`old=None` ajoute `new` à la fin de la fiche. `description` remplace la description de la fiche.",
        en = 'Modifies the card `name`: replaces the passage `old`, copied word for word from the card, with `new`. What is in `old` and not in `new` is erased, so `old` = only the lines to change, and `new` keeps the old state of a change ("before: …"). `old` is copied from the shown card, never from a previous call of the program: to complete what you have just written, put everything in the same `new`.\n`old=None` appends `new` at the end of the card. `description` replaces the description of the card.'
    )
    messages    = {
        'appended'      : Translation(fr = '{name} : ajouté en fin de fiche', en = '{name}: added at the end of the card'),
        'edited'        : Translation(fr = '{name} : passage remplacé', en = '{name}: passage replaced'),
        'erased'        : Translation(fr = '{name} : passage effacé', en = '{name}: passage erased'),
        'described'     : Translation(fr = ', description mise à jour', en = ', description updated'),
        'unknown_card'  : Translation(
            fr = "la fiche {name!r} n'existe pas{close}. Pour la créer, utilise `write`",
            en = 'the card {name!r} does not exist{close}. To create it, use `write`'
        ),
        'close_names'   : Translation(fr = ' (noms proches : {names})', en = ' (close names: {names})'),
        'no_match'      : Translation(
            fr = '`old` introuvable dans la fiche. Passage le plus proche ({ratio:.2f}) : {candidate!r}',
            en = '`old` not found in the card. Closest passage ({ratio:.2f}): {candidate!r}'
        )
    }

    def call(self, name: str, old: Optional[str], new: str, *, description: str = None, evidence: list,
             reason: str = None):
        toolkit = self.toolkit
        target  = toolkit.resolve(name)
        with self.operation(target) as op:
            self.check_card(name, target, op, evidence)
            op.data = {'name' : target, 'old' : old, 'new' : toolkit.canonical_text(new, target), 'description' : description}

        card, edit = toolkit.apply(op)
        if edit.how not in (EXACT, APPEND): op.warnings.append('{}_match ({:.2f})'.format(edit.how, edit.ratio))
        if edit.dropped: op.warnings.append('dropped_line ({})'.format(' | '.join(edit.dropped)))

        if edit.how == APPEND:  key = 'appended'
        elif edit.new:          key = 'edited'
        else:                   key = 'erased'
        summary = self.message(key, name = name if card.name == target else toolkit.prompts.display(card.name))
        self.log(summary + self.message('described') if description else summary)

    def check_card(self, name, target, op, evidence):
        """ The target of the edit (`name` as written, `target` its name in the store) : a card in the
            scope of the pass (`owned`), existing (the close names : those it may write), whose policy
            accepts the operation ; a card neither shown nor written by the program is accepted with a
            warning """
        toolkit = self.toolkit
        if not isinstance(name, str): raise CardError('bad_name', repr(name))
        toolkit.check_owned(target)
        if target not in toolkit.state.cards:
            names = [toolkit.prompts.display(card) for card in toolkit.state.cards if toolkit.writable(card)]
            close = difflib.get_close_matches(name, names, n = 2)
            raise self.error(
                'unknown_card', name = name, close = self.message('close_names', names = close) if close else ''
            )
        toolkit.check_special(target, op, evidence)
        if not toolkit.is_visible(target): op.warnings.append('unseen_card')
        elif not toolkit.is_whole(target): op.warnings.append('partial_card')

    @staticmethod
    def apply(state, op, *, t, source, base = None, ids = None):
        data = op.data
        card = state.cards.get(data['name'], None)
        if card is None and base is not None: card = base.cards.get(data['name'], None)
        if card is None:
            raise CardError('unknown_card', Edit.messages['unknown_card'].format(name = data['name'], close = ''))

        edit = apply_edit(card.content, data['old'], data['new'])
        if not edit.matched:
            # a line moved to a descendant of the card : replaced there (the `description` being that of the
            # named card, it is not applied)
            for other in state.family(card.name):
                moved = apply_edit(other.content, data['old'], data['new'])
                if moved.matched:
                    card, edit = other, moved
                    break
        if not edit.matched:
            raise CardError(
                'no_match', Edit.messages['no_match'].format(ratio = edit.ratio, candidate = edit.passage),
                best_candidate = edit.passage, best_ratio = round(edit.ratio, 3)
            )

        changes = {'content' : edit.content}
        if data.get('description', None) and card.name == data['name']: changes['description'] = data['description'].strip()
        card = card.next(t = t, source = source, ** changes)
        state.cards[card.name] = card
        return card, edit

##############################
#    Passage replacement     #
##############################

def apply_edit(content, old, new):
    """
        Replaces the passage `old` of `content` by `new` (see the module docstring) : an `EditResult`.
        `old = None` (or blank) appends `new` at the end ; a passage matched by the tolerant match
        keeps its bullet when `new` has none ; an empty `new` erases the passage
    """
    content = content or ''
    new     = (new or '').strip()
    if old is None or not str(old).strip():
        return EditResult(content = (content + '\n' + new).strip(), how = APPEND, new = new)

    start, stop, how, ratio = find_passage(content, str(old))
    if start is None:
        return EditResult(content = None, how = None, ratio = ratio, passage = how, new = new)

    # an `old` copied without the theme of its line (an exact match stopping before it) : the theme is
    # replaced with the passage instead of being left at the end of `new`
    stop   += len(_trailing_theme(content, stop))
    passage = content[start : stop]
    if how != EXACT and passage.lstrip().startswith('- ') and new and not new.startswith('-'):
        new = '- ' + new
    # the new lines without theme inherit the theme of the passage (its first one)
    theme = next((theme for theme in map(line_theme, passage.split('\n')) if theme), None)
    if theme and new:
        new = '\n'.join(set_theme(line, theme) if line.strip() and not line_theme(line) else line for line in new.split('\n'))
    dropped = dropped_lines(passage, new) if new else []

    updated = content[: start] + new + content[stop :]
    updated = re.sub(r'\n{2,}', '\n', updated).strip()
    return EditResult(content = updated, how = how, ratio = ratio, passage = passage, dropped = dropped, new = new)

def find_passage(content, old):
    """
        Where `old` is in `content` : `(start, stop, how, ratio)` (character span, `how` = `exact` /
        `normalized` / `fuzzy`), else `(None, None, best candidate, ratio)`. Exact = substring ;
        normalized / fuzzy = a window of whole lines (one more than `old`'s at most), fuzzy only if
        a single window reaches `FUZZY_RATIO`
    """
    old = old.strip()
    start = content.find(old)
    if old and start >= 0: return start, start + len(old), EXACT, 1.

    lines, offsets, pos = content.split('\n'), [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    target = normalize(old)
    size   = max(1, old.count('\n') + 1)
    windows = []
    for i in range(len(lines)):
        for n in range(1, size + 2):
            if i + n > len(lines): break
            text = '\n'.join(lines[i : i + n])
            if not text.strip(): continue
            ratio = difflib.SequenceMatcher(None, target, normalize(text)).ratio()
            windows.append((ratio, i, i + n, text))
    if not windows: return None, None, None, 0.

    for ratio, i, j, text in windows:
        if normalize(text) == target:
            return offsets[i], offsets[i] + len(text), NORMALIZED, 1.

    windows.sort(key = lambda w: -w[0])
    best = windows[0]
    if best[0] >= FUZZY_RATIO:
        # a single candidate : the other windows above the threshold overlap the best one
        rivals = [w for w in windows[1:] if w[0] >= FUZZY_RATIO and (w[2] <= best[1] or w[1] >= best[2])]
        if not rivals:
            return offsets[best[1]], offsets[best[1]] + len(best[3]), FUZZY, best[0]
    return None, None, best[3], best[0]

def dropped_lines(old, new, threshold = 0.5):
    """ The lines of `old` that vanish from `new` (an `edit` replacing several lines but rewriting
        only some of them) : less than `threshold` of their words are still in `new` """
    words = set(normalize(new).split())
    dropped = []
    for line in old.split('\n'):
        line_words = normalize(line).split()
        if line_words and sum(w in words for w in line_words) / len(line_words) < threshold:
            dropped.append(line.strip())
    return dropped

def _trailing_theme(content, stop):
    """ The theme ending the line of `content` at `stop` (`' #musique'`), `''` when the rest of the line
        is anything else (a passage matched inside a line) """
    end  = content.find('\n', stop)
    rest = content[stop :] if end < 0 else content[stop : end]
    return rest if THEME_RE.fullmatch(rest) else ''
