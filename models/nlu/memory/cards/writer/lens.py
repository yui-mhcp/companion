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
    `CardLens` : a **lens** of the `cards` memory — a writing pass (`CardWriter`) that reads the same units
    again after the main pass (`after = (MAIN, )`), from another angle : its own texts (a template :
    `prompts.get_prompts(template = …)`) and the family of cards it owns (`family.py`, its scope : `scope.py`),
    in the same store. The memory runs the passes of a unit in order (`CardMemoryWriter`), so that a lens sees
    what the main pass has just written.

    Everything else is the generic pass (`writer.py` : the same `infer`, the same review loop, the same
    commit) ; what a lens adds is two blocks of its prompt (`ContextBlock`, in reduction order) :
        - `pinned` (`show_pinned`) : the pinned cards, read-only, their themes masked — dropped first when
          over budget ;
        - `diff` (`diff`) : the cards changed by the operations of the main pass on the unit — the groups of
          its commit left out : what the main writer wrote, not the lines moved —, as compact diffs
          (`render_card_diff`, `diff_context`), themes masked, the `no_diff` message when nothing was
          written. Derived from the journal of the store (`CardStore.unit_changes`) : identical after a
          restart. Over budget, its unchanged lines go (the changed lines stay). Its statistics :
          `diff_lines`, recorded with the result.
    Its scope makes the rest : the root of its family always shown (created at its first need, empty,
    `version = 0`, its description the template's `family_description`, else the family's), its sub-cards
    linked by name (unless the family is never linked, `CardFamily.name_bonus = 0`) or nearest by embedding,
    its index listing its family only, its writes in its family only (`owned`), never in the families of the
    other passes (hidden). Its tools : `write`, `edit` and the dates by default (no agenda).

    The variables of its prompts : those of the writer, plus `writer_family` (the displayed name of the
    root), `writer_diff` and `writer_pinned` ; `writer_agenda` is empty.
"""

from functools import partial

from utils.translation import Translation, get_translation
from ..store.grouping import GROUP
from ..render import render_card, render_card_diff
from ..special import pinned_names
from ..themes import strip_theme
from .writer import MAIN, CardWriter, ContextBlock

# the tools of a lens by default : the cards and the dates, never the agenda
LENS_TOOLS  = ('write', 'edit', 'before', 'after')

MESSAGES    = {
    # the diff of a main pass that wrote nothing
    'no_diff'   : Translation(fr = '(rien)', en = '(nothing)')
}

class CardLens(CardWriter):
    """
        Arguments :
            - name      : the name of the lens (its key in the memory : `{unit}~{name}`)
            - template  : its texts (a task of the prompt templates, or `{key : {lang : text}}`, see
                          `prompts.get_prompts`)
            - family    : the `CardFamily` it owns (or its configuration, see `CardFamily.build`)
            - diff      : whether it is shown the diff of the main pass on the unit
            - show_pinned   : whether it is shown the pinned cards, read-only, their themes masked
            - tools     : the names of its tools (`None` : every tool of the writer)
            - agent_only    : whether it only reads the units holding a message of the agent (a unit made of
                              messages heard in a room, without answer, is skipped)
            - kwargs    : see `CardWriter` (`max_new_tokens`, `max_rounds`, `max_shown`, `min_score`, ...,
                          `hidden` : the families of the other passes)
    """
    after   = (MAIN, )

    def __init__(self, *, name, template, family, diff = True, show_pinned = False, tools = LENS_TOOLS, agent_only = True,
                 ** kwargs):
        if name is MAIN: raise ValueError('A lens has a name')
        if family is None: raise ValueError('A lens owns a family')
        super().__init__(name = name, template = template, family = family, tools = tools, ** kwargs)
        self.diff   = diff
        self.show_pinned    = show_pinned
        self.agent_only     = agent_only

    def __repr__(self):
        return '<CardLens {} family={} max_rounds={}>'.format(self.name, self.family.name, self.max_rounds)

    def describe(self):
        return {** super().describe(), 'blocks' : {k : v.to_dict() for k, v in MESSAGES.items()}}

    ##############################
    #           Blocks           #
    ##############################

    def blocks(self, unit, store, state, prompts, *, participants = ()):
        """ The blocks of the pass (the members of a room, see `CardWriter.blocks`), the read-only pinned cards
            (`show_pinned`), then the diff of the main pass (`diff`) """
        pinned  = self.render_pinned(state, prompts, tz = unit.tz)
        changes = self.diff_changes(store, unit) if self.diff else []
        diff, n = self.render_diff(changes, prompts) if self.diff else ('', 0)
        trim_diff = changes and self.diff_context != 0
        return super().blocks(unit, store, state, prompts, participants = participants) + [
            ContextBlock('pinned', pinned, trim = (lambda: '') if pinned else None, trim_key = 'pinned'),
            ContextBlock(
                'diff', diff, trim = partial(self.diff_text, changes, prompts, context = 0) if trim_diff else None,
                trim_key = 'diff_context', stats = {'diff_lines' : n}
            )
        ]

    def diff_changes(self, store, unit):
        """ `[(before, after)]` : the cards changed by the main pass of `unit` (see the module docstring) """
        return [
            (before, after) for before, after in store.unit_changes(unit.id, exclude = (GROUP, ))
            if before is None or before.content != after.content or before.description != after.description
        ]

    def render_diff(self, changes, prompts, *, context = None):
        """ `(diff, n)` : the diff of the cards `changes` (`diff_changes`), and its number of changed lines ;
            `context` : the unchanged lines kept around a change (default : `diff_context`) """
        context = self.diff_context if context is None else context
        parts, n = [], 0
        for before, after in changes:
            text = strip_theme(render_card_diff(before, after, prompts, context = context))
            n   += sum(line.startswith(('+ ', '- ')) for line in text.split('\n'))
            parts.append(text)
        return '\n\n'.join(parts) or get_translation(MESSAGES['no_diff'], prompts.lang), n

    def diff_text(self, changes, prompts, *, context = None):
        """ The text of the diff of `changes` (see `render_diff`) """
        return self.render_diff(changes, prompts, context = context)[0]

    def render_pinned(self, state, prompts, *, tz = None):
        """ The pinned cards, read-only and their themes masked (`show_pinned`), else `''` """
        if not self.show_pinned: return ''
        return '\n\n'.join(
            strip_theme(render_card(state.cards[name], prompts, tz = tz)) for name in pinned_names() if name in state.cards
        )

    def get_config(self):
        return {
            ** super().get_config(),
            'diff'      : self.diff,
            'show_pinned'   : self.show_pinned,
            'tools'     : list(self.tools) if self.tools is not None else None,
            'agent_only'    : self.agent_only
        }
