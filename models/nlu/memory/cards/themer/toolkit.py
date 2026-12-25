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
    `ThemeToolkit` : the tool of the rethemer as one `Toolkit` — given as is to `BaseLLM.infer(tools = [toolkit])`,
    its tool loop being the review of the program :

        tools       `theme(name, lines, description)` (`ThemeTool`) : the theme `name` given to the lines `lines`
        bindings()  the lines of the card `L1…` (`LineRef`, its lines themed by the card itself : its pointers to its
                    children and its lines already of a finer theme keep their theme)
        finalize()  closes the executed block (a block cut by `max_new_tokens` too : its complete calls) : its
                    problems (`problems` : a theme whose slug is empty, too long, or the topic of the card itself or of
                    one of its ancestors, lines left without theme — shown again with their text) and the themes of
                    the program with their number of lines are its output, a review block following it ; without
                    problem, or after `max_rounds` blocks, the loop stops
        lead / tools_format / profile   the forced start of the review block, the `python_tools` section (the
                    texts of `prompts.TOOLS`, `prompts.MERGE_TOOLS` for a merge), the profile `expressions`

    The calls are recorded (`calls` : `{name, theme, lines, description, round}` — `theme` : its canonical name, as
    a theme written in the card, see `themes.canonical_theme`), never applied : `operation()` folds them into the
    single `theme` operation of the card (`tools/theme.py`) — a line cited by several calls takes the theme of the
    last one (`overridden`), a line left without theme keeps its own, the description of each new theme is the last
    one given (a theme already waiting in the card keeps its own, `Card.themes`).
"""

import collections

from dataclasses import dataclass

from ....tools import EXPRESSIONS, Tool, Toolkit
from ..card import Operation
from ..themes import canonical_theme, strip_theme, theme_slug
from ..tools.theme import THEME
from .prompts import LEAD

# `ThemeToolkit.problems` : the codes of the problems of a block (the keys of `prompts.REVIEW`)
BAD_NAME    = 'bad_name'
TOO_LONG    = 'too_long'
OWN         = 'own'
MISSING     = 'missing'

def bare_line(line):
    """ A line as the rethemer reads it : without its theme nor its bullet """
    line = strip_theme(line).strip()
    return line[2 :].strip() if line.startswith(('- ', '* ', '• ')) else line

@dataclass(frozen = True)
class LineRef:
    """ A line `L3` of the card in a program : `index`, its index among the lines of the card """
    var     : str
    index   : int

    def __repr__(self):
        return self.var

class ThemeTool(Tool):
    """ `theme(name, lines, description)` : the calls of the program, recorded by the toolkit """
    name    = THEME

    def __init__(self, toolkit = None):
        super().__init__(description = toolkit.prompts.theme_tool if toolkit is not None else None)
        self.themes = toolkit

    def call(self, name: str, lines: list, description: str):
        self.themes.record(name, lines, description)

class ThemeToolkit(Toolkit):
    """
        Arguments :
            - card      : the `Card` rethemed
            - display   : the name of the card as the model reads it (`prompts.display`), and `root` : the name of
                          the root of its family (the canonical themes, see `themes.canonical_theme`)
            - numbered  : the indices of the lines of the card numbered `L1…` (its lines themed by the card itself,
                          its pointers excluded)
            - waiting   : `{theme : n lines}` of the finer themes already waiting in the card (shown, not numbered)
            - prompts   : the `ThemerPrompts`
            - slug_length   : the longest slug of a theme (its name without the name of the card)
            - max_rounds    : the maximal number of executed blocks (the program, then a review on problem)
            - merge     : the lines numbered are those of the small themes waiting in the card (a merge)
    """
    name    = 'themes'
    profile = EXPRESSIONS
    lead    = LEAD
    # a block cut by `max_new_tokens` is executed (its complete calls) : the lines it left without theme are reviewed
    continue_truncated  = True

    def __init__(self, card, *, display, root, numbered, prompts, slug_length, max_rounds = 3, waiting = None,
                 merge = False):
        self.card       = card
        self.display    = display
        self.root       = root
        self.numbered   = list(numbered)
        self.waiting    = dict(waiting or {})
        self.prompts    = prompts
        self.slug_length    = slug_length
        self.max_rounds = max_rounds
        self.merge      = merge

        self.calls      = []        # every call, in order
        self.problems   = []        # `[{round, code, name | lines}]` : the problems told to the model
        self.outputs    = []        # the output shown after each block (`None` : the loop stopped)
        self.rounds     = 0
        self.refs       = {'L{}'.format(k) : LineRef('L{}'.format(k), i) for k, i in enumerate(self.numbered, start = 1)}
        super().__init__([ThemeTool(self)])

    @property
    def lang(self):
        return self.prompts.lang

    @property
    def tools_format(self):
        return self.prompts.merge_tools if self.merge else self.prompts.tools

    def __repr__(self):
        return '<ThemeToolkit card={} calls={}>'.format(self.card.name, len(self.calls))

    ##############################
    #           Calls            #
    ##############################

    def record(self, name, lines, description):
        """ Records a call of `theme` (its references `L…` resolved, the others ignored) """
        refs  = lines if isinstance(lines, (list, tuple)) else [lines]
        theme = canonical_theme(name, self.display, self.root) if isinstance(name, str) else None
        self.calls.append({
            'name' : name if isinstance(name, str) else repr(name), 'theme' : theme,
            'lines' : [ref.index for ref in refs if isinstance(ref, LineRef) and self.refs.get(ref.var, None) == ref],
            'description' : description if isinstance(description, str) else None, 'round' : self.rounds
        })

    def check(self, call):
        """ The problem of a call (`None` : none) : its slug empty, too long, or the topic of the card itself or of
            one of its ancestors (its root, its parent… : no finer theme) """
        theme = call['theme']
        if not theme: return BAD_NAME
        if theme == self.display or self.display.startswith(theme + '-'): return OWN
        slug = theme_slug(theme, self.display)
        if slug is not None and len(slug) > self.slug_length: return TOO_LONG
        return None

    def assignment(self):
        """ `({line index : theme}, overridden)` : the theme of each line given by the valid calls (the last one),
            and the lines cited again with another theme (`[[index, before, after]]`) """
        themes, overridden = {}, []
        for call in self.calls:
            if self.check(call) is not None: continue
            for i in call['lines']:
                if i in themes and themes[i] != call['theme']: overridden.append([i, themes[i], call['theme']])
                themes[i] = call['theme']
        return themes, overridden

    def descriptions(self):
        """ `{theme : description}` : the last description given to each theme of a valid call """
        result = {}
        for call in self.calls:
            if self.check(call) is None and call['description']: result[call['theme']] = call['description'].strip()
        return result

    def missing(self):
        """ The numbers `k` of the lines `Lk` left without theme """
        themes, _ = self.assignment()
        return [k for k, i in enumerate(self.numbered, start = 1) if i not in themes]

    def operation(self, name):
        """ The `theme` operation of the card `name` (a name of the store) folding the calls, `None` without any line
            themed """
        themes, _ = self.assignment()
        if not themes: return None
        used = set(themes.values())
        return Operation(
            op = THEME, target = name, rank = 0, data = {
                'name' : name,
                'lines' : [[strip_theme(self.card.lines[i]).strip(), themes[i]] for i in sorted(themes)],
                'themes' : {
                    theme : text for theme, text in self.descriptions().items() if theme in used and theme not in self.card.themes
                }
            }
        )

    ##############################
    #         Loop hooks         #
    ##############################

    def bindings(self):
        return dict(self.refs)

    def finalize(self, tool_round):
        """ The problems of the block are its output (a review follows), else the loop stops (see the module
            docstring) """
        index, self.rounds = self.rounds, self.rounds + 1
        texts    = self.prompts.review
        problems = []
        for call in self.calls:
            if call['round'] != index: continue
            code = self.check(call)
            if code is None: continue
            name = call['name']
            if code == TOO_LONG:
                slug = theme_slug(call['theme'], self.display) or call['theme']
                problems.append((code, texts[code].format(name = slug, length = len(slug), max = self.slug_length), name))
            else:
                problems.append((code, texts[code].format(name = name, max = self.slug_length), name))
        missing = self.missing()
        if missing:
            lines = '\n'.join(self.prompts.line.format(k = k, line = bare_line(self.card.lines[self.numbered[k - 1]])) for k in missing)
            problems.append((MISSING, texts[MISSING].format(lines = lines), ', '.join('L{}'.format(k) for k in missing)))
        self.problems.extend({'round' : index, 'code' : code, 'name' : name} for code, _, name in problems)

        if not problems or self.rounds >= self.max_rounds:
            tool_round.stop = True
            self.outputs.append(None)
            return
        tool_round.output = texts['output'].format(
            problems = '\n'.join(text for _, text, _ in problems), themes = texts['themes'].format(themes = self.listing())
        )
        self.outputs.append(tool_round.output)

    def listing(self):
        """ The themes of the program and those waiting in the card, by number of lines : `tenues (5), pain (4)` """
        themes, _ = self.assignment()
        counts = collections.Counter(self.waiting)
        counts.update(themes.values())
        return ', '.join(
            '{} ({})'.format(theme_slug(theme, self.display) or theme, n)
            for theme, n in sorted(counts.items(), key = lambda item: (-item[1], item[0]))
        )
