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
    The **review loop** of the card writer : after each executed block (the program, then each review), the model reads a ```output block in the
    same assistant message (the python tool loop of `BaseLLM.infer`, `CardToolkit.finalize`) and writes its
    corrections, or `# rien à corriger` (`# nothing to correct`).

    - `Round`   : an executed block — its interpreted `Program`, the operations it made, the state
                  before / after it
    - `format_feedback` : the output of a round — the result of each statement (`✓ ligne 3 — <the
      summary logged by the tool>` / `✗ ligne 5 — <source> → <error>`), the cards it modified
      as a line diff (full, or its changes within `diff_context` lines), then the current state of the cards targeted by a rejected call (to copy a
      correct `old` from), the modified agenda entries, the deterministic **points to check**
      (`check_round`) and the instruction of the review
    - `check_round` : the warnings ⚠ on the lines a round added (the patterns of the language of the
      prompts, French or English) : a relative date, a preposition that does not match the precision
      of the date, « depuis » / "since" a date to come, a fact to come (« prévue », « partira », "will")
      at a past date, « avant : » / "before:" without a written old state or after the unchanged old state
      (the replaced line still leading the new one), and the removed lines whose information vanishes —
      hints, the model judges whether they hold. In a room (`people`), a line added to the card of a member
      without a message of this member in evidence nor an attribution (« selon … »), or to the card of an absent person
      without attribution : `hearsay`
    - `stop_after` : the stop rule — a program **without statement** (nothing to remember : nothing
      to review), a review **without statement** (« rien à corriger »), a review whose statements
      **all succeed** (no confirmation review) unless the lines it added raise a point to check, a cut
      block without statement, or the `max_rounds` budget
    - `format_continuation` : the output of a block cut by `max_new_tokens` (`Round.truncated`) — the
      result of its statements and the request to continue it after its last processed message ;
      the next block is a **part** of the same block (`Round.first`), reviewed as a whole
"""

import re

from dataclasses import dataclass, field
from typing import Any

from utils.text import format_text
from utils.translation import get_translation
from ..themes import strip_theme
from ..tools.edit import dropped_lines
from ..render import render_card, render_card_diff, render_agenda

# the error prefix of a rejected call in a statement error (`CardError: no_match : …`)
_ERROR_PREFIX   = 'CardError: '
# the longest source quoted by a failed statement / the longest line quoted by a check
_MAX_SOURCE = 90
_MAX_LINE   = 120

@dataclass
class Round:
    """ An executed block of the review loop (`index` 0 = the program) : its `program` (the
        interpreted `Program`), the `operations` it made and the `CardState` `before` / `after` it.
        A block cut by `max_new_tokens` (`truncated`, its incomplete last statement `dropped`) is
        continued by the next one : the **parts** of one block, `first` being the index of its first
        part (itself for a whole block) and `previous` the programs of its earlier parts (see
        `CardToolkit.block`) """
    index   : int
    program : Any
    operations  : list  = field(default_factory = list)
    before  : Any   = None
    after   : Any   = None
    truncated   : bool  = False
    dropped : str   = None
    first   : int   = None
    previous    : list  = field(default_factory = list, repr = False)

    def __post_init__(self):
        if self.first is None: self.first = self.index

    @property
    def is_review(self):
        """ Whether the block is a review (its first part is not the program) """
        return self.first > 0

    @property
    def statements(self):
        """ The statements of this part """
        return self.program.statements if self.program is not None else []

    @property
    def block_statements(self):
        """ The statements of the whole block (its earlier parts, then this one) """
        return [statement for program in self.previous for statement in program.statements] + self.statements

    @property
    def failed(self):
        """ Whether a statement of the block failed (a rejected call, an error of the interpreter) """
        return any(statement.error is not None for statement in self.block_statements)

    def changed(self):
        """ The names of the cards the block created or modified (state order) """
        before = self.before.cards
        return [name for name, card in self.after.cards.items() if before.get(name, None) is not card]

    def agenda_changed(self):
        """ The agenda entries the block added or modified """
        before = self.before.agenda
        return [entry for entry_id, entry in self.after.agenda.items() if before.get(entry_id, None) is not entry]

    def to_record(self):
        record = {
            'index' : self.index,
            'program'   : self.program.to_record() if self.program is not None else None,
            'operations'    : [op.to_record() for op in self.operations]
        }
        if self.truncated: record.update({'truncated' : True, 'dropped' : self.dropped})
        if self.first != self.index: record['first'] = self.first
        return record

def stop_after(round_, max_rounds, *, checked = False):
    """ Whether the loop ends after `round_` (a whole block, or the last part of one : `CardToolkit.block`) :
        `max_rounds` blocks executed, a cut block whose part has no statement (never continued : only
        comments, or its first statement cut), a block without statement (the program or a review — a
        block that does not parse has a failed statement), or a review whose statements all succeed —
        unless the lines it added raise a point to check (`checked`, see `check_round`) : its output is then
        reviewed too """
    if round_.index + 1 >= max_rounds: return True
    if round_.truncated: return not round_.statements
    if not round_.block_statements: return True
    return round_.is_review and not round_.failed and not checked

##############################
#         Feedback           #
##############################

_DAY_RE     = r'\d{4}-\d{2}-\d{2}'
_MONTH_RE   = r'\d{4}-\d{2}(?![-\d])'
_YEAR_RE    = r'\d{4}(?![-\d])'

_EN_WEEKDAYS    = 'monday|tuesday|wednesday|thursday|friday|saturday|sunday'
_EN_MONTHS      = 'january|february|march|april|may|june|july|august|september|october|november|december'
_EN_COUNT       = r'(?:\d+|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a few|a couple of|several)'
_EN_PERIODS     = r'(?:days?|weeks?|months?|years?)'

# a date of the `future` check (a year is 19xx / 20xx, never a count), and its span : the first date
# after a marker of the future, within its clause
_DATE_RE        = '(' + _DAY_RE + '|' + _MONTH_RE + r'|\b(?:19|20)\d{2}(?![-\d]))'
_FUTURE_SPAN    = r'\b[^.;\n]{0,60}?' + _DATE_RE

@dataclass(frozen = True)
class _Patterns:
    """ The patterns of the checks in one language (that of the prompts, the cards being written in
        it) : the relative dates (`relative`, group 1 = the text), the preposition checks of an added
        line (`lines` : `(regex, message key)`, group 1 = the date), « since » a date (`since`, group 1
        = the date), a fact to come and its date (`future`, group 1 = the date) and the marker of an
        old state (`old_state`) """
    relative    : Any
    lines       : tuple
    since       : Any
    future      : Any
    old_state   : Any

# the attribution of a line of hearsay (`check_round`, `hearsay`) : what someone else reports
_ATTRIBUTION    = {
    'fr' : re.compile(r"\b(?:selon|d'après|d’après|dit|disent|raconte|rapporte|rapportent|aurait|auraient|serait|seraient)\b", re.I),
    'en' : re.compile(r'\b(?:according|says|say|said|tells|told|reports?|reportedly|reported)\b', re.I)
}

_PATTERNS   = {
    'fr' : _Patterns(
        relative    = re.compile(
            r"\b(hier|avant-hier|demain|après-demain|aujourd'hui|ce matin|ce soir|cette semaine|ce mois-ci|"
            r"la semaine (?:dernière|prochaine)|le mois (?:dernier|prochain)|l'an(?:née)? (?:dernier|dernière|prochain|prochaine)|"
            r"(?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|janvier|février|mars|avril|mai|juin|juillet|août|"
            r"septembre|octobre|novembre|décembre) (?:dernier|prochain))\b", re.I
        ),
        lines   = (
            (re.compile(r'\ben (' + _DAY_RE + r')'), 'day_preposition'),
            (re.compile(r'\b(?:en|le) (semaine du ' + _DAY_RE + r')'), 'week_preposition'),
            (re.compile(r'\ble (' + _MONTH_RE + r')'), 'month_preposition')
        ),
        since   = re.compile(r"\bdepuis (?:le |la |l'|)(?:semaine du )?(" + _DAY_RE + '|' + _MONTH_RE + '|' + _YEAR_RE + ')'),
        future  = re.compile(
            r"\b(?:(?<!que )(?<!comme )prévu(?:e|s|es)?|planifié(?:e|s|es)?|à venir|aura lieu|sera|seront|aura|auront|ira|fera|"
            r"\w{2,}(?:era|ira|dra|eront|iront|dront))" + _FUTURE_SPAN, re.I
        ),
        old_state   = re.compile('avant :')
    ),
    'en' : _Patterns(
        relative    = re.compile(
            r"\b(the day before yesterday|the day after tomorrow|yesterday|tomorrow|today|tonight|"
            r"this (?:morning|afternoon|evening|week|month|year)|"
            r"(?<!the )(?:last|next) (?:week|month|year|" + _EN_WEEKDAYS + '|' + _EN_MONTHS + r')|'
            + _EN_COUNT + ' ' + _EN_PERIODS + r' ago|in ' + _EN_COUNT + ' ' + _EN_PERIODS + r')\b', re.I
        ),
        lines   = (
            (re.compile(r'\bin (' + _DAY_RE + r')'), 'day_preposition'),
            (re.compile(r'\b(?:in|on) (?:the )?(week of ' + _DAY_RE + r')'), 'week_preposition'),
            (re.compile(r'\bon (' + _MONTH_RE + r')'), 'month_preposition')
        ),
        since   = re.compile(r'\bsince (?:the )?(?:week of )?(' + _DAY_RE + '|' + _MONTH_RE + '|' + _YEAR_RE + ')', re.I),
        future  = re.compile(r'\b(?:will|planned|scheduled|upcoming|(?:is|are) going to|to come)' + _FUTURE_SPAN, re.I),
        old_state   = re.compile(r'\bbefore ?:', re.I)
    )
}

def check_round(round_, prompts, *, today = None, relative = True, people = None, speakers = None):
    """
        The deterministic warnings on what `round_` wrote : `[(card, message)]` (`card` : its name in
        the store), on the added lines of the modified cards (see the module docstring), with the
        patterns of the language of `prompts` ; `today` : the ISO day of the unit (« depuis » /
        "since" a later date is a fact to come, a fact to come at an earlier date a wrong one, `None` : not
        checked) ; `relative` : whether the dates relative to the unit are warned (a text reporting its own
        times, e.g. a document, has none) ; `people` : `{card : (key, name)}`, the cards of the members of a room,
        `speakers` : `{turn : key}`, the authors of the turns of the unit (the `hearsay` check)
    """
    patterns = _PATTERNS.get(prompts.lang, _PATTERNS['fr'])
    warnings = []
    hearsay  = _hearsay_lines(round_, people or {}, speakers or {})
    for name in round_.changed():
        before, after = round_.before.cards.get(name, None), round_.after.cards[name]
        old = before.lines if before is not None else []
        added   = [line for line in after.lines if line not in old]
        removed = [line for line in old if line not in after.lines]
        for line in added:
            short = line if len(line) <= _MAX_LINE else line[: _MAX_LINE].rstrip() + ' …'
            for match in (patterns.relative.finditer(line) if relative else ()):
                warnings.append((name, prompts.message('relative_date', text = match.group(1), line = short)))
            for regex, key in patterns.lines:
                for match in regex.finditer(line):
                    warnings.append((name, prompts.message(key, date = match.group(1))))
            if today is not None:
                for match in patterns.since.finditer(line):
                    date = match.group(1)
                    if date > today[: len(date)]:
                        warnings.append((name, prompts.message('future_since', date = date, line = short)))
                for match in patterns.future.finditer(line):
                    date = match.group(1)
                    if date < today[: len(date)]:
                        warnings.append((name, prompts.message('future_past', date = date, line = short)))
            if name in hearsay and _statement_text(line) in hearsay[name][1] \
               and not _ATTRIBUTION.get(prompts.lang, _ATTRIBUTION['fr']).search(strip_theme(line)):
                warnings.append((name, prompts.message('hearsay', line = short, name = hearsay[name][0])))
            old_state = patterns.old_state.search(line)
            if old_state and not removed:
                key = 'before_new_card' if before is None else 'before_addition'
                warnings.append((name, prompts.message(key, line = short)))
            elif old_state and _leads_with(line[: old_state.start()], removed):
                warnings.append((name, prompts.message('before_unchanged', line = short)))
        for line in dropped_lines('\n'.join(removed), '\n'.join(added)) if removed else []:
            warnings.append((name, prompts.message('dropped_line', line = line)))
    return warnings

def _hearsay_lines(round_, people, speakers):
    """ `{card : (name, lines)}` : in a room (`people` : the cards of its members), the lines the accepted operations of
        `round_` wrote into the card of a member without a message of this member in evidence (`speakers` : the authors of
        the turns), or into the card of an absent person (a card of a person bound to no member : what is said of them is
        always reported) — the lines of the text of each operation (`new` of an `edit`, `content` of a `write`), each
        operation judged on its own """
    if not people: return {}
    from ..tools import operation_card
    from ..people import PERSON_KINDS

    found = {}
    for op in round_.operations:
        if not op.accepted: continue
        try:
            card = operation_card(op)
        except ValueError:
            continue
        if card in people:
            if any(speakers.get(str(turn), None) == people[card][0] for turn in op.evidence or ()): continue
            name = people[card][1]
        else:
            after = round_.after.cards.get(card, None) if round_.after is not None else None
            if after is None or after.person is not None or str(after.kind).lower() not in PERSON_KINDS: continue
            name = (after.aliases[0] if after.aliases else card)
        text = (op.data or {}).get('new', None) or (op.data or {}).get('content', None) or ''
        lines = {_statement_text(line) for line in str(text).split('\n') if line.strip()}
        if lines: found.setdefault(card, (name, set()))[1].update(lines)
    return found

def _leads_with(head, removed):
    """ Whether `head` (an added line up to its « avant : » / "before:") is one of the `removed` lines : the
        replaced line kept as the current state, the old state written after it """
    head = _statement_text(head)
    return bool(head) and any(_statement_text(line) == head for line in removed)

def _statement_text(line):
    """ The text of a line without its bullet, its theme, its trailing punctuation and its case """
    return strip_theme(line).strip().lstrip('-').strip().rstrip(' .(').lower()

def summary_of(statement, lang):
    """ The summary of a succeeded statement : what its tools logged (in `lang`, `"marc : fiche créée"`),
        else its value when it is a text (e.g. a date of `after`), else `None` """
    if statement.logs: return '\n'.join(get_translation(message, lang) for message in statement.logs)
    return statement.value if isinstance(statement.value, str) else None

def format_feedback(round_, prompts, *, tz = None, today = None, diff_context = None, relative = True, people = None,
                    speakers = None, variables = None):
    """ The content of the ```output block shown after `round_` (see the module docstring), in the
        calendar `tz` of the agent ; `today` : see `check_round` ; `diff_context` : the unchanged lines
        kept around each change of a modified card (`render_card_diff`, `None` : the whole card) ; `people` /
        `speakers` : see `check_round` ; `variables` : the variables of the writer (`writer_agent`, …), rendered in the
        review text of a template that uses them (the names of the output prevail). The
        last part of a cut block is reviewed with the earlier ones : their statements, and the changes
        since the first one """
    lines   = _statement_lines(round_.block_statements, prompts)
    after   = round_.after
    changed = round_.changed()
    cards   = '\n\n'.join(
        render_card_diff(round_.before.cards.get(name, None), after.cards[name], prompts, context = diff_context)
        for name in changed
    )
    failed  = list(dict.fromkeys(
        op.target for op in round_.operations
        if not op.accepted and isinstance(op.target, str) and op.target in after.cards and op.target not in changed
    ))
    if failed:
        cards = (cards + '\n\n' if cards else '') + prompts.message('failed_cards') + '\n' + '\n\n'.join(
            render_card(after.cards[name], prompts, with_date = False) for name in failed
        )

    agenda  = ''
    entries = round_.agenda_changed()
    if entries:
        agenda_lines = [
            render_agenda([entry], prompts, tz = tz) if entry.is_planned else prompts.message('cancelled_entry', id = entry.id, text = entry.text)
            for entry in entries
        ]
        agenda = '\n\n{}\n{}'.format(prompts.message('agenda_title'), '\n'.join(agenda_lines))

    checks = '\n'.join(
        prompts.message('check', name = prompts.display(name), message = message)
        for name, message in check_round(round_, prompts, today = today, relative = relative, people = people, speakers = speakers)
    )

    return format_text(prompts.feedback, ** {
        ** (variables or {}),
        'statements'    : '\n'.join(lines) or prompts.message('no_statement'),
        'cards'     : cards or prompts.message('no_card'),
        'agenda'    : agenda,
        'checks'    : checks or prompts.message('no_check')
    })

def format_continuation(round_, prompts, *, prefix = 'T'):
    """
        The content of the ```output block shown after the part `round_` of a block cut by
        `max_new_tokens` : the result of its statements, then the request to continue the block in a
        new one — after its last processed message (the last `# Tn` comment before its last statement ;
        `prefix` : the names of the evidence, e.g. `P` for the passages of a document), its cut statement
        (`dropped`) to be written again whole
    """
    lines   = _statement_lines(round_.statements, prompts)
    last    = last_processed_turn(round_, prefix = prefix)
    return '{}\n{}\n\n{}'.format(
        prompts.message('truncated_results'),
        '\n'.join(lines) or prompts.message('no_statement'),
        prompts.message(
            'truncated_block',
            dropped = prompts.message('truncated_dropped') if round_.dropped else '',
            resume  = prompts.message('truncated_resume', turn = last) if last else prompts.message('truncated_resume_start')
        )
    )

_TURN_COMMENT   = r'^\s*#\s*({}\d+)\b'

def last_processed_turn(round_, *, prefix = 'T'):
    """ The last message processed by the part `round_` : the last `# Tn` comment (`prefix` : `T`) at or before
        its last statement (`None` : none) """
    if round_.program is None or not round_.statements: return None
    last, comment = None, re.compile(_TURN_COMMENT.format(re.escape(prefix)))
    for lineno, line in enumerate(round_.program.code.split('\n'), start = 1):
        if lineno > round_.statements[-1].lineno: break
        match = comment.match(line)
        if match: last = match.group(1)
    return last

def _statement_lines(statements, prompts):
    """ The result of each statement : `✓ ligne 3 — <summary>` / `✗ ligne 5 — <source> → <error>` """
    lines = []
    for statement in statements:
        source = statement.source.strip().split('\n', 1)[0]
        if len(source) > _MAX_SOURCE or '\n' in statement.source.strip():
            source = source[: _MAX_SOURCE].rstrip() + ' …'
        if statement.error is not None:
            error = statement.error
            if error.startswith(_ERROR_PREFIX): error = error[len(_ERROR_PREFIX) :]
            lines.append(prompts.message('failed_statement', lineno = statement.lineno, source = source, error = error))
        else:
            text = summary_of(statement, prompts.lang)
            lines.append(prompts.message('ok_statement', lineno = statement.lineno, text = text if text is not None else source))
    return lines
