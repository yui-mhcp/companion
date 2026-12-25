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
    The **tool calls** of a generation, in the two formats of the tool-calling loop of
    `BaseLLM.infer(tools = ...)` (pure functions, no model) :
        - `native`  : the format of the chat template (Qwen3.x : `<tool_call>` blocks with XML
          parameters, or Hermes JSON), rendered from `Tool.to_json` ; the calls of a pass are
          parsed by `parse_tool_calls` and executed by `execute_tool_calls`, their results being
          rendered by the template as `tool` messages
        - `python`  : a ```python block, interpreted by the strict AST `Interpreter` (see
          `interpreter/`) : `find_code_block` / `python_stop_condition` detect it, what it
          produced is rendered by `format_program_output`, shown to the model in a ```output
          block right after the code ; a block left open (cut by the generation budget) is split
          by `split_truncated_python_text`, for a toolkit continuing it (`Toolkit.continue_truncated`)

    A round (the calls of a pass, `ToolRound`) is extracted from the text of the pass by
    `extract_round`, executed by `execute_round` (configured by the protocol of the `Toolkit`),
    its results given back to the model by `round_results`.

    The calls / results are stored in the assistant message as **content items** (hidden from
    `Message.text`, see `conversations.message`) :
        {'type' : 'tool_call', 'mode' : 'native', 'id' : ..., 'name' : ..., 'arguments' : {...}, 'text' : raw}
        {'type' : 'tool_call', 'mode' : 'python', 'id' : ..., 'code' : ..., 'text' : raw block}
        {'type' : 'tool_result', 'mode' : ..., 'id' : ..., ('name' : ...,) 'text' : output}
    and a whole round (the calls of a pass and their results) is recorded as a `ToolRound`. The `id` of a call
    (`new_call_id`) pairs it with its result : a native call has its own, the block of the python mode is one call (the
    id of its round). The **effects** of the calls (`effects.py`) are recorded on the round (`ToolRound.effects`), each
    with the id of its call.
"""

import re
import json
import uuid
import logging

from typing import Any, Dict, List
from dataclasses import dataclass, field

from utils.translation import Translation, get_translation
from .logs import capture_logs
from .effects import capture_effects
from .schema import coerce_argument
from .interpreter import Interpreter
from .interpreter.errors import format_error
from .interpreter.parsing import split_incomplete_tail

logger = logging.getLogger(__name__)
from .interpreter.program import PYTHON_TAGS
from ..conversations.message import TOOL_CALL, TOOL_RESULT

NATIVE  = 'native'
PYTHON  = 'python'
TOOL_MODES  = (NATIVE, PYTHON)

# the fence of the output of an executable code block
OUTPUT_TAG  = 'output'
# the openings cutting the streamed text (see `RequestController`) : what follows is not said
PYTHON_MARKERS  = ('```python', '```py\n')

# the largest rendered output of a round (characters), the rest is replaced by a notice
MAX_OUTPUT_LENGTH   = 4000
# the longest source line quoted by an error of a statement
_MAX_SOURCE_LENGTH  = 100

_NO_OUTPUT  = Translation(en = '(no output)', fr = '(aucune sortie)')
# appended to the results of the last round of a turn (`BaseLLM.infer(last_round_notice = True)`)
LAST_ROUND_NOTICE   = Translation(
    fr = "C'était ta dernière manche d'outils. Réponds maintenant avec ce que tu as, sans inventer de résultat.",
    en = 'That was your last round of tools. Answer now with what you have, without making up any result.'
)
# the same, when tools ending the turn stay callable in the last pass (`Tool.ends_turn`)
LAST_ROUND_NOTICE_CLOSING   = Translation(
    fr = "C'était ta dernière manche d'outils (tu peux encore terminer ton tour avec {tools}). Réponds maintenant avec "
         "ce que tu as, sans inventer de résultat.",
    en = 'That was your last round of tools (you may still end your turn with {tools}). Answer now with what you have, '
         'without making up any result.'
)

def new_call_id():
    """ A new id of a tool call (`call_` + 12 hexadecimal digits) """
    return 'call_{}'.format(uuid.uuid4().hex[: 12])
_TRUNCATED  = Translation(en = '... ({n} more characters, truncated)', fr = '... ({n} caractères de plus, tronqué)')

_CODE_BLOCK_RE  = re.compile(
    r'```(?:' + '|'.join(PYTHON_TAGS) + r')[^\S\n]*\n((?:[\s\S]*?\n)?)[^\S\n]*```'
)

# the opening of a python block (its first line)
_OPEN_BLOCK_RE  = re.compile(r'```(?:' + '|'.join(PYTHON_TAGS) + r')[^\S\n]*\n')

_TOOL_CALL_RE   = re.compile(r'<tool_call>([\s\S]*?)(?:</tool_call>|$)')
_FUNCTION_RE    = re.compile(r'<function=([^>\s]+)>([\s\S]*?)(?:</function>|$)')
_PARAMETER_RE   = re.compile(
    r'<parameter=([^>\s]+)>\n?([\s\S]*?)\n?(?:</parameter>|(?=<parameter=)|(?=</function>)|$)'
)

@dataclass
class ToolCall:
    """
        A native tool call : the called `name`, its `arguments` (parsed and converted to the
        annotated types), the `raw` text of the call, then its `result` (the returned value),
        its `logs` (what the tool `log`ged, see `logs.py`) and `output` (the text shown to the
        model). `error` : a parsing / binding / execution error (`'{ExceptionName}: {message}'`),
        the `output` being then `'Error: ...'`. `id` : the id of the call (`new_call_id`), `effects` : what the call
        asked of its turn (see `effects.py`), `alias` : the name the call gave, an alias of the tool it runs (`name`)
    """
    name    : str   = None
    arguments   : Dict[str, Any] = field(default_factory = dict)
    raw     : str   = ''
    error   : str   = None
    result  : Any   = field(default = None, repr = False)
    logs    : list  = field(default_factory = list, repr = False)
    output  : str   = None
    id      : str   = field(default_factory = new_call_id)
    effects : list  = field(default_factory = list, repr = False)
    alias   : str   = None

    def to_record(self):
        record = {
            'id' : self.id, 'name'  : self.name, 'arguments' : _jsonable(self.arguments), 'error' : self.error,
            'output' : self.output
        }
        if self.alias is not None: record['alias'] = self.alias
        return record

    def resolve(self, tools):
        """ The tool of `tools` (`tools_index`) the call names (`None` : none) — called by an alias of the tool, the call
            takes its name and keeps the alias """
        tool = tools.get(self.name, None) if self.name is not None else None
        if tool is not None and tool.name != self.name:
            self.alias, self.name = self.name, tool.name
        return tool

@dataclass
class ToolRound:
    """
        A round of the tool-calling loop : the calls of a generation pass (`calls` in the native
        mode, the `code` of a block in the python mode) and what their execution produced
        (`program` : the interpreted `Program`). Set by the `finalize` hook of the tools (see
        `Tool.finalize`), else by the loop : `output` (the text shown to the model after the
        round, the default being the console rendering) and `stop` (the turn ends after the round,
        without output nor final pass). `truncated` : a python block left open by its pass (cut
        by the generation budget), `dropped` being its incomplete last statement (not executed). `id` : the id of the
        call of a python round (its block), `effects` : the effects of its calls (see `effects.py`)
    """
    index   : int
    mode    : str
    calls   : List[ToolCall]    = field(default_factory = list)
    code    : str   = None
    output  : str   = None
    stop    : bool  = False
    truncated   : bool  = False
    dropped : str   = None
    program : Any   = field(default = None, repr = False)
    id      : str   = field(default_factory = new_call_id)
    effects : list  = field(default_factory = list, repr = False)

    @property
    def errors(self):
        """ The errors of the round (`[(source, error)]`) : failed calls / statements """
        if self.mode == PYTHON:
            if self.program is None: return []
            return [(statement.source, statement.error) for statement in self.program.errors]
        return [(call.raw, call.error) for call in self.calls if call.error]

    def to_record(self):
        record = {'index' : self.index, 'mode' : self.mode}
        if self.stop: record['stop'] = True
        if self.truncated: record.update({'truncated' : True, 'dropped' : self.dropped})
        if self.mode == PYTHON:
            record.update({'code' : self.code, 'output' : self.output})
            if self.program is not None: record['program'] = self.program.to_record()
        else:
            record['calls'] = [call.to_record() for call in self.calls]
        return record

##############################
#        Python mode         #
##############################

def find_code_block(text):
    """
        The first **closed** python block of `text` : `(start, end, code)` (the block spans
        `text[start : end]`, fences included), `None` if there is none
    """
    if not text or '```' not in text: return None
    match = _CODE_BLOCK_RE.search(text)
    if match is None: return None
    return match.start(), match.end(), match.group(1).rstrip('\n')

def python_stop_condition(prefix = ''):
    """
        The `stop_condition` of a python-mode pass : a python block is closed. `prefix` is the
        forced start of the generated text (e.g. an `answer_start` opening the block) : the
        condition only sees the generated text
    """
    def condition(text):
        return find_code_block(prefix + text) is not None
    return condition

def split_python_text(text):
    """
        Splits the text of a python-mode pass at its first closed block : `(before, call_item)`,
        `call_item` being the `tool_call` item of the block (`None` without block : `before` is
        then the whole text). What follows the block is dropped (the stop condition is checked
        on the host, one step late)
    """
    block = find_code_block(text)
    if block is None: return text, None

    start, end, code = block
    return text[: start], {'type' : TOOL_CALL, 'mode' : PYTHON, 'code' : code, 'text' : text[start : end]}

def split_truncated_python_text(text):
    """
        Splits the text of a python-mode pass ending inside a block (no closed block : the pass was
        cut by its generation budget) at the opening of that block : `(before, call_item, dropped)`,
        `call_item` being its `tool_call` item — its `code` without the incomplete last statement
        (`dropped`, `None` if none : `interpreter.split_incomplete_tail`), its `text` the cut block
        closed by a fence (a well-formed prompt for the next pass). `(text, None, None)` without an
        opened block
    """
    match = _OPEN_BLOCK_RE.search(text or '')
    if match is None: return text, None, None

    raw  = text[match.start() :]
    code, dropped = split_incomplete_tail(text[match.end() :].rstrip())
    return text[: match.start()], {
        'type' : TOOL_CALL, 'mode' : PYTHON, 'code' : code.strip('\n'), 'text' : raw.rstrip('\n') + '\n```'
    }, dropped

def format_program_output(program, *, lang = 'en', max_length = MAX_OUTPUT_LENGTH):
    """
        What a program produced, as a console would show it, statement by statement : what it
        printed, what its tools logged (in `lang`), the value of an **expression** statement (not
        `None`, a `str` as is, anything else as its `repr`), and the error of a failed statement
        (its line, the beginning of its source, then the error). `(no output)` when nothing was
        produced ; truncated beyond `max_length` characters
    """
    parts = []
    for statement in program.statements:
        if statement.output: parts.append(statement.output.rstrip('\n'))
        parts.extend(get_translation(message, lang) for message in getattr(statement, 'logs', ()))
        if statement.error is not None:
            source = statement.source.strip().split('\n', 1)[0]
            if len(source) > _MAX_SOURCE_LENGTH or '\n' in statement.source.strip():
                source = source[: _MAX_SOURCE_LENGTH].rstrip() + ' ...'
            parts.append('Line {} : {}\n  -> {}'.format(statement.lineno, source, statement.error))
        elif statement.target is None and statement.value is not None:
            parts.append(format_value(statement.value))

    output = '\n'.join(parts)
    if not output: return get_translation(_NO_OUTPUT, lang)
    return truncate(output, max_length, lang = lang)

def format_python_call(item):
    """ The text of a python `tool_call` item in the assistant message (its raw block) """
    return item.get('text') or '```python\n{}\n```'.format(item.get('code', ''))

def format_python_result(item):
    """ The ```output block of a python `tool_result` item, right after the code block """
    return '\n```{}\n{}\n```\n'.format(OUTPUT_TAG, item.get('text', ''))

##############################
#        Native mode         #
##############################

def extract_round(items,
                  *,

                  mode,
                  index = 0,
                  exhausted = False,
                  allowed   = (),
                  continue_truncated = False,
                  tools = None,
                  call_token = '<tool_call>',
                  response_token = None
                 ):
    """
        The tool calls of a generation pass, from its content `items` (its text, the lead of the pass included) :
        `(items, tool_round)`, the items to append to the answer — the text before the calls, then the calls — and the
        `ToolRound` to execute (`None` : none)
            - python mode : the first closed ```python block. Once the rounds are spent (`exhausted`), the block stays
              in the text. A block left open (cut by the generation budget) is a round only when `continue_truncated`
              (`ToolRound.truncated`, without its incomplete last statement : `ToolRound.dropped`)
            - native mode : the `call_token` blocks (up to a hallucinated `response_token`), parsed against `tools`
              (`{name : Tool}`), a `tool_call` item each. Once the rounds are spent, they are dropped, except the calls
              of the tools named in `allowed` (the tools ending the turn, `Tool.ends_turn`)
    """
    head, texts = [], []
    for item in items:
        if isinstance(item, str):   texts.append(item)
        elif item.get('type', 'text') == 'text': texts.append(item.get('text', '') or '')
        else:   head.append(item)
    text = ''.join(texts)

    if mode == PYTHON:
        if exhausted: return items, None

        before, call = split_python_text(text)
        truncated, dropped = False, None
        if call is None and continue_truncated:
            before, call, dropped = split_truncated_python_text(text)
            truncated = call is not None
        if call is None: return items, None

        tool_round = ToolRound(index = index, mode = PYTHON, code = call['code'], truncated = truncated, dropped = dropped)
        return head + [before, {** call, 'id' : tool_round.id}], tool_round

    before, raw_calls = split_native_text(text, start_token = call_token, stop_token = response_token)
    if not raw_calls: return head + [before], None
    calls = parse_tool_calls(''.join(raw_calls), tools) if not exhausted or allowed else []
    if exhausted:
        kept = [call for call in calls if call.name in allowed]
        if len(kept) < len(raw_calls):
            logger.warning('The tool rounds are spent : {} tool call(s) dropped'.format(len(raw_calls) - len(kept)))
        if not kept: return head + [before], None
        calls = kept

    # the template renders the calls after the (trimmed) content
    return head + [before.rstrip()] + [{
        'type'  : TOOL_CALL,
        'mode'  : NATIVE,
        'id'    : call.id,
        'name'  : call.name or '',
        'arguments' : call.arguments,
        'text'  : call.raw
    } for call in calls], ToolRound(index = index, mode = NATIVE, calls = calls)

def split_native_text(text, *, start_token = '<tool_call>', stop_token = None):
    """
        Splits the text of a native pass : `(before, raw_calls)` — the text before the first
        call, and the raw text of each `<tool_call>` block. The text between / after the calls
        is dropped (the template renders the calls after the content), as what follows a
        `stop_token` (a hallucinated `<tool_response>`)
    """
    if stop_token and stop_token in text: text = text[: text.index(stop_token)]
    if start_token not in text: return text, []

    index = text.index(start_token)
    return text[: index], [match.group(0) for match in _TOOL_CALL_RE.finditer(text, index)]

def parse_tool_calls(text, tools = None):
    """
        The tool calls of `text` (`[ToolCall]`) : `<tool_call>` blocks with XML parameters
        (`<function=name><parameter=x>value</parameter></function>`, Qwen3.x) or JSON
        (`{"name" : ..., "arguments" : {...}}`, Hermes / Qwen2.5). The values of the XML
        parameters are converted to the annotated types of `tools` (`{name : Tool}`, its aliases
        included : `tools_index`, see `coerce_argument`) ; a call by an alias takes the name of its tool
    """
    tools = tools or {}

    calls = []
    for match in _TOOL_CALL_RE.finditer(text or ''):
        raw, body = match.group(0), match.group(1).strip()
        try:
            function = _FUNCTION_RE.search(body)
            if function is not None:
                call = ToolCall(name = function.group(1), raw = raw)
                arguments = {
                    key : value for key, value in _PARAMETER_RE.findall(function.group(2))
                }
                tool = call.resolve(tools)
                if tool is not None:
                    parameters = tool.signature.parameters
                    arguments = {
                        key : coerce_argument(value, parameters[key].annotation) if key in parameters else value
                        for key, value in arguments.items()
                    }
            else:
                data = json.loads(body)
                call = ToolCall(name = data['name'], raw = raw)
                call.resolve(tools)
                arguments = data.get('arguments', data.get('parameters', {}))
                if isinstance(arguments, str): arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError('the arguments must be an object')
            call.arguments = arguments
            calls.append(call)
        except Exception as e:
            calls.append(ToolCall(raw = raw, error = _format_error(e, 'invalid tool call')))
    return calls

def execute_tool_calls(calls, tools, *, max_length = MAX_OUTPUT_LENGTH, lang = 'en'):
    """
        Executes the (parsed) native `calls` with `tools` (`{name : Tool}`, its aliases included :
        `tools_index`), in order : each
        call gets its `result`, its `logs` and `output` (its logs in `lang`, then its result when
        not `None`), or its `error` (unknown tool, invalid arguments, exception raised by the
        tool), and its `effects` (those of a failed call dropped) — never raises. Returns `calls`
    """
    for call in calls:
        if call.error is None:
            tool = call.resolve(tools)
            if tool is None:
                call.error = "NameError: unknown tool {!r}".format(call.name)
            else:
                with capture_logs() as logs, capture_effects() as effects:
                    try:
                        bound = _bind(tool, call.arguments)
                        call.result = tool(* bound.args, ** bound.kwargs)
                    except Exception as e:
                        call.error = _format_error(e, lang = lang)
                call.logs = logs
                if call.error is None: call.effects = _with_call_id(effects, call.id)

        if call.error is not None:
            call.output = 'Error: {}'.format(call.error)
        else:
            parts = [get_translation(message, lang) for message in call.logs]
            if call.result is not None or not parts:
                parts.append(format_value(call.result, json_like = True))
            call.output = truncate('\n'.join(parts), max_length, lang = lang)
    return calls

def tools_index(tools):
    """ `{name : Tool}` of `tools` : their names, then their aliases (`Tool.aliases`) taken by no name nor an earlier
        alias """
    index = {tool.name : tool for tool in tools}
    for tool in tools:
        for alias in getattr(tool, 'aliases', None) or ():
            index.setdefault(alias, tool)
    return index

def _bind(tool, arguments):
    """ The arguments of a native call bound to the signature of `tool` : a mismatch raises its `binding_error` """
    try:
        return tool.signature.bind(** arguments)
    except TypeError as e:
        error = tool.binding_error(e)
        if error is None: raise
        raise error from e

##############################
#          Rounds            #
##############################

def execute_round(tool_round, toolkit, tools, *, variables = None, lang = 'en'):
    """
        Executes `tool_round` with `tools` (the callable leaves of `toolkit`, bound) : the python
        program on an `Interpreter` configured by the protocol of `toolkit` (its bindings asked
        again, its profile, its implicit f-strings) with the `variables` of the previous rounds
        (the read-only names left out), or the native calls. Never raises because of a tool : its
        errors are its results. Returns the variables for the next round (`variables` unchanged
        in the native mode). The effects of the calls are recorded on the round (`ToolRound.effects`)
    """
    if tool_round.mode != PYTHON:
        execute_tool_calls(tool_round.calls, tools_index(tools), lang = lang)
        tool_round.effects = [effect for call in tool_round.calls for effect in call.effects]
        return variables

    interpreter = Interpreter(
        tools,
        bindings    = toolkit.bindings(),
        profile     = toolkit.get_profile(),
        implicit_fstrings   = bool(toolkit.get_implicit_fstrings()),
        lang        = lang
    )
    variables = {k : v for k, v in (variables or {}).items() if k not in interpreter.readonly}
    with capture_effects() as effects:
        tool_round.program = interpreter.run(tool_round.code, variables = variables)
    tool_round.effects = _with_call_id(effects, tool_round.id)
    return tool_round.program.variables

def round_results(tool_round, *, lang = 'en', escape = None, exclude = None, notice = None):
    """
        The `tool_result` items of an executed round, appended to the answer : its `output` (default :
        the console rendering of its program, set on the round) in the python mode, the output of
        each call in the native mode (the calls of `exclude`, ids, left out) — their texts passed through
        `escape` (e.g. the escape of the special tokens). `notice` (a text, or a `Translation` read in `lang`) is
        appended to the last of them (e.g. `LAST_ROUND_NOTICE`)
    """
    if escape is None: escape = lambda text: text
    if tool_round.mode == PYTHON:
        if tool_round.output is None:
            tool_round.output = format_program_output(tool_round.program, lang = lang)
        items = [{'type' : TOOL_RESULT, 'mode' : PYTHON, 'id' : tool_round.id, 'text' : escape(tool_round.output)}]
    else:
        items = [{
            'type' : TOOL_RESULT, 'mode' : NATIVE, 'id' : call.id, 'name' : call.name or '', 'text' : escape(call.output)
        } for call in tool_round.calls if call.id not in (exclude or ())]

    if notice and items:
        items[-1] = {** items[-1], 'text' : '{}\n\n{}'.format(items[-1]['text'], get_translation(notice, lang))}
    return items

def add_call_note(tool_round, call_id, note, *, lang = 'en'):
    """ Appends `note` (a text, or a `Translation` read in `lang`) to the output of the call `call_id` of an executed
        round (a python round : its own output) """
    note = get_translation(note, lang)
    if tool_round.mode == PYTHON:
        if tool_round.output is None: tool_round.output = format_program_output(tool_round.program, lang = lang)
        tool_round.output = '{}\n{}'.format(tool_round.output, note)
        return
    for call in tool_round.calls:
        if call.id == call_id: call.output = '{}\n{}'.format(call.output, note)

##############################
#          Helpers           #
##############################

def _with_call_id(effects, call_id):
    """ `effects` with the id of the call that emitted them (when they have a `call_id`) """
    for effect in effects:
        if hasattr(effect, 'call_id') and getattr(effect, 'call_id', None) is None: effect.call_id = call_id
    return list(effects)

def format_value(value, *, json_like = False):
    """ A returned value as text : a `str` as is, else its `repr` (`json_like` : JSON when possible) """
    if isinstance(value, str): return value
    if json_like:
        try:
            return json.dumps(value, ensure_ascii = False)
        except (TypeError, ValueError):
            pass
    return repr(value)

def truncate(text, max_length, *, lang = 'en'):
    if max_length is None or len(text) <= max_length: return text
    return text[: max_length] + '\n' + get_translation(_TRUNCATED.format(n = len(text) - max_length), lang)

def _format_error(error, default = None, *, lang = 'en'):
    """ `format_error` of the interpreter (`'{ExceptionName}: {message}'`), `default` for an error
        without message """
    if default is not None and not str(error): return default
    return format_error(error, lang)

def _jsonable(value):
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return json.loads(json.dumps(value, default = str))
