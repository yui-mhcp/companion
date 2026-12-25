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

import time

from datetime import datetime
from functools import cached_property, partial

from loggers import Timer, timer
from utils import timestamp_to_str
from utils.text import format_text
from ..dates import format_datetime, get_timezone, relative_time
from ..conversations.message import REASONING, TOOL_CALL, TOOL_RESULT, TOOL_TYPES, content_reasoning

format_text = timer(format_text)

# the content items flattened before the rendering (moved to `reasoning_content`, or expanded)
_FLATTENED_TYPES    = frozenset({REASONING}) | TOOL_TYPES

# the sections of the memories (absent key = no section, baseline unchanged) : the pinned cards and
# the index of the `cards` memory (frozen, refreshed at a session open / a fold), then `summaries`
# (the folded part of the session, `SummaryMemory`), which changes only at a fold, right before the
# history
_default_prompt_order = (
    'system',
    'paragraphs',
    'python_tools',
    'personnality',
    'instructions',
    'pinned_cards',
    'memory_index',
    'summaries'
)
# the blocks of each turn (`working_memory`, the current `state`, what the tool of an inner conversation shows of it now
# : `agent_view`, `agenda`, the prefetched `cards`, the `episodic` memories) : rendered at the start of the last
# message by default ; a key moved to `prompt_order` becomes a section of the system prompt instead (a key belongs to
# one of the two orders only)
_default_last_message_order = ('working_memory', 'state', 'agent_view', 'agenda', 'cards', 'episodic')
# the date and time of the turn : a section / block rendered only when listed in `prompt_order` /
# `last_message_order`. It changes every turn : what follows it in the prompt is not reused from the
# KV cache of the previous turn
CURRENT_TIME    = 'current_time'
# the sections rendered as text only : their multimodal parts (an image of a pinned message) are never
# collected — the rendering would not reference them
_TEXT_ONLY_SECTIONS = frozenset(_default_last_message_order)

class PromptFormatter:
    def __init__(self, tokenizer, audio_token = None, image_token = None, video_token = None):
        self.tokenizer = tokenizer

        self.audio_token = audio_token
        self.image_token = image_token
        self.video_token = video_token

        self._default_kwargs    = self.tokenizer.tokens.copy()
        self._default_kwargs.update({
            'audio_token'   : self.audio_token,
            'image_token'   : self.image_token,
            'video_token'   : self.video_token,

            'timestamp_to_str'  : timestamp_to_str,
            'relative_time'     : relative_time,
            'format_datetime'   : format_datetime
        })


    @property
    def template(self):
        return self.tokenizer.template

    @property
    def is_text_only(self):
        return not self.image_token and not self.video_token and not self.audio_token

    @property
    def is_omni(self):
        return self.image_token and self.video_token and self.audio_token

    @cached_property
    def supported_types(self):
        supported = ['text']
        if self.image_token: supported.append('image')
        if self.video_token: supported.append('video')
        if self.audio_token: supported.append('audio')
        return supported

    @property
    def default_kwargs(self):
        return self._default_kwargs

    def prepare_query(self, text, *, format = None, prefix = None, suffix = None, ** kwargs):
        if format: text = format_text(format, text = text, ** kwargs)
        if prefix: text = format_text(prefix, ** kwargs) + text
        if suffix: text = text + format_text(suffix, ** kwargs)

        return text

    @timer
    def get_prompt(self,
                   messages = None,
                   *,

                   prompt_order = _default_prompt_order,
                   last_message_order   = _default_last_message_order,
                   prompt_format    = None,
                   history_prefix   = None,
                   message_format   = None,
                   last_message_format    = None,

                   answer_start   = None,
                   add_generation_prompt  = True,
                   preserve_reasoning = False,

                   tools    = None,
                   tool_mode    = None,
                   partial_answer   = None,
                   preserve_tool_calls  = False,

                   format = None,
                   prefix = None,

                   ** kwargs
                  ):
        """
            Encode `messages` according to `self.chat_template`. This is used for chat-based LLM.

            Arguments :
                - text  : the new message (handled as the new user message)

                - messages  : `list` of messages (`dict` or `models.nlu.Message`)
                              should have at least `content` and `role` entries
                - paragraphs    : `list` of paragraphs (`dict`) with a `type` entry (text, table, ...)
                - answer_start  : string added after the chat template, used to guide the start of generation
                - add_generation_prompt : bool, whether to add generation special tokens or not
                                          This special argument is used in most of modern templates
                - preserve_reasoning    : whether the reasoning of the **previous** turns is
                                          rendered (see `flatten_message_content`)

                - tools     : the `Tool`s offered to the model (tool-calling loop), rendered
                              according to `tool_mode` :
                              - `native`    : by the chat template itself, through its `tools`
                                              variable (`Tool.to_json`)
                              - `python`    : as Python stubs in the `python_tools` section of
                                              the system prompt (`python_tools_format`)
                - partial_answer    : the `content` items of the assistant answer in progress
                                      (the previous passes of a multi-pass turn), rendered after
                                      the messages (see `expand_tool_content`) : the prompt then
                                      continues it — a new assistant message after the `tool`
                                      messages of the native calls, or the **same** message
                                      (continued, without end-of-message) otherwise
                - preserve_tool_calls   : whether the tool calls / results of the **previous**
                                          turns are rendered (see `flatten_message_content`)


                - system_prompt : custom system message (used as the first message)
                                  if `messages[0]['role'] == 'system'`, this argument is ignored
                - prompt_format : special string used in custom system prompts (`models.nlu.prompts`)
                - message_format    : special format applied to each message
                - paragraphs_format : custom string to format paragraphs
                                      arguments are `paragraphs` and `kwargs`

                - last_message_format   : special format applied only on the last message
                - prompt_order  : the keys rendered as sections of the system prompt (through their
                                  `{key}_format`), in order
                - last_message_order    : the keys rendered as blocks at the start of the last
                                          message (`last_message_sections` of `last_message_format`),
                                          in order — disjoint from `prompt_order`. Their formats
                                          receive `in_last_message` (where they are rendered) and
                                          `before_message` (the last block, right before the text)
                  The `current_time` key (the date and time of the turn, `now` unless given) is
                  only filled when listed in one of them (`current_time_format`)
            Return :
                - tokens    : the encoded chat message

            **Important Note**: the `paragraphs` and `prompt_format` are custom arguments used in the custom system prompts defined in `models.nlu.prompts`. If these arguments are not exploited in any of the format (e.g., system_prompt, message_format, last_message_format), they will be ignored.
            If `paragraphs_format` is provided, the `paragraphs` argument forwarded to the chat template will be a `string`, while if `paragraphs_format` is not provided, `paragraphs` will be forwarded directly no matter what it is.

            The heavy lifting is delegated to the pure module-level helpers (`normalize_messages`,
            `extract_formats`, `build_system_sections`, `flatten_message_content`,
            `normalize_message_content`,
            `apply_message_formats`, `assemble_system_prompt`) so each step is unit-testable on its
            own ; this method only orchestrates them and renders the final chat template.
        """
        with Timer('initialization'):
            messages, system = normalize_messages(messages, ** kwargs)
            if system is not None:
                if 'system' in kwargs:
                    raise RuntimeError(
                        '`system` kwargs and `role = "system"` cannot be provided together'
                    )
                kwargs['system'] = system

            formats = extract_formats(kwargs)

            kwargs.update(self.default_kwargs)
            kwargs['prompt_format'] = prompt_format

            # Injectable clock : every time-derived value rendered into the prompt is computed
            # from a single `now` (the turn timestamp threaded by `BaseLLM.infer`), so the prompt
            # is byte-identical on replay. Falls back to the wall-clock only for live inference
            # (no `now` injected). `now` stays in `kwargs` so `_build_message` derives from it too.
            now = kwargs.get('now')
            if now is None: now = time.time()
            # the templates derive their relative dates from it (e.g. `relative_time`)
            kwargs['now'] = now
            # the time zone of the agent (`timezone`, `None` = the machine's) : the calendar every
            # date of the prompt is read in — never a source of time
            tz = get_timezone(kwargs.get('timezone', None))
            if tz is not None:
                kwargs['timestamp_to_str'] = partial(timestamp_to_str, tz = tz)
                kwargs['relative_time']    = partial(relative_time, tz = tz)
                kwargs['format_datetime']  = partial(format_datetime, tz = tz)
            if 'date_string' not in kwargs and 'date_string' in self.template:
                kwargs['date_string'] = timestamp_to_str(now, include_time = False, tz = tz)
            if 'strftime_now' in self.template:
                kwargs['strftime_now'] = lambda fmt: datetime.fromtimestamp(now, tz).strftime(fmt)
            # the date and time of the turn (`current_time_format`), opt-in : only when a section /
            # block of the prompt asks for it (the `now` of the turn, unless given)
            if CURRENT_TIME in prompt_order or CURRENT_TIME in (last_message_order or ()):
                kwargs.setdefault(CURRENT_TIME, now)

            if tools: add_tools(kwargs, formats, tools, tool_mode)

            both = set(prompt_order) & set(last_message_order or ())
            if both:
                raise ValueError('{} cannot be both in `prompt_order` and in `last_message_order`'.format(sorted(both)))

            kwargs['in_last_message'] = False
            kwargs['before_message']  = False
            prompt_data, multimodal_data = build_system_sections(
                prompt_order, formats, self.supported_types, kwargs
            )
            kwargs['last_message_sections'] = build_message_sections(last_message_order or (), formats, kwargs)

        with Timer('messages preparation'):
            messages = flatten_message_content(
                messages, preserve_reasoning = preserve_reasoning, preserve_tool_calls = preserve_tool_calls
            )
            messages, message_multimodal = normalize_message_content(
                messages, self.supported_types, self.is_text_only
            )
            for key, items in message_multimodal.items():
                multimodal_data.setdefault(key, []).extend(items)

        with Timer('messages formatting'):
            messages = apply_message_formats(
                messages, message_format, last_message_format, kwargs
            )

            system_prompt = assemble_system_prompt(
                prompt_data, history_prefix, messages, kwargs
            )
            # no section produced any content : inserting the message anyway would render an
            # empty `system` turn in the chat template
            if system_prompt:
                messages.insert(0, {'role' : 'system', 'content' : system_prompt})

        # the answer in progress comes **after** the formats : the last message format applies
        # to the query, not to the partial answer
        continued = None
        if partial_answer:
            if isinstance(partial_answer, str):
                partial_answer = [{'type' : 'text', 'text' : partial_answer}]
            pending = expand_tool_content({'role' : 'assistant', 'content' : partial_answer})
            if pending and pending[-1]['role'] == 'assistant':
                continued = pending[-1]
            messages.extend(pending)

        if continued is not None:
            prompt = format_text(
                self.template, messages = messages, add_generation_prompt = False, ** kwargs
            )
            prompt = continue_final_message(prompt, continued['content'])
        else:
            prompt = format_text(
                self.template,
                messages = messages,
                add_generation_prompt = add_generation_prompt,
                ** kwargs
            )
            if add_generation_prompt and answer_start:
                prompt = prompt + answer_start

        return prompt, multimodal_data


def normalize_messages(messages, ** kwargs):
    """
        Normalize the `messages` argument into a `list[dict]`.

        Supports `None` (→ empty list), a single `dict`, a raw `str` (→ new user message),
        or a `list` of `dict` / `models.nlu.Message` (converted through `to_dict`).

        Return :
            - messages  : the normalized `list[dict]` (a fresh list, never the caller's)
            - system    : the `content` of a leading `role == 'system'` message (popped out),
                          or `None` if the first message is not a system message
    """
    if messages is None:
        return [], None
    if isinstance(messages, dict):
        return [messages], None
    if isinstance(messages, str):
        return [_build_message(messages, ** kwargs)], None
    if not isinstance(messages, list):
        raise ValueError('Unsupported `messages` type ({}) : {}'.format(
            type(messages), messages
        ))

    messages = messages.copy()
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            messages[i] = message.to_json()

    system = None
    if messages and messages[0]['role'] == 'system':
        system = messages.pop(0)['content']

    return messages, system


def extract_formats(kwargs):
    """
        Pop every `*_format` entry out of `kwargs` and return them as a `{name : format}`
        mapping (the `_format` suffix is stripped from the key). `kwargs` is mutated in place.
    """
    return {
        key[:-7] : kwargs.pop(key) for key in list(kwargs.keys()) if key.endswith('_format')
    }


def build_system_sections(prompt_order, formats, supported_types, kwargs):
    """
        Build the ordered system-prompt sections from `prompt_order`.

        For each key of `prompt_order` present (and truthy) in `kwargs`, the section is either
        rendered through its matching entry in `formats` or appended as-is. Multimodal parts
        found in list-valued sections (e.g. `paragraphs`) are collected along the way.

        Return :
            - prompt_data       : the `list` of rendered section strings, in order
            - multimodal_data   : a `{type : [parts]}` mapping of the collected multimodal parts
    """
    multimodal_types = supported_types[1:]

    prompt_data, multimodal_data = [], {}
    for key in prompt_order:
        value = kwargs.get(key, None)
        if not value:
            continue

        if key in formats:
            prompt_data.append(format_text(formats[key], ** kwargs))
        else:
            prompt_data.append(value)

        if isinstance(value, list) and key not in _TEXT_ONLY_SECTIONS:
            for item in value:
                if not isinstance(item, dict):
                    continue
                for part in item.get('content', [item]):
                    if isinstance(part, dict) and part.get('type', 'text') in multimodal_types:
                        multimodal_data.setdefault(part['type'], []).append(part)

    return prompt_data, multimodal_data


def build_message_sections(last_message_order, formats, kwargs):
    """
        The blocks of the last message (`last_message_sections` of `last_message_format`) : each key of
        `last_message_order` present (and truthy) in `kwargs`, rendered through its format (with
        `in_last_message = True`, and `before_message = True` for the last one : the text of the message
        follows it) or as-is, followed by a blank line ; `''` without any
    """
    present  = [key for key in last_message_order if kwargs.get(key, None)]
    sections = []
    for key in present:
        if key in formats:
            text = format_text(formats[key], ** {** kwargs, 'in_last_message' : True, 'before_message' : key == present[-1]})
        else:
            text = str(kwargs[key])
        if text: sections.append(text + '\n\n')

    return ''.join(sections)


def flatten_message_content(messages, *, preserve_reasoning = False, preserve_tool_calls = False):
    """
        Flattens the structured `content` of the messages to the shape the chat templates
        expect : the `reasoning` items of an assistant message are moved to its
        `reasoning_content` entry (the HF convention, e.g. Qwen3.x), the remaining items stay
        in `content` (collapsed to a plain string when only text is left).

        The reasoning of the **previous** turns (the assistant messages before the last `user`
        one) is only kept when `preserve_reasoning` ; the one of the current turn (after the
        last `user` message) is always kept. The reasoning of any other role is dropped.

        The tool calls / results (`tool_call` / `tool_result` items, see
        `models.nlu.tools.tool_calls`) follow the same rule (`preserve_tool_calls`) : dropped
        from the previous turns by default (only the answer is rendered, like a turn without
        tool), else the message is expanded into the messages of the template (see
        `expand_tool_content`).

        The previous reasoning is dropped **here** rather than through the template's own
        switch (`preserve_thinking = False` for Qwen3.8) : that switch also removes the (empty)
        `<think>\\n\\n</think>` block of the turns generated without reasoning, which would change
        the prompt of every existing conversation and break the KV cache reuse of the previous
        turns. Dropped here, a previous reasoning turn renders exactly like a turn generated
        without reasoning.

        The answer of a resumption (an assistant message that `resumes` the answers of an exchange suspended on a
        inner conversation) is merged into the assistant message before it (`merge_resumptions`) : the exchange renders
        as a single answer, like a turn whose tool calls were all answered at once.

        `messages` is updated in place (like `normalize_message_content`, the message dicts
        being copied) and returned.
    """
    messages[:] = merge_resumptions(messages)
    last_user = max((i for i, msg in enumerate(messages) if msg['role'] == 'user'), default = -1)

    flattened = []
    for i, message in enumerate(messages):
        content = message['content']
        if isinstance(content, str) or not any(
                isinstance(c, dict) and c.get('type', 'text') in _FLATTENED_TYPES for c in content):
            flattened.append(message)
            continue

        is_assistant    = message['role'] == 'assistant'
        keep_reasoning  = is_assistant and (preserve_reasoning or i > last_user)
        if is_assistant and (preserve_tool_calls or i > last_user) and any(
                isinstance(c, dict) and c.get('type', 'text') in TOOL_TYPES for c in content):
            flattened.extend(expand_tool_content(message, keep_reasoning = keep_reasoning))
            continue

        message = message.copy()
        reasoning   = content_reasoning(content)
        content     = [c for c in content if c.get('type', 'text') not in _FLATTENED_TYPES]

        if not content:
            content = ''
        elif all(c.get('type', 'text') == 'text' for c in content):
            # the text of the answer, as `Message.text` joins it
            content = '\n'.join(c['text'] for c in content if c.get('text', None))

        message['content'] = content
        if reasoning and keep_reasoning:
            message['reasoning_content'] = reasoning

        flattened.append(message)

    messages[:] = flattened
    return messages


def merge_resumptions(messages):
    """ `messages` (dicts) where each assistant message carrying `resumes` (the ids of the answers it continues, see
        `BaseLLM.infer(resume = ...)`) is merged into the assistant message right before it, when it is one of them :
        their contents concatenated (a new list, the dicts copied) """
    merged = []
    for message in messages:
        resumes = message.get('resumes', None) if message.get('role', None) == 'assistant' else None
        if resumes and merged and merged[-1].get('role', None) == 'assistant' and str(merged[-1].get('id', None)) in {
                str(i) for i in resumes}:
            previous = merged[-1]
            content    = _content_items(previous['content']) + _content_items(message['content'])
            merged[-1] = {** previous, 'content' : content}
            continue
        merged.append(message)
    return merged

def _content_items(content):
    if not content: return []
    if isinstance(content, str): return [{'type' : 'text', 'text' : content}]
    return [item if isinstance(item, dict) else {'type' : 'text', 'text' : item} for item in content]

def expand_tool_content(message, *, keep_reasoning = True):
    """
        Expands an assistant `message` whose `content` holds tool calls / results into the
        messages the chat templates expect, in order :
            - a **native** call is a `tool_calls` entry of the assistant message
              (`{'type' : 'function', 'function' : {'name', 'arguments'}}`), its result a
              `tool` message (the template renders both in its own format) ; the items after
              the results open a new assistant message
            - a **python** call (its raw ```python block) and its result (a ```output block)
              are inlined in the text of the assistant message, which goes on after them
        The `reasoning` items go to the `reasoning_content` of their assistant message (only
        when `keep_reasoning`). The content of the assistant messages is a plain string ; an
        empty trailing assistant message is dropped.
    """
    from ..tools.tool_calls import NATIVE, format_python_call, format_python_result

    base = {
        k : v for k, v in message.items() if k not in ('content', 'reasoning_content', 'tool_calls')
    }

    messages, current = [], None
    for item in message['content']:
        if isinstance(item, str): item = {'type' : 'text', 'text' : item}
        kind, native = item.get('type', 'text'), item.get('mode', NATIVE) == NATIVE

        if kind == TOOL_RESULT and native:
            if current is not None: messages.append(current)
            current = None

            result = {'role' : 'tool', 'content' : item.get('text', '') or ''}
            if item.get('name', None): result['name'] = item['name']
            messages.append(result)
            continue

        if current is None: current = {** base, 'role' : 'assistant', 'content' : '', '_reasoning' : []}

        if kind == REASONING:
            if item.get('text', None): current['_reasoning'].append(item['text'].strip())
        elif kind == TOOL_CALL and native:
            current.setdefault('tool_calls', []).append({
                'type' : 'function',
                'function' : {'name' : item.get('name', None), 'arguments' : item.get('arguments', None) or {}}
            })
        elif kind == TOOL_CALL:
            current['content'] += format_python_call(item)
        elif kind == TOOL_RESULT:
            current['content'] += format_python_result(item)
        elif item.get('text', None):
            current['content'] += item['text']

    if current is not None and (current['content'] or current.get('tool_calls') or current['_reasoning']):
        messages.append(current)

    for msg in messages:
        reasoning = msg.pop('_reasoning', None)
        if reasoning and keep_reasoning: msg['reasoning_content'] = '\n\n'.join(reasoning)
    return messages


def continue_final_message(prompt, content):
    """
        Cuts the rendered `prompt` right after the `content` of its last message, i.e. before
        its end-of-message (the `continue_final_message` of `transformers`) : the generation
        goes on **inside** that message. The templates trim the content : its trailing
        whitespace is restored
    """
    stripped = content.strip()
    index    = prompt.rfind(stripped) if stripped else -1
    if index < 0:
        raise ValueError('The chat template does not render the partial answer verbatim : it cannot be continued')
    return prompt[: index + len(stripped)] + content[len(content.rstrip()) :]


def add_tools(kwargs, formats, tools, tool_mode):
    """
        Adds the `tools` to the template `kwargs` (mutated in place) according to `tool_mode` :
        `native` -> the `tools` variable of the chat template (the function schemas of
        `Tool.to_json`) ; `python` -> the `python_tools` section of the system prompt, rendered by
        `python_tools_format` (or as bare Python stubs without it), which receives the `Tool`s
        (`python_tools`) and their stubs already rendered (`python_signatures`, one per tool,
        separated by a blank line). A task with its own protocol (e.g. the card writer) gives its own
        `python_tools_format`, the default one being the protocol of the agent
    """
    from ..tools.tool_calls import NATIVE, PYTHON

    lang  = kwargs.get('lang', None) or 'en'
    if tool_mode == NATIVE:
        kwargs['tools'] = [tool.to_json(lang) for tool in tools]
    elif tool_mode == PYTHON:
        kwargs['python_tools']      = tools
        kwargs['python_signatures'] = '\n\n'.join(tool.to_signature(lang) for tool in tools)
        if 'python_tools' not in formats:
            kwargs['python_tools'] = '```python\n{}\n```'.format(kwargs['python_signatures'])
    else:
        raise ValueError('Unknown `tool_mode` : {!r}'.format(tool_mode))


def normalize_message_content(messages, supported_types, is_text_only):
    """
        Filter each message `content` against `supported_types`.

        When `is_text_only`, multimodal parts are dropped and the remaining texts joined into a
        single string. Otherwise unsupported parts are filtered out — but a part of `TEXT_FALLBACK_TYPES`
        (the mention of an attached `document`) is kept as its `text`, the texts of a content then made of
        texts only being joined —, a lone text part is collapsed to a plain string, and the surviving
        non-text parts are collected as multimodal data.

        `messages` is mutated in place (matching the previous behaviour) and returned.

        Return :
            - messages          : the (possibly mutated) message list
            - multimodal_data   : a `{type : [parts]}` mapping of the collected multimodal parts
    """
    multimodal_data = {}
    if not any(isinstance(msg['content'], list) for msg in messages):
        return messages, multimodal_data

    for i, message in enumerate(messages):
        if isinstance(message['content'], str):
            continue

        message = message.copy()
        if is_text_only:
            message['content'] = '\n\n'.join([
                c['text'] for c in message['content'] if c.get('text', None)
            ])
        else:
            # a part of an unsupported type with a text (e.g. the mention of an attached `document`) is
            # rendered by its text ; a content made of texts only is then joined like a text-only one
            fallback = any(_is_text_fallback(c, supported_types) for c in message['content'])
            message['content'] = [
                c if c['type'] in supported_types else {'type' : 'text', 'text' : c['text']}
                for c in message['content']
                if c['type'] in supported_types or _is_text_fallback(c, supported_types)
            ]
            if fallback and all(c['type'] == 'text' for c in message['content']):
                message['content'] = [{'type' : 'text', 'text' : '\n\n'.join(
                    c['text'] for c in message['content'] if c.get('text', None)
                )}]

            if len(message['content']) == 1 and message['content'][0]['type'] == 'text':
                message['content'] = message['content'][0]['text']
            else:
                for c in message['content']:
                    if c['type'] != 'text':
                        multimodal_data.setdefault(c['type'], []).append(c)

        messages[i] = message

    return messages, multimodal_data


# the types of the content parts rendered by their `text` when the model does not support them (the other
# unsupported parts are dropped)
TEXT_FALLBACK_TYPES = ('document', )

def _is_text_fallback(part, supported_types):
    return part['type'] not in supported_types and part['type'] in TEXT_FALLBACK_TYPES and bool(part.get('text', None))

def apply_message_formats(messages, message_format, last_message_format, kwargs):
    """
        Apply `message_format` to every non-leading-system message and `last_message_format`
        to the last message. `messages` is mutated in place and returned.
    """
    if message_format:
        for i, message in enumerate(messages):
            if i == 0 and message['role'] == 'system':
                continue

            message = message.copy()
            if isinstance(message['content'], str):
                message['content'] = format_text(
                    message_format, text = message['content'], message = message, ** kwargs
                )
            else:
                message['content'] = message['content'].copy()
                message['content'].insert(0, {'type' : 'text', 'text' : format_text(
                    message_format, text = message['content'], message = message, ** kwargs
                )})

            messages[i] = message

    if last_message_format:
        last_msg  = messages[-1].copy()
        formatted = format_text(
            last_message_format, text = last_msg['content'], message = last_msg, ** kwargs
        )
        if isinstance(last_msg['content'], str):
            last_msg['content'] = formatted
        else:
            last_msg['content'] = [{'type' : 'text', 'text' : formatted}] + last_msg['content']
        messages[-1] = last_msg

    return messages


def assemble_system_prompt(prompt_data, history_prefix, messages, kwargs):
    """
        Join the system-prompt `prompt_data` sections with blank lines, optionally appending the
        rendered `history_prefix` when the conversation holds more than one user message.
    """
    prompt_data = list(prompt_data)
    if history_prefix and sum(msg['role'] == 'user' for msg in messages) > 1:
        prompt_data.append(format_text(history_prefix, messages = messages, ** kwargs))

    return '\n\n'.join(prompt_data)


def _build_message(content, user = None, now = None, ** kwargs):
    return {
        'role'      : 'user',
        'content'   : content,
        'time'      : now if now is not None else time.time(),
        'user'      : user
    }
