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

""" Byte-level tests for the injectable clock in :class:`models.nlu.prompts.PromptFormatter`.

`BaseLLM.infer` threads a single ``now`` (the turn timestamp) into ``get_prompt`` so that every
time-derived value rendered into the prompt (``date_string``, ``strftime_now``) comes from it —
making the *rendered prompt string* deterministically replayable instead of leaking the wall-clock.

Two levels :
  - **hermetic** (always-run, keras-free) : a minimal char tokenizer carrying a tiny Jinja template
    that references ``date_string`` / ``strftime_now``, so the injection logic is locked in CI with
    no heavy dependency ;
  - **realistic** (``@pytest.mark.slow``, skipped when ``transformers`` / the model is unavailable) :
    the *real* Llama-3.1 chat template, asserting the injected date appears in the actual rendered
    prompt. The gated official weights are avoided via a non-gated mirror ; any load failure skips.

NOTE : ``date_string`` is **day-granular** (``timestamp_to_str(..., include_time = False)`` ->
``'%d %B %Y'``), so two timestamps on the *same calendar day* render identically — the tests below
pick same-day vs different-day timestamps accordingly.
"""

import time
import datetime

import pytest

from utils import timestamp_to_str
from utils.text import default_english_tokenizer
from models.nlu.prompts import PromptFormatter


# a fixed, non-today reference day (2001) so no assertion ever collides with the wall-clock
_DAY      = datetime.datetime(2001, 9, 9, 12, 0, 0)
_NOW      = _DAY.timestamp()
_MESSAGES = [{'role' : 'user', 'content' : 'Hello'}]


# ===================================================================================
#  Hermetic : minimal template, always runs, keras-free
# ===================================================================================

def _formatter(template):
    """ A `PromptFormatter` over a throw-away char tokenizer carrying `template`. """
    return PromptFormatter(default_english_tokenizer(template = template))

_DATE_TEMPLATE = "Today Date: {{ date_string }}"
_BOTH_TEMPLATE = "Today Date: {{ date_string }} | Year: {{ strftime_now('%Y') }}"


def test_date_string_injected_from_now():
    prompt, _ = _formatter(_DATE_TEMPLATE).get_prompt(messages = _MESSAGES, now = _NOW)
    assert timestamp_to_str(_NOW, include_time = False) in prompt

def test_strftime_now_injected_from_now():
    prompt, _ = _formatter(_BOTH_TEMPLATE).get_prompt(messages = _MESSAGES, now = _NOW)
    # `strftime_now` derives from the same injected `now`, not the wall-clock
    assert str(_DAY.year) in prompt

def test_timezone_is_the_calendar_of_the_prompt_dates():
    """ `timezone` only changes the calendar `now` is read in : 2001-09-09 23:30 UTC is already
        the 10th in Tokyo, and still the 9th in New York """
    now = datetime.datetime(2001, 9, 9, 23, 30, tzinfo = datetime.timezone.utc).timestamp()
    fmt = _formatter(_BOTH_TEMPLATE)
    tokyo, _ = fmt.get_prompt(messages = _MESSAGES, now = now, timezone = 'Asia/Tokyo')
    york, _  = fmt.get_prompt(messages = _MESSAGES, now = now, timezone = 'America/New_York')
    assert 'Today Date: 10 September 2001' in tokyo and 'Today Date: 09 September 2001' in york
    # the template helpers follow the same calendar
    fmt = _formatter("{{ timestamp_to_str(now, False) }} | {{ relative_time(now - 3600, now) }}")
    assert fmt.get_prompt(messages = _MESSAGES, now = now, timezone = 'Asia/Tokyo')[0].startswith('10 September 2001 | today')
    assert timestamp_to_str(now, False, tz = 'America/New_York') == '09 September 2001'

def test_prompt_is_deterministic_for_same_now(asserts):
    fmt = _formatter(_BOTH_TEMPLATE)
    asserts.assert_equal(
        fmt.get_prompt(messages = _MESSAGES, now = _NOW)[0],
        fmt.get_prompt(messages = _MESSAGES, now = _NOW)[0],
    )

def test_same_day_different_seconds_render_identically(asserts):
    """ Day-granular `date_string` : two times on the same day must give the same prompt. """
    fmt = _formatter(_DATE_TEMPLATE)
    morning = datetime.datetime(2001, 9, 9, 9, 0, 0).timestamp()
    evening = datetime.datetime(2001, 9, 9, 21, 0, 0).timestamp()
    asserts.assert_equal(
        fmt.get_prompt(messages = _MESSAGES, now = morning)[0],
        fmt.get_prompt(messages = _MESSAGES, now = evening)[0],
    )

def test_different_days_render_differently(asserts):
    fmt = _formatter(_DATE_TEMPLATE)
    day2 = datetime.datetime(2001, 9, 10, 12, 0, 0).timestamp()
    asserts.assert_not_equal(
        fmt.get_prompt(messages = _MESSAGES, now = _NOW)[0],
        fmt.get_prompt(messages = _MESSAGES, now = day2)[0],
    )

def test_no_wallclock_leak_when_now_injected():
    prompt, _ = _formatter(_DATE_TEMPLATE).get_prompt(messages = _MESSAGES, now = _NOW)
    assert timestamp_to_str(_NOW, include_time = False) in prompt
    # today's date (2026+) can never appear when `now` is pinned to 2001
    assert timestamp_to_str(time.time(), include_time = False) not in prompt

# --- the `summaries` section (the `summaries` memory) ---------------------------------

_CHAT_TEMPLATE = "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</{{ m['role'] }}>{% endfor %}"
_SUMMARIES     = [
    {'id' : 'summary:a', 'messages' : ['a'], 'text' : 'Anna parle de son voyage à Lyon.', 't_start' : _NOW, 't_end' : _NOW + 60},
    {'id' : 'summary:b', 'messages' : ['b'], 'text' : 'Le code du casier est JC-215.', 't_start' : _NOW + 120, 't_end' : _NOW + 180},
]

def _summaries_prompt(now = _NOW, ** kwargs):
    from models.nlu.prompts.templates.fr import prompts_default
    return _formatter(_CHAT_TEMPLATE).get_prompt(
        messages = _MESSAGES, now = now, system = 'SYS',
        summaries_format = prompts_default['summaries_format'], ** kwargs
    )[0]

def test_summaries_section_closes_the_system_prompt():
    prompt = _summaries_prompt(summaries = _SUMMARIES)
    system = prompt.split('</system>')[0]

    assert system.startswith('<system>SYS\n\nRésumé des échanges précédents')
    assert system.index('voyage à Lyon') < system.index('JC-215')
    assert '[{} → {}]'.format(timestamp_to_str(_NOW), timestamp_to_str(_NOW + 60)) in system

def test_no_summaries_no_section():
    # the baseline (memory off) prompt is unchanged
    assert _summaries_prompt() == '<system>SYS</system><user>Hello</user>'
    assert _summaries_prompt(summaries = []) == _summaries_prompt()

def test_summaries_section_is_stable_between_turns(asserts):
    """ Absolute times only : the section is byte-identical whatever the turn's `now` """
    asserts.assert_equal(
        _summaries_prompt(now = _NOW + 600, summaries = _SUMMARIES),
        _summaries_prompt(now = _NOW + 7200, summaries = _SUMMARIES)
    )

@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_summaries_of_the_previous_session_come_first(lang, asserts):
    """ The `carried` summaries (the end of the previous session) : their own part, before the ones
        of the session, stable between turns """
    import importlib
    template = importlib.import_module('models.nlu.prompts.templates.' + lang).prompts_default['summaries_format']
    carried  = {'id' : 'summary:p', 'messages' : ['p'], 'text' : 'Pazu a fini son puzzle.', 't_start' : _NOW - 86400,
                't_end' : _NOW - 86000, 'carried' : True}
    render   = lambda summaries, now = _NOW: _formatter(_CHAT_TEMPLATE).get_prompt(
        messages = _MESSAGES, now = now, system = 'SYS', summaries_format = template, summaries = summaries
    )[0].split('</system>')[0]

    both   = render([carried] + _SUMMARIES)
    alone  = render([carried])
    assert both.index('puzzle') < both.index('voyage à Lyon') < both.index('JC-215')
    assert 'puzzle' in alone and 'Lyon' not in alone
    # the part of the session is rendered as without the previous one
    current = render(_SUMMARIES).split('SYS\n\n')[1]
    assert both.endswith(current)
    asserts.assert_equal(both, render([carried] + _SUMMARIES, now = _NOW + 3600))

@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_summaries_of_other_conversations_come_between(lang, asserts):
    """ The `elsewhere` summaries (the other conversations since the previous session) : their own part, each with
        its source (its speakers, its description), between the end of the previous session and the session """
    import importlib
    template = importlib.import_module('models.nlu.prompts.templates.' + lang).prompts_default['summaries_format']
    carried  = {'id' : 'summary:p', 'messages' : ['p'], 'text' : 'Pazu a fini son puzzle.', 't_start' : _NOW - 86400,
                't_end' : _NOW - 86000, 'carried' : True}
    source   = {'conv' : 'room', 'kind' : 'group', 'handle' : 'stats', 'description' : 'révisions', 'names' : ['Nausicaä', 'Haku'],
                'more' : 2}
    other    = {'id' : 'summary:o', 'messages' : ['o'], 'text' : 'Nausicaä a réussi son examen.', 't_start' : _NOW - 4000,
                't_end' : _NOW - 3600, 'elsewhere' : True, 'source' : source}
    render   = lambda summaries, now = _NOW: _formatter(_CHAT_TEMPLATE).get_prompt(
        messages = _MESSAGES, now = now, system = 'SYS', summaries_format = template, summaries = summaries
    )[0].split('</system>')[0]

    full = render([carried, other] + _SUMMARIES)
    assert full.index('puzzle') < full.index('examen') < full.index('voyage à Lyon')
    line = [line for line in full.split('\n') if 'examen' in line][0]
    assert 'Nausicaä, Haku' in line and '2' in line and 'révisions' in line and '#stats' in line
    # without the previous session, the same section under another header ; the part of the session unchanged
    alone = render([other])
    assert 'examen' in alone and 'puzzle' not in alone
    header = lambda text: text.split('\n')[[i for i, line in enumerate(text.split('\n')) if 'examen' in line][0] - 1]
    assert header(alone) != header(full)
    assert full.endswith(render(_SUMMARIES).split('SYS\n\n')[1])
    asserts.assert_equal(full, render([carried, other] + _SUMMARIES, now = _NOW + 3600))
    # a source without names nor description
    bare = render([dict(other, source = dict(source, handle = None, names = [], more = 0, description = None))])
    assert 'Nausicaä' not in bare.replace('Nausicaä a réussi', '') and 'révisions' not in bare
    assert '#' not in [line for line in bare.split('\n') if 'examen' in line][0]

def test_fallback_to_wallclock_without_now():
    fmt    = _formatter(_DATE_TEMPLATE)
    before = timestamp_to_str(time.time(), include_time = False)
    prompt, _ = fmt.get_prompt(messages = _MESSAGES)
    after  = timestamp_to_str(time.time(), include_time = False)
    # no `now` -> the wall-clock is used ; tolerate a midnight rollover between the two reads
    assert before in prompt or after in prompt


# ===================================================================================
#  Realistic : the actual Llama-3.1 chat template (heavy / network -> slow + skippable)
# ===================================================================================

_LLAMA_MIRROR = 'meta-llama/Meta-Llama-3.1-8B-Instruct'


@pytest.fixture(scope = 'module')
def llama_formatter():
    """ A `PromptFormatter` over the real Llama-3.1 tokenizer/template, or skip if unavailable. """
    pytest.importorskip('transformers')

    from utils.text import Tokenizer
    try:
        tokenizer = Tokenizer.from_transformers_pretrained(_LLAMA_MIRROR)
    except Exception as e:      # gated / offline / repo moved / fast-tokenizer quirk -> skip
        pytest.skip('could not load {} : {}'.format(_LLAMA_MIRROR, e))

    if not tokenizer.template or 'date_string' not in tokenizer.template:
        pytest.skip('{} has no `date_string` chat template'.format(_LLAMA_MIRROR))

    return PromptFormatter(tokenizer)


@pytest.mark.slow
def test_llama_date_string_injected(llama_formatter):
    prompt, _ = llama_formatter.get_prompt(
        messages = [
            {'role' : 'system', 'content' : 'You are helpful.'},
            {'role' : 'user',   'content' : 'Hi'},
        ],
        now = _NOW,
    )
    # the injected day-granular date is rendered verbatim into the real Llama system header
    assert timestamp_to_str(_NOW, include_time = False) in prompt

@pytest.mark.slow
def test_llama_prompt_deterministic(asserts, llama_formatter):
    kwargs = {'messages' : [{'role' : 'user', 'content' : 'Hi'}], 'now' : _NOW}
    asserts.assert_equal(
        llama_formatter.get_prompt(** kwargs)[0], llama_formatter.get_prompt(** kwargs)[0]
    )

@pytest.mark.slow
def test_llama_no_wallclock_leak(llama_formatter):
    prompt, _ = llama_formatter.get_prompt(messages = [{'role' : 'user', 'content' : 'Hi'}], now = _NOW)
    assert timestamp_to_str(_NOW, include_time = False) in prompt
    assert timestamp_to_str(time.time(), include_time = False) not in prompt

# --- the blocks of each turn : in the last message (default) or in the system prompt -----------

# formats of the test (the templates' texts are never compared) : the block, and where it is rendered
_BLOCK_FORMATS = {
    'working_memory_format' : "W:{{ 'last' if in_last_message else 'system' }}",
    'agenda_format'         : "A:{{ 'last' if in_last_message else 'system' }}",
    'cards_format'          : "C:{{ 'last' if in_last_message else 'system' }}",
    'episodic_format'       : "E:{{ 'last' if in_last_message else 'system' }}",
    'last_message_format'   : "{{ last_message_sections }}{{ text }}"
}
_BLOCKS = {'working_memory' : ['w'], 'agenda' : [{'text' : 'a'}], 'cards' : [{'text' : 'c'}], 'episodic' : [{'kind' : 'turn'}]}

def _blocks_prompt(** kwargs):
    return _formatter(_CHAT_TEMPLATE).get_prompt(messages = _MESSAGES, now = _NOW, system = 'SYS', ** {** _BLOCK_FORMATS, ** kwargs})[0]

def test_the_blocks_of_the_turn_open_the_last_message_by_default():
    assert _blocks_prompt(** _BLOCKS) == '<system>SYS</system><user>W:last\n\nA:last\n\nC:last\n\nE:last\n\nHello</user>'
    # an absent block : no section, no blank line
    assert _blocks_prompt(cards = _BLOCKS['cards']) == '<system>SYS</system><user>C:last\n\nHello</user>'
    assert _blocks_prompt() == '<system>SYS</system><user>Hello</user>'

def test_the_blocks_of_the_turn_in_the_system_prompt():
    from models.nlu.prompts.prompt_formatter import _default_prompt_order

    prompt = _blocks_prompt(prompt_order = _default_prompt_order + ('cards', 'episodic'), last_message_order = ('working_memory', 'agenda'), ** _BLOCKS)
    assert prompt == '<system>SYS\n\nC:system\n\nE:system</system><user>W:last\n\nA:last\n\nHello</user>'
    # the order of each list is the order of the prompt
    prompt = _blocks_prompt(prompt_order = ('system', 'episodic', 'working_memory'), last_message_order = ('cards', ), ** _BLOCKS)
    assert prompt == '<system>SYS\n\nE:system\n\nW:system</system><user>C:last\n\nHello</user>'

def test_the_last_block_of_the_last_message_comes_right_before_the_message():
    """ `before_message` : true for the last block rendered in the last message only, never in the system prompt """
    formats = {** _BLOCK_FORMATS, ** {
        key + '_format' : key[0].upper() + "{{ '!' if before_message else '' }}" for key in ('working_memory', 'agenda', 'cards', 'episodic')
    }}
    prompt = _formatter(_CHAT_TEMPLATE).get_prompt(messages = _MESSAGES, now = _NOW, system = 'SYS', ** {** formats, ** _BLOCKS})[0]
    assert prompt == '<system>SYS</system><user>W\n\nA\n\nC\n\nE!\n\nHello</user>'
    prompt = _formatter(_CHAT_TEMPLATE).get_prompt(
        messages = _MESSAGES, now = _NOW, system = 'SYS', prompt_order = ('system', 'agenda'), last_message_order = ('working_memory', ),
        ** {** formats, ** _BLOCKS}
    )[0]
    assert prompt == '<system>SYS\n\nA</system><user>W!\n\nHello</user>'

@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_working_memory_format_frames_the_pinned_messages(lang):
    """ The default formats : each pinned message quoted on its own (its lines indented under it), its answer under it,
        and the announcement of the message after the block only when the block comes right before it (the texts of
        the templates are not compared, only the structure) """
    import importlib
    from utils.text import format_text

    class Item:
        def __init__(self, role, text): self.role, self.text = role, text

    template = importlib.import_module('models.nlu.prompts.templates.' + lang).prompts_default['working_memory_format']
    items    = [Item('user', 'premier point\n- second point\nune question ?'), Item('assistant', 'oui\nc est noté')]
    render   = lambda ** kwargs: format_text(template, working_memory = items, prompt_format = None, ** kwargs)

    last  = render(in_last_message = True, before_message = True)
    other = render(in_last_message = True, before_message = False)
    assert last.startswith(other) and len(last) > len(other)
    for line in ('  - second point', '  une question ?', '  c est noté'):
        assert '\n' + line in other
    assert other.count('\n- ') == 1, 'One item per pinned message : its own lines never open a new item'
    assert render(in_last_message = False, before_message = False) != other
    assert format_text(template, working_memory = [], prompt_format = None) == ''

def test_the_state_block_follows_the_working_memory():
    formats = {** _BLOCK_FORMATS, 'state_format' : "S:{{ state[0]['text'] }}"}
    prompt  = _formatter(_CHAT_TEMPLATE).get_prompt(
        messages = _MESSAGES, now = _NOW, system = 'SYS', ** {** formats, ** _BLOCKS, 'state' : [{'text' : 's'}]}
    )[0]
    assert prompt == '<system>SYS</system><user>W:last\n\nS:s\n\nA:last\n\nC:last\n\nE:last\n\nHello</user>'

@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_state_format_renders_the_prerendered_lines(lang):
    import importlib
    from utils.text import format_text

    template = importlib.import_module('models.nlu.prompts.templates.' + lang).prompts_default['state_format']
    lines    = '- Scène (il y a 5 min) : au salon\n- Anna (il y a 2 min) : cuisine'
    for prompt_format in (None, 'markdown', 'html'):
        text = format_text(template, state = [{'text' : lines}], prompt_format = prompt_format)
        assert text.endswith(lines) or text.endswith(lines + '\n</situation>')
        assert ';' not in text.replace(lines, '')
    assert format_text(template, state = [], prompt_format = None) == ''

def test_a_block_belongs_to_one_order_only():
    with pytest.raises(ValueError):
        _blocks_prompt(prompt_order = ('system', 'cards'), ** _BLOCKS)

def test_the_images_of_a_pinned_message_are_not_collected():
    """ The blocks are text only : an image of a pinned message is never sent to the model, wherever the block is """
    pinned = [{'role' : 'user', 'content' : [{'type' : 'text', 'text' : 'w'}, {'type' : 'image', 'image' : 'x.png'}]}]
    fmt = PromptFormatter(default_english_tokenizer(template = _CHAT_TEMPLATE))
    fmt.image_token = '<img>'
    for order in ({}, {'prompt_order' : ('system', 'working_memory'), 'last_message_order' : ()}):
        _, multimodal = fmt.get_prompt(messages = _MESSAGES, now = _NOW, system = 'SYS', working_memory = pinned, ** _BLOCK_FORMATS, ** order)
        assert multimodal == {}

# --- the date and time of the turn (`current_time`) ---------------------------------------

_TIME_FORMATS = {** _BLOCK_FORMATS, 'current_time_format' : "T:{{ current_time }}", 'history_prefix' : 'H'}
_HISTORY      = [{'role' : 'user', 'content' : 'u1'}, {'role' : 'assistant', 'content' : 'a1'}, {'role' : 'user', 'content' : 'u2'}]

def _time_prompt(messages = _MESSAGES, ** kwargs):
    return _formatter(_CHAT_TEMPLATE).get_prompt(messages = messages, now = _NOW, system = 'SYS', ** {** _TIME_FORMATS, ** kwargs})[0]

def test_no_current_time_unless_listed():
    """ Opt-in : the baseline orders render no date, even with its format """
    from models.nlu.prompts.prompt_formatter import CURRENT_TIME, _default_last_message_order, _default_prompt_order

    assert CURRENT_TIME not in _default_prompt_order + _default_last_message_order
    assert _time_prompt() == '<system>SYS</system><user>Hello</user>'

def test_current_time_closes_the_system_prompt_right_before_the_history():
    prompt = _time_prompt(_HISTORY, prompt_order = ('system', 'episodic', 'current_time'), last_message_order = (), ** _BLOCKS)
    system = prompt.split('</system>')[0]
    # the `now` of the turn, after the blocks of the turn, then the history (its prefix)
    assert system == '<system>SYS\n\nE:system\n\nT:{}\n\nH'.format(_NOW)
    # the first turn of a session (no history prefix) : the date ends the system prompt
    assert _time_prompt(prompt_order = ('system', 'current_time')).startswith('<system>SYS\n\nT:{}</system>'.format(_NOW))

def test_current_time_as_a_block_of_the_last_message():
    prompt = _time_prompt(prompt_order = ('system', ), last_message_order = ('current_time', 'working_memory'), ** _BLOCKS)
    assert prompt == '<system>SYS</system><user>T:{}\n\nW:last\n\nHello</user>'.format(_NOW)

def test_a_given_current_time_is_kept(asserts):
    assert 'T:42' in _time_prompt(prompt_order = ('system', 'current_time'), current_time = 42)
    # deterministic : the same `now`, the same prompt
    asserts.assert_equal(_time_prompt(prompt_order = ('system', 'current_time')), _time_prompt(prompt_order = ('system', 'current_time')))

@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_current_time_format_renders_the_date_of_the_turn_in_the_time_zone(lang):
    """ The default formats : the date and time of `now`, read in the calendar of the agent (the texts of the
        templates are not compared, only the rendered date) """
    import importlib
    from models.nlu.dates import format_datetime

    template = importlib.import_module('models.nlu.prompts.templates.' + lang).prompts_default['current_time_format']
    now      = datetime.datetime(2001, 9, 9, 23, 30, tzinfo = datetime.timezone.utc).timestamp()
    for tz in ('Asia/Tokyo', 'America/New_York'):
        prompt, _ = _formatter(_CHAT_TEMPLATE).get_prompt(
            messages = _MESSAGES, now = now, timezone = tz, system = 'SYS', prompt_order = ('system', 'current_time'),
            current_time_format = template
        )
        system = prompt.split('</system>')[0]
        assert format_datetime(now, lang, tz = tz) in system and system.startswith('<system>SYS\n\n')
    assert format_datetime(now, lang, tz = 'Asia/Tokyo') != format_datetime(now, lang, tz = 'America/New_York')


# --- the author of the messages of a room (`message_format`, `is_group`) -------------------------

_ROOM = [
    {'role' : 'user', 'content' : 'Salut', 'user' : 'Anna'},
    {'role' : 'user', 'content' : 'Coucou', 'user' : 'Pazu'},
    {'role' : 'assistant', 'content' : 'Bonjour !', 'user' : None},
    {'role' : 'user', 'content' : 'Ca va ?', 'user' : 'Anna'},
]

def _room_prompt(lang, ** kwargs):
    import importlib
    template = importlib.import_module('models.nlu.prompts.templates.' + lang).prompts_default['message_format']
    return _formatter(_CHAT_TEMPLATE).get_prompt(messages = [dict(m) for m in _ROOM], now = _NOW, message_format = template, ** kwargs)[0]

@pytest.mark.parametrize('lang, sep', [('fr', ' : '), ('en', ': ')])
def test_the_user_messages_of_a_room_open_with_their_author(lang, sep):
    prompt = _room_prompt(lang, is_group = True)
    assert prompt == (
        '<user>Anna{0}Salut</user><user>Pazu{0}Coucou</user><assistant>Bonjour !</assistant><user>Anna{0}Ca va ?</user>'
    ).format(sep)

@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_the_messages_of_a_dm_are_unchanged(lang):
    expected = ''.join('<{0}>{1}</{0}>'.format(m['role'], m['content']) for m in _ROOM)
    assert _room_prompt(lang) == expected and _room_prompt(lang, is_group = False) == expected
