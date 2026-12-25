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

""" Tests for ``models.nlu.memory.summary_memory.SummaryMemory`` — the compressed history of a
session.

It owns the history of the prompt (the raw window + the summaries of the folded part) and keeps the
**coverage invariant** : every message of the session is either raw or covered by a summary, in
order (``_assert_covered``, checked after every turn). The fold happens on overflow
(``max_messages + slack`` turns, or ``max_window_length`` tokens), preferably on the most recent
recorded segment boundary (``segment_close``), and the final fold covers the closed session. The
summaries come from a :class:`FakeSummarizer` (no LLM) ; the lists run inline, so a fold is applied
right after the turn that triggered it.
"""

import os
import logging

from types import SimpleNamespace

import pytest

from models.nlu.context import get_context
from models.nlu.memory import Boundary, Memory, MemoryList, SummaryMemory, get_memory_dir
from models.nlu.memory.utils import SEGMENT, SESSION, TOPIC

from ._helpers import T0, FakeSummarizer, FakeTokenizer, close_session, hear, open_session, play_turn


class _Recorder(Memory):
    """ Records the `summary` events """
    name    = '_recorder'

    def __init__(self, conv, session, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.events = []

    def on_summary(self, record):
        self.events.append(record)

def _build(conv, session, *, directory = None, model = None, fail_on = (), fail_once = False,
           raise_on = (), truncated = False, ** kwargs):
    """ A `MemoryList` [summaries, recorder] (inline), the summarizer faked """
    kwargs  = {'max_messages' : 3, 'slack' : 1, ** kwargs}
    memory  = SummaryMemory(
        conv, session, directory = os.path.join(directory, 'summaries') if directory else None, ** kwargs
    )
    memory.summarizer = FakeSummarizer(fail_on = fail_on, fail_once = fail_once, raise_on = raise_on, truncated = truncated)
    recorder = _Recorder(conv, session)
    memories = MemoryList([memory, recorder], conv = conv, session = session, directory = directory, model = model)
    return memories, memory, recorder

def _play(memories, n, *, start = 0):
    """ `n` turns `t{start}` ... (the coverage invariant checked after each one) """
    turns = []
    for i in range(start, start + n):
        turns.append(play_turn(memories, 't{}'.format(i), T0 + 60 * i))
        _assert_covered(memories['summaries'])
    return turns

def _assert_covered(memory):
    """ The coverage invariant : the summaries (in order) then the raw window are exactly the
        messages of the session, in order — no gap, no overlap """
    covered = [i for record in memory.summaries() for i in record['messages']]
    window  = [str(msg.id) for msg in memory.window()]
    assert covered + window == [str(msg.id) for msg in memory.session.messages]

def _ids(* turns):
    """ The message ids of `turns` (user message + answer) """
    ids = []
    for turn in turns:
        session = turn.session
        index   = session.messages.index(turn.message)
        ids += [str(turn.message.id), str(session.messages[index + 1].id)]
    return ids

def _texts(messages):
    return [msg.text for msg in messages]

def _boundary(turn, *, kind = SEGMENT):
    """ A closed segment ending with `turn` (as emitted by `SegmentMemory`) """
    return Boundary(
        kind = kind, reason = TOPIC, segment = 'seg', after = str(turn.message.id), time = turn.now,
        turns = [str(turn.message.id)], session = turn.session.id
    )

def _persist(conv, session):
    session.save(conv.get_session_dir(session.id))
    conv.save()


# --- configuration -----------------------------------------------------------------

@pytest.mark.parametrize('kwargs', [
    {'max_messages' : 0}, {'slack' : -1}, {'max_messages' : 3, 'slack' : 3}, {'max_block' : 0},
    {'max_summaries' : -1}, {'previous_summaries' : -1}
])
def test_invalid_configuration(kwargs):
    conv, session = open_session()
    with pytest.raises(ValueError):
        SummaryMemory(conv, session, ** kwargs)

def test_default_configuration():
    conv, session = open_session()
    config = SummaryMemory(conv, session).get_config()
    assert {k : config[k] for k in ('max_messages', 'slack', 'max_summaries', 'max_block', 'max_window_length')} == {
        'max_messages' : 6, 'slack' : 3, 'max_summaries' : 4, 'max_block' : 8, 'max_window_length' : None
    }
    assert config['summarizer']['max_new_tokens'] == 512 and config['previous_summaries'] == 0
    assert SummaryMemory(conv, session, summarizer = False).get_config()['summarizer'] is False

def test_registered_as_summaries():
    from models.nlu.memory import get_memory_class
    assert get_memory_class('summaries') is SummaryMemory


# --- fold --------------------------------------------------------------------------

def test_no_fold_below_the_threshold():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    _play(memories, 4)

    assert memory.summarizer.calls == [] and memory.summaries() == []
    assert memory.window() == session.messages and memory.anchor == str(session.messages[0].id)

def test_fold_on_overflow_with_a_fixed_cut():
    conv, session = open_session()
    memories, memory, recorder = _build(conv, session)
    turns = _play(memories, 5)

    # 5 turns > 3 + 1 : the 2 oldest are folded, 3 stay raw
    assert memory.summarizer.calls == [{
        'blocks' : [['t0', 'answer to t0', 't1', 'answer to t1']], 'previous' : None, 'lang' : None
    }]
    [record] = memory.summaries()
    assert record == {
        'id' : 'summary:{}'.format(turns[0].message.id), 'messages' : _ids(* turns[:2]),
        'text' : 'summary of t0, t1', 't_start' : T0, 't_end' : T0 + 60, 'cut' : 'fixed',
        'truncated' : False, 'session' : session.id, 'model' : 'fake-summarizer',
        'prompt_version' : 'v0', 'copied_from' : None
    }
    assert _texts(memory.window())[0] == 't2' and len(memory.window()) == 6
    assert recorder.events == [record] and not memory.pending

def test_hysteresis_and_chained_previous_summary():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    _play(memories, 6)
    # 4 raw turns after the first fold : no new fold
    assert len(memory.summarizer.calls) == 1

    _play(memories, 1, start = 6)
    assert len(memory.summarizer.calls) == 2
    assert memory.summarizer.calls[1] == {
        'blocks' : [['t2', 'answer to t2', 't3', 'answer to t3']], 'previous' : 'summary of t0, t1', 'lang' : None
    }
    assert [r['text'] for r in memory.summaries()] == ['summary of t0, t1', 'summary of t2, t3']

def test_the_language_of_the_turns_reaches_the_summarizer():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    for i in range(5): play_turn(memories, 't{}'.format(i), T0 + i, lang = 'fr')
    assert memory.summarizer.calls[0]['lang'] == 'fr'

def test_the_agent_of_the_turns_reaches_the_summarizer():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    for i in range(5): play_turn(memories, 't{}'.format(i), T0 + i, agent = 'Totoro')
    assert memory.summarizer.agents[0] == 'Totoro'

def test_fold_on_the_most_recent_segment_cut():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, max_messages = 4, slack = 2)
    turns = _play(memories, 6)

    # cuts after t1 (2 folded turns : out of the range [3, 5]), t3 (4) and t4 (5)
    for turn in (turns[1], turns[3], turns[4]): memories.emit('segment_close', _boundary(turn))
    _play(memories, 1, start = 6)

    [record] = memory.summaries()
    assert record['cut'] == 'segment' and record['messages'] == _ids(* turns[:5])
    assert _texts(memory.window()) == ['t5', 'answer to t5', 't6', 'answer to t6']

def test_a_cut_out_of_range_falls_back_to_a_fixed_cut():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, max_messages = 4, slack = 2)
    turns = _play(memories, 6)
    memories.emit('segment_close', _boundary(turns[1]))
    _play(memories, 1, start = 6)

    [record] = memory.summaries()
    assert record['cut'] == 'fixed' and record['messages'] == _ids(* turns[:3])

def test_session_boundaries_are_ignored():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    [turn] = _play(memories, 1)
    memories.emit('segment_close', _boundary(turn, kind = SESSION))
    assert memory._cuts == [] and len(memory.cut_log) == 0

def test_a_cut_is_recorded_once():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    [turn] = _play(memories, 1)
    for _ in range(2): memories.emit('segment_close', _boundary(turn))
    assert memory._cuts == [str(turn.message.id)] and len(memory.cut_log) == 1

def test_token_budget():
    conv, session = open_session()
    model = SimpleNamespace(tokenizer = FakeTokenizer())
    # 4 tokens per turn (`tX` + `answer to tX`) : 4 turns = 16 > 12
    memories, memory, _ = _build(conv, session, model = model, max_messages = 10, slack = 2, max_window_length = 12)
    first = _play(memories, 3)
    assert memory.summaries() == []

    _play(memories, 1, start = 3)
    [record] = memory.summaries()
    assert record['messages'] == _ids(first[0]) and record['cut'] == 'fixed'

def test_token_budget_measures_the_window_as_rendered():
    """ A model measuring its messages as they are rendered (`count_message` : tool items, images) : the window
        is measured with it, with the rendering of the last turn (`preserve_tool_calls`) """
    conv, session = open_session()
    calls = []
    def count_message(message, *, preserve_tool_calls = False):
        calls.append(preserve_tool_calls)
        return 5
    model = SimpleNamespace(tokenizer = FakeTokenizer(), count_message = count_message)
    # 10 tokens per turn : 2 turns = 20 > 12
    memories, memory, _ = _build(conv, session, model = model, max_messages = 10, slack = 2, max_window_length = 12)
    first = _play(memories, 2)
    [record] = memory.summaries()
    assert record['messages'] == _ids(first[0]) and calls and not any(calls)

def test_token_budget_is_estimated_without_model():
    conv, session = open_session()
    # ~4 characters per token : `t0` = 1 token, `answer to t0` = 3 tokens -> 4 per turn
    memories, memory, _ = _build(conv, session, max_messages = 10, slack = 2, max_window_length = 6)
    first = _play(memories, 1)
    assert memory.summaries() == []

    _play(memories, 1, start = 1)
    [record] = memory.summaries()
    assert record['messages'] == _ids(first[0]) and record['cut'] == 'fixed'

def test_turns_are_not_measured_without_token_budget():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, max_messages = 10, slack = 2)
    _play(memories, 3)
    assert memory._counter is None and memory.summaries() == []

def test_the_token_budget_folds_as_many_turns_as_needed():
    """ The fold keeps the newest turns that fit the budget (at least one stays raw) """
    conv, session = open_session()
    model = SimpleNamespace(tokenizer = FakeTokenizer())
    memories, memory, _ = _build(conv, session, model = model, max_messages = 10, slack = 2, max_window_length = 9)
    turns = _play(memories, 2)                                  # 8 tokens : fits
    assert memory.summaries() == []

    # a long turn (10 + 12 tokens) : 30 > 9, the 2 oldest turns folded, the long one stays raw
    play_turn(memories, ' '.join(['long'] * 10), T0 + 120)
    _assert_covered(memory)
    [record] = memory.summaries()
    assert record['messages'] == _ids(* turns)


# --- failures ----------------------------------------------------------------------

def test_a_failed_fold_keeps_the_turns_raw_and_is_retried():
    conv, session = open_session()
    memories, memory, recorder = _build(conv, session, fail_on = {'t0'}, fail_once = True)
    _play(memories, 5)

    # failed : nothing folded, nothing pending, nothing emitted
    assert len(memory.summarizer.calls) == 1 and memory.summaries() == []
    assert not memory.pending and recorder.events == []

    # retried at the next turn (6 turns : the 3 oldest)
    _play(memories, 1, start = 5)
    assert [r['text'] for r in memory.summaries()] == ['summary of t0, t1, t2']

def test_a_raising_job_does_not_block_the_folds():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, raise_on = {'t0'})
    _play(memories, 6)
    assert len(memory.summarizer.calls) == 2 and not memory.pending and memory.summaries() == []

def test_truncation_is_recorded():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, truncated = True)
    _play(memories, 5)
    assert memory.summaries()[0]['truncated'] is True


# --- final fold / blocks -----------------------------------------------------------

def test_the_final_fold_covers_the_closed_session():
    conv, session = open_session()
    memories, memory, recorder = _build(conv, session)
    turns = _play(memories, 6)
    close_session(conv, memories)

    assert [r['cut'] for r in memory.summaries()] == ['fixed', 'session']
    assert memory.summaries()[1]['messages'] == _ids(* turns[2:])
    assert memory.window() == [] and memory.anchor is None
    assert len(recorder.events) == 2
    _assert_covered(memory)

def test_no_fold_during_the_session_without_max_messages():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, max_messages = None, max_block = 3)
    turns = _play(memories, 7)
    assert memory.summarizer.calls == [] and memory.window() == session.messages

    # final fold : blocks of at most 3 turns, chained in a single job
    memories.emit('segment_close', _boundary(turns[1]))
    close_session(conv, memories)

    assert len(memory.summarizer.calls) == 1
    assert [len(block) for block in memory.summarizer.calls[0]['blocks']] == [4, 6, 4]
    assert [r['cut'] for r in memory.summaries()] == ['segment', 'fixed', 'session']
    assert [r['messages'] for r in memory.summaries()] == [_ids(* turns[:2]), _ids(* turns[2:5]), _ids(* turns[5:])]
    _assert_covered(memory)

def test_a_partial_final_fold_leaves_the_rest_raw(caplog):
    conv, session = open_session()
    memories, memory, recorder = _build(conv, session, max_messages = None, max_block = 2, fail_on = {'t2'})
    _play(memories, 5)

    with caplog.at_level(logging.WARNING):
        close_session(conv, memories)

    assert [r['text'] for r in memory.summaries()] == ['summary of t0, t1']
    assert _texts(memory.window())[0] == 't2' and len(recorder.events) == 1
    assert 'not summarized' in caplog.text
    _assert_covered(memory)

def test_without_summarizer_nothing_is_folded():
    conv, session = open_session()
    memory   = SummaryMemory(conv, session, max_messages = 1, slack = 0, summarizer = False)
    memories = MemoryList([memory], conv = conv, session = session)
    for i in range(4): play_turn(memories, 't{}'.format(i), T0 + i)
    close_session(conv, memories)
    assert memory.summaries() == [] and memory.window() == session.messages


# --- read face ---------------------------------------------------------------------

def test_selectors_before_any_fold():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    turn = play_turn(memories, 't0', T0)

    selectors = memory.get_selectors(turn)
    assert selectors == {'messages' : {'name' : 'last_messages', 'items' : session.messages, 'max_messages' : None}}

def test_selectors_after_a_fold():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    turns = _play(memories, 5)

    selectors = memories.get_selectors(turns[-1])
    assert selectors['messages_selector']['items'] == memory.window()
    assert selectors['summaries_selector']['name'] == 'last'
    assert [s['id'] for s in selectors['summaries_selector']['items']] == memory.ids()

    # the items are copies : the selection (e.g. a cached `length`) never reaches the memory
    selectors['summaries_selector']['items'][0]['length'] = 3
    assert 'length' not in memory.summaries()[0]

# regression : a bound above the number of summaries (4 or 5 for 3 summaries) showed only the last
# ones (a negative slice start)
@pytest.mark.parametrize('max_summaries, expected', [(None, 3), (5, 3), (4, 3), (3, 3), (2, 2), (0, 0)])
def test_max_summaries(max_summaries, expected):
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, max_messages = 1, slack = 0, max_summaries = max_summaries)
    _play(memories, 4)

    assert len(memory.summaries()) == 3
    assert [s['id'] for s in memory.shown()] == (memory.ids()[3 - expected :] if expected else [])
    assert ('summaries' in memory.get_selectors(SimpleNamespace(kwargs = {}))) == bool(expected)

def test_a_pending_fold_stays_raw():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    _play(memories, 4)
    # a fold submitted but not applied yet : its turns are still in the window
    memory._pending.update(str(msg.id) for msg in session.messages[:4])
    assert memory.window() == session.messages and memory.pending
    assert memory._foldable() == session.messages[4:]

def test_the_messages_selector_of_the_caller_is_ignored(caplog):
    conv, session = open_session()
    _, memory, _ = _build(conv, session)
    turn = SimpleNamespace(kwargs = {'messages_selector' : {'name' : 'last', 'scope' : 'conversation'}})

    with caplog.at_level(logging.WARNING):
        for _ in range(2): selectors = memory.get_selectors(turn)
    assert selectors['messages']['name'] == 'last_messages'
    assert caplog.text.count('is ignored') == 1

def test_get_context_integration():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    turns = _play(memories, 5)

    context = get_context(
        conv, session, 'next', tokenizer = FakeTokenizer(), ** memories.get_selectors(turns[-1])
    )
    assert [str(m.id) for m in context['messages']] == [str(m.id) for m in memory.window()]
    assert [s['id'] for s in context['summaries']] == memory.ids()

def test_surface():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)
    _play(memories, 5)
    assert memories.surface()['summaries'] == memory.ids()
    assert memories.surface()['summary_anchor'] == str(memory.window()[0].id)
    assert memories.surface()['summary_pending'] is False
    # the coverage of every summary (the ones out of the prompt included)
    assert memories.surface()['summary_messages'] == {r['id'] : r['messages'] for r in memory.summaries()}
    assert memories.surface()['summary_messages']


# --- storage -----------------------------------------------------------------------

def test_reload_without_llm(tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    directory = get_memory_dir(conv, session)
    memories, memory, _ = _build(conv, session, directory = directory, max_messages = 4, slack = 2)
    _persist(conv, session)
    turns = _play(memories, 6)
    memories.emit('segment_close', _boundary(turns[4]))
    _play(memories, 1, start = 6)
    memories.save()

    reloaded, again, _ = _build(conv, session, directory = directory, max_messages = 4, slack = 2)
    reloaded.load()
    assert again.summaries() == memory.summaries() and again._cuts == memory._cuts
    assert again.window() == memory.window() and again.summarizer.calls == []
    assert os.path.isfile(os.path.join(directory, 'summaries', 'summaries', 'data.jsonl'))
    assert os.path.isfile(os.path.join(directory, 'summaries', 'cuts', 'data.jsonl'))

    # the replay produces no new summary
    reloaded.emit('turn_end', SimpleNamespace(kwargs = {}))
    assert again.summarizer.calls == []

def test_reload_restores_the_language(tmp_path):
    conv, session = open_session(directory = str(tmp_path))
    directory = get_memory_dir(conv, session)
    memories, _, _ = _build(conv, session, directory = directory)
    _persist(conv, session)
    for i in range(2):
        message = session.add_message(text = 't{}'.format(i), role = 'user', time = T0 + i, metadata = {'lang' : 'fr'})
        session.add_message(text = 'answer', role = 'assistant', time = T0 + i)
        memories.emit('turn_end', SimpleNamespace(session = session, message = message, kwargs = {'lang' : 'fr'}, now = T0 + i))
    memories.save()

    reloaded, again, _ = _build(conv, session, directory = directory)
    reloaded.load()
    assert again._lang == 'fr'

    close_session(conv, reloaded)
    assert again.summarizer.calls[0]['lang'] == 'fr'

def _resumable(tmp_path, ** kwargs):
    """ A closed, persisted first session (5 turns, folded) and the session resuming it """
    conv, first = open_session(directory = str(tmp_path))
    memories, memory, _ = _build(conv, first, directory = get_memory_dir(conv, first), ** kwargs)
    _persist(conv, first)
    _play(memories, 5)
    close_session(conv, memories)
    _persist(conv, first)

    second, _ = conv.resolve_session(T0 + 3600, session_id = first.id)
    resumed, again, recorder = _build(conv, second, directory = get_memory_dir(conv, second))
    resumed.emit('session_open', second)
    return memory, again, recorder

def test_a_resumed_session_copies_the_summaries(tmp_path):
    original, memory, recorder = _resumable(tmp_path)
    session = memory.session

    assert session.continues == original.session.id and len(session.messages) == 10
    # every copy is covered : nothing raw, nothing summarized again, nothing emitted
    assert memory.window() == [] and memory.summarizer.calls == [] and recorder.events == []
    assert [r['text'] for r in memory.summaries()] == [r['text'] for r in original.summaries()]
    assert [r['copied_from'] for r in memory.summaries()] == original.ids()
    assert all(r['cut'] == 'copied' and r['session'] == session.id for r in memory.summaries())
    assert memory.summaries()[0]['messages'] == [str(m.id) for m in session.messages[:4]]
    _assert_covered(memory)

    play_turn(memory.memories, 'new', T0 + 3600)
    assert _texts(memory.window()) == ['new', 'answer to new']

def test_a_resumed_session_keeps_the_uncovered_copies_raw(tmp_path):
    # the final fold of the first session failed : only its first summary exists
    original, memory, _ = _resumable(tmp_path, fail_on = {'t2'})
    assert len(original.summaries()) == 1

    assert len(memory.summaries()) == 1
    assert _texts(memory.window()) == ['t2', 'answer to t2', 't3', 'answer to t3', 't4', 'answer to t4']
    _assert_covered(memory)

def test_an_in_memory_resumed_session_keeps_the_copies_raw():
    conv, first = open_session()
    memories, _, _ = _build(conv, first)
    _play(memories, 5)
    close_session(conv, memories)

    second, _ = conv.resolve_session(T0 + 3600, session_id = first.id)
    resumed, memory, _ = _build(conv, second)
    resumed.emit('session_open', second)
    assert memory.summaries() == [] and memory.window() == second.messages


# --- end of the previous session (`previous_summaries`) ----------------------------

def _next_session(tmp_path, ** kwargs):
    """ A closed, persisted first session (5 turns : 2 summaries) and the **new** session after it """
    conv, first = open_session(directory = str(tmp_path))
    memories, memory, _ = _build(conv, first, directory = get_memory_dir(conv, first))
    _persist(conv, first)
    _play(memories, 5)
    close_session(conv, memories)
    _persist(conv, first)

    second, _ = conv.resolve_session(T0 + 24 * 3600)
    opened, again, _ = _build(conv, second, directory = get_memory_dir(conv, second), ** kwargs)
    opened.emit('session_open', second)
    return memory, again

def test_a_new_session_shows_the_end_of_the_previous_one(tmp_path):
    original, memory = _next_session(tmp_path, previous_summaries = 1, max_summaries = 2)
    assert memory.session.continues is None and len(original.summaries()) == 2

    # display only : nothing copied, nothing covered, the original id kept (the `episodic` de-duplication)
    last = original.ids()[-1]
    assert [r['id'] for r in memory.carried()] == [last] and memory.carried()[0]['carried'] is True
    assert memory.summaries() == [] and memory.ids() == [] and memory.window() == []
    assert memory.surface()['summary_carried'] == [last] and memory.surface()['summaries'] == []
    selector = memory.get_selectors(SimpleNamespace(kwargs = {}))['summaries']
    assert [r['id'] for r in selector['items']] == [last]

    # they share the `max_summaries` window : the first fold keeps it, the second pushes it out
    _play(memory.memories, 5)
    assert len(memory.summaries()) == 1 and [r['id'] for r in memory.shown()] == [last] + memory.ids()
    _play(memory.memories, 2, start = 5)
    assert len(memory.summaries()) == 2 and [r['id'] for r in memory.shown()] == memory.ids()
    # never the context of a fold
    assert memory.summarizer.calls[0]['previous'] is None

def test_the_shown_end_of_the_previous_session_is_restored(tmp_path):
    _, memory = _next_session(tmp_path, previous_summaries = 2)
    memory.memories.save()

    reloaded, again, _ = _build(memory.conv, memory.session, directory = get_memory_dir(memory.conv, memory.session), previous_summaries = 2)
    reloaded.load()
    assert again.carried() == memory.carried() and len(again.carried()) == 2

def test_no_previous_summaries_by_default(tmp_path):
    _, memory = _next_session(tmp_path)
    assert memory.carried() == [] and memory.shown() == []

def test_a_resumed_session_shows_no_previous_summary(tmp_path):
    # its copies already carry its past
    _, memory, _ = _resumable(tmp_path)
    memory.previous_summaries = 2
    assert memory._previous_summaries() == [] and memory.carried() == [] and len(memory.summaries()) == 2

def test_an_in_memory_conversation_shows_no_previous_summary():
    conv, first = open_session()
    memories, _, _ = _build(conv, first)
    _play(memories, 5)
    close_session(conv, memories)

    second, _ = conv.resolve_session(T0 + 24 * 3600)
    opened, memory, _ = _build(conv, second, previous_summaries = 2)
    opened.emit('session_open', second)
    assert memory.carried() == []


# --- the other conversations since the previous session (`elsewhere`) -------------------

DAY = 24 * 3600

def _room(directory, conv_id, start, *, audience = ('Claude', 'Nausicaä'), turns = 5, name = None, description = None):
    """ A room of the agent `directory` (its `audience`) : one closed session of `turns` turns of Claude and Nausicaä, its
        summaries persisted """
    from models.nlu.conversations import GROUP

    room, session = open_session(conv_id, directory = directory, now = start, kind = GROUP)
    room.declare_audience(list(audience) if audience is not None else None)
    room.rename(name)
    room.describe(description)
    memories, memory, _ = _build(room, session, directory = get_memory_dir(room, session))
    _persist(room, session)
    for i in range(turns):
        play_turn(memories, '{} {}'.format(conv_id, i), start + 60 * i, user = 'Nausicaä' if i % 2 else 'Claude')
    close_session(room, memories)
    _persist(room, session)
    return memory

def _dm_then(tmp_path, rooms = (), ** kwargs):
    """ The DM of Claude (a first closed session), then the `rooms` (`[(conv_id, start, room kwargs)]`), then the new
        session of the DM """
    from models.nlu.conversations import DM

    directory = str(tmp_path)
    dm, first = open_session('claude', directory = directory, kind = DM)
    dm.add_participant('Claude')
    memories, _, _ = _build(dm, first, directory = get_memory_dir(dm, first))
    _persist(dm, first)
    _play(memories, 5)
    close_session(dm, memories)
    _persist(dm, first)

    sources = [_room(directory, conv_id, start, ** room_kwargs) for conv_id, start, room_kwargs in rooms]
    second, _ = dm.resolve_session(T0 + 3 * DAY)
    opened, memory, _ = _build(dm, second, directory = get_memory_dir(dm, second), ** kwargs)
    opened.emit('session_open', second)
    return sources, memory

@pytest.mark.parametrize('elsewhere', [{'per_conversation' : 0}, {'max_conversations' : 0}, {'max_age' : 0}, {'other' : 1}, 'yes'])
def test_invalid_elsewhere(elsewhere):
    conv, session = open_session()
    with pytest.raises(ValueError):
        SummaryMemory(conv, session, elsewhere = elsewhere)

def test_a_new_session_shows_the_end_of_the_readable_rooms_since(tmp_path):
    (room, ), memory = _dm_then(
        tmp_path, [('nausicaa', T0 + DAY, {'name' : 'Serveur / #stats', 'description' : 'révisions'})], elsewhere = {'per_conversation' : 1}
    )
    shown = memory.elsewhere_summaries()
    assert [r['id'] for r in shown] == room.ids()[-1 :]
    assert shown[0]['elsewhere'] is True and shown[0]['source'] == {
        'conv' : 'nausicaa', 'kind' : 'group', 'handle' : 'stats', 'description' : 'révisions', 'names' : ['Nausicaä'], 'more' : 0
    }
    # display only : nothing copied nor covered, out of the episodic de-duplication of the session
    assert memory.summaries() == [] and memory.ids() == [] and memory.carried() == []
    assert memory.surface()['summary_elsewhere'] == [{'id' : room.ids()[-1], 'conv' : 'nausicaa'}]
    selector = memory.get_selectors(SimpleNamespace(kwargs = {}))['summaries']
    assert [r['id'] for r in selector['items']] == room.ids()[-1 :]
    assert memory.get_config()['elsewhere']['per_conversation'] == 1

def test_the_rule_of_the_audience_chooses_the_rooms(tmp_path):
    rooms = [
        ('nausicaa', T0 + DAY, {}),                                           # Claude is a member
        ('porco', T0 + DAY + 3600, {'audience' : ('Porco', 'Satsuki')}),      # he is not
        ('unknown', T0 + DAY + 7200, {'audience' : None}),                    # nobody knows
    ]
    _, memory = _dm_then(tmp_path, rooms, elsewhere = True)
    assert {r['source']['conv'] for r in memory.elsewhere_summaries()} == {'nausicaa'}

def test_only_the_rooms_since_the_previous_session_the_most_recent_first(tmp_path):
    rooms = [('before', T0 - DAY, {}), ('a', T0 + DAY, {}), ('b', T0 + DAY + 3600, {}), ('c', T0 + DAY + 7200, {})]
    sources, memory = _dm_then(tmp_path, rooms, elsewhere = {'per_conversation' : 1, 'max_conversations' : 2})
    # the 2 most recent rooms after the previous session of the DM, oldest first
    assert [r['source']['conv'] for r in memory.elsewhere_summaries()] == ['b', 'c']
    assert [r['id'] for r in memory.elsewhere_summaries()] == [sources[2].ids()[-1], sources[3].ids()[-1]]

    _, old = _dm_then(tmp_path / 'old', [('a', T0 + DAY, {})], elsewhere = {'max_age' : 1})
    assert old.elsewhere_summaries() == []

def test_the_rooms_leave_with_the_first_summary_of_the_previous_session(tmp_path):
    (room, ), memory = _dm_then(
        tmp_path, [('nausicaa', T0 + DAY, {})], previous_summaries = 2, max_summaries = 4, elsewhere = {'per_conversation' : 2}
    )
    carried, others = [r['id'] for r in memory.carried()], room.ids()[-2 :]
    assert len(carried) == 2 and [r['id'] for r in memory.shown()] == carried + others

    start = T0 + 3 * DAY
    for i in range(20):
        play_turn(memory.memories, 'n{}'.format(i), start + 60 * i)
        shown = [r['id'] for r in memory.shown()]
        # on extra slots : the window of the previous session and of the session is the usual one
        assert [i for i in shown if i not in others] == [r['id'] for r in memory.carried() + memory.summaries()][-4 :]
        assert (carried[0] in shown) == all(i in shown for i in others)
        if carried[0] not in shown: break
    assert carried[0] not in shown and not any(i in shown for i in others)

def test_without_previous_summaries_the_rooms_leave_when_the_window_is_full(tmp_path):
    (room, ), memory = _dm_then(tmp_path, [('nausicaa', T0 + DAY, {})], max_summaries = 2, elsewhere = {'per_conversation' : 1})
    other = room.ids()[-1]
    start = T0 + 3 * DAY
    for i in range(20):
        play_turn(memory.memories, 'n{}'.format(i), start + 60 * i)
        assert (other in [r['id'] for r in memory.shown()]) == (len(memory.summaries()) < 2)
        if len(memory.summaries()) >= 2: break
    assert [r['id'] for r in memory.shown()] == memory.ids()[-2 :]

def test_the_rooms_shown_are_restored(tmp_path):
    _, memory = _dm_then(tmp_path, [('nausicaa', T0 + DAY, {})], elsewhere = True)
    memory.memories.save()
    reloaded, again, _ = _build(memory.conv, memory.session, directory = get_memory_dir(memory.conv, memory.session), elsewhere = True)
    reloaded.load()
    assert again.elsewhere_summaries() == memory.elsewhere_summaries() and len(again.elsewhere_summaries()) == 2

def test_a_rebuilt_list_shows_the_rooms_ended_before_the_session_only(tmp_path):
    _, memory = _dm_then(tmp_path, [('nausicaa', T0 + DAY, {})], elsewhere = True)
    memory.memories.save()
    # a room ended during the session : never shown by a list rebuilt meanwhile
    _room(str(tmp_path), 'later', T0 + 3 * DAY + 3600)
    reloaded, again, _ = _build(memory.conv, memory.session, directory = get_memory_dir(memory.conv, memory.session), elsewhere = True)
    reloaded.load()
    assert {r['source']['conv'] for r in again.elsewhere_summaries()} == {'nausicaa'}

def test_no_rooms_by_default_nor_for_a_resumed_session(tmp_path):
    _, memory = _dm_then(tmp_path, [('nausicaa', T0 + DAY, {})])
    assert memory.elsewhere is None and memory.elsewhere_summaries() == []
    assert memory.get_config()['elsewhere'] is None

    _, resumed, _ = _resumable(tmp_path / 'resumed')
    resumed.elsewhere = {'per_conversation' : 1, 'max_conversations' : 1, 'max_age' : None, 'max_names' : 5}
    assert resumed._elsewhere_summaries() == []


##############################
#       Heard messages       #
##############################

def test_the_heard_messages_join_the_exchange_of_the_next_turn():
    """ The window counts the exchanges : the heard messages between two turns do not fold the earlier turns """
    conv, session = open_session()
    memories, memory, _ = _build(conv, session)

    _play(memories, 2)
    for i in range(6): hear(memories, 'h{}'.format(i), T0 + 200 + i)
    _assert_covered(memory)
    _play(memories, 1, start = 4)

    assert memory.summaries() == [] and len(memory.window()) == len(session.messages)

def test_heard_messages_longer_than_the_window_are_folded_message_by_message():
    conv, session = open_session()
    memories, memory, _ = _build(conv, session, max_window_length = 20)

    _play(memories, 1)
    heard = [hear(memories, 'x' * 60 + str(i), T0 + 100 + i) for i in range(6)]
    _assert_covered(memory)

    assert memory.summaries() and memory.window() == heard[-1 :]


# --- the parent of an inner conversation (`parent_summaries`) -----------------------------------------

def _dm_with_inner(tmp_path, ** kwargs):
    """ The DM of Claude (an open session, folded), then an inner conversation opened from it : the `SummaryMemory` of
        its session """
    from models.nlu.conversations import DM, ConversationManager, InnerPolicy

    directory = str(tmp_path)
    manager = ConversationManager()
    dm = manager.get_conv(conv_id = 'claude', directory = directory, kind = DM)
    dm.add_participant('Claude')
    session, _ = manager.resolve_session(dm, T0)
    memories, parent, _ = _build(dm, session, directory = get_memory_dir(dm, session))
    _persist(dm, session)
    _play(memories, 8)
    memories.save()
    _persist(dm, session)

    inner = manager.create_inner(dm, 'skill-x', policy = InnerPolicy().resolve(caller = 'Claude'), status = 'open')
    opened, _ = manager.open_inner_session(dm, inner, T0 + 3600, anchor = 'call_1', copies = 2)
    built, memory, _ = _build(inner, opened, directory = get_memory_dir(inner, opened), ** kwargs)
    built.emit('session_open', opened)
    return parent, memory

def test_an_inner_conversation_shows_the_summaries_of_its_parent(tmp_path):
    parent, memory = _dm_with_inner(tmp_path, parent_summaries = 1)
    assert parent.ids()
    shown = memory.shown()
    assert [r['id'] for r in shown] == parent.ids()[-1 :] and shown[0]['parent'] is True
    # display only
    assert memory.summaries() == [] and memory.surface()['summary_parent'] == parent.ids()[-1 :]
    assert memory.get_config()['parent_summaries'] == 1

def test_no_summary_of_the_parent_by_default(tmp_path):
    _, memory = _dm_with_inner(tmp_path)
    assert memory.shown() == []
