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

""" Tests for the ``models.nlu.context.selectors`` package (registry + naive / last-messages selectors).

The ``rag`` selectors are covered through their **selection stage** only (``select_rag`` without
embedder : already retrieved candidates, e.g. the units of the ``episodic`` memory), the indexing /
search being replaced by stubs (the real one pulls the encoder deps). The document-parsing branch of the naive selectors (``parse_documents`` -> ``utils.text``) is likewise
skipped : it pulls a heavy import and belongs to the ``utils.text`` suite.

Token budgets use the whitespace :class:`FakeTokenizer`, so a text's length in tokens is simply
its number of words. The selectors receive either a ``list`` (``session`` scope) or a lazy
``History`` (``conversation`` scope) : both are covered.
"""

from functools import partial

import pytest

from models.nlu.conversations import Conversation, CONVERSATION
from models.nlu.context import get_selector, select_items
from models.nlu.context.selectors import select_all, select_first, select_last
from models.nlu.context.selectors.last_messages_selector import select_last_messages
from models.nlu.context.selectors import rag_selectors
from models.nlu.context.selectors.rag_selectors import select_rag
from models.nlu.context.selectors.utils import estimate_token_budget

from ._base import make_message, make_conv, persist, texts


# --- estimate_token_budget ---------------------------------------------------------

def test_estimate_token_budget_from_text(fake_tokenizer):
    item = {'text' : 'a b c'}
    assert estimate_token_budget(item, fake_tokenizer) == 3
    # the computed length is cached back onto a plain `dict` item
    assert item['length'] == 3

def test_estimate_token_budget_uses_cache(fake_tokenizer):
    # a pre-existing `length` short-circuits the (tokenizer-based) computation
    assert estimate_token_budget({'text' : 'a b c', 'length' : 99}, fake_tokenizer) == 99

def test_estimate_token_budget_from_content(fake_tokenizer):
    item = {'content' : [
        {'type' : 'text', 'text' : 'a b'}, {'type' : 'image'}, {'type' : 'text', 'text' : 'c'}
    ]}
    assert estimate_token_budget(item, fake_tokenizer) == 3

def test_estimate_token_budget_no_text_is_zero(fake_tokenizer):
    assert estimate_token_budget({'role' : 'user'}, fake_tokenizer) == 0

def test_estimate_token_budget_never_caches_on_messages(fake_tokenizer):
    # a `Message` routes unknown keys to its (persisted) metadata : a tokenizer-specific length
    # must never land in the durable log
    message = make_message('user', 'a b c')
    assert estimate_token_budget(message, fake_tokenizer) == 3
    assert 'length' not in message.metadata


# --- registry : get_selector -------------------------------------------------------

def test_get_selector_by_name():
    assert get_selector('last') is select_last
    assert get_selector('last_messages') is select_last_messages

def test_get_selector_normalizes_name():
    # `select_` prefix / `selector` suffix are stripped, the name is case-insensitive
    assert get_selector('select_last') is select_last
    assert get_selector('Last') is select_last

def test_get_selector_with_kwargs_returns_partial():
    selector = get_selector('all', max_items = 3)
    assert isinstance(selector, partial)
    assert selector.keywords['max_items'] == 3

def test_get_selector_from_dict():
    selector = get_selector({'name' : 'all', 'max_items' : 2})
    assert selector.keywords['max_items'] == 2

def test_get_selector_callable_passthrough():
    def custom(query, items, ** kwargs): return items, 0
    assert get_selector(custom) is custom

def test_get_selector_unknown_raises():
    with pytest.raises(ValueError):
        get_selector('does_not_exist')


# --- select_items dispatch ---------------------------------------------------------

def test_select_items_empty_short_circuits(fake_tokenizer):
    assert select_items('q', [], tokenizer = fake_tokenizer) == ([], 0)

def test_select_items_empty_history_short_circuits(fake_tokenizer):
    history = Conversation().history(CONVERSATION)
    assert select_items('q', history, tokenizer = fake_tokenizer) == ([], 0)

def test_select_items_dispatches_by_name(fake_tokenizer):
    items = [{'text' : 'a'}, {'text' : 'b'}, {'text' : 'c'}]
    selected, _ = select_items('q', items, selector = 'last', tokenizer = fake_tokenizer)
    assert selected == items

def test_select_items_accepts_callable():
    marker = object()
    def custom(query, items, ** kwargs):
        return [marker], 7
    assert select_items('q', [{'text' : 'a'}], selector = custom) == ([marker], 7)


# --- naive selectors : select_all / first / last -----------------------------------

def test_select_all_without_budget(fake_tokenizer):
    items = [{'text' : 'a'}, {'text' : 'b'}, {'text' : 'c'}]
    selected, length = select_all('q', items, tokenizer = fake_tokenizer, max_items = 2)
    assert selected == [{'text' : 'a'}, {'text' : 'b'}]
    assert length is None

def test_select_all_with_budget_stops_when_exceeded(fake_tokenizer):
    items = [{'text' : 'a b'}, {'text' : 'c d'}, {'text' : 'e'}]
    selected, length = select_all('q', items, tokenizer = fake_tokenizer, max_length = 3)
    # first item (2) < budget, second item pushes total to 4 >= 3 -> stop
    assert len(selected) == 2
    assert length == 4

def test_select_first_caps_at_ten(fake_tokenizer):
    items = [{'text' : str(i)} for i in range(15)]
    selected, _ = select_first('q', items, tokenizer = fake_tokenizer)
    assert len(selected) == 10

def test_select_last_keeps_tail_in_order(fake_tokenizer):
    items = [{'text' : c} for c in 'abcd']
    selected, _ = select_last('q', items, tokenizer = fake_tokenizer, max_items = 2)
    # the last two items, restored to chronological order
    assert selected == [{'text' : 'c'}, {'text' : 'd'}]

def test_select_last_on_history(fake_tokenizer):
    conv = make_conv(n_sessions = 2, turns = 1)
    selected, _ = select_last('q', conv.history(CONVERSATION), tokenizer = fake_tokenizer, max_items = 3)
    assert texts(selected) == ['s0 assistant message 0', 's1 user message 0', 's1 assistant message 0']


# --- select_last_messages ----------------------------------------------------------

def _messages():
    return [
        make_message('user', 'a b'),           # 2 tokens
        make_message('assistant', 'c'),        # 1 token
        make_message('user', 'd e f'),         # 3 tokens
    ]

def test_last_messages_returns_chronological(fake_tokenizer):
    selected, length = select_last_messages('q', _messages(), tokenizer = fake_tokenizer, max_messages = 5)
    assert texts(selected) == ['a b', 'c', 'd e f']
    assert length == 6

def test_last_messages_respects_max_messages(fake_tokenizer):
    selected, _ = select_last_messages('q', _messages(), tokenizer = fake_tokenizer, max_messages = 1)
    # stops after the most recent user message
    assert texts(selected) == ['d e f']

def test_last_messages_keeps_trailing_assistant_messages(fake_tokenizer):
    messages = _messages() + [make_message('assistant', 'g')]
    selected, _ = select_last_messages('q', messages, tokenizer = fake_tokenizer, max_messages = 1)
    assert texts(selected) == ['d e f', 'g']

def test_last_messages_skips_system(fake_tokenizer):
    messages = [make_message('system', 'sys prompt')] + _messages()
    selected, _ = select_last_messages('q', messages, tokenizer = fake_tokenizer, max_messages = 5)
    assert all(m.role != 'system' for m in selected)

def test_last_messages_skip_counts_user_messages(fake_tokenizer):
    # skip = 1 -> the most recent user message ('d e f') is skipped
    selected, _ = select_last_messages('q', _messages(), tokenizer = fake_tokenizer, skip = 1)
    assert texts(selected) == ['a b', 'c']

def _turns(n):
    """ `n` alternating user / assistant messages : `u0`, `a0`, `u1`, `a1`, ... """
    messages = []
    for i in range(n):
        messages += [make_message('user', 'u{}'.format(i)), make_message('assistant', 'a{}'.format(i))]
    return messages

def test_last_messages_skipped_turns_do_not_count_in_max_messages(fake_tokenizer):
    # regression : the skipped user messages used to count in `max_messages`
    selected, _ = select_last_messages('q', _turns(4), tokenizer = fake_tokenizer, skip = 1, max_messages = 2)
    assert texts(selected) == ['u1', 'a1', 'u2', 'a2']

def test_last_messages_skip_beyond_max_messages_keeps_the_cap(fake_tokenizer):
    # regression : with `skip >= max_messages`, the cap never triggered (the counter overshot it)
    selected, _ = select_last_messages('q', _turns(5), tokenizer = fake_tokenizer, skip = 2, max_messages = 1)
    assert texts(selected) == ['u2', 'a2']

def test_last_messages_skip_and_min_messages(fake_tokenizer):
    # `min_messages` counts the selected user messages only : a second one is forced in
    messages = [make_message('user', '1 2 3 4 5'), make_message('user', '6 7'), make_message('user', 'skipped')]
    selected, _ = select_last_messages(
        'q', messages, tokenizer = fake_tokenizer, skip = 1, max_length = 3, min_messages = 2
    )
    assert texts(selected) == ['1 2 3 4 5', '6 7']

def test_last_messages_skip_everything(fake_tokenizer):
    assert select_last_messages('q', _turns(2), tokenizer = fake_tokenizer, skip = 5) == ([], 0)

def test_last_messages_budget_stops_before_exceeding(fake_tokenizer):
    messages = [make_message('user', '1 2 3 4 5'), make_message('user', '6 7')]   # 5, then 2 tokens
    selected, length = select_last_messages(
        'q', messages, tokenizer = fake_tokenizer, max_length = 3, min_messages = 1
    )
    # only the last message fits (2 <= 3) ; adding the 5-token one would exceed the budget
    assert texts(selected) == ['6 7']
    assert length == 2

def test_last_messages_min_messages_may_exceed_budget(fake_tokenizer):
    messages = [make_message('user', '1 2 3 4 5'), make_message('user', '6 7')]
    selected, length = select_last_messages(
        'q', messages, tokenizer = fake_tokenizer, max_length = 3, min_messages = 2
    )
    # min_messages = 2 forces a second user message in, exceeding the 3-token budget
    assert texts(selected) == ['1 2 3 4 5', '6 7']
    assert length == 7

def test_last_messages_across_sessions(fake_tokenizer):
    conv = make_conv(n_sessions = 3, turns = 1)
    selected, _ = select_last_messages(
        'q', conv.history(CONVERSATION), tokenizer = fake_tokenizer, max_messages = 2
    )
    assert texts(selected) == [
        's1 user message 0', 's1 assistant message 0', 's2 user message 0', 's2 assistant message 0'
    ]

def test_last_messages_loads_previous_sessions_lazily(fake_tokenizer, tmp_path, session_loads):
    persist(make_conv(n_sessions = 3, turns = 1, directory = str(tmp_path)))
    conv = Conversation.load(str(tmp_path), 'c1')
    ids  = conv.session_ids

    history = conv.history(CONVERSATION)
    selected, _ = select_last_messages('q', history, tokenizer = fake_tokenizer, max_messages = 1)
    # the budget is exhausted within the current session : the previous ones are never loaded
    assert texts(selected) == ['s2 user message 0', 's2 assistant message 0']
    assert session_loads == [ids[2]]

    select_last_messages('q', conv.history(CONVERSATION), tokenizer = fake_tokenizer, max_messages = 2)
    assert session_loads == [ids[2], ids[1]]


# --- rag : selection stage (`select_rag` without embedder) ---------------------------

def _scored(id, score, *, t = 0, text = 'x', kind = 'turn', messages = None):
    """ A retrieved candidate (the shape of an `episodic` unit) """
    return {
        'id' : id, 'kind' : kind, 'score' : score, 't_start' : t, 'text' : text,
        'messages' : messages if messages is not None else [id, id + '-a']
    }

def _ids_of(items):
    return [item['id'] for item in items]

def test_rag_without_embedder_ranks_the_given_candidates(fake_tokenizer):
    items = [_scored('a', 0.5), _scored('b', 0.9), _scored('c', 0.7)]
    # the default order : decreasing score, reversed (the most relevant last)
    assert _ids_of(select_rag('q', items, tokenizer = fake_tokenizer)[0]) == ['a', 'c', 'b']
    assert _ids_of(select_rag('q', items, tokenizer = fake_tokenizer, reverse = False)[0]) == ['b', 'c', 'a']

def test_rag_thresholds_and_max_items(fake_tokenizer):
    items = [_scored('a', 0.9, t = 3), _scored('b', 0.8, t = 1), _scored('c', 0.7, t = 2), _scored('d', 0.3, t = 0)]
    select = partial(select_rag, 'q', items, tokenizer = fake_tokenizer, order = 'time')

    assert _ids_of(select(alpha = 0.75)[0]) == ['b', 'c', 'a']
    assert _ids_of(select(alpha = 0.75, max_items = 2)[0]) == ['b', 'a']
    assert _ids_of(select(threshold = 0.75)[0]) == ['b', 'a']
    # an absolute threshold allows the abstention, a relative one always keeps the best item
    assert select(threshold = 0.95) == ([], 0)
    assert _ids_of(select(alpha = 0.99)[0]) == ['a']

def test_rag_alpha_without_positive_score_keeps_the_best(fake_tokenizer):
    items = [_scored('a', -0.2), _scored('b', -0.1)]
    assert _ids_of(select_rag('q', items, tokenizer = fake_tokenizer, alpha = 0.5)[0]) == ['b']

def test_rag_budget_keeps_the_most_relevant(fake_tokenizer):
    # `select_all` (the item that reaches the budget is kept), in score order whatever the
    # rendering order
    items = [_scored('a', 0.5, text = 'one two'), _scored('b', 0.9, text = 'three four'), _scored('c', 0.7, text = 'five')]
    selected, length = select_rag('q', items, tokenizer = fake_tokenizer, max_length = 3)
    assert _ids_of(selected) == ['c', 'b'] and length == 3

def test_rag_quotas_select_a_kind_in_its_own_pool(fake_tokenizer):
    items = [
        _scored('t1', 0.9, t = 1), _scored('t2', 0.8, t = 2), _scored('t3', 0.4, t = 3),
        _scored('s1', 0.6, t = 0, kind = 'summary'), _scored('s2', 0.55, t = 4, kind = 'summary'),
        _scored('s3', 0.2, t = 5, kind = 'summary')
    ]
    select = partial(select_rag, 'q', items, tokenizer = fake_tokenizer, order = 'time', alpha = 0.85)

    # without quota, the summaries are below `alpha` times the best turn
    assert _ids_of(select()[0]) == ['t1', 't2']
    # the quota : `alpha` relative to the best summary, at most `n` of them, `max_items` for the others
    assert _ids_of(select(quotas = {'summary' : 1})[0]) == ['s1', 't1', 't2']
    assert _ids_of(select(quotas = {'summary' : 2}, max_items = 1)[0]) == ['s1', 't1', 's2']
    # the absolute threshold applies to every pool
    assert _ids_of(select(quotas = {'summary' : 2}, threshold = 0.7)[0]) == ['t1', 't2']
    # a kind without item : the others only
    assert _ids_of(select_rag('q', items[:3], tokenizer = fake_tokenizer, quotas = {'summary' : 1}, order = 'time')[0]) == ['t1', 't2', 't3']

def test_rag_quotas_come_first_in_the_budget(fake_tokenizer):
    items = [_scored('t1', 0.9, text = 'one two'), _scored('s1', 0.3, text = 'three four', kind = 'summary')]
    selected, length = select_rag('q', items, tokenizer = fake_tokenizer, max_length = 2, quotas = {'summary' : 1})
    assert _ids_of(selected) == ['s1'] and length == 2
    # the `score` order of the rendering (the most relevant last), whatever the pools
    selected, _ = select_rag('q', items, tokenizer = fake_tokenizer, quotas = {'summary' : 1})
    assert _ids_of(selected) == ['s1', 't1']

def test_rag_unknown_order(fake_tokenizer):
    with pytest.raises(ValueError):
        select_rag('q', [_scored('a', 0.5)], tokenizer = fake_tokenizer, order = 'random')

def test_rag_dedup_is_opt_in(fake_tokenizer):
    items    = [_scored('m1', 0.9)]
    selected = {'messages' : [make_message('user', 'x')]}
    selected['messages'][0].id = 'm1'
    assert _ids_of(select_rag('q', items, tokenizer = fake_tokenizer, selected = selected)[0]) == ['m1']
    assert select_rag('q', items, tokenizer = fake_tokenizer, selected = selected, dedup = True) == ([], 0)

def test_rag_dedup_drops_the_shown_items(fake_tokenizer):
    shown, pinned = make_message('user', 'x'), make_message('user', 'y')
    shown.id, pinned.id = 'm1', 'm3'
    copy     = {'id' : 'copy', 'copied_from' : 'm2', 'role' : 'user', 'content' : 'z'}
    items    = [_scored(i, 0.9) for i in ('m1', 'm2', 'm3', 'm4')]
    selected = {'messages' : [shown, copy], 'working_memory' : [pinned]}

    # in the raw history, a copy of it, pinned
    selected_items, _ = select_rag('q', items, tokenizer = fake_tokenizer, selected = selected, dedup = True)
    assert _ids_of(selected_items) == ['m4']

def test_rag_dedup_keeps_a_turn_covered_by_a_shown_summary(fake_tokenizer):
    shown = {'id' : 'summary:m1', 'messages' : ['m1', 'm1-a'], 'copied_from' : None}
    items = [_scored('m1', 0.9), _scored('summary:m1', 0.9, kind = 'summary', messages = ['m1', 'm1-a'])]
    selected, _ = select_rag('q', items, tokenizer = fake_tokenizer, selected = {'summaries' : [shown]}, dedup = True)
    # the summary is displayed, its turn keeps the details it may have lost
    assert _ids_of(selected) == ['m1']

def test_rag_dedup_drops_the_summaries_shown_or_raw(fake_tokenizer):
    copy = {'id' : 'summary:c', 'messages' : [], 'copied_from' : 'summary:s1'}
    raw  = [{'id' : 'copy-a', 'copied_from' : 'a'}, {'id' : 'copy-b', 'copied_from' : 'b'}]
    items = [
        _scored('summary:s1', 0.9, kind = 'summary', messages = ['x']),
        _scored('summary:s2', 0.9, kind = 'summary', messages = ['a', 'b']),
        _scored('summary:s3', 0.9, kind = 'summary', messages = ['a', 'z'])
    ]
    selected, _ = select_rag(
        'q', items, tokenizer = fake_tokenizer, selected = {'summaries' : [copy], 'messages' : raw}, dedup = True
    )
    assert _ids_of(selected) == ['summary:s3']

def test_rag_dedup_never_drops_items_without_id(fake_tokenizer):
    chunk = {'text' : 'a chunk', 'score' : 0.9, 'source' : 'doc.pdf'}
    selected, _ = select_rag('q', [chunk], tokenizer = fake_tokenizer, selected = {'paragraphs' : [{'text' : 'p'}]}, dedup = True)
    assert selected == [chunk]

def test_rag_with_embedder_keeps_its_behavior(fake_tokenizer, monkeypatch):
    """ The indexing / search path (stubbed) : the selection kwargs never reach the indexing,
        the threshold and the order are those of the selection stage """
    import models.encoder.rag as rag

    calls = {}
    def index_data(encoder, database, ** kwargs):
        calls['index'] = kwargs
        return 'db'
    def search(encoder, database, query, k = 10):
        calls['k'] = k
        return [_scored('b', 0.9, text = 'b'), _scored('c', 0.6, text = 'c'), _scored('a', 0.2, text = 'a')]
    monkeypatch.setattr(rag, 'index_data', index_data)
    monkeypatch.setattr(rag, 'search', search)

    encoder = type('Encoder', (), {'pred_dir' : 'pred'})()
    selected, _ = select_rag(
        'q', [{'text' : 'a'}], embedding_model = encoder, tokenizer = fake_tokenizer, k = 3,
        threshold = 0.5, max_length = 10, selected = {}, format = '{text}'
    )
    assert _ids_of(selected) == ['c', 'b'] and calls['k'] == 3
    assert set(calls['index']) == {'texts', 'documents', 'format'}

def test_estimate_token_budget_with_a_measure(fake_tokenizer):
    # the measure wins, and is never cached in the item
    item = {'text' : 'a b c'}
    assert estimate_token_budget(item, fake_tokenizer, measure = lambda item: 42) == 42
    assert 'length' not in item
