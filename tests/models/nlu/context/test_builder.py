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

""" Tests for ``models.nlu.context.builder`` : ``get_context`` and ``filter_multimodal_content``.

``get_context(conv, session, query)`` runs one selector per prompt key, each consuming a part of
the token budget. Its internals (query prefixing with the attachments, per-key budget, item source,
history ``scope``) are observed through :class:`RecordingSelector` spies, registered so that the
named-selector ``{'name' : ...}`` form — the only one carrying ``max_length`` / ``conv_attr`` /
``scope`` / ``items`` — can run.

``filter_multimodal_content`` semantics (see its docstring) : it runs on the *selected history*,
the current query being added afterwards, so the user-turn counter ``n`` is incremented **before**
a user message is inspected and an item is dropped when ``n >= keep_last_n_<type>`` :
``keep_last_n_<type> = 1`` keeps the multimodal parts of the current turn only (none of the
history's user messages), ``= 2`` keeps the last user turn of the history, and so on.
"""

import collections

from models.nlu.conversations import Conversation, History
from models.nlu.context import get_context, filter_multimodal_content
from models.nlu.context.builder import MIN_LENGTH_THRESHOLD

from ._base import (
    T0, HOUR, make_message, texts, types, RecordingSelector,
    text_item, image_item, audio_item, screenshot_item
)


# --- defaults ----------------------------------------------------------------------

def test_default_keys(conv, session, fake_tokenizer):
    ctx = get_context(conv, session, 'query', tokenizer = fake_tokenizer)

    assert set(ctx) == {'messages', 'paragraphs'}
    assert ctx['paragraphs'] == []
    # the current session only (the previous one is out of the default context)
    assert texts(ctx['messages']) == texts(session)

def test_new_session_starts_with_an_empty_context(conv, fake_tokenizer):
    session, _ = conv.resolve_session(T0 + 10 * HOUR, new_session = True)
    ctx = get_context(conv, session, 'query', tokenizer = fake_tokenizer)
    assert ctx['messages'] == []

def test_selector_override_kwarg(conv, session, fake_tokenizer):
    # the `<key>_selector` kwarg overrides the default selector for that key
    ctx = get_context(
        conv, session, 'query', tokenizer = fake_tokenizer,
        messages_selector = {'name' : 'last_messages', 'max_messages' : 1}
    )
    assert texts(ctx['messages']) == ['s1 user message 1', 's1 assistant message 1']

def test_selector_override_kwarg_adds_a_key(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    ctx = get_context(
        conv, session, 'query', tokenizer = fake_tokenizer, extra_selector = {'name' : 'rec', 'items' : [1]}
    )
    assert ctx['extra'] == [1] and len(rec.calls) == 1

def test_callers_selectors_are_not_mutated(conv, session, fake_tokenizer, register_selector):
    register_selector('rec', RecordingSelector())
    config    = {'name' : 'rec', 'max_length' : 0.5, 'scope' : 'conversation'}
    selectors = collections.OrderedDict([('messages', config)])

    get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, max_length = 100,
        selectors = selectors, other_selector = {'name' : 'rec', 'items' : [1]}
    )
    assert list(selectors) == ['messages']
    assert config == {'name' : 'rec', 'max_length' : 0.5, 'scope' : 'conversation'}

def test_falsy_selector_is_skipped(conv, session, fake_tokenizer):
    ctx = get_context(
        conv, session, 'query', tokenizer = fake_tokenizer,
        selectors = collections.OrderedDict([
            ('messages', {'name' : 'last_messages'}), ('paragraphs', None)
        ])
    )
    assert 'messages' in ctx
    assert 'paragraphs' not in ctx   # a `None` / empty selector is skipped entirely

def test_selector_without_item_source_is_skipped(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    ctx = get_context(
        conv, session, 'q', tokenizer = fake_tokenizer,
        selectors = {'x' : {'name' : 'rec', 'conv_attr' : None}}
    )
    assert 'x' not in ctx and rec.calls == []


# --- messages : history scope ------------------------------------------------------

def test_messages_scope_session(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    get_context(conv, session, 'q', tokenizer = fake_tokenizer, selectors = {'messages' : {'name' : 'rec'}})

    assert isinstance(rec.last['items'], list)
    assert texts(rec.last['items']) == texts(session)

def test_messages_scope_conversation(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    ctx = get_context(
        conv, session, 'q', tokenizer = fake_tokenizer,
        selectors = {'messages' : {'name' : 'rec', 'scope' : 'conversation'}}
    )

    assert isinstance(rec.last['items'], History)
    assert len(ctx['messages']) == 8
    assert ctx['messages'][0].text == 's0 user message 0'

def test_messages_scope_conversation_with_last_messages(conv, session, fake_tokenizer):
    ctx = get_context(
        conv, session, 'query', tokenizer = fake_tokenizer,
        messages_selector = {'name' : 'last_messages', 'max_messages' : 3, 'scope' : 'conversation'}
    )
    assert texts(ctx['messages']) == [
        's0 user message 1', 's0 assistant message 1',
        's1 user message 0', 's1 assistant message 0', 's1 user message 1', 's1 assistant message 1'
    ]

def test_messages_history_is_never_the_session_list(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    get_context(conv, session, 'q', tokenizer = fake_tokenizer, selectors = {'messages' : {'name' : 'rec'}})

    # a fresh list : a selector mutating its items cannot corrupt the session
    rec.last['items'].append('junk')
    assert len(session) == 4

def test_conv_and_session_are_forwarded(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    get_context(conv, session, 'q', tokenizer = fake_tokenizer, selectors = {'messages' : {'name' : 'rec'}})
    assert rec.last['conv'] is conv and rec.last['session'] is session
    assert rec.last['tokenizer'] is fake_tokenizer


# --- attachments prefixing ---------------------------------------------------------

def test_single_attachment_prefix(conv, session, fake_tokenizer):
    rec = RecordingSelector()
    get_context(
        conv, session, 'hello', tokenizer = fake_tokenizer,
        selectors = {'messages' : rec}, attachments = ['/path/to/file.png']
    )
    assert rec.last['query'] == 'Attachments: file.png\n\nhello'

def test_str_attachment_prefix(conv, session, fake_tokenizer):
    rec = RecordingSelector()
    get_context(
        conv, session, 'hello', tokenizer = fake_tokenizer,
        selectors = {'messages' : rec}, attachments = '/path/to/file.png'
    )
    assert rec.last['query'] == 'Attachments: file.png\n\nhello'

def test_multi_attachment_prefix(conv, session, fake_tokenizer):
    rec = RecordingSelector()
    get_context(
        conv, session, 'hello', tokenizer = fake_tokenizer,
        selectors = {'messages' : rec}, attachments = ['/a/x.png', '/b/y.png']
    )
    assert rec.last['query'] == 'Attachments:\n- x.png\n- y.png\n\nhello'

def test_attachment_not_reduplicated(conv, session, fake_tokenizer):
    rec = RecordingSelector()
    get_context(
        conv, session, 'Attachments: already\n\nhello', tokenizer = fake_tokenizer,
        selectors = {'messages' : rec}, attachments = ['/a/x.png']
    )
    # the query already advertises attachments -> left untouched
    assert rec.last['query'] == 'Attachments: already\n\nhello'


# --- token budget ------------------------------------------------------------------

def test_float_max_length_is_a_ratio(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, max_length = 100,
        selectors = {'messages' : {'name' : 'rec', 'max_length' : 0.5}}
    )
    assert rec.last['max_length'] == 50

def test_float_max_length_without_global_budget(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, max_length = None,
        selectors = {'messages' : {'name' : 'rec', 'max_length' : 0.5}}
    )
    # a ratio of an unbounded budget is meaningless : the key keeps the (unbounded) budget
    assert rec.last['max_length'] is None

def test_int_max_length_is_capped_by_the_remaining_budget(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, max_length = 100,
        selectors = {'messages' : {'name' : 'rec', 'max_length' : 500}}
    )
    assert rec.last['max_length'] == 100

def test_budget_is_consumed_key_by_key(conv, session, fake_tokenizer, register_selector):
    first  = register_selector('first', RecordingSelector(ret_length = 30))
    second = register_selector('second', RecordingSelector())
    get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, max_length = 100,
        selectors = collections.OrderedDict([
            ('a', {'name' : 'first', 'items' : [1]}), ('b', {'name' : 'second', 'items' : [2]})
        ])
    )
    assert first.last['max_length'] == 100
    assert second.last['max_length'] == 70

def test_min_length_threshold_skips_the_rest(conv, session, fake_tokenizer, register_selector):
    big  = register_selector('big', RecordingSelector(ret_length = 100 - MIN_LENGTH_THRESHOLD + 5))
    rest = register_selector('rest', RecordingSelector())

    ctx = get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, max_length = 100,
        selectors = collections.OrderedDict([
            ('first',  {'name' : 'big',  'conv_attr' : 'messages'}),
            ('second', {'name' : 'rest', 'conv_attr' : 'messages'}),
        ])
    )
    # after `first` the remaining budget is below MIN_LENGTH_THRESHOLD -> `second` is skipped
    assert 'first' in ctx and 'second' not in ctx
    assert rest.calls == []


# --- item sources ------------------------------------------------------------------

def test_conv_attr_override(conv, session, fake_tokenizer, register_selector):
    conv.declare_audience(['a', 'b'])
    rec = register_selector('rec', RecordingSelector())
    get_context(
        conv, session, 'q', tokenizer = fake_tokenizer,
        selectors = {'people' : {'name' : 'rec', 'conv_attr' : 'audience'}}
    )
    assert rec.last['items'] == ['a', 'b']

def test_explicit_items(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    get_context(
        conv, session, 'q', tokenizer = fake_tokenizer,
        selectors = {'x' : {'name' : 'rec', 'items' : [{'text' : 'z'}]}}
    )
    assert rec.last['items'] == [{'text' : 'z'}]

def test_memory_selector_entry_adds_a_key(conv, session, fake_tokenizer):
    # the shape a memory contributes (`MemoryList.get_selectors`) : a `{key}_selector` kwarg
    # with explicit `items`, appended after the default keys, within its own budget
    pinned = [make_message('user', 'a b c'), make_message('user', 'd e')]
    ctx = get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, max_length = 100,
        working_memory_selector = {'name' : 'last', 'items' : pinned, 'max_items' : 2, 'max_length' : 2}
    )

    assert list(ctx) == ['messages', 'paragraphs', 'working_memory']
    # the most recent items first, within the 2-token budget, restored to chronological order
    assert ctx['working_memory'] == [pinned[1]]
    # the items are the memory's messages themselves (never filtered like `messages`)
    assert ctx['working_memory'][0] is pinned[1]

def test_memory_selectors_keep_their_slot_whatever_the_configuration_order(conv, session, fake_tokenizer, register_selector):
    # the memory keys have a slot in the default order : `episodic` comes last even when its
    # selector is given first (the order of a memory configuration does not matter)
    register_selector('rec', RecordingSelector())
    item = lambda: {'name' : 'rec', 'items' : [{'text' : 'x'}]}
    ctx = get_context(
        conv, session, 'q', tokenizer = fake_tokenizer,
        episodic_selector = item(), summaries_selector = item(), working_memory_selector = item()
    )
    assert list(ctx) == ['messages', 'paragraphs', 'working_memory', 'summaries', 'episodic']

def test_selectors_receive_the_previous_selection(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    ctx = get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, episodic_selector = {'name' : 'rec', 'items' : [{'text' : 'x'}]}
    )

    selected = rec.last['selected']
    assert list(selected) == ['messages', 'paragraphs']
    assert selected['messages'] == ctx['messages']
    # a copy : the selection of the next keys never reaches a previous selector's view
    assert 'episodic' not in selected

def test_paragraphs_use_the_documents_of_the_turn(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, documents = ['given.pdf'],
        selectors = {'paragraphs' : {'name' : 'rec'}}
    )
    assert rec.last['items'] == ['given.pdf'] and rec.last['documents'] == ['given.pdf']

def test_explicit_none_items_are_kept(conv, session, fake_tokenizer, register_selector):
    rec = register_selector('rec', RecordingSelector())
    ctx = get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, selectors = {'messages' : {'name' : 'rec', 'items' : None}}
    )
    assert ctx['messages'] == [] and rec.calls == []

def test_paragraphs_use_the_given_paragraphs(conv, session, fake_tokenizer, register_selector):
    """ Already parsed `paragraphs` (e.g. a page of a document) are selected instead of the documents """
    paragraphs = [{'text' : 'first paragraph'}, {'text' : 'second paragraph'}]
    rec = register_selector('rec', RecordingSelector())
    get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, paragraphs = paragraphs, documents = ['given.pdf'],
        selectors = {'paragraphs' : {'name' : 'rec'}}
    )
    assert rec.last['items'] == paragraphs and 'documents' not in rec.last


# --- messages : multimodal filtering -----------------------------------------------

def test_messages_are_filtered_but_the_session_is_untouched(fake_tokenizer):
    conv = Conversation()
    session, _ = conv.resolve_session(T0)
    session.add_message(text = 'q1', image = 'A.png', role = 'user', time = T0)
    session.add_message(text = 'a1', role = 'assistant', time = T0 + 1)
    session.add_message(text = 'q2', image = 'B.png', role = 'user', time = T0 + 2)

    ctx = get_context(conv, session, 'q3', tokenizer = fake_tokenizer, keep_last_n_image = 1)

    # `keep_last_n_image = 1` : only the current turn (added afterwards) keeps its images
    assert types(ctx['messages'][0]) == ['text']
    assert types(ctx['messages'][2]) == ['text']
    assert types(session[0]) == ['text', 'image'] and types(session[2]) == ['text', 'image']

def test_other_keys_are_not_filtered(conv, session, fake_tokenizer, register_selector):
    register_selector('rec', RecordingSelector())
    item = make_message('user', [text_item('x'), image_item()])
    ctx  = get_context(
        conv, session, 'q', tokenizer = fake_tokenizer, keep_last_n_image = 1,
        selectors = {'x' : {'name' : 'rec', 'items' : [item]}}
    )
    assert ctx['x'][0] is item


# --- filter_multimodal_content -----------------------------------------------------

def test_filter_multimodal_noop_when_unbounded():
    messages = [make_message('user', [text_item('hi'), image_item()])]
    # all filters infinite (screenshot cap disabled) -> the very same list is returned
    assert filter_multimodal_content(messages, keep_last_n_screenshot = None) is messages

def test_filter_multimodal_text_only_messages_are_kept():
    messages = [make_message('user', 'q1'), make_message('assistant', 'a1')]
    result   = filter_multimodal_content(messages, keep_last_n_image = 1)
    assert result == messages and result is not messages

def test_filter_multimodal_keep_last_n_one_drops_history_user_images():
    messages = [
        make_message('user', [text_item('q1'), image_item('A.png')]),
        make_message('assistant', [text_item('a1'), image_item('X.png')]),
    ]
    result = filter_multimodal_content(messages, keep_last_n_image = 1, keep_last_n_screenshot = None)

    assert types(result[0]) == ['text']
    # after the last user message (n = 0) : the trailing assistant image is kept
    assert types(result[1]) == ['text', 'image']

def test_filter_multimodal_keeps_last_image_turn():
    messages = [
        make_message('user', [text_item('q1'), image_item('A.png')]),
        make_message('assistant', 'a1'),
        make_message('user', [text_item('q2'), image_item('B.png')]),
    ]
    result = filter_multimodal_content(messages, keep_last_n_image = 2, keep_last_n_screenshot = None)

    # image in the older user turn is dropped, the recent one kept ; text always survives
    assert types(result[0]) == ['text']
    assert types(result[2]) == ['text', 'image']

def test_filter_multimodal_is_per_type():
    messages = [
        make_message('user', [image_item('A.png'), audio_item('a.wav')]),
        make_message('user', [text_item('q2')]),
    ]
    result = filter_multimodal_content(messages, keep_last_n_image = 2, keep_last_n_screenshot = None)
    # the image is 2 user turns back (dropped), the audio is unbounded (kept)
    assert types(result[0]) == ['audio']

def test_filter_multimodal_max_image_caps_total():
    messages = [
        make_message('user', [image_item('A.png')]),
        make_message('user', [image_item('B.png')]),
    ]
    result = filter_multimodal_content(messages, max_image = 1, keep_last_n_screenshot = None)
    # at most one image survives overall : the most recent (B), the older (A) is dropped
    assert result[0]['content'] == []
    assert types(result[1]) == ['image']

def test_filter_multimodal_default_drops_history_screenshots():
    messages = [
        make_message('user', [text_item('q1'), screenshot_item('S.png')]),
        make_message('user', [text_item('q2'), image_item('I.png')]),
    ]
    # default `keep_last_n_screenshot = 1` : screenshots of the history are dropped, not the images
    result = filter_multimodal_content(messages)
    assert types(result[0]) == ['text']
    assert types(result[1]) == ['text', 'image']

def test_filter_multimodal_screenshot_boundary():
    messages = [
        make_message('user', [text_item('q1'), screenshot_item('S1.png')]),
        make_message('assistant', 'a1'),
        make_message('user', [text_item('q2'), screenshot_item('S2.png')]),
    ]
    result = filter_multimodal_content(messages, keep_last_n_screenshot = 2)

    assert types(result[0]) == ['text']                                  # older screenshot dropped
    assert any(c.get('screenshot') for c in result[2]['content'])        # recent screenshot kept

def test_filter_multimodal_accepts_dict_items():
    messages = [{'role' : 'user', 'content' : [text_item('q1'), image_item()]}]
    result   = filter_multimodal_content(messages, keep_last_n_image = 1)
    assert types(result[0]) == ['text']
    assert types(messages[0]) == ['text', 'image']

def test_filter_multimodal_does_not_mutate_original():
    original = [
        make_message('user', [text_item('q1'), image_item('A.png')]),
        make_message('user', [text_item('q2'), image_item('B.png')])
    ]
    filter_multimodal_content(original, keep_last_n_image = 1, keep_last_n_screenshot = None)
    # the source messages keep their content (the filter works on copies)
    assert len(original[0].content) == 2
    assert len(original[1].content) == 2


# --- measure / exclude / return_length ----------------------------------------------

def test_the_measure_applies_to_the_history_only(conv, session, fake_tokenizer):
    measured = []
    def measure(message):
        measured.append(message)
        return 1

    ctx = get_context(conv, session, 'query', tokenizer = fake_tokenizer, measure = measure)
    assert measured and all(m in list(session.messages) for m in measured)
    assert texts(ctx['messages']) == texts(session)

def test_the_measure_bounds_the_history(conv, session, fake_tokenizer):
    # every message weighs 100 tokens : a budget of 250 keeps the last 2 messages
    ctx = get_context(
        conv, session, 'query', tokenizer = fake_tokenizer, max_length = 250, measure = lambda message: 100,
        messages_selector = {'name' : 'last_messages', 'min_messages' : 0}
    )
    assert texts(ctx['messages']) == texts(session)[-2 :]

def test_excluded_messages_leave_the_history(conv, session, fake_tokenizer):
    last = list(session.messages)[-1]
    ctx  = get_context(conv, session, 'query', tokenizer = fake_tokenizer, exclude = {str(last.id)})
    assert texts(ctx['messages']) == texts(session)[: -1]

def test_the_selected_length_is_returned(conv, session, fake_tokenizer):
    ctx, length = get_context(
        conv, session, 'query', tokenizer = fake_tokenizer, max_length = 1000, measure = lambda message: 7,
        return_length = True
    )
    assert length == 7 * len(ctx['messages'])
