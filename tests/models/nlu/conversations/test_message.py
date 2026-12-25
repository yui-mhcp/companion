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

""" Tests for :class:`models.nlu.conversations.message.Message`.

Covers the dict-like protocol (``__getitem__`` / ``__setitem__`` / ``__contains__`` / ``get``),
the ``text`` view over string vs multimodal content and the
``to_json`` <-> ``from_dict`` round-trip whose contract is that arbitrary ``metadata`` keys are
flattened to the top level on serialize and re-routed back into ``metadata`` on load, while the
structural ids (``user_id`` / ``conv_id`` / ``session_id`` / ``copied_from``) stay fields.
"""

import time

import pytest

from models.nlu.conversations import Message

from ._base import text_item, image_item


# --- construction / defaults -------------------------------------------------------

def test_defaults(asserts):
    msg = Message(role = 'user', content = 'hi')

    asserts.assert_equal('user', msg.role)
    asserts.assert_equal('hi', msg.content)
    asserts.assert_equal([], msg.attachments)
    asserts.assert_equal({}, msg.metadata)
    assert msg.user is None
    assert msg.user_id is None
    assert msg.conv_id is None
    assert msg.session_id is None
    assert msg.copied_from is None
    # `id` / `time` are auto-populated
    assert msg.id is not None
    assert isinstance(msg.time, float)

def test_distinct_default_ids():
    # `id` uses a `default_factory` : two messages must not share the same id / metadata dict
    a, b = Message('user', 'x'), Message('user', 'y')
    assert a.id != b.id
    a.metadata['k'] = 1
    assert 'k' not in b.metadata


# --- time : injectable-clock contract ----------------------------------------------
# `time` is the substrate seam the injectable clock relies on : `BaseLLM.infer` stamps every
# message with the turn's `now`, so `time` must be a first-class *field* (deterministically
# settable, never silently swallowed into `metadata`) and only default to the wall-clock.

def test_time_defaults_to_wallclock():
    before = time.time()
    msg    = Message('user', 'hi')
    after  = time.time()
    assert before <= msg.time <= after

def test_time_explicit_is_a_field_not_metadata(asserts):
    msg = Message('user', 'hi', time = 1234.5)

    asserts.assert_equal(1234.5, msg.time)
    assert 'time' not in msg.metadata

def test_time_survives_json_round_trip(asserts):
    # a field -> flattened at the top level by `to_json`, restored as `.time` by `from_dict`
    msg  = Message('user', 'hi', time = 1234.5)
    data = msg.to_json()

    asserts.assert_equal(1234.5, data['time'])
    asserts.assert_equal(1234.5, Message.from_dict(data).time)


# --- text view ---------------------------------------------------------------------

def test_text_from_string():
    assert Message('user', 'hello world').text == 'hello world'

def test_text_from_multimodal_content():
    msg = Message('user', [text_item('caption a'), image_item(), text_item('caption b')])
    # `text` joins every content item that carries a non-empty `text` entry (image has none)
    assert msg.text == 'caption a\ncaption b'

def test_text_from_multimodal_without_text():
    msg = Message('user', [image_item()])
    assert msg.text == ''


# --- dict-like protocol ------------------------------------------------------------

def test_getitem_text_field_and_metadata(asserts):
    msg = Message('user', 'hi', metadata = {'score' : 0.5})

    asserts.assert_equal('hi', msg['text'])     # `text` special-case
    asserts.assert_equal('user', msg['role'])   # dataclass field
    asserts.assert_equal(0.5, msg['score'])     # metadata key

def test_getitem_missing_raises():
    with pytest.raises(KeyError):
        Message('user', 'hi')['nope']

def test_setitem_text_updates_content():
    msg = Message('user', 'hi')
    msg['text'] = 'bye'
    assert msg.content == 'bye'

def test_setitem_field_vs_metadata(asserts):
    msg = Message('user', 'hi')

    msg['role'] = 'assistant'       # dataclass field -> setattr
    msg['custom'] = 42              # unknown key -> metadata

    asserts.assert_equal('assistant', msg.role)
    asserts.assert_equal(42, msg.metadata['custom'])

def test_contains():
    msg = Message('user', 'hi', metadata = {'score' : 1})
    assert 'text' in msg
    assert 'role' in msg
    assert 'score' in msg
    assert 'missing' not in msg

def test_get_default(asserts):
    msg = Message('user', 'hi')
    asserts.assert_equal('fallback', msg.get('missing', 'fallback'))
    asserts.assert_equal('hi', msg.get('text', 'fallback'))
    # no default + missing key -> KeyError (mirrors dict.get with no default arg)
    with pytest.raises(KeyError):
        msg.get('missing')


# --- to_json / from_dict round-trip ------------------------------------------------

def test_to_json_flattens_metadata(asserts):
    msg = Message('user', 'hi', metadata = {'score' : 0.5, 'lang' : 'en'})
    data = msg.to_json()

    # metadata is flattened to the top level (no nested `metadata` key remains)
    assert 'metadata' not in data
    asserts.assert_equal(0.5, data['score'])
    asserts.assert_equal('en', data['lang'])
    asserts.assert_equal('hi', data['content'])

def test_from_dict_routes_unknown_keys_to_metadata(asserts):
    msg = Message.from_dict({'role' : 'user', 'content' : 'hi', 'score' : 0.5})

    asserts.assert_equal('user', msg.role)
    asserts.assert_equal({'score' : 0.5}, msg.metadata)

def test_round_trip_is_lossless(asserts):
    msg = Message(
        'assistant', 'answer', user = None, conv_id = 'c1',
        metadata = {'score' : 0.9, 'nested' : {'a' : 1}}
    )
    clone = Message.from_dict(msg.to_json())

    asserts.assert_equal(msg.role, clone.role)
    asserts.assert_equal(msg.content, clone.content)
    asserts.assert_equal(msg.conv_id, clone.conv_id)
    asserts.assert_equal(msg.metadata, clone.metadata)

def test_round_trip_keeps_structural_ids(asserts):
    # the ids linking a message to its place (conversation / session / original of a copy) and
    # its emitter are fields : they survive the (flattened) round-trip, never land in `metadata`
    msg = Message(
        'user', 'hi', user = 'Anna', user_id = 42,
        conv_id = 'c1', session_id = 's1', copied_from = 'orig'
    )
    data  = msg.to_json()
    clone = Message.from_dict(data)

    for key, value in (('user_id', 42), ('conv_id', 'c1'), ('session_id', 's1'), ('copied_from', 'orig')):
        asserts.assert_equal(value, data[key])
        asserts.assert_equal(value, getattr(clone, key))
    asserts.assert_equal({}, clone.metadata)

def test_structural_ids_are_items(asserts):
    msg = Message('user', 'hi', session_id = 's1')
    asserts.assert_equal('s1', msg['session_id'])
    assert msg['copied_from'] is None

def test_from_dict_merges_explicit_metadata(asserts):
    # both a nested `metadata` block and flattened extras are merged into `metadata`
    msg = Message.from_dict({
        'role' : 'user', 'content' : 'hi', 'metadata' : {'a' : 1}, 'b' : 2
    })
    asserts.assert_equal({'a' : 1, 'b' : 2}, msg.metadata)

def test_heard_is_a_metadata_written_only_when_true():
    from models.nlu.conversations import HEARD

    plain = Message(role = 'user', content = 'hi')
    assert not plain.heard and HEARD not in plain.to_json()

    heard = Message(role = 'user', content = 'hi', metadata = {HEARD : True})
    data  = heard.to_json()
    assert heard.heard and data[HEARD] is True
    assert Message.from_dict(data).heard


# --- visible tool results ----------------------------------------------------------

def test_a_visible_tool_result_is_part_of_the_text_only():
    from models.nlu.conversations import VISIBLE, content_text

    content = [
        {'type' : 'tool_result', 'text' : 'outcome', VISIBLE : True},
        {'type' : 'tool_result', 'text' : 'hidden'},
        {'type' : 'text', 'text' : 'answer'}
    ]
    assert Message(role = 'assistant', content = content).text == 'outcome\nanswer'
    assert content_text(content, visible = False) == 'answer'
