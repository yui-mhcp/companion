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

""" Tests for :mod:`models.nlu.turn` — the per-turn state and its persistence policy.

Keras-free : a `Turn` is built by hand (this is precisely why the metadata policy lives here
rather than on `BaseLLM` — it is testable without instantiating a model), around a real
in-memory `Conversation` / `Session` (the storage paths are derived from them).

The policy replaces the previous catch-all routing of `Conversation._append`, which persisted
**every** unknown kwarg in the message log — including the ~5 KB of Jinja templates injected by
`add_template_wrapper` on every single call, and callables such as `post_processing` (which
`utils.to_json` silently turned into `str(value)`).
"""

import os
import queue

import pytest

from models.nlu.turn import Turn, hash_text
from models.nlu.conversations import Message, Session, Conversation

SESSION_ID  = '2026-09-19_12-00-00'


class FakeController:
    def __init__(self, aborted = False):
        self._aborted = aborted
        self.closed = 0
        self.events = []

    def is_aborted(self):   return self._aborted
    def close(self):        self.closed += 1

    def notify(self, event):
        self.events.append(event)
        return True


def _turn(** kwargs):
    conv = kwargs.setdefault('conv', Conversation())
    kwargs.setdefault('session', Session(id = SESSION_ID, conv_id = conv.id))
    kwargs.setdefault('controller', FakeController())
    kwargs.setdefault('now', 1_700_000_000.0)
    return Turn(** kwargs)


# --- abort protocol -----------------------------------------------------------------

def test_aborted_delegates_to_the_controller(asserts):
    asserts.assert_equal(False, _turn().aborted)
    asserts.assert_equal(True, _turn(controller = FakeController(True)).aborted)


def test_aborted_result_closes_the_controller(asserts):
    controller = FakeController(True)
    turn = _turn(controller = controller)

    asserts.assert_equal({'predicted' : None, 'aborted' : True}, turn.aborted_result())
    asserts.assert_equal(1, controller.closed)


def test_notify_delegates_to_the_controller(asserts):
    controller = FakeController()
    asserts.assert_equal(True, _turn(controller = controller).notify({'action' : 'reading', 'done' : 1}))
    asserts.assert_equal([{'action' : 'reading', 'done' : 1}], controller.events)


# --- storage paths ------------------------------------------------------------------

def test_paths_of_an_in_memory_conversation(asserts):
    turn = _turn()

    asserts.assert_equal(None, turn.conv_dir)


def test_paths_of_a_persisted_conversation(asserts, tmp_path):
    """ agent `directory` -> `conversations/{conv.id}` (pure path derivation, nothing is written) """
    turn = _turn(conv = Conversation(id = 'general', directory = str(tmp_path)))

    asserts.assert_equal(os.path.join(str(tmp_path), 'conversations', 'general'), turn.conv_dir)


# --- metadata policy ----------------------------------------------------------------

def test_templates_are_not_persisted(asserts):
    """ The `*_format` / section kwargs are code (versioned templates), not message metadata """
    turn = _turn(kwargs = {
        'paragraphs_format' : '{%- if x -%}...{%- endif -%}',
        'last_message_format'   : '{{ text }}',
        'personnality_format'   : '...',
        'system'    : 'You are an AI assistant.',
        'history_prefix'    : '## Conversation History',
        'prompt_order'  : ('system', 'instructions'),
        'answer_start'  : 'The translation is:\n\n',
        'prefix'    : 'Translate this:',
        'lang'  : 'fr',
    })

    asserts.assert_equal({'lang' : 'fr'}, turn.filter_metadata())


def test_selectors_are_not_persisted(asserts):
    turn = _turn(kwargs = {
        'paragraphs_selector' : {'name' : 'rag', 'embedding_model' : 'hf_bge_m3'},
        'messages_selector'   : {'name' : 'last_messages'},
        'channel_id'    : 'general',
    })

    asserts.assert_equal({'channel_id' : 'general'}, turn.filter_metadata())


def test_non_data_values_are_dropped(asserts):
    """ The type rule is the safety net : if it is not plain data, it is not metadata """
    turn = _turn(kwargs = {
        'post_processing'   : queue.Queue(),
        'stop_condition'    : lambda text: text.endswith('```'),
        'callback'  : print,
        'some_object'   : object(),
        'user'  : 'anna',
        'lang'  : 'fr',
    })

    # `user` is a `Message` field -> `message_kwargs`, not metadata
    asserts.assert_equal({'lang' : 'fr'}, turn.filter_metadata())


def test_unknown_application_keys_are_kept(asserts):
    """ Exclusion, not allowlist : a new application-level key must not be silently lost """
    turn = _turn(kwargs = {'is_vocal' : True, 'session_tag' : 'abc', 'retry' : 2})

    asserts.assert_equal(
        {'is_vocal' : True, 'session_tag' : 'abc', 'retry' : 2}, turn.filter_metadata()
    )


def test_generation_parameters_are_kept(asserts):
    """ Small and genuinely needed to replay a turn, unlike the templates """
    turn = _turn(kwargs = {'num_beams' : 4, 'temperature' : 0.7, 'max_workers' : 8})

    asserts.assert_equal({'num_beams' : 4, 'temperature' : 0.7}, turn.filter_metadata())


def test_runtime_generation_parameters_are_kept(asserts):
    """ `max_new_tokens` is derived by the pipeline (`BaseLLM._get_generation_config`) instead
        of being provided by the caller : it must still be persisted like `temperature` & co,
        while the rest of `runtime_kwargs` is either plumbing or not plain data """
    turn = _turn(
        kwargs  = {'temperature' : 0.7},
        runtime_kwargs  = {
            'max_new_tokens'    : 2048,
            'streaming' : True,                             # plumbing
            'stop_condition'    : lambda text: False,       # excluded suffix + not storable
            'allowed_tokens'    : object(),                 # a padded array in production
            'prompt_table'  : object(),                     # multimodal runtime inputs
        }
    )

    asserts.assert_equal({'temperature' : 0.7, 'max_new_tokens' : 2048}, turn.filter_metadata())


def test_reserved_message_fields_are_never_routed(asserts):
    """ `metadata` would collide with the explicit one passed to `add_message` (duplicate
        keyword), and `content` would shadow the query (`add_message` prefers it over the
        `CONTENT_KEYS`) : neither is a message kwarg nor metadata """
    turn = _turn(kwargs = {
        'metadata'  : {'x' : 1},
        'content'   : 'shadows the query',
        'id'    : 'forged-id',
        'user'  : 'anna',
        'user_id'   : 'anna',
    })

    # `user_id` is a `Message` field (the stable emitter id) : routed like `user`
    asserts.assert_equal({'user' : 'anna', 'user_id' : 'anna'}, turn.message_kwargs())
    asserts.assert_equal({}, turn.filter_metadata())


def test_structural_ids_are_reserved(asserts):
    """ The identifiers are assigned by the `Session` : `_append` passes `conv_id` /
        `session_id` explicitly, so a leftover one in `message_kwargs` would raise ("got
        multiple values for keyword argument"), and a forged `copied_from` would hide the
        message from the conversation-wide history and from the memories """
    turn = _turn(kwargs = {
        'id'    : 'forged-id',
        'conv_id'   : 'other-conv',
        'session_id'    : 'other-session',
        'copied_from'   : 'some-message',
        'user'  : 'anna',
        'lang'  : 'fr',
    })

    asserts.assert_equal({'user' : 'anna'}, turn.message_kwargs())
    asserts.assert_equal({'lang' : 'fr'}, turn.filter_metadata())


def test_nested_containers_are_inspected(asserts):
    turn = _turn(kwargs = {
        'tags'  : ['a', 'b'],
        'nested'    : {'ok' : 1, 'deep' : [1, 2]},
        'poisoned'  : {'fn' : print},
        'poisoned_list' : [1, print],
    })

    asserts.assert_equal(
        {'tags' : ['a', 'b'], 'nested' : {'ok' : 1, 'deep' : [1, 2]}}, turn.filter_metadata()
    )


def test_extra_entries_are_merged(asserts):
    turn = _turn(kwargs = {'lang' : 'fr'})
    asserts.assert_equal({'lang' : 'fr', 'source' : 'cli'}, turn.filter_metadata(source = 'cli'))


def test_message_kwargs_are_split_out(asserts):
    """ `add_message` consumes those structurally ; leaving them in `metadata` would make
        `Message(** kwargs)` raise (the explicit `metadata` disables the automatic routing) """
    turn = _turn(kwargs = {
        'user'  : 'anna',
        'attachments'   : ['a.pdf'],
        'image' : ['screen.png'],
        'user_id'   : 'u1',
        'paragraphs_format' : '...',
        'lang'  : 'fr',
    })

    asserts.assert_equal(
        {'user' : 'anna', 'attachments' : ['a.pdf'], 'image' : ['screen.png'], 'user_id' : 'u1'},
        turn.message_kwargs()
    )
    asserts.assert_equal({'lang' : 'fr'}, turn.filter_metadata())


def test_query_metadata_tags_a_scripted_turn_only(asserts):
    """ The user-message counterpart of `answer_metadata` : `filter_metadata` + the `scripted` tag """
    asserts.assert_equal({'lang' : 'fr'}, _turn(kwargs = {'lang' : 'fr'}).query_metadata())
    asserts.assert_equal(
        {'lang' : 'fr', 'scripted' : True},
        _turn(kwargs = {'lang' : 'fr'}, scripted = True).query_metadata()
    )


def test_a_turn_never_marks_its_message_heard():
    turn = _turn(kwargs = {'lang' : 'fr', 'heard' : True})
    assert 'heard' not in turn.message_kwargs()
    assert 'heard' not in turn.query_metadata()


def test_metadata_survives_the_message_round_trip(asserts):
    turn = _turn(kwargs = {'lang' : 'fr', 'is_vocal' : True, 'paragraphs_format' : '...'})

    message = Message(role = 'user', content = 'hi', metadata = turn.filter_metadata())
    restored = Message.from_dict(message.to_json())

    asserts.assert_equal({'lang' : 'fr', 'is_vocal' : True}, restored.metadata)


# --- answer metadata ----------------------------------------------------------------

def test_answer_metadata_replaces_the_prompt_by_its_hash(asserts):
    turn = _turn(prompt = 'a very long rendered prompt', tokens = [1, 2, 3], latency = 1.25)
    turn.answer = 'hello'
    turn.n_output_tokens = 5

    metadata = turn.answer_metadata()

    assert 'prompt' not in metadata, 'The rendered prompt is still persisted'
    asserts.assert_equal(hash_text('a very long rendered prompt'), metadata['prompt_hash'])
    asserts.assert_equal(1.25, metadata['latency'])
    asserts.assert_equal(3, metadata['n_input_tokens'])
    asserts.assert_equal(5, metadata['n_output_tokens'])


def test_prompt_hash_detects_drift(asserts):
    """ The hash is there to *verify* a replay, so it must differ on any prompt change """
    asserts.assert_equal(hash_text('same'), hash_text('same'))
    assert hash_text('a') != hash_text('b')
    asserts.assert_equal(None, hash_text(None))


def test_context_digest_records_selected_items(asserts):
    message = Message(role = 'user', content = 'hi')
    turn = _turn(context = {
        'messages'  : [message],
        'paragraphs'    : [
            {'text' : 'some paragraph', 'filename' : '/docs/a.pdf', 'page' : 3},
            {'text' : 'another one', 'url' : 'https://example.com'},
        ],
        'instructions'  : [],
    })

    digest = turn.context_digest()

    asserts.assert_equal([str(message.id)], digest['messages'])
    asserts.assert_equal(
        {'filename' : '/docs/a.pdf', 'page' : 3, 'hash' : hash_text('some paragraph')},
        digest['paragraphs'][0]
    )
    asserts.assert_equal(
        {'url' : 'https://example.com', 'hash' : hash_text('another one')},
        digest['paragraphs'][1]
    )
    assert 'instructions' not in digest, 'Empty selections should not be recorded'


def test_context_digest_is_none_without_context(asserts):
    asserts.assert_equal(None, _turn().context_digest())
    asserts.assert_equal(None, _turn(context = {'messages' : []}).context_digest())


def test_context_digest_of_serialized_messages_and_plain_items(asserts):
    """ `filter_multimodal_content` may hand serialized messages (`to_json`) ; anything else is
        identified by the hash of its text, and non-list context entries are not selections """
    message = Message(role = 'user', content = 'hi')
    turn = _turn(context = {
        'messages'  : [message.to_json()],
        'paragraphs'    : ['a raw paragraph'],
        'lang'  : 'fr',
    })

    asserts.assert_equal(
        {'messages' : [str(message.id)], 'paragraphs' : [hash_text('a raw paragraph')]},
        turn.context_digest()
    )


def test_context_digest_of_summaries(asserts):
    """ A summary (`summaries` memory) is identified by its id, like a message """
    summary = {'id' : 'summary:m1', 'messages' : ['m1', 'm2'], 'text' : 'They talked.', 't_start' : 0., 't_end' : 1.}
    asserts.assert_equal({'summaries' : ['summary:m1']}, _turn(context = {'summaries' : [summary]}).context_digest())


def test_answer_metadata_without_context(asserts):
    metadata = _turn(prompt = 'p', tokens = [1]).answer_metadata()
    assert 'context' not in metadata
    assert 'scripted' not in metadata, 'A generated turn must not be tagged `scripted`'
    assert 'memory' not in metadata, 'The memories persist their own data, never in the messages'


def test_answer_metadata_of_a_scripted_turn(asserts):
    """ `BaseLLM.infer(scripted_answer = ...)` : no prompt, no tokens — the missing hash /
        counts plus the explicit tag are what lets a replay tell the injected answer from a
        generated one """
    turn = _turn(scripted = True)
    turn.answer = 'a pre-written answer'

    asserts.assert_equal({
        'latency'   : 0.,
        'prompt_hash'   : None,
        'n_input_tokens'    : None,
        'n_output_tokens'   : None,
        'scripted'  : True
    }, turn.answer_metadata())


def test_default_memories_are_an_empty_list(asserts):
    """ The memory layer off : an empty `MemoryList`, a fresh one per turn """
    first, second = _turn(), _turn()

    asserts.assert_equal(0, len(first.memories))
    assert first.memories is not second.memories
    asserts.assert_equal(False, first.is_new_session)
    asserts.assert_equal({}, first.memories.get_selectors(first))


def test_answer_metadata_records_the_repetition_of_an_earlier_answer(asserts):
    """ `repeats` : measured against the answers of the history and of the recalled turns, never against the user
        messages nor the tool items of the answer ; absent when nothing is repeated """
    paragraph = 'Ce que je retiens surtout, c est cette idée que la confiance se construit pas à pas avec le temps.'
    earlier   = Message(role = 'assistant', content = 'Bonjour.\n\n' + paragraph)
    user      = Message(role = 'user', content = 'Une autre idée encore très différente de tout le reste ici même.')
    recalled  = {'id' : 'u7', 'answer_text' : 'Une formule toute faite que je répète souvent quand on se quitte le soir.'}
    turn = _turn(context = {'messages' : [user, earlier], 'episodic' : [recalled]})

    turn.answer = 'Autre chose, vraiment nouveau et sans rapport avec ce qui précède du tout.\n\n' + paragraph
    repeats = turn.answer_metadata()['repeats']
    asserts.assert_equal(str(earlier.id), repeats['source'])
    asserts.assert_equal([1], repeats['paragraphs'])
    asserts.assert_equal(1.0, repeats['tail'])
    assert 0 < repeats['ratio'] < 1

    turn.answer = recalled['answer_text']
    asserts.assert_equal('u7', turn.answer_metadata()['repeats']['source'])

    turn.answer = user.content
    assert 'repeats' not in turn.answer_metadata()


def test_answer_metadata_records_the_repetition_guard_over_the_passes(asserts):
    turn = _turn()
    assert 'guard' not in turn.answer_metadata()

    turn.add_guard_record({'steps' : 10, 'penalized' : 4, 'left' : 1, 'max' : 8., 'tail' : 2., 'end' : 1.})
    turn.add_guard_record({'steps' : 5, 'penalized' : 1, 'left' : 1, 'max' : 3., 'tail' : 0., 'end' : 0.})
    asserts.assert_equal(
        {'steps' : 15, 'penalized' : 5, 'left' : 2, 'max' : 8., 'tail' : 0., 'end' : 0.}, turn.answer_metadata()['guard']
    )


def test_repetition_sources_hold_the_pinned_answers_once():
    """ The working memory shows its pinned answers : they are sources of the repetition guard, once even when the
        answer is still in the history ; the pinned user messages are not """
    pinned_user   = Message(role = 'user', content = 'Retiens bien ce code, je te le redemanderai plus tard ce soir.')
    pinned_answer = Message(role = 'assistant', content = 'C est noté, je le garde pour toi.')
    later         = Message(role = 'assistant', content = 'Une autre réponse, plus tard dans la session.')

    turn = _turn(context = {'messages' : [later], 'working_memory' : [pinned_user, pinned_answer]})
    assert [i for i, _ in turn.repetition_sources()] == [str(later.id), str(pinned_answer.id)]

    turn = _turn(context = {'messages' : [pinned_user, pinned_answer, later], 'working_memory' : [pinned_user, pinned_answer]})
    assert [i for i, _ in turn.repetition_sources()] == [str(pinned_answer.id), str(later.id)]
