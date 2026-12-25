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

""" The atelier of the posts (``CreatePost``) : its call (a new inner conversation, named by the minute of its opening),
the draft written by the agent (``write_post`` and ``write_image_description`` : effects on the state of the inner
conversation, the description bound to its image), what the agent sees and hears (the draft, an image joined or
removed), when it may propose the delivery, the review (per target, the image, the editable texts and the choice of the
image, their checks), the delivery target by target (a partial failure resumed with the key of its attempt), and the
output given back to the parent (the links of the visible targets only). Every hook receives the context of its inner
conversation. """

import os
import datetime

import pytest

from PIL import Image

from models.nlu.conversations import InnerConversation
from models.nlu.tools import Closing, DeliveryRefused, InnerContext, ToolError, capture_effects, register_packages, tool_from_spec
from models.nlu.tools.inner import EditRefused, StateUpdate, Suspension
from models.nlu.tools.logs import capture_logs
from utils.translation import get_translation
from models.nlu.conversations import TurnRefused
from capabilities.tools.create_post import CreatePost, checks
from capabilities.tools.create_post.tool import _TEXTS, JOINED, REMOVED, WriteImageDescription, WritePost
from capabilities.tools.create_post.targets import ManualTarget, PostTarget, TargetError


class _Target(PostTarget):
    """ A target recording what it publishes (with its key), failing while `fail` is set, its keys numbered """
    kind    = 'fake'

    def __init__(self, ** kwargs):
        super().__init__(** kwargs)
        self.posts  = []
        self.calls  = []
        self.fail   = None
        self.keys   = 0

    def new_key(self):
        self.keys += 1
        return 'key-{}'.format(self.keys)

    def publish(self, post, *, key = None, retry = False):
        self.calls.append((key, retry))
        if self.fail: raise TargetError(self.fail)
        self.posts.append(post)
        return {
            'target' : self.name, 'url' : 'https://net.example/{}'.format(len(self.posts)), 'id' : str(len(self.posts)),
            'created_at' : '2026-12-21T10:00:00Z', 'manual' : False
        }

def _tool(** kwargs):
    targets = kwargs.pop('targets', None) or [
        _Target(name = 'net', max_length = 30, max_image_bytes = 200000),
        ManualTarget(name = 'mirror', counter = 'x', max_length = 25)
    ]
    return CreatePost(targets = targets, ** kwargs)

def _inner(status = None):
    inner = InnerConversation(
        parent = 'dm', inner_id = 'create_post-1', opener = {'kind' : 'tool', 'tool' : 'create_post', 'arguments' : {}}
    )
    if status is not None: inner.status = status
    session, _ = inner.resolve_session(1000., new_session = True)
    return inner, session

def _image(tmp_path, name = 'a.png'):
    path = str(tmp_path / name)
    Image.new('RGB', (40, 20), (10, 120, 200)).save(path)
    return path

def _send(session, path, time = 1001.):
    session.add_message(text = 'look', image = [path], role = 'user', time = time)
    return path

def _call(tool, ctx, name, ** arguments):
    """ The tool `name` of the inner conversation called in a turn : its effects """
    found = next(item for item in tool.tools(ctx) if item.name == name)
    with capture_effects() as effects:
        found(** arguments)
    return effects

def _draft(inner, text = 'Hello world', alt = None, image = None, ** state):
    """ The state of `inner` holding a draft (written out of a turn), `alt` the description of `image` """
    ctx = InnerContext(inner)
    ctx.state.update(text = text, alt = {'image' : image, 'text' : alt} if alt else None, ** state)
    return ctx


def test_it_needs_distinct_targets():
    with pytest.raises(ValueError):
        CreatePost(targets = [])
    with pytest.raises(ValueError):
        CreatePost(targets = [ManualTarget(name = 'a'), ManualTarget(name = 'a')])

def test_it_is_found_by_the_registry():
    register_packages('capabilities.tools')
    tool = tool_from_spec({'tool' : 'create_post', 'targets' : [{'target' : 'manual', 'name' : 'x'}]})
    assert isinstance(tool, CreatePost) and [target.name for target in tool.targets] == ['x']

def test_its_texts_for_the_agent():
    """ The description of each tool, in both languages (never shadowed by a method) """
    tool = _tool()
    inner, _ = _inner()
    for item in [tool, * tool.tools(InnerContext(inner)), WriteImageDescription()]:
        for lang in ('fr', 'en'):
            assert isinstance(get_translation(item.description, lang), str) and get_translation(item.description, lang)
    assert tool.to_json()['function']['description'] == get_translation(CreatePost.description, 'en')

def test_the_call_opens_a_new_inner_conversation():
    """ Without argument : never opened again (a post is written again, a published one never changes) """
    tool = _tool()
    with capture_effects() as effects:
        tool()
    assert len(effects) == 1 and isinstance(effects[0], Suspension) and effects[0].arguments == {}
    inner, _ = _inner()
    assert tool.key is None and tool.find_inner([inner], {}) is None

def test_its_name_is_the_minute_of_its_opening():
    tool = _tool()
    inner, _ = _inner()
    now  = datetime.datetime(2026, 12, 22, 14, 5, 30, tzinfo = datetime.timezone.utc).timestamp()
    assert tool.inner_name(InnerContext(inner, now = now, timezone = 'UTC')) == '2026-12-22-14h05'
    assert tool.inner_name(InnerContext(inner, now = now, timezone = 'Europe/Brussels')) == '2026-12-22-15h05'
    # out of a turn : the time of its first event
    inner.events = [{'event' : 'open', 'time' : now}]
    assert tool.inner_name(InnerContext(inner, timezone = 'UTC')) == '2026-12-22-14h05'
    inner.events = []
    assert tool.inner_name(InnerContext(inner)) is None

def test_write_post_changes_the_text_at_the_commit():
    tool = _tool()
    inner, _ = _inner()
    ctx = InnerContext(inner)
    effects = _call(tool, ctx, 'write_post', text = ' Hello world ')
    updates = [effect for effect in effects if isinstance(effect, StateUpdate)]
    assert [update.values for update in updates] == [{'text' : 'Hello world'}]
    # seen at once by the context of the turn, written in the inner conversation at the commit only
    assert ctx.state['text'] == 'Hello world' and not inner.state

def test_write_post_keeps_the_description_of_the_image(tmp_path):
    tool = _tool()
    inner, session = _inner()
    image = _send(session, _image(tmp_path))
    ctx = _draft(inner, text = 'Hello', alt = 'A blue box', image = image)
    _call(tool, ctx, 'write_post', text = 'Hello again')
    assert ctx.state['text'] == 'Hello again' and ctx.state['alt'] == {'image' : image, 'text' : 'A blue box'}
    assert tool.ready(ctx) is None

def test_write_post_tells_its_length():
    """ Its characters as a reader counts them, its limit once too long (said once), never a target """
    tool = _tool()
    inner, _ = _inner()
    write = WritePost(owner = tool, ctx = InnerContext(inner))
    def written(text):
        with capture_logs() as logs, capture_effects():
            write(text = text)
        return '\n'.join(log if isinstance(log, str) else log.get('en') for log in logs)

    texts = written('Hello world 👋🏽')
    assert WritePost.messages['length'].get('en').format(count = 13) in texts
    assert _TEXTS['no_image'].get('en') in texts
    assert not any(word in texts for word in ('30', '25', 'net', 'mirror'))

    # too long for the hidden target : told by the length line only
    texts = written('x' * 26)
    advice = get_translation(checks._TEXTS['too_long_agent'], 'en').format(
        how = checks._TEXTS['a_little'].get('en'), limit = 25
    )
    assert WritePost.messages['too_long'].get('en').format(count = 26, advice = advice) in texts
    assert texts.count(advice) == 1 and 'mirror' not in texts
    assert WritePost.messages['cut'].get('en') not in texts

    # the same text again : told, with another way to shorten it
    texts = written(' ' + 'x' * 26)
    assert WritePost.messages['unchanged'].get('en') in texts and WritePost.messages['cut'].get('en') in texts
    assert advice in texts and WritePost.messages['replaced'].get('en') not in texts
    written('Short')
    texts = written('Short')
    assert WritePost.messages['unchanged'].get('en') in texts and WritePost.messages['cut'].get('en') not in texts

    with pytest.raises(ToolError) as error:
        write(text = '   ')
    assert error.value.code == 'empty'

def test_the_description_is_offered_while_an_image_is_joined(tmp_path):
    tool = _tool()
    inner, session = _inner()
    ctx = InnerContext(inner)
    assert [item.name for item in tool.tools(ctx)] == ['write_post']
    with pytest.raises(ToolError) as error, capture_effects():
        WriteImageDescription(owner = tool, ctx = ctx)(text = 'A box')
    assert error.value.code == 'no_image'

    image = _send(session, _image(tmp_path))
    assert [item.name for item in tool.tools(ctx)] == ['write_post', 'write_image_description']
    effects = _call(tool, ctx, 'write_image_description', text = ' A blue box ')
    assert [effect.values for effect in effects if isinstance(effect, StateUpdate)] == [
        {'alt' : {'image' : image, 'text' : 'A blue box'}}
    ]
    # removed by an approver : nothing to describe
    ctx = _draft(inner, without_image = image)
    assert [item.name for item in tool.tools(ctx)] == ['write_post']

def test_the_agent_sees_its_draft_and_its_image(tmp_path):
    tool = _tool()
    inner, session = _inner()
    assert tool.agent_view(InnerContext(inner)).startswith(_TEXTS['no_draft'].get('en'))
    assert _TEXTS['no_image'].get('en') in tool.agent_view(InnerContext(inner))
    ctx  = _draft(inner, text = 'A post far too long for every target here')
    view = tool.agent_view(ctx)
    assert 'A post far too long for every target here' in view and 'net' not in view and 'mirror' not in view
    assert _TEXTS['no_image'].get('en') in view
    assert get_translation(checks._TEXTS['too_long_agent'], 'en').split('{limit}')[0] in view.split('\n')[-1]
    assert tool.agent_view(_draft(inner, text = 'Hello')).endswith(_TEXTS['no_image'].get('en'))

    # an image without description : said once, never ready
    image = _send(session, _image(tmp_path))
    assert _TEXTS['to_describe'].get('en') in tool.agent_view(InnerContext(inner))
    view  = tool.agent_view(_draft(inner, text = 'Hello'))
    assert _TEXTS['to_describe'].get('en') in view and 'write_image_description' not in view
    view  = tool.agent_view(_draft(inner, text = 'Hello', alt = 'A blue box', image = image))
    assert 'A blue box' in view
    assert view.endswith('A blue box')
    # removed by an approver : no image
    assert _TEXTS['no_image'].get('en') in tool.agent_view(_draft(inner, text = 'Hello', without_image = image))

def test_an_image_joined_is_heard_once_per_image(tmp_path):
    tool = _tool()
    inner, session = _inner()
    assert tool.notices(InnerContext(inner)) == []
    first = _send(session, _image(tmp_path))
    assert [notice.key for notice in tool.notices(InnerContext(inner))] == ['image:' + first]
    second = _send(session, _image(tmp_path, 'b.png'), time = 1002.)
    assert [notice.key for notice in tool.notices(InnerContext(inner))] == ['image:' + second]
    assert tool.notices(_draft(inner, without_image = second)) == []

def test_the_delivery_is_proposed_once_the_draft_is_right(tmp_path):
    tool = _tool()
    inner, session = _inner()
    assert tool.ready(InnerContext(inner)) == _TEXTS['no_draft'].get('en')
    assert tool.ready(_draft(inner, text = 'x' * 40)) is not None
    assert tool.ready(_draft(inner, text = 'x' * 26)) is not None
    assert tool.ready(_draft(inner, text = 'Hello')) is None

    # an image sent : its description only, the text is kept
    first = _send(session, _image(tmp_path))
    assert 'write_image_description' in tool.ready(_draft(inner, text = 'Hello'))
    assert tool.ready(_draft(inner, text = 'Hello', image = first, alt = 'A blue box')) is None
    # a newer image : its own description
    second = _send(session, _image(tmp_path, 'b.png'), time = 1002.)
    assert tool.ready(_draft(inner, text = 'Hello', image = first, alt = 'A blue box')) is not None
    assert tool.ready(_draft(inner, text = 'Hello', image = second, alt = 'A red box')) is None
    # removed : no description needed
    assert tool.ready(_draft(inner, text = 'Hello', without_image = second)) is None

def test_the_review_shows_each_target_and_the_image(tmp_path):
    tool = _tool()
    inner, session = _inner()
    assert tool.review(InnerContext(inner)) is None
    image  = _send(session, _image(tmp_path))
    ctx    = _draft(inner, text = 'A text of twenty-six chars', image = image, alt = 'A box')
    review = tool.review(ctx)
    facts, problem, media = review['preview']['blocks']
    facts  = {fact['label'] : fact for fact in facts['facts']}
    assert set(facts) == {'net', 'mirror'}
    assert not facts['net'].get('warn') and facts['mirror']['warn']
    assert problem['type'] == 'note' and problem['warn'] and 'mirror' in problem['text']
    assert media == {'type' : 'media', 'path' : image, 'alt' : 'A box', 'label' : _TEXTS['alt_label'].get('en')}
    assert [field['key'] for field in review['editable']] == ['text', 'alt', 'image']
    choice = review['editable'][2]
    assert choice['format'] == 'choice' and choice['text'] == JOINED
    assert [item['value'] for item in choice['choices']] == [JOINED, REMOVED]
    assert review['version']

    removed = tool.review(_draft(inner, text = 'Hello', without_image = image))
    assert [block['type'] for block in removed['preview']['blocks']] == ['facts', 'media']
    assert removed['preview']['blocks'][1]['label'] == _TEXTS['removed_image'].get('en') and removed['editable'][2]['text'] == REMOVED

def test_its_display_is_the_draft_as_it_is(tmp_path):
    """ Before the draft : a note, with the image if one was sent ; then the text, the image and its description, the facts
        of the review, its problems flagged """
    tool = _tool()
    inner, session = _inner()
    blocks = lambda ctx: tool.display(ctx).to_dict()['blocks']
    assert [(b['type'], b.get('warn')) for b in blocks(InnerContext(inner))] == [('note', None)]

    path = _send(session, _image(tmp_path))
    assert [b['type'] for b in blocks(InnerContext(inner))] == ['note', 'media']

    ctx = _draft(inner)
    text, media, facts, problem = blocks(ctx)
    assert text['text'] == 'Hello world' and media['path'] == path and 'alt' not in media
    assert [facts, problem, media] == tool.preview(ctx).to_dict()['blocks'] and problem['warn']

    ctx = _draft(inner, alt = 'A blue image', image = path)
    assert [b['type'] for b in blocks(ctx)] == ['text', 'media', 'facts'] and blocks(ctx)[1]['alt'] == 'A blue image'
    assert tool.display(ctx).summary == 'Hello world'

def test_its_display_follows_a_call_before_the_commit():
    tool = _tool()
    inner, _ = _inner()
    ctx = InnerContext(inner)
    _call(tool, ctx, 'write_post', text = 'Fresh draft')
    assert tool.display(ctx).to_dict()['blocks'][0]['text'] == 'Fresh draft' and not inner.state.get('text')

def test_the_edits_of_an_approver_are_checked_then_written():
    tool = _tool()
    inner, _ = _inner()
    ctx = _draft(inner, text = 'Hello')
    with pytest.raises(EditRefused):
        tool.edit(ctx, {'text' : 'A post far too long for every target here'})
    assert inner.state['text'] == 'Hello'
    with pytest.raises(TurnRefused):
        tool.apply_edits(ctx, {'alt' : 'no image here'})
    diffs = tool.apply_edits(ctx, {'text' : 'Hello there'})
    assert set(diffs) == {'text'} and inner.state['text'] == 'Hello there'

def test_an_approver_removes_the_image_or_joins_it_again(tmp_path):
    tool = _tool()
    inner, session = _inner()
    image = _send(session, _image(tmp_path))
    ctx = _draft(inner, text = 'Hello', image = image, alt = 'A box')
    diffs = tool.apply_edits(ctx, {'image' : REMOVED})
    assert set(diffs) == {'image'} and inner.state['without_image'] == image and tool.joined_image(ctx) is None
    tool.apply_edits(ctx, {'image' : JOINED})
    assert 'without_image' not in inner.state and tool.joined_image(ctx) == image

    # joined without description : refused, unless it is written with it
    ctx = _draft(inner, text = 'Hello', without_image = image)
    with pytest.raises(TurnRefused) as error:
        tool.apply_edits(ctx, {'image' : JOINED, 'alt' : ''})
    assert error.value.code == 'edits_invalid' and inner.state['without_image'] == image
    tool.apply_edits(ctx, {'image' : JOINED, 'alt' : 'A blue box'})
    assert inner.state['alt'] == {'image' : image, 'text' : 'A blue box'} and 'without_image' not in inner.state

    # the description edited, bound to the image
    tool.apply_edits(ctx, {'alt' : 'A small blue box'})
    assert tool.image_description(ctx, image) == 'A small blue box'
    with pytest.raises(TurnRefused):
        tool.apply_edits(ctx, {'alt' : ''})

def test_the_delivery_publishes_on_each_target(tmp_path):
    tool = _tool()
    net  = tool.targets[0]
    inner, session = _inner()
    image  = _send(session, _image(tmp_path))
    result = tool.deliver(_draft(inner, text = 'Hello', image = image, alt = 'A box'))
    assert [publication['target'] for publication in result['publications']] == ['net', 'mirror']
    assert result['publications'][1]['manual'] is True
    assert result['text'] == 'Hello' and result['image'] is True and result['alt'] == 'A box'
    # the image prepared once, its alternative text with it
    post = net.posts[0]
    assert post.text == 'Hello' and len(post.images) == 1 and post.images[0].alt == 'A box'
    assert set(inner.state['published']) == {'net', 'mirror'}
    # a key drawn for the target that has keys only, before its first attempt
    assert net.calls == [('key-1', False)] and inner.state['attempts'] == {'net' : 'key-1'}

def test_an_image_removed_is_not_published(tmp_path):
    tool = _tool()
    inner, session = _inner()
    image  = _send(session, _image(tmp_path))
    result = tool.deliver(_draft(inner, text = 'Hello', without_image = image))
    assert result['image'] is False and tool.targets[0].posts[0].images == []

def test_a_partial_failure_is_resumed_without_publishing_twice():
    first, second = _Target(name = 'first'), _Target(name = 'second')
    tool  = _tool(targets = [first, second])
    inner, _ = _inner()
    ctx   = _draft(inner, text = 'Hello')
    second.fail = 'down'
    with pytest.raises(DeliveryRefused) as error:
        tool.deliver(ctx)
    assert 'down' in error.value.reason and 'first' in error.value.reason
    assert set(inner.state['published']) == {'first'}

    # the failed target attempted again with the key of its first attempt
    second.fail = None
    result = tool.deliver(ctx)
    assert len(first.posts) == 1 and len(second.posts) == 1
    assert second.calls == [('key-1', False), ('key-1', True)] and second.keys == 1
    assert [publication['target'] for publication in result['publications']] == ['first', 'second']

def test_a_draft_with_a_problem_is_never_delivered():
    tool = _tool()
    inner, _ = _inner()
    with pytest.raises(DeliveryRefused):
        tool.deliver(_draft(inner, text = 'A post far too long for every target here'))
    assert tool.targets[0].posts == []

def test_an_image_gone_is_never_published(tmp_path):
    """ A file gone since is not the image of the post anymore : the post without image is published """
    tool = _tool()
    inner, session = _inner()
    image = _send(session, _image(tmp_path))
    ctx = _draft(inner, text = 'Hello', image = image, alt = 'A box')
    os.remove(image)
    assert tool.deliver(ctx)['image'] is False

def test_the_output_shows_the_visible_links_and_the_text():
    tool = _tool()
    inner, _ = _inner()
    result = {'text' : 'Hello', 'publications' : [
        {'target' : 'net', 'url' : 'https://net.example/1'}, {'target' : 'mirror', 'url' : None, 'manual' : True}
    ]}
    output = tool.output(InnerContext(inner), Closing(status = 'delivered', result = result, summaries = ['We wrote it.']))
    assert 'https://net.example/1' in output and 'Hello' in output and 'mirror' not in output
    assert 'We wrote it.' in output

def test_the_output_of_a_post_not_published():
    tool = _tool()
    inner, _ = _inner()
    output = tool.output(InnerContext(inner), Closing(status = 'abandoned', reason = 'not now'))
    assert 'not now' in output
    # published on a target before it was abandoned
    result = {'publications' : [{'target' : 'net', 'url' : 'https://net.example/1'}]}
    output = tool.output(InnerContext(inner), Closing(status = 'interrupted', result = result))
    assert 'https://net.example/1' in output

def test_the_outcome_keeps_the_partial_publications():
    tool = _tool()
    inner, _ = _inner()
    assert tool.outcome(InnerContext(inner)) is None
    ctx = InnerContext(inner)
    ctx.state.update(published = {'net' : {'target' : 'net', 'url' : 'u'}})
    assert tool.outcome(ctx) == {'publications' : [{'target' : 'net', 'url' : 'u'}]}


def test_an_image_sent_with_the_message_of_the_turn_is_described_in_it(tmp_path):
    """ The tools of a turn and what its agent sees are made before its message is added : an image sent with it is
        joined at once (`write_image_description` offered, the line of the image asking for it), and once described
        its notice is never heard """
    from types import SimpleNamespace

    tool = _tool()
    inner, session = _inner()
    path = _image(tmp_path)
    turn = SimpleNamespace(message = None, scripted = False, kwargs = {'image' : [path]})
    ctx  = InnerContext(inner, lang = 'fr', turn = turn)
    ctx.state.update(text = 'Hello world')
    assert 'write_image_description' in [item.name for item in tool.tools(ctx)]
    assert get_translation(_TEXTS['to_describe'], 'fr') in tool.agent_view(ctx)

    # the message added, then the description written in the turn
    _send(session, path)
    turn.message = session.messages[-1]
    effects = _call(tool, ctx, 'write_image_description', text = 'un ciel bleu')
    assert any(isinstance(effect, StateUpdate) for effect in effects)
    ctx.state.update(alt = {'image' : path, 'text' : 'un ciel bleu'})
    assert tool.notices(InnerContext(inner, lang = 'fr')) == []
