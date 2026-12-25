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

""" The atelier of the posts end to end in `BaseLLM`, on the fake runtime (one scripted reply per pass) : the call from
the DM opens its inner conversation (named by the minute of its opening), the agent writes its draft (`write_post`,
committed in the state, seen at the next turn) and describes its image (`write_image_description`), proposes it
(`finish`), the approver reviews it (its targets, its image), edits and approves it, it is published, and the DM resumes
with its link. """

from PIL import Image

from models.nlu.conversations import ConversationManager
from models.nlu.conversations.inner import DELIVERED, PENDING
from models.nlu.dates import to_datetime
from capabilities.tools.create_post import CreatePost
from capabilities.tools.create_post.tool import NAME_FORMAT
from capabilities.tools.create_post.targets import ManualTarget, PostTarget

from tests.models.nlu._helpers import build_fake_tool_llm
from tests.models.nlu.conftest import _clean_model_registry, _nlu_saving_dir, _register_fake_llm_runtime, make_llm
from tests.models.nlu.test_inner_conversations import T, _infer, _prompts, _user, call_xml


class _Net(PostTarget):
    kind    = 'net'

    def __init__(self, ** kwargs):
        super().__init__(** kwargs)
        self.posts = []

    def publish(self, post, *, key = None, retry = False):
        self.posts.append(post)
        return {'target' : self.name, 'url' : 'https://net.example/1', 'id' : '1', 'created_at' : None, 'manual' : False}


def _inner(model, agent):
    parent = ConversationManager().get_conv(conv_id = 'dm', directory = agent)
    return model.conv_manager.get_inner(parent, 'create_post-1')

def test_a_post_written_reviewed_and_published(make_llm, tmp_path):
    model, agent = build_fake_tool_llm(), str(tmp_path / 'agent')
    net  = _Net(name = 'net', max_image_bytes = 100000)
    tool = CreatePost(targets = [net, ManualTarget(name = 'mirror', counter = 'x', max_length = 20)])
    image = str(tmp_path / 'outfit.png')
    Image.new('RGB', (40, 20), (200, 30, 30)).save(image)

    _infer(model, agent, 'Hello!', 'hi', now = T, ** _user())
    _infer(model, agent, 'Sure.' + call_xml('create_post'), 'post it', tools = [tool],
           roles = {'admin' : ['anna']}, now = T + 10, ** _user())
    inner = _inner(model, agent)
    assert inner.name == to_datetime(T + 10).strftime(NAME_FORMAT) and inner.is_active

    # the image sent in the inner conversation, then the draft written for it
    session = inner.active_session
    session.add_message(text = 'with this one', image = [image], role = 'user', time = T + 15, user = 'Anna', user_id = 'anna')
    model.conv_manager.save(inner, session)

    out = _infer(model, agent, [
        call_xml('write_post', text = 'Hi all, here is my winter outfit!') + call_xml('write_image_description', text = 'A red coat'),
        'Here is the draft.'
    ], 'write it', inner_id = 'create_post-1', tools = [tool], now = T + 20, ** _user())
    state = out['conv'].state
    assert state['text'] == 'Hi all, here is my winter outfit!' and state['alt'] == {'image' : image, 'text' : 'A red coat'}

    # the draft seen at the next turn, its problem told : the delivery is not proposed yet
    out = _infer(model, agent, [call_xml('finish'), 'I will fix it.'], 'propose it', inner_id = 'create_post-1',
                 tools = [tool], now = T + 30, _add_prompts = True, ** _user())
    assert 'Hi all, here is my winter outfit!' in _prompts(model)[0]
    assert _inner(model, agent).status != PENDING

    # the text written again, its image keeps its description
    _infer(model, agent, [call_xml('write_post', text = 'My winter outfit!'), call_xml('finish')],
           'fixed?', inner_id = 'create_post-1', tools = [tool], now = T + 40, ** _user())
    assert _inner(model, agent).status == PENDING

    listed = model.inner_conversations(conv_id = 'dm', directory = agent, tools = [tool], review = True)
    review = listed['inner_conversations'][0]['review']
    facts, media = review['preview']['blocks']
    assert [fact['label'] for fact in facts['facts']] == ['net', 'mirror']
    assert (media['type'], media['path'], media['alt']) == ('media', image, 'A red coat')

    done = model.inner_event('approve_close', conv_id = 'dm', directory = agent, inner_id = 'create_post-1', by = 'anna',
                             tools = [tool], edits = {'text' : 'Finally, my outfit!'}, reviewed = review['version'],
                             now = T + 50)
    assert done['status'] == DELIVERED
    assert net.posts[0].text == 'Finally, my outfit!' and net.posts[0].images[0].alt == 'A red coat'
    assert set(_inner(model, agent).state['published']) == {'net', 'mirror'}

    out = _infer(model, agent, 'Yay!', resume = True, tools = [tool], now = T + 60)
    result = out['session'].messages[-1].content[0]['text']
    assert 'https://net.example/1' in result and 'Finally, my outfit!' in result and 'mirror' not in result
