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

""" The checks of a post : its length per target, told to an approver with its counts and its targets, to the agent
with its limit (each problem once, a hidden target never named), the description of its image. """

from capabilities.tools.create_post.checks import _TEXTS, allowed_length, check_post, shortening
from capabilities.tools.create_post.targets import ManualTarget, PostTarget
from utils.translation import get_translation


def _targets():
    return [PostTarget(name = 'net', max_length = 20), ManualTarget(name = 'mirror', counter = 'x', max_length = 10)]

def _codes(problems):
    return [problem.code for problem in problems]


def test_a_short_post_has_no_problem():
    assert check_post('Hello', _targets()) == []

def test_an_empty_post():
    assert _codes(check_post('   ', _targets())) == ['empty']

def test_a_long_post_names_its_targets_to_an_approver():
    problems = check_post('x' * 25, _targets())
    assert _codes(problems) == ['too_long', 'too_long']
    assert 'net' in problems[0].text and 'mirror' in problems[1].text and '25' in problems[0].text

def test_a_long_post_is_told_once_to_the_agent_with_its_limit():
    """ The limit of its most demanding target and how much of it to remove, never a target """
    for text in ('x' * 15, 'x' * 25):
        problems = check_post(text, _targets(), for_agent = True)
        assert _codes(problems) == ['too_long']
        how = get_translation(_TEXTS[shortening(text, _targets())], 'en')
        assert problems[0].text == get_translation(_TEXTS['too_long_agent'], 'en').format(how = how, limit = 10)
        assert not any(word in problems[0].text for word in ('net', 'mirror'))

def test_how_much_to_remove_follows_the_overflow():
    """ The share of the post beyond what fits its most demanding target (with a margin), never a count """
    target = [PostTarget(name = 'net', max_length = 100)]
    assert [shortening('x' * n, target) for n in (101, 140, 200, 300)] == ['a_little', 'a_third', 'a_half', 'two_thirds']
    # the most demanding target decides
    assert shortening('x' * 200, [PostTarget(name = 'a', max_length = 180), PostTarget(name = 'b', max_length = 100)]) == 'a_half'

def test_the_limit_is_told_in_the_characters_of_a_reader():
    """ Whatever the target counts : an emoji counts 2 on X """
    target = ManualTarget(name = 'mirror', counter = 'x', max_length = 10)
    assert allowed_length('x' * 20, [target]) == 10
    assert allowed_length('👋' * 20, [target]) == 5
    assert allowed_length('x' * 20, [target, PostTarget(name = 'net', max_length = 8)]) == 8

def test_an_image_needs_its_description():
    targets = [PostTarget(name = 'net', max_alt_length = 5)]
    assert _codes(check_post('Hi', targets, image = True)) == ['alt_missing']
    assert _codes(check_post('Hi', targets, image = True, alt = 'a long one')) == ['alt_too_long']
    assert check_post('Hi', targets, image = True, alt = 'cat') == []
    # without image, no description is needed
    assert check_post('Hi', targets) == []
    # the agent is told how to write it, never the counts
    problems = check_post('Hi', targets, image = True, for_agent = True)
    assert problems[0].text == get_translation(_TEXTS['alt_missing_agent'], 'en')
    problems = check_post('Hi', targets, image = True, alt = 'a long one', for_agent = True)
    assert problems[0].text == get_translation(_TEXTS['alt_too_long_agent'], 'en')

def test_a_target_without_image():
    targets = [PostTarget(name = 'net', max_images = 0)]
    assert _codes(check_post('Hi', targets, image = True, alt = 'cat')) == ['too_many_images']
