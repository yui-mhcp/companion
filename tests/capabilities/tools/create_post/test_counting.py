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

""" How a platform counts a post : the graphemes a reader sees, the weighted count of X (a link 23, an emoji 2, a latin
character 1, another one 2). """

from capabilities.tools.create_post.counting import URL_WEIGHT, count_graphemes, count_x, links


def test_graphemes_count_what_a_reader_sees():
    assert count_graphemes('') == 0
    assert count_graphemes('abc') == 3
    # an emoji with its skin tone, a flag, a decomposed accent : one each
    assert count_graphemes('👋🏽') == 1
    assert count_graphemes('🇫🇷') == 1
    assert count_graphemes('e\u0301') == 1

def test_x_weighs_links_emojis_and_scripts():
    assert count_x('hello') == 5
    assert count_x('👋🏽') == 2
    assert count_x('日本') == 4
    # a link counts its weight whatever its length, the punctuation after it is a character of the text
    assert count_x('https://example.com/a/very/long/path') == URL_WEIGHT
    assert count_x('see https://example.com.') == len('see ') + URL_WEIGHT + 1
    assert count_x('www.example.com') == URL_WEIGHT

def test_x_reads_the_text_in_nfc():
    assert count_x('e\u0301') == count_x('é') == 1

def test_links_leave_the_final_punctuation_out():
    assert links('voir https://example.com/a, et www.test.org.') == ['https://example.com/a', 'www.test.org']
