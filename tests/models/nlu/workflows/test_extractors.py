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

""" Tests for the extraction nodes : :class:`TextExtractorNode`, :class:`JSONExtractorNode`,
:class:`PythonExtractorNode`.
"""

import pytest

from models.nlu.workflows import TextExtractorNode, JSONExtractorNode, PythonExtractorNode


# --- TextExtractorNode -------------------------------------------------------------

def test_text_extractor_single_match_returns_string(asserts):
    node = TextExtractorNode('text', r'\d+')
    asserts.assert_equal('123', node.start({'text' : 'abc 123 def'})[1])

def test_text_extractor_multiple_matches_returns_list(asserts):
    node = TextExtractorNode('text', r'\d+')
    asserts.assert_equal(['12', '34'], node.start({'text' : 'a12 b34'})[1])

def test_text_extractor_no_match_raises(asserts):
    node = TextExtractorNode('text', r'\d+')
    with pytest.raises(ValueError):
        node.start({'text' : 'no digits here'})

def test_text_extractor_missing_key_raises(asserts):
    node = TextExtractorNode('text', r'\d+')
    with pytest.raises(RuntimeError):
        node.start({})


# --- JSONExtractorNode -------------------------------------------------------------

def test_json_extractor_from_fenced_block(asserts):
    node = JSONExtractorNode('text')
    text = 'Here is the answer:\n```json\n{"a": 1, "b": [2, 3]}\n```\nThanks.'
    asserts.assert_equal({'a' : 1, 'b' : [2, 3]}, node.start({'text' : text})[1])

def test_json_extractor_fallback_without_fence(asserts):
    # no fenced block -> fall back to slicing from the first `{` to the end
    node = JSONExtractorNode('text')
    asserts.assert_equal({'x' : 2}, node.start({'text' : 'result: {"x": 2}'})[1])


# --- PythonExtractorNode -----------------------------------------------------------

def test_python_extractor_from_fenced_block(asserts):
    node = PythonExtractorNode('text')
    text = 'run this:\n```python\nprint(1 + 1)\n```'
    asserts.assert_equal('print(1 + 1)', node.start({'text' : text})[1])
