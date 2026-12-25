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

"""
    Conditions and cuts on the generated text : the stop conditions of a generation (`stop_condition` of the runtimes,
    called with the text generated so far) and the cut of an answer back to its last complete sentence.
"""

import re

# the end of a sentence : its punctuation, then its closing quotes / brackets / emphasis (after a space in the
# French typography : `!  »`), before a space or the end
_SENTENCE_END   = re.compile(r'[.!?…]+(?:\s*[»"”’\')\]*_~]+)?(?=\s|$)')

def trim_to_sentence(text):
    """ `text` up to the end of its last complete sentence (or of its last line), unchanged without any """
    if not text: return text
    ends = [m.end() for m in _SENTENCE_END.finditer(text)]
    cut  = max(ends[-1] if ends else -1, text.rstrip().rfind('\n'))
    if cut <= 0: return text
    return text[: cut].rstrip()

def stop_words_condition(stop_words):
    """ The stop condition of `stop_words` (a word or a list of them) : one of them is generated """
    if isinstance(stop_words, str): stop_words = [stop_words]
    stop_words = list(stop_words)
    return lambda text: any(word in text for word in stop_words)

def any_condition(conditions):
    """ The stop condition met when one of `conditions` is (`None` without any) """
    conditions = [condition for condition in conditions if condition is not None]
    if not conditions: return None
    if len(conditions) == 1: return conditions[0]
    return lambda text: any(condition(text) for condition in conditions)

def answer_only(condition, reasoning_end):
    """ Restricts a stop `condition` to the text after the (last) end of the reasoning block `reasoning_end` """
    def answer_condition(text):
        return reasoning_end in text and condition(text.rsplit(reasoning_end, 1)[1])
    return answer_condition
