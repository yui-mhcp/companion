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

""" Shared, dependency-light helpers for the ``models.nlu.context`` test-suite.

The context layer only needs a ``tokenizer`` to estimate token budgets : it is stubbed by
:class:`FakeTokenizer`, a whitespace splitter, so a text's length in tokens is simply its number
of words (``'a b c'`` -> 3 tokens). The conversations are built with the builders of the
``conversations`` suite (injected times, deterministic session ids).

:class:`RecordingSelector` is a spy selector used to observe how ``get_context`` dispatches to its
selectors (query prefixing, per-key token budget, item source, scope) without depending on any
concrete selector's semantics.
"""

from tests.models.nlu.conversations._base import (   # noqa: F401 (re-exported)
    T0, MINUTE, HOUR, make_message, make_conv, fill_session, persist, texts,
    text_item, image_item, audio_item, screenshot_item, types
)


class FakeTokenizer:
    """ Minimal stand-in for the model tokenizer : one token per whitespace-separated word. """
    def tokenize(self, text):
        return text.split()


# --- spy selector ------------------------------------------------------------------

class RecordingSelector:
    """ A selector that records every call and echoes its inputs.

        The recorded ``items`` are the **raw** object received (a ``list`` or a lazy ``History``),
        the returned selection is ``list(items)`` with a configurable ``ret_length`` (so a test
        can drive the remaining-budget bookkeeping / ``MIN_LENGTH_THRESHOLD`` skip).
    """
    def __init__(self, ret_length = 0):
        self.ret_length = ret_length
        self.calls      = []

    def __call__(self, query, items, ** kwargs):
        self.calls.append({'query' : query, 'items' : items, ** kwargs})
        return list(items), self.ret_length

    @property
    def last(self):
        return self.calls[-1]
