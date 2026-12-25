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

from .utils import estimate_token_budget

def select_last_messages(query,
                         items,
                         *,
                         
                         tokenizer,
                         measure    = None,
                         
                         skip   = 0,
                         max_length = None,
                         min_messages   = 1,
                         max_messages   = 5,
                         
                         ** _
                        ):
    """
        The last messages of `items` (`(messages, length)`, in their order) : backward from the most recent one, the
        `system` messages skipped, up to `max_messages` user messages within `max_length` tokens

        Arguments :
            - query : the user query (not used)
            - items : the `list` of `Message` from which to select

            - tokenizer : the model tokenizer (used to compute messages' length in tokens)
            - measure   : `callable(message) -> int`, the length of a message as rendered (see
                          `estimate_token_budget`), instead of the length of its text

            - skip  : number of most recent user messages (and the messages following them) to
                      skip before selecting
            - max_length    : maximum cumulated length (in tokens)
            - min_messages  : minimum number of **selected** user messages, kept beyond `max_length` (with
                              `min_messages < 1`, no user message may be selected)
            - max_messages  : maximum number of **selected** user messages (the skipped ones
                              are not counted)
    """
    if not max_length: max_length = float('inf')

    messages, n, n_skipped, total_length = [], 0, 0, 0
    for message in reversed(items):
        if message.get('role', '') == 'system':
            continue
        elif n_skipped < skip:
            n_skipped += message.get('role', '') == 'user'
            continue
        
        length = estimate_token_budget(message, tokenizer, measure)

        if messages and n >= min_messages and total_length + length > max_length:
            break

        total_length += length
        messages.append(message)

        if message['role'] == 'user':
            n += 1
            if n == max_messages:
                break

    return messages[::-1], total_length