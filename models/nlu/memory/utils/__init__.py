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
    The building blocks of the memories (no `Memory` here, see the package root) :
    - `storage.py`  : the storage layout (scopes, memory directories, `config.json`, the
      append-only logs `get_memory_log`)
    - `turns.py`    : the turns of a session as the memories see them (`is_turn_message`,
      `turn_of`, `answer_of`, `history_before`, ...), its exchanges (a turn with the heard messages
      before it : `group_turns`, `exchanges`, `exchange_of`), the text of a message (`message_text`) and
      its length in tokens (`TokenCounter`)
    - `task.py`     : `MemoryTask`, the base of the background LLM calls of the memories (model,
      language, `prompt_version`, the greedy `infer` call)
    - `classifier.py`   : `Question` (the closed question a memory asks on each turn), `Decision`
      (its answer on one turn) and `Classifier` (asks it to the LLM, with the common frame)
    - `segmenter.py`    : `Segmenter` (the pure topic split of a session, with hysteresis) and
      `Boundary` (a closed segment), wired to the events by `SegmentMemory`
    - `summarizer.py`   : `Summarizer` (asks the LLM the chained summaries of blocks of turns,
      with the common frame) and `Summary`, the producer of the `SummaryMemory`
    - `state.py`    : `StateSlot` (a slot of the current state), `StateTracker` (asks the LLM how the
      latest exchange changes the state) and `StateUpdate`, the producer of the `StateMemory`
    - `query.py`    : the retrieval query of a turn (`query_text`, its vector `query_vector`), shared by the
      memories searching by embedding
    - `embedding.py`    : the embedder of those memories (`resolve_embedder`, `embedder_key`), the
      embeddings of a query / a batch (`embed_query`, `embed_texts`), their derived vector index
      (`open_vector_index`, `text_hash`)
    - `dates`   : calendar dates at their precision, time zones, relative dates (pure) — the
      module `models.nlu.dates`, re-exported here
    - `units.py`    : the consolidation units of a background writer (`Unit`, `ExcerptTurn`, the
      excerpt rendering, the split of a long segment)
"""

from ... import dates
from .storage import (
    SESSION_SCOPE, CONVERSATION_SCOPE, MEMORY_DIR, CONFIG_FILE, get_memory_dir, get_memory_path,
    get_memory_log, has_memory, load_config, save_config
)
from .turns import (
    CHARS_PER_TOKEN, DEFAULT_AGENT, TokenCounter, is_heard, is_turn_message, turn_messages, last_turn_message, turn_of,
    answer_of, history_before, group_turns, exchange_key, exchanges, exchange_of, waits_for_turn, trailing_heard, message_get,
    message_text, turn_agent, turn_user, last_user_name, last_user_metadata
)
from .task import GREEDY, MemoryTask
from .classifier import Question, Decision, Classifier
from .segmenter import Segmenter, Boundary, SEGMENT, SESSION, TOPIC, MAX_TURNS
from .summarizer import Summarizer, Summary
from .state import CLEAR, DEFAULT_SLOTS, StateSlot, StateUpdate, StateTracker, get_slots
from .query import query_text, query_messages, query_vector, query_words, is_short_query
from .embedding import (
    SCORE_DECIMALS, resolve_embedder, embedder_key, embed_query, embed_texts, open_vector_index, text_hash
)
from .units import Unit, ExcerptTurn, message_speaker, render_excerpt, unit_messages, split_unit, unit_id
