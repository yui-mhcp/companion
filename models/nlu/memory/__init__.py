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
    Memory systems of the agent.

    The structure (conversation -> session -> message, `models.nlu.conversations`) says *where /
    when* ; the memories decide *what* a turn sees of the past.

    Layout : the package root holds the framework and the memories (the `Memory` subclasses),
    the sub-packages their building blocks.
    - `Memory` (`base_memory.py`)   : the common interface (events `on_{name}`, optional hooks,
      selectors, services of the list, append-only logs)
    - `QuestionMemory` (`question_memory.py`)   : a `Memory` asking a closed `Question` on every
      completed turn (its `Decision`s recorded, then applied)
    - `MemoryList` (`memory_list.py`)   : the memories of a turn as one object (event dispatch,
      background jobs, selectors, surface), hooked on `BaseLLM` through `Turn.memories`
    - `MemoryManager` (`memory_manager.py`) : the registry `BaseLLM` holds ; resolves
      `infer(memory = ...)` and caches one `MemoryList` per session
    - `admission.py`    : the admission of a turn by the memories (a refusal, an occupant to close and hand over first)
    - `WorkingMemory` (`working_memory.py`)  : the scratchpad of pinned messages (session scope)
    - `SegmentMemory` (`segment_memory.py`)  : the topic segments of a session (session scope)
    - `SessionMemory` (`session_memory.py`) : working memory + segments with a single (joint)
      question per turn
    - `SummaryMemory` (`summary_memory.py`) : the compressed history of a session (summaries of
      the folded part + raw window), fed by the `Summarizer` (session scope)
    - `EpisodicMemory` (`episodic_memory.py`) : the recall of the past exchanges (raw turns +
      the summaries received through the `summary` event), retrieved by embedding at each turn
      and rendered as the "memories" block (conversation scope : one instance per conversation,
      see `MemoryManager`)
    - `StateMemory` (`state_memory.py`) : the current state of the conversation (a few slots where
      the last value wins : where the agent and the user are, what they do), updated by the `StateTracker` after each
      turn and rendered with the age of each value (conversation scope)
    - `CardMemory` (`card_memory.py`)   : the memory cards of the agent (`cards/` : its store,
      shared by the conversations of the agent, its read face and its background writer)
    - `cards/`  : the building blocks of the memory cards (data model, store, special cards, the
      rendering of the read face, the writer's API, review loop and prompts) and the two faces of
      `CardMemory` (`CardMemoryReader`, `CardMemoryWriter`)
    - `utils/`  : the storage layout, the turns of a session, `Question` / `Decision` /
      `Classifier`, the `Segmenter`, the `Summarizer`, the retrieval query and the embeddings, the
      calendar `dates` and the consolidation `units` of a background writer

    Registry : every `Memory` subclass with a `name` defined in a module of the package root is
    registered here (`get_memory_class`) : a configuration enables it by its name (see
    `MemoryManager`). Adding a memory = dropping its module at the root. The base classes have no
    `name` : they are never registered.

    This package re-exports the whole public API of its modules : import from here.
"""

from utils.generic_utils import import_submodules

from .utils import (
    SESSION_SCOPE, CONVERSATION_SCOPE, get_memory_dir, get_memory_path, get_memory_log, has_memory,
    load_config, DEFAULT_AGENT, Question, Decision, Classifier, Segmenter, Boundary, Summarizer, Summary
)
from .admission import ConversationBusy, HandoverFailed, MemoryAdmissionError, Occupant
from .base_memory import Memory
from .question_memory import QuestionMemory
from .memory_list import MemoryList
from .memory_manager import DEFAULT_CONFIG, MemoryManager, build_memories, memory_entries, merge_config, resolve_config

# `{Memory.name : class}` : the memories a configuration can enable (filled by the scan below)
_memories   = {}

def register_memory(cls):
    """ Registers the `Memory` class `cls` under its `name` (idempotent, a name is unique) """
    if not cls.name:
        raise ValueError('A registered memory needs a `name` : {}'.format(cls))
    if _memories.get(cls.name, cls) is not cls:
        raise ValueError('Two memories are named `{}` : {} and {}'.format(cls.name, _memories[cls.name], cls))

    _memories[cls.name] = cls
    return cls

def get_memory_class(name):
    """ The registered `Memory` class named `name` """
    if name not in _memories:
        raise ValueError('Unknown memory `{}` (expected one of {})'.format(name, list(_memories)))
    return _memories[name]

def get_memory_names():
    return list(_memories)

_globals = {}
for _module in import_submodules(__package__, filter_fn = lambda name: name.endswith('.py')):
    for _name, _value in vars(_module).items():
        if isinstance(_value, type) and issubclass(_value, Memory) and _value.name:
            _globals[_name] = register_memory(_value)

globals().update(_globals)
del _globals
