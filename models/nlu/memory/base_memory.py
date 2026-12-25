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
    `Memory` : the common interface of the memories of the agent.

    The structure (conversation -> session -> message) says *where / when* ; the memories
    decide *what* a turn sees of the past. A memory **reacts to events** and may contribute a
    selector, nothing else :
        - **events** (`on_event(name, data)`, dispatched by the `MemoryList` to `on_{name}`). The
          lifecycle events are emitted by the pipeline (`BaseLLM`, `MemoryManager`) :
            session_open(session)   a session is opened by the resolution of the turn
            turn_begin(turn)        start of a turn, before the context selection
            turn_end(turn)          end of a **completed** turn : the answer is in the session,
                                    which is persisted (never emitted for an aborted turn)
            message_heard(message)  a message heard by the agent without being addressed to it
                                    (`BaseLLM.observe`) : in the session and persisted, out of any
                                    turn. Never a turn : it joins the exchange of the next one
            session_close(session)  the session is closed (`session.end` / `session.reason`)
            session_closed(session) the close is complete : every job of the session applied and
                                    persisted, those launched by `session_close` included
            handover(session)       the conversation hands the agent over to another one (its last
                                    session, closed) : the jobs it launches are applied before the
                                    other conversation is admitted (`MemoryManager.handover`)
          and the memories emit their own facts (`emit`), e.g. `segment_close(Boundary)` ;
        - a **read** face : `get_selectors(turn)` returns `{selector name : selector config}`,
          added to the `context.get_context` kwargs (e.g. `{'working_memory' : {...}}`),
          `get_tools(turn)` the `Tool`s the model may call during the turn (e.g. `read` of the
          `cards` memory), and `get_content(turn)` the items added to the user message of the turn
          (e.g. the mention of an attached document) ;
        - a **state scope** (`scope`) : the lifetime of its state — `session` (created at the
          session opening, destroyed at its closing) or `conversation` (**one instance per
          conversation**, shared by the lists of its successive sessions : it follows the session
          through `attach`, and receives the events of every session — `session_open` /
          `session_close` then mean "a session of the conversation opens / closes"). What is
          shared between conversations is keyed by agent directory (see `MemoryManager`).
    A memory asking a closed question on every completed turn is a `QuestionMemory`.

    Each memory **owns its storage** (`directory`, its own sub-directory of the memory directory
    of its scope, see `utils/storage.py`) and its reconstruction (`load`), which **only reads its
    own storage** : a memory never depends on the state nor on the records of another one (a
    memory can be enabled / disabled on its own), and no decision is ever re-derived from a
    configuration. Its storage is made of append-only logs (`open_log` in `__init__`,
    `{directory}/{log name}/data.jsonl`), read from the disk when opened and all flushed by `save`.

    Before a turn, the class of each configured memory may **admit** it (`admit`, see `admission.py`) :
    refuse it, or ask that another conversation be closed first.

    Hooks : the lifecycle handlers (`on_session_open`, `on_turn_begin`, `on_turn_end`, `on_message_heard`,
    `on_session_close`, `on_session_closed`, `on_handover`) and `get_selectors`, `get_tools`, `get_content`, `load`, `surface`, `get_config` are **optional
    hooks**, no-op by default (`save` persists the logs) : a memory only overrides the ones it uses. They are not
    abstract (no memory uses them all), and they are defined here because the memories are
    **cooperative** (e.g. `SessionMemory(WorkingMemory, SegmentMemory)`) : every override **calls
    `super()`**, and this base terminates the chain.
    The handlers of the events emitted by the memories (e.g. `on_segment_close`, `on_summary`) are
    not hooks : they are looked up by name (`on_event`), and do not call `super()`. Hence two
    mixins of a combined memory must not handle the same emitted event.

    Threading : the handlers and the callbacks of the jobs run under the lock of the `MemoryList`,
    out of the jobs, and no callback is applied during a turn of the session : a memory needs no
    lock. Its state is never rolled back : before the commit of a turn, the events only apply
    facts of the turns already finished. A memory of scope `conversation` needs no lock either :
    the sessions of a conversation are closed sequentially (see `MemoryManager`), so two lists
    never hold it at the same time.
"""

import os
import logging

from .utils import SESSION_SCOPE, embed_query, get_memory_log

logger = logging.getLogger(__name__)

class Memory:
    """
        Arguments :
            - conv      : the `Conversation`
            - session   : the `Session` (for a `conversation`-scoped memory : the session it is
              built for, then the current one, see `attach`)
            - directory : where the memory persists its data (`None` = in-memory)
    """
    name    = None
    scope   = SESSION_SCOPE
    # the options of the memory that belong to the agent (`a.b` : nested) : a level of a configuration (a kind of
    # conversation, a conversation, see `MemoryManager`) never changes them
    agent_options   = ()

    def __init__(self, conv, session, *, directory = None):
        self.conv       = conv
        self.session    = session
        self.directory  = directory
        # the `MemoryList` holding this memory (set by `attach`) : provides `emit` / `submit` / `model`
        self.memories   = None
        # `{name : log}` : the logs opened by the memory (`open_log`), persisted by `save`
        self._logs      = {}

    @property
    def model(self):
        """ The conversational model (the agent), `None` outside of a `MemoryList` """
        return self.memories.model if self.memories is not None else None

    def __repr__(self):
        return '<{} session={}>'.format(self.__class__.__name__, getattr(self.session, 'id', None))

    def attach(self, memories):
        """
            Attaches the memory to the `MemoryList` `memories` (its services : `emit`, `submit`,
            `model`), to its session and to its `Conversation`. A `session`-scoped memory is
            attached once ; a `conversation`-scoped one is re-attached to the list of every new
            session — and follows the `Conversation` object, which is re-created when the
            `ConversationManager` evicts then reloads it
        """
        self.memories = memories
        if memories.conv is not None:       self.conv = memories.conv
        if memories.session is not None:    self.session = memories.session

    def get_path(self, name):
        return os.path.join(self.directory, name) if self.directory else None

    def get_session(self, session_id):
        """ The session `session_id` of the conversation : the current one, else a closed one (`None`
            if unknown) """
        if self.session is not None and str(session_id) == str(self.session.id): return self.session
        return self.conv.get_session(session_id)

    def open_log(self, name):
        """
            Opens the append-only log `name` of the memory (`{directory}/{name}/data.jsonl`,
            in-memory without `directory`), read from the disk (see `utils.storage.get_memory_log`).
            Called in `__init__` : the log is then persisted by `save`, and read by `load`
        """
        log = self._logs[name] = get_memory_log(self.get_path(name))
        return log

    ##############################
    #           Events           #
    ##############################

    def on_event(self, name, data = None):
        """ Dispatches the event `name` to the `on_{name}` handler, if the memory defines one """
        handler = getattr(self, 'on_' + name, None)
        if handler is not None: handler(data)

    def on_session_open(self, session):
        """ Hook : the session is opened (the memory has just been created, on an empty session) """

    def on_turn_begin(self, turn):
        """ Hook : start of a turn, before the context selection (hot path : no LLM, no storage) """

    def on_turn_end(self, turn):
        """ Hook : end of a completed turn (the answer is in the session) """

    def on_message_heard(self, message):
        """ Hook : a message heard without being addressed to the agent is added to the session (out of any turn) """

    def on_session_close(self, session):
        """ Hook : the session is closed (`session.end` / `session.reason` are set) """

    def on_session_closed(self, session):
        """ Hook : the close of the session is complete (its jobs applied and persisted) — never submit a job here """

    def on_handover(self, session):
        """ Hook : the conversation hands the agent over to another one (`session` : its last session, closed) — the jobs
            launched here are applied before the other conversation is admitted """

    ##############################
    #          Read face         #
    ##############################

    def get_selectors(self, turn):
        """ Hook : the selectors to add to the context selection, `{selector name : config}` """
        return {}

    def get_tools(self, turn):
        """ Hook : the `Tool`s the model may call during the turn (hot path : no LLM, no storage) """
        return []

    def get_content(self, turn):
        """ Hook : the content items (`{'type' : …, 'text' : …}`) the memory adds to the user message of the turn,
            e.g. the mention of an attached document — persisted with the message, rendered by their `text` for
            a model that does not support their type. An item rendering an attachment of the turn names it (`file` :
            its path among the `attachments`) : the message no longer lists it among its `attachments` """
        return []

    ##############################
    #   Services (`MemoryList`)  #
    ##############################

    def emit(self, name, data = None):
        """ Emits an event to every memory of the list (dispatched after the current one) """
        if self.memories is not None: self.memories.emit(name, data)

    def embed_query(self, embedder, text, *, key = None):
        """ The `(1, dim)` embedding of a retrieval query, shared by the memories of the list
            for the current turn (see `MemoryList.embed_query`) """
        if self.memories is not None: return self.memories.embed_query(embedder, text, key = key)
        return embed_query(embedder, text)

    def submit(self, fn, callback):
        """ Runs `fn` (a worker : it must only read a snapshot) ; `callback(result)` is applied
            by the `MemoryList`, in submission order — with `None` if `fn` failed """
        if self.memories is not None:
            self.memories.submit(self, fn, callback)
            return

        try:
            result = fn()
        except Exception:
            logger.error('A background job of `{}` failed'.format(self.name), exc_info = True)
            result = None
        callback(result)

    ##############################
    #    State / storage / misc  #
    ##############################

    @classmethod
    def admit(cls, conv, config, *, now, participant = None):
        """
            Hook (class level, before the session of the turn is resolved) : whether the memory configured with `config`
            (its kwargs) admits a turn of `participant` (the stable id of its user, `None` if unknown) in `conv` at the
            time `now`. Returns `None` (admitted) or an `admission.Occupant` to close first ; raises a
            `MemoryAdmissionError` to refuse the turn
        """
        return None

    @classmethod
    def occupant(cls, conv, config):
        """ Hook (class level, read only) : the `admission.Occupant` holding the resource of the agent the memory
            configured with `config` would ask a turn of `conv` to close first, `None` when free or held by `conv` """
        return None

    @classmethod
    def serial_admission(cls, conv, config):
        """ Hook (class level) : whether the admission of a turn of `conv` by the memory configured with `config` must be
            atomic with the resolution of its session, for its agent (e.g. a memory holding the agent for one
            conversation at a time : another conversation admitted meanwhile would see no active session yet) """
        return False

    @classmethod
    def vacate(cls, conv, config):
        """ Hook (class level) : `conv` holds a resource of the agent (an `admission.Occupant`) while its last session is
            closed and its memories have nothing left to complete : the memory configured with `config` frees it """

    @classmethod
    def release_directory(cls, directory):
        """ Hook (class level) : forgets what the memory keeps open for the agent `directory` (its registries of stores,
            persisted first) — the agent directory is about to be removed (e.g. the temporary agent of a scenario) """

    @classmethod
    def declared_kwargs(cls, kwargs, conv):
        """ Hook (class level) : the kwargs of the memory in `conv` completed by what its agent declared (e.g. the
            families of cards of the tools of the agent), applied to the resolved configuration of every entry point
            (`MemoryManager.config_for`) — `kwargs` itself is never mutated """
        return kwargs

    @classmethod
    def declare_families(cls, directory, families):
        """ Hook (class level) : the families of cards the tools of a turn declare to the agent `directory` (`[{name,
            ...}]`, see `tools.inner.tool_families`). Whether something changed """
        return False

    def load(self):
        """
            Hook : rebuilds the state from the session and the memory's **own** storage (its logs,
            read from the disk when opened) — never calls the LLM. Called once, on a freshly
            built memory (see `MemoryList.load`)
        """

    def save(self):
        """ Persists the logs (no-op when `directory` is `None`) ; an override persisting another
            storage (e.g. an index) calls `super()` """
        for log in self._logs.values(): log.save_data()

    def surface(self):
        """ Hook : the deterministic observation of the memory (evaluation surface) """
        return {}

    def get_config(self):
        """
            Hook : the **resolved** kwargs of the memory (defaults included), persisted in the
            `config.json` of the session and used to rebuild it : a memory taking kwargs returns
            them all
        """
        return {}
