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
    `MemoryList` : the memories of a turn, as a single object (the keras `CallbackList` of the
    memory layer). It is the only memory object the pipeline talks to (`Turn.memories`) :

        emit(name, data)    applies the finished background results, then dispatches the event
                            to every memory (`Memory.on_event`)
        begin_turn()        a turn of the session starts (no result applied out of its events)
        end_turn()          the turn ends : the results finished meanwhile are applied
        after_turn(fn)      `fn` is applied once no turn is in progress (what a memory leaves out of the turns)
        get_selectors(turn) the selectors of the memories, as `context.get_context` kwargs
        get_tools(turn)     the tools of the memories, offered to the model for the turn
        get_content(turn)   the content items the memories add to the user message of the turn
        surface()           the deterministic observation of the memories (evaluation)
        embed_query(...)    the embedding of a retrieval query, computed once per turn and shared
                            by the memories (same embedder, same text : one call per turn)
        flush(hurried)      waits for the background jobs, applies them, persists
        save()              persists the configuration and the memories' data

    An empty list is the memory layer **off** : `emit` does nothing, `get_selectors` returns `{}`,
    `get_tools` and `get_content` `[]` (the baseline prompt is byte-identical), so the pipeline never branches
    on the memory.

    Events : an event emitted while another one is dispatched (e.g. `segment_close`, emitted by
    a memory handling `turn_end`) is queued and dispatched afterwards (FIFO, no re-entrance) : the
    order of the memories in the list does not matter.

    Background jobs (`submit`) — the threading contract :
        - the job (`fn`) runs in a worker and **only** reads the snapshot it was built from (see
          `Classifier.job`) : it calls the LLM and returns a value ;
        - its `callback` is **applied by the list**, under its lock and never during one of its
          turns (`begin_turn` / `end_turn`) : at the next `emit` (or `flush`), at the end of the
          turn, or between two turns by the `applier` as soon as the job finishes — a result is
          used as soon as it is available, never awaited by a turn — in submission order per
          memory (a slow job never delays the results of another memory). A callback submitting
          a new job thus starts a chain that goes on between two turns ;
        - a job that raises is logged, and its callback receives `None` : the memory releases
          what it marked as pending (a job never has to catch its own failures) ;
        - every state mutation and every storage write therefore happens under the list's lock,
          out of the jobs and never concurrently with a turn of the session : the memories need
          no lock (what is shared between conversations has its own, e.g. the `CardStore`).
    The `applier` is a single thread (shared by the lists of a `MemoryManager`) : a worker never
    waits for the list's lock (`flush` holds it while it waits for the jobs). Without `applier`,
    the results finished between two turns wait for the next event. Without executor
    (`memory_workers = 0`), the job runs inline and its callback is dispatched right after the
    current event (unit tests, the keras runtime, the read-only bot command).

    Persistence : `{session_dir}/memory/config.json` (the resolved configuration of the list,
    `get_config`, used to rebuild it for its session close after a restart), each memory
    persisting its own data in its
    sub-directory (`{session_dir}/memory/{name}/`, or `{conv_dir}/memory/{name}/` for a memory
    of scope `conversation` : see `utils/storage.py`). Nothing is written while the session itself
    is not persisted (a session opened by an aborted turn leaves no memory data behind).

    Shared memories : a memory of scope `conversation` may be held by the lists of several
    sessions (one after the other, see `MemoryManager`). The list only **loads** the memories it
    built itself (`fresh`) : a re-used memory keeps its live state.
"""

import os
import logging
import threading
import collections

from functools import partial

from .utils import embed_query, last_turn_message, save_config

logger = logging.getLogger(__name__)

class MemoryList:
    """
        Arguments :
            - memories  : the `Memory` instances (two memories covering each other, e.g.
              `session_memory` and `working_memory`, are rejected)
            - conv / session    : the `Conversation` / `Session` of the memories
            - directory : the memory directory of the session (`None` = in-memory)
            - model     : the conversational model (`Memory.model`, e.g. for the classifiers)
            - executor  : the `concurrent.futures.Executor` running the jobs (`None` = inline)
            - applier   : the single-thread `Executor` applying the results finished between two
              turns (`None` : they wait for the next event)
            - config   : the configuration the list was built from (compared by the
              `MemoryManager` to detect a configuration change) ; `None` = nothing persisted. The
              persisted configuration is the **resolved** one (`get_config`)
            - fresh     : the memories built for this list, the only ones `load` rebuilds from
              their storage (`None` = all of them). A memory not in `fresh` is a live, re-used
              one (a memory of scope `conversation`, see `build_memories`)
    """
    def __init__(self,
                 memories   = (),
                 *,
                 conv   = None,
                 session    = None,
                 directory  = None,
                 model  = None,
                 executor   = None,
                 applier    = None,
                 config = None,
                 fresh  = None
                ):
        self.memories   = list(memories)
        self.conv       = conv
        self.session    = session
        self.directory  = directory
        self.model      = model
        self.executor   = executor
        self.applier    = applier
        self.config     = config

        for i, memory in enumerate(self.memories):
            for other in self.memories[i + 1 :]:
                if isinstance(memory, type(other)) or isinstance(other, type(memory)):
                    raise ValueError('The memories `{}` and `{}` overlap : enable only one of them'.format(
                        memory.name, other.name
                    ))
            memory.attach(self)

        # identities (a memory is not hashable by value)
        self._fresh     = set(id(m) for m in (self.memories if fresh is None else fresh))

        self._lock      = threading.RLock()
        self._queue     = collections.deque()   # (event name, data) | (None, callback)
        self._jobs      = {}                    # {memory : deque([(future, callback), ...])}
        self._dispatching   = False
        self._config_saved  = False
        self._turns     = 0                     # the turns of the session in progress
        self._deferred  = []                    # the callbacks waiting for the end of the turns (`after_turn`)
        self._waking    = False                 # an application is submitted to the `applier`
        self._closed    = False
        self._hurried   = False                 # a hurried `flush` is waiting for the jobs
        # `{(embedder key, text) : vector}` : the query embeddings of the current turn
        self._query_vectors = {}

    @property
    def session_id(self):
        return getattr(self.session, 'id', None)

    @property
    def pending(self):
        """ Number of background jobs not applied yet """
        return sum(len(jobs) for jobs in self._jobs.values())

    @property
    def in_turn(self):
        """ Whether a turn of the session is in progress (`begin_turn` / `end_turn`) """
        return self._turns > 0

    @property
    def hurried(self):
        """ Whether someone waits for the jobs in progress (`flush(hurried = True)`, e.g. the close of the session) : a long
            job that may go on later stops, none is launched """
        return self._hurried

    def __repr__(self):
        return '<MemoryList session={} memories={} pending={}>'.format(
            self.session_id, [m.name for m in self.memories], self.pending
        )

    def __len__(self):
        return len(self.memories)

    def __iter__(self):
        return iter(self.memories)

    def __contains__(self, name):
        return any(memory.name == name for memory in self.memories)

    def __getitem__(self, name):
        for memory in self.memories:
            if memory.name == name: return memory
        raise KeyError(name)

    def get(self, name, default = None):
        return self[name] if name in self else default

    ##############################
    #           Events           #
    ##############################

    def emit(self, name, data = None):
        """ Applies the finished jobs (never waits), then dispatches the event `name` """
        if name == 'event': raise ValueError('`event` is not a valid event name')

        with self._lock:
            if name == 'turn_begin': self._query_vectors = {}
            self._collect(wait = False)
            self._queue.append((name, data))
            self._dispatch()

    def begin_turn(self):
        """ A turn of the session starts : until its `end_turn`, the results are only applied by
            its events """
        with self._lock:
            self._turns += 1

    def end_turn(self):
        """ The turn ends (completed, aborted or failed) : the results finished meanwhile are
            applied now, and the jobs they launch go on between the two turns """
        with self._lock:
            self._turns = max(0, self._turns - 1)
        self._apply_finished()

    def after_turn(self, callback):
        """ `callback()` is applied by the list at the end of the turn in progress, once per turn however many times it is
            given (after the current event without a turn) """
        with self._lock:
            if self._turns:
                if callback not in self._deferred: self._deferred.append(callback)
            else:
                self._queue.append((None, callback))
                self._dispatch()

    def submit(self, memory, fn, callback):
        """ Runs `fn` in the executor (inline without one) ; `callback(result)` is applied by the
            list, in submission order per memory. A failed job is logged and its callback receives
            `None` """
        with self._lock:
            if self.executor is None:
                try:
                    result = fn()
                except Exception:
                    logger.error('A background job of `{}` failed'.format(memory.name), exc_info = True)
                    result = None
                self._queue.append((None, partial(callback, result)))
                self._dispatch()
            else:
                future = self.executor.submit(fn)
                self._jobs.setdefault(memory, collections.deque()).append((future, callback))
                if self.applier is not None: future.add_done_callback(self._wake)

    def flush(self, *, hurried = False):
        """ Waits for the background jobs, applies them (and what they trigger) and persists.
            Called **between** turns only (evaluation target, session close, release). `hurried` : a turn, or
            another conversation, waits for it (see `hurried`) """
        # set out of the lock : the job in progress reads it at once
        self._hurried = hurried
        try:
            with self._lock:
                if self._dispatching:
                    raise RuntimeError('`flush` cannot be called from an event handler')

                while True:
                    self._collect(wait = True)
                    if not self._queue: break
                    self._dispatch()
                self.save()
        finally:
            self._hurried = False
        return self

    def _wake(self, future):
        """ A job finished (on its worker) : its result is applied by the `applier` — the worker
            never waits for the lock, and one application at a time is submitted """
        if self._closed or self._waking: return
        self._waking = True
        try:
            self.applier.submit(self._apply_finished)
        except RuntimeError:
            # the applier is shut down (the manager is closed) : applied by the next event
            self._waking = False

    def _apply_finished(self):
        """ Applies the finished jobs, and those their callbacks launched that finished meanwhile,
            then persists — a no-op during a turn (applied at its end), while dispatching or once
            closed. A raising callback is logged : the rest of the queue goes to the next event """
        with self._lock:
            self._waking = False
            if self._turns or self._dispatching or self._closed: return

            applied = False
            self._queue.extend((None, callback) for callback in self._deferred)
            self._deferred.clear()
            try:
                while True:
                    self._collect(wait = False)
                    if not self._queue: break
                    applied = True
                    self._dispatch()
            except Exception:
                logger.error('A result of the memories of session {} failed to apply'.format(
                    self.session_id
                ), exc_info = True)
            if applied: self.save()

    def _collect(self, *, wait):
        """ Queues the callbacks of the finished jobs, in submission order per memory """
        for memory, jobs in self._jobs.items():
            while jobs:
                future, callback = jobs[0]
                if not wait and not future.done(): break

                jobs.popleft()
                try:
                    result = future.result()
                except Exception:
                    logger.error('A background job of `{}` failed'.format(memory.name), exc_info = True)
                    result = None
                self._queue.append((None, partial(callback, result)))

    def _dispatch(self):
        """ Dispatches the queue (FIFO) ; a no-op when already dispatching (re-entrant `emit`) """
        if self._dispatching: return

        self._dispatching = True
        try:
            while self._queue:
                name, data = self._queue.popleft()
                if name is None:
                    data()
                else:
                    for memory in self.memories: memory.on_event(name, data)
        finally:
            self._dispatching = False

    ##############################
    #      Read face / misc      #
    ##############################

    def get_selectors(self, turn):
        """ The `{'{name}_selector' : config}` kwargs of `context.get_context` (`{}` = none) """
        with self._lock:
            selectors = {}
            for memory in self.memories:
                for name, selector in memory.get_selectors(turn).items():
                    if name in selectors:
                        raise ValueError('Two memories provide the `{}` selector'.format(name))
                    selectors[name] = selector
            return {'{}_selector'.format(name) : selector for name, selector in selectors.items()}

    def get_tools(self, turn):
        """ The `Tool`s of the memories, in list order (`[]` = none) : a tool name is unique """
        with self._lock:
            tools, names = [], set()
            for memory in self.memories:
                for tool in memory.get_tools(turn):
                    if tool.name in names:
                        raise ValueError('Two memories provide the `{}` tool'.format(tool.name))
                    names.add(tool.name)
                    tools.append(tool)
            return tools

    def get_content(self, turn):
        """ The content items the memories add to the user message of the turn, in list order (`[]` = none) """
        with self._lock:
            return [item for memory in self.memories for item in memory.get_content(turn)]

    def embed_query(self, embedder, text, *, key = None):
        """
            The `(1, dim)` embedding of the retrieval query `text` (see `utils.query`), computed
            once per turn : the memories embedding the same text with the same embedder (`key`,
            default : its `name`, else its identity) share one call on the hot path. Reset at
            every `turn_begin`
        """
        if key is None: key = getattr(embedder, 'name', None) or id(embedder)
        with self._lock:
            vector = self._query_vectors.get((key, text), None)
            if vector is None:
                vector = self._query_vectors[(key, text)] = embed_query(embedder, text)
            return vector

    def surface(self):
        """
            Deterministic per-turn observation : the ids, then the memories' surfaces.

            `message` is the user message of the last turn (derived from the session : it stays
            exact whatever the memories) : it is the key everything else is expressed in (the
            pinned ids, the decisions, the segment turns), so an evaluation scorer can relate a
            scenario turn to what the memories did with it
        """
        with self._lock:
            message = last_turn_message(self.session)
            surface = {'session' : self.session_id, 'message' : str(message.id) if message is not None else None}
            for memory in self.memories:
                surface.update(memory.surface())
            return surface

    ##############################
    #    State / storage / misc  #
    ##############################

    def load(self):
        """ Rebuilds the memories built for this list (`fresh`) from their own storage (no LLM
            call) ; a re-used memory keeps its live state """
        with self._lock:
            for memory in self.memories:
                if id(memory) in self._fresh: memory.load()
        return self

    def save(self):
        """
            Persists the configuration (once) and the memories' data. A no-op while the session
            is not persisted : a session opened by an aborted turn leaves nothing behind
        """
        with self._lock:
            if not self.directory or not os.path.isdir(os.path.dirname(self.directory)): return

            if not self._config_saved and self.config is not None:
                save_config(self.directory, self.get_config())
                self._config_saved = True
            for memory in self.memories: memory.save()

    def get_config(self):
        """
            The **resolved** configuration of the list : `{name : memory.get_config()}` (the
            effective kwargs, defaults included), plus the `memory_workers` of the given `config`.
            Persisted by `save` : a session is rebuilt with what it actually used
        """
        config = {memory.name : memory.get_config() for memory in self.memories}
        if self.config is not None and 'memory_workers' in self.config:
            config['memory_workers'] = self.config['memory_workers']
        return config

    def close(self):
        """ Applies and persists the pending jobs (the executor and the applier belong to the
            `MemoryManager`) : nothing is applied between two turns anymore """
        self.flush(hurried = True)
        self._closed = True
