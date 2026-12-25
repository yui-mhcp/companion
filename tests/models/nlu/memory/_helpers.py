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

""" Shared builders for the session-scoped memories test-suite (``MemoryList`` and the ``Memory``
classes ; keras-free, not collected).

- ``open_session`` : a ``Conversation`` + its first ``Session`` (injected time ``T0``)
- ``card_memories`` : the ``MemoryList`` of a ``cards`` memory (its options, a seed), loaded
- ``program`` / ``NOTHING`` / ``REVIEW`` : the scripted replies of the card writer (a program, an empty
  one, a review with nothing to correct)
- ``FakeEmbedder`` : hashed bag of words (texts sharing words are close), recording its calls
- ``call_xml`` : a native tool call, as the fake runtime generates it
- ``FakeClassifier`` : a ``Classifier`` stand-in with scripted decisions (by user text),
  recording its calls
- ``make_memories`` : the ``MemoryList`` of a configuration, **inline** (no executor), each
  classifier replaced by a ``FakeClassifier``
- ``play_turn`` : one complete turn, with the events in the exact order of ``BaseLLM``
- ``close_session`` : the structural close, as ``MemoryManager.close_session`` notifies it
- ``FakeTokenizer`` : whitespace tokenizer (``get_context`` integration)
- ``FakeSummarizer`` : a ``Summarizer`` stand-in (summaries derived from the user texts, scripted
  failures), recording its calls
"""

import zlib

from types import SimpleNamespace
from functools import partial

import numpy as np

from models.nlu.conversations import Conversation
from models.nlu.memory import Decision, QuestionMemory, build_memories
from models.nlu.memory.utils import Summary, history_before


# 2027-01-15 08:00:00 UTC (same reference time as the `conversations` suite)
T0  = 1_800_000_000.0

# `FakeClassifier` scripted values
PIN         = {'pin' : True}
NEW_TOPIC   = {'new_topic' : True}
BOTH        = {'pin' : True, 'new_topic' : True}

# the two shapes of the session memory layer (no classifier unless faked by `make_memories`)
JOINT   = {'session_memory' : {}}
SPLIT   = {'working_memory' : {}, 'segments' : {}}

# the scripted replies of the card writer (after the forced opening of the block)
NOTHING = '# rien a retenir\n```'
REVIEW  = '# rien a corriger\n```'

def open_session(conv_id = 'c1', *, directory = None, now = T0, timezone = None, kind = None):
    """ A new `Conversation` (persisted in the agent `directory` if given, of `kind`) and its first `Session` """
    conv = Conversation(id = conv_id, directory = directory, timezone = timezone, kind = kind)
    session, _ = conv.resolve_session(now)
    return conv, session

class FakeClassifier:
    """
        `Classifier` stand-in : the decided values of a turn are scripted by its user text
        (`values = {text : {'pin' : True, ...}}`, default : every value of the question `False`),
        a text of `fail_on` raises. Every call is recorded (`calls`), so a test can assert the
        classifier input and that a reload never calls it. The snapshot is taken by `job`, like
        the real one
    """
    def __init__(self, question, values = None, *, fail_on = ()):
        self.question   = question
        self.values     = dict(values or {})
        self.fail_on    = set(fail_on)
        self.calls  = []

    def job(self, turn, *, model):
        return partial(
            self, model, history = history_before(turn.session, turn.message),
            message = turn.message, answer = turn.pred, now = turn.now,
            lang = turn.kwargs.get('lang', None)
        )

    def __call__(self, model, *, history, message, answer, now, lang = None):
        self.calls.append({
            'model' : model, 'history' : list(history), 'message' : message, 'answer' : answer,
            'now' : now, 'lang' : lang
        })
        if message.text in self.fail_on: raise RuntimeError('Classifier failure (test)')

        values = {key : False for key in self.question.keys}
        values.update({k : v for k, v in self.values.get(message.text, {}).items() if k in values})
        return Decision(
            message = str(message.id), answer = 'fake', values = values, time = now,
            raw = 'fake', model = 'fake-classifier'
        )

    def get_config(self):
        return {'fake' : True}

def make_memories(conv, session, config = JOINT, *, values = None, fail_on = (), directory = None,
                  executor = None, model = None):
    """
        The `MemoryList` of `config` on `session`, inline unless an `executor` is given, each
        enabled classifier replaced by a `FakeClassifier` scripted with `values`
    """
    memories = build_memories(
        conv, session, config, directory = directory, model = model, executor = executor
    )
    for memory in memories:
        if isinstance(memory, QuestionMemory) and memory.classifier is not None:
            memory.classifier = FakeClassifier(memory.question, values, fail_on = fail_on)
    return memories

def card_memories(model, *, seed = None, conv_id = 'c1', directory = None, memory_dir = None, timezone = None,
                  executor = None, memories = None, kind = None, ** cards):
    """ The loaded `MemoryList` of a `cards` memory (its options `cards`, its `seed`) on a new conversation of the
        agent `directory` (of `kind`, the memories persisted in `memory_dir`) ; `memories` : the other memories of the
        list (`{name : config}`) """
    conv, session = open_session(conv_id, directory = directory, timezone = timezone, kind = kind)
    config = {** (memories or {}), 'cards' : {** ({'seed' : seed} if seed else {}), ** cards}}
    memories = build_memories(conv, session, config, model = model, executor = executor, directory = memory_dir)
    memories.load()
    return memories

def program(* calls):
    """ The reply of a program pass of the card writer (after its forced opening) """
    return '\n'.join(calls) + '\n```'

def play_turn(memories, text, now, *, answer = None, user = 'anna', lang = None, agent = None, is_new_session = False):
    """
        One complete turn on `memories.session`, the events in the order of `BaseLLM` :
        `begin_turn` -> (`session_open`) -> `turn_begin` -> selectors -> user message -> answer
        -> `turn_end` -> `save` -> `end_turn`. Returns the turn, with the selectors (`selectors`)
    """
    session = memories.session
    turn    = SimpleNamespace(
        session = session, message = None, pred = None, now = now,
        kwargs = {k : v for k, v in (('lang', lang), ('agent', agent)) if v}
    )

    memories.begin_turn()
    if is_new_session: memories.emit('session_open', session)
    memories.emit('turn_begin', turn)
    turn.selectors  = memories.get_selectors(turn)
    turn.message    = session.add_message(text = text, role = 'user', user = user, time = now)
    turn.pred       = answer if answer is not None else 'answer to {}'.format(text)
    session.add_message(text = turn.pred, role = 'assistant', time = now)
    memories.emit('turn_end', turn)
    memories.save()
    memories.end_turn()
    return turn

def hear(memories, text, now, *, user = 'pazu'):
    """ A message heard without answer on `memories.session`, the events in the order of `BaseLLM.observe` : the
        message in the session -> `message_heard` -> `save` (out of any turn). Returns the message """
    from models.nlu.conversations import HEARD

    message = memories.session.add_message(text = text, role = 'user', user = user, time = now, metadata = {HEARD : True})
    memories.emit('message_heard', message)
    memories.save()
    return message

def close_session(conv, memories, *, now = None, reason = 'explicit'):
    """ Closes the active session of `conv` and notifies `memories` as the `MemoryManager` does """
    session = conv.close_session(now, reason = reason)
    memories.flush()
    memories.emit('session_close', session)
    memories.close()
    return session

def user_turn(session, text, now):
    """ A minimal completed turn (user message + answer in `session`) for a memory tested alone """
    message = session.add_message(text = text, role = 'user', time = now)
    session.add_message(text = 'answer to {}'.format(text), role = 'assistant', time = now)
    return SimpleNamespace(
        session = session, message = message, pred = 'answer to {}'.format(text), now = now, kwargs = {}
    )

def decision(message, *, time = T0, ** values):
    """ A `Decision` on `message` (a `Message` or an id), e.g. `decision(msg, pin = True)` """
    return Decision(
        message = str(getattr(message, 'id', message)), answer = 'test', values = values, time = time
    )

class FakeTokenizer:
    """ One token per whitespace-separated word """
    def tokenize(self, text):
        return text.split()

class FakeSummarizer:
    """
        `Summarizer` stand-in : the summary of a block is `summary of {user texts}`. A block holding
        a user text of `fail_on` fails (the chain stops there, like the real one) — only once if
        `fail_once` ; a text of `raise_on` makes the whole job raise. Every call is recorded
        (`calls` : the texts of the blocks, the previous summary, the language ; `agents` : the name of
        the agent given to each call)
    """
    def __init__(self, *, fail_on = (), fail_once = False, raise_on = (), truncated = False):
        self.fail_on    = set(fail_on)
        self.fail_once  = fail_once
        self.raise_on   = set(raise_on)
        self.truncated  = truncated
        self.lang   = None
        self.calls  = []
        self.agents = []

    def job(self, blocks, *, model, previous = None, now = None, lang = None, agent = None):
        return partial(
            self.summarize, model, blocks = [list(block) for block in blocks], previous = previous, lang = lang,
            agent = agent
        )

    def summarize(self, model, *, blocks, previous = None, now = None, lang = None, agent = None):
        self.agents.append(agent)
        self.calls.append({
            'blocks' : [[msg.text for msg in block] for block in blocks], 'previous' : previous, 'lang' : lang
        })

        summaries = []
        for block in blocks:
            texts = [msg.text for msg in block if msg.role == 'user']
            if any(text in self.raise_on for text in texts): raise RuntimeError('Summarizer failure (test)')
            failed = [text for text in texts if text in self.fail_on]
            if failed:
                if self.fail_once: self.fail_on.difference_update(failed)
                break

            summaries.append(Summary(
                text = 'summary of ' + ', '.join(texts), model = 'fake-summarizer', prompt_version = 'v0',
                truncated = self.truncated
            ))
        return summaries

    def get_config(self):
        return {'fake' : True}


class FakeEmbedder:
    """ Hashed bag of words (normalized counts), recording the embedded texts. Never copied (a
        configuration holding it is compared by identity, like a model name) """
    name    = 'fake-embedder'
    dim     = 64

    def __init__(self, *, fail = False):
        self.fail   = fail
        self.calls  = []

    @property
    def n_texts(self):
        return sum(len(call) for call in self.calls)

    def __deepcopy__(self, memo):
        return self

    def embed(self, texts, ** kwargs):
        if isinstance(texts, str): texts = [texts]
        self.calls.append(list(texts))
        if self.fail: raise RuntimeError('Embedder failure (test)')

        vectors = np.zeros((len(texts), self.dim), dtype = 'float32')
        for i, text in enumerate(texts):
            for word in text.lower().replace(',', ' ').split():
                vectors[i, zlib.crc32(word.encode()) % self.dim] += 1.
        return vectors / np.maximum(np.linalg.norm(vectors, axis = 1, keepdims = True), 1e-6)

def call_xml(function, ** arguments):
    """ A native tool call of `function`, as generated by the model """
    parameters = ''.join('<parameter={}>\n{}\n</parameter>\n'.format(k, v) for k, v in arguments.items())
    return '<tool_call>\n<function={}>\n{}</function>\n</tool_call>'.format(function, parameters)
