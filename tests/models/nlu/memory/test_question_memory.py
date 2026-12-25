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

""" Tests for ``models.nlu.memory.question_memory`` : the ``QuestionMemory``.

Its ``question`` is asked on ``turn_end`` through the classifier, its ``Decision`` recorded in the
``decisions`` log (keyed by the decided message) and applied (``apply_decision``), then reloaded
from the memory's own storage without asking again.
"""

import os

import pytest

from utils import load_data
from models.nlu.memory import Question, QuestionMemory

from ._helpers import T0, FakeClassifier, open_session, user_turn


_QUESTION = Question('test', answers = {'1' : {'flag' : True}, '0' : {'flag' : False}}, default = '0')

class _Asking(QuestionMemory):
    name        = 'asking'
    question    = _QUESTION

    def __init__(self, * args, ** kwargs):
        super().__init__(* args, ** kwargs)
        self.applied = []

    def apply_decision(self, decision):
        super().apply_decision(decision)
        self.applied.append((decision.message, decision.values['flag']))

def test_a_question_is_required():
    conv, session = open_session()
    with pytest.raises(TypeError):
        QuestionMemory(conv, session)

def test_question_builds_a_classifier():
    conv, session = open_session()

    memory = _Asking(conv, session, classifier = {'context_turns' : 5})
    assert memory.classifier.question is _QUESTION and memory.classifier.context_turns == 5
    assert memory.get_config() == {'classifier' : memory.classifier.get_config()}
    assert memory.recorded_decisions() == [] and memory.last_decision is None

    disabled = _Asking(conv, session, classifier = False)
    assert disabled.classifier is None and disabled.get_config() == {'classifier' : False}
    assert disabled.surface() == {}

def test_turn_end_asks_records_and_applies(tmp_path):
    conv, session = open_session()
    memory = _Asking(conv, session, directory = str(tmp_path))
    memory.classifier = FakeClassifier(_QUESTION, {'flag me' : {'flag' : True}})

    first   = user_turn(session, 'hello', T0)
    memory.on_event('turn_end', first)
    second  = user_turn(session, 'flag me', T0 + 1)
    memory.on_event('turn_end', second)

    assert memory.applied == [(str(first.message.id), False), (str(second.message.id), True)]
    assert [r['message'] for r in memory.decisions] == [str(first.message.id), str(second.message.id)]
    # the classifier sees the session history before the turn, and the answer
    assert [m.text for m in memory.classifier.calls[1]['history']] == ['hello', 'answer to hello']
    assert memory.classifier.calls[1]['answer'] == 'answer to flag me'

    assert memory.surface() == {
        'flag' : {'message' : str(second.message.id), 'value' : True, 'parsed' : True}
    }

    memory.save()
    assert len(load_data(os.path.join(str(tmp_path), 'decisions', 'data.jsonl'))) == 2

def test_a_decision_is_recorded_once(tmp_path):
    """ The `decisions` log is keyed by the decided message : a decision received twice (e.g. a
        replayed turn) is recorded once """
    conv, session = open_session()
    memory = _Asking(conv, session, directory = str(tmp_path))
    memory.classifier = FakeClassifier(_QUESTION)
    turn   = user_turn(session, 'hello', T0)

    for _ in range(2): memory.on_event('turn_end', turn)
    memory.save()

    assert len(memory.decisions) == 1
    assert len(load_data(os.path.join(str(tmp_path), 'decisions', 'data.jsonl'))) == 1

def test_load_reads_the_own_decisions_without_asking(tmp_path):
    conv, session = open_session()
    memory = _Asking(conv, session, directory = str(tmp_path))
    memory.classifier = FakeClassifier(_QUESTION, {'flag me' : {'flag' : True}})
    turn   = user_turn(session, 'flag me', T0)
    memory.on_event('turn_end', turn)
    memory.save()

    reloaded = _Asking(conv, session, directory = str(tmp_path))
    reloaded.classifier = FakeClassifier(_QUESTION)
    reloaded.load()

    assert reloaded.classifier.calls == []
    assert reloaded.last_decision.message == str(turn.message.id)
    assert [d.values for d in reloaded.recorded_decisions()] == [{'flag' : True}]

def test_no_question_without_classifier():
    conv, session = open_session()
    memory = _Asking(conv, session, classifier = False)
    memory.on_event('turn_end', user_turn(session, 'hello', T0))
    assert memory.applied == [] and len(memory.decisions) == 0

def test_a_memory_without_question_rejects_a_classifier():
    """ Only a `QuestionMemory` takes a `classifier` (it was silently ignored before) """
    from models.nlu.memory import build_memories

    conv, session = open_session()
    with pytest.raises(TypeError):
        build_memories(conv, session, {'summaries' : {'classifier' : {}, 'summarizer' : False}})

def test_the_question_is_asked_once_by_a_combined_memory():
    """ `SessionMemory(WorkingMemory, SegmentMemory)` : `QuestionMemory` is once in its MRO """
    from models.nlu.memory import SessionMemory

    conv, session = open_session()
    memory = SessionMemory(conv, session)
    memory.classifier = FakeClassifier(SessionMemory.question)
    memory.on_event('turn_end', user_turn(session, 'hello', T0))

    assert SessionMemory.__mro__.count(QuestionMemory) == 1
    assert len(memory.classifier.calls) == 1 and len(memory.decisions) == 1
