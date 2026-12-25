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

""" Tests for ``models.nlu.memory.utils.classifier`` : ``Question``, ``Decision`` and ``Classifier``.

The classifier **classifies, it never writes** : it asks the ``Question`` of a memory (the common
frame — system prompt + exchange — then the text of the question, defined by the memory) and maps
the single-character answer to the decided values ; an unparseable answer yields the question's
``default`` (the bias : ``pin`` in doubt, no ``new_topic``). The joint question of
``SessionMemory`` keeps the v0 write-gate answers (``1`` .. ``4``), and every prompt is
**byte-identical** to the v0 templates (``_v0_prompts.py``). It runs as a separate ``infer`` call on
a fresh, never-persisted ``Conversation`` with ``memory = None`` : these kwargs are observed through
a :class:`FakeModel`.
"""

import pytest

from utils.text import elide, format_text
from models.nlu.conversations import Conversation, Message
from models.nlu.memory import DEFAULT_AGENT, Classifier, Decision, Question, SegmentMemory, SessionMemory, WorkingMemory

from .._helpers import T0, open_session, user_turn
from ._v0_prompts import V0_SYSTEM_FORMAT, V0_FORMAT

PIN, NEW_TOPIC, JOINT = WorkingMemory.question, SegmentMemory.question, SessionMemory.question


class FakeModel:
    """ `BaseLLM` stand-in : `infer` records its call and returns a canned answer — a `dict`
        `{classifier_question : answer}` answers each question on its own """
    def __init__(self, answer = '1', *, name = 'fake-llm', lang = 'fr', guided = False, fail = False):
        self.answer = answer
        self.name   = name
        self.lang   = lang
        self.fail   = fail
        self.model  = type('Runtime', (), {'supports_guided_decoding' : guided})()
        self.calls  = []

    def infer(self, text, ** kwargs):
        self.calls.append((text, kwargs))
        if self.fail: raise RuntimeError('LLM failure (test)')
        if isinstance(self.answer, dict): return {'predicted' : self.answer[kwargs['classifier_question']]}
        return {'predicted' : self.answer}

def _msg(role, text):
    return Message(role = role, content = text, time = T0)

def _history(n):
    """ `n` turns : `u0`, `a0`, ..., `u{n-1}`, `a{n-1}` """
    messages = []
    for i in range(n): messages += [_msg('user', 'u{}'.format(i)), _msg('assistant', 'a{}'.format(i))]
    return messages


# --- Question ----------------------------------------------------------------------

@pytest.mark.parametrize('text, expected', [
    ('1', ('1', True)),
    ('2', ('2', True)),
    ('3', ('3', True)),
    ('4', ('4', True)),
    ('Answer: 3.', ('3', True)),                  # the first answer character wins
    ('4 then 1', ('4', True)),
    ('9', ('2', False)),                          # out of the answer space : the default
    ('', ('2', False)),
    (None, ('2', False)),
])
def test_parse_joint(text, expected):
    assert JOINT.parse(text) == expected

@pytest.mark.parametrize('question, text, expected', [
    (PIN, '1', ('1', True)),
    (PIN, 'Answer: 0.', ('0', True)),
    (PIN, '2', ('1', False)),                     # in doubt : pin
    (NEW_TOPIC, None, ('0', False)),              # in doubt : same topic
])
def test_parse_binary(question, text, expected):
    assert question.parse(text) == expected

def test_builtin_questions():
    assert PIN.keys == ('pin',) and NEW_TOPIC.keys == ('new_topic',)
    assert JOINT.keys == ('pin', 'new_topic')
    assert JOINT.answers['1'] == {'pin' : False, 'new_topic' : False}
    assert JOINT.answers['4'] == {'pin' : True, 'new_topic' : True}
    # the biases of the v0 gate : in doubt, pin and same topic
    assert JOINT.answers[JOINT.default] == {'pin' : True, 'new_topic' : False}
    assert PIN.answers[PIN.default] == {'pin' : True}
    assert NEW_TOPIC.answers[NEW_TOPIC.default] == {'new_topic' : False}
    assert NEW_TOPIC.requires_history and not PIN.requires_history and not JOINT.requires_history

def test_invalid_questions_raise():
    with pytest.raises(ValueError):
        Question('q', answers = {'yes' : {}}, default = 'yes')     # not a single character
    with pytest.raises(ValueError):
        Question('q', answers = {'1' : {}}, default = '0')         # unknown default


# --- build_context -----------------------------------------------------------------

def test_build_context_keeps_the_last_turns():
    context = Classifier(PIN, context_turns = 2).build_context(_history(4), _msg('user', 'now'), 'answer')

    assert context == {
        'classifier_history'    : [
            {'role' : 'user', 'text' : 'u2', 'user' : None}, {'role' : 'assistant', 'text' : 'a2', 'user' : None},
            {'role' : 'user', 'text' : 'u3', 'user' : None}, {'role' : 'assistant', 'text' : 'a3', 'user' : None}
        ],
        'classifier_user'   : None,
        'text'              : 'now',
        'classifier_answer' : 'answer'
    }

def test_build_context_skips_other_roles_and_handles_dicts():
    history = [
        _msg('system', 'sys'),
        {'role' : 'user', 'content' : [{'type' : 'text', 'text' : 'hi'}, {'type' : 'image', 'image' : 'x.png'}]},
        {'role' : 'tool', 'content' : 'result'},
        {'role' : 'assistant', 'text' : 'hello'}
    ]
    context = Classifier(PIN, context_turns = 5).build_context(history, 'raw query', None)

    assert context['classifier_history'] == [
        {'role' : 'user', 'text' : 'hi', 'user' : None}, {'role' : 'assistant', 'text' : 'hello', 'user' : None}
    ]
    assert context['text'] == 'raw query' and context['classifier_answer'] == ''

def test_build_context_names_the_authors_in_a_room():
    history = [Message(role = 'user', content = 'u', user = 'Nausicaä'), Message(role = 'assistant', content = 'a')]
    message = Message(role = 'user', content = 'now', user = 'Haku')
    dm      = Classifier(PIN).build_context(history, message, 'ok')
    group   = Classifier(PIN).build_context(history, message, 'ok', group = True)

    assert [m['user'] for m in dm['classifier_history']] == [None, None] and dm['classifier_user'] is None
    assert [m['user'] for m in group['classifier_history']] == ['Nausicaä', None] and group['classifier_user'] == 'Haku'

def test_build_context_drops_multimodal_parts_of_the_message():
    message = Message(role = 'user', content = [{'type' : 'text', 'text' : 'look'}, {'type' : 'image', 'image' : 'x.png'}])
    assert Classifier(PIN).build_context([], message, 'ok')['text'] == 'look'


# --- Decision ----------------------------------------------------------------------

def test_decision_record_round_trip():
    decision = Decision(
        message = 'm1', answer = '2', values = {'pin' : True, 'new_topic' : False}, time = T0,
        raw = '2', parsed = True, model = 'fake-llm', prompt_version = 'abc', context = {'text' : 'hi'}
    )
    record = decision.to_record()

    assert record['id'] == 'decision:m1'
    assert 'context' not in record                  # the classifier input is never persisted

    loaded = Decision.from_record({** record, 'future_key' : 1})
    assert loaded.context is None
    assert (loaded.message, loaded.answer, loaded.values, loaded.time, loaded.raw, loaded.model) == (
        'm1', '2', {'pin' : True, 'new_topic' : False}, T0, '2', 'fake-llm'
    )


# --- __call__ ----------------------------------------------------------------------

def test_call_returns_the_decision():
    model   = FakeModel('4')
    message = _msg('user', 'remember my name is Pazu')
    result  = Classifier(JOINT)(model, history = [], message = message, answer = 'noted', now = T0 + 5)

    assert isinstance(result, Decision)
    assert (result.message, result.answer, result.parsed) == (str(message.id), '4', True)
    assert result.values == {'pin' : True, 'new_topic' : True}
    assert (result.time, result.raw, result.model) == (T0 + 5, '4', 'fake-llm')
    assert result.prompt_version == Classifier(JOINT).prompt_version('fr')
    assert result.context['text'] == 'remember my name is Pazu'

def test_call_infer_kwargs():
    model   = FakeModel()
    message = _msg('user', 'hello')
    Classifier(JOINT, max_new_tokens = 1)(model, history = _history(1), message = message, answer = 'hi', now = T0)

    (text, kwargs), = model.calls
    assert text == 'hello'
    assert 'task' not in kwargs and kwargs['lang'] == 'fr' and kwargs['now'] == T0
    # the frame and the question are passed explicitly (no prompt task)
    assert kwargs['system'].startswith('Tu es le module de triage mémoire ' + elide(DEFAULT_AGENT))
    assert kwargs['format'] and kwargs['classifier_agent'] == DEFAULT_AGENT
    assert kwargs['classifier_question'] == 'session'
    assert kwargs['classifier_question_text'] == JOINT.render('fr')
    # a fresh, never-persisted conversation, and never a memory from a classification
    assert isinstance(kwargs['conv'], Conversation) and not kwargs['conv'].is_persisted
    assert kwargs['save'] is False and kwargs['memory'] is None
    assert kwargs['max_new_tokens'] == 1 and kwargs['add_answer_start'] is False
    assert kwargs['reasoning'] is False and kwargs['return_output'] is True
    assert kwargs['classifier_history'] == [{'role' : 'user', 'text' : 'u0', 'user' : None}, {'role' : 'assistant', 'text' : 'a0', 'user' : None}]
    assert kwargs['classifier_answer'] == 'hi'
    assert 'text' not in kwargs and 'possible_answers' not in kwargs

@pytest.mark.parametrize('question', [PIN, NEW_TOPIC, JOINT])
def test_call_uses_guided_decoding_when_supported(question):
    model = FakeModel(guided = True)
    Classifier(question)(model, history = _history(1), message = _msg('user', 'x'), answer = 'y', now = T0)
    assert model.calls[0][1]['possible_answers'] == list(question.answers)

def test_call_lang_priority():
    """ The turn's language first, then the classifier's, then the model's """
    message = _msg('user', 'x')

    model = FakeModel(lang = 'fr')
    Classifier(PIN)(model, history = [], message = message, answer = '', now = T0)
    Classifier(PIN, lang = 'en')(model, history = [], message = message, answer = '', now = T0)
    Classifier(PIN, lang = 'en')(model, history = [], message = message, answer = '', now = T0, lang = 'fr')
    assert [kwargs['lang'] for _, kwargs in model.calls] == ['fr', 'en', 'fr']

@pytest.mark.parametrize('question, values', [
    (JOINT, {'pin' : True, 'new_topic' : False}),
    (PIN, {'pin' : True}),
    (NEW_TOPIC, {'new_topic' : False})
])
def test_call_failure_keeps_the_bias(question, values):
    result = Classifier(question)(FakeModel(fail = True), history = _history(1), message = _msg('user', 'x'), answer = 'y', now = T0)
    assert (result.values, result.parsed, result.raw) == (values, False, None)

def test_call_unparseable_answer_keeps_the_bias():
    result = Classifier(JOINT)(FakeModel('no idea'), history = [], message = _msg('user', 'x'), answer = 'y', now = T0)
    assert (result.values, result.parsed, result.raw) == ({'pin' : True, 'new_topic' : False}, False, 'no idea')

def test_requires_history_skips_the_first_turn():
    model  = FakeModel('1')
    result = Classifier(NEW_TOPIC)(model, history = [], message = _msg('user', 'x'), answer = 'y', now = T0)

    assert model.calls == []
    assert (result.values, result.parsed, result.raw) == ({'new_topic' : False}, True, None)

    Classifier(NEW_TOPIC)(model, history = _history(1), message = _msg('user', 'x'), answer = 'y', now = T0)
    assert len(model.calls) == 1

def test_own_model_overrides_the_conversational_one():
    own, default = FakeModel('3', name = 'small'), FakeModel('1')
    result = Classifier(JOINT, model = own)(default, history = [], message = _msg('user', 'x'), answer = 'y', now = T0)

    assert default.calls == [] and len(own.calls) == 1
    assert (result.values['new_topic'], result.model) == (True, 'small')

def test_job_snapshots_the_turn():
    conv, session = open_session()
    user_turn(session, 'u0', T0)
    turn  = user_turn(session, 'u1', T0 + 1)
    turn.kwargs['lang'] = 'en'
    model = FakeModel('0')

    job = Classifier(PIN).job(turn, model = model)
    # a turn appended afterwards does not leak into the snapshot
    user_turn(session, 'u2', T0 + 2)
    result = job()

    (text, kwargs), = model.calls
    assert text == 'u1' and kwargs['lang'] == 'en' and kwargs['classifier_answer'] == 'answer to u1'
    assert kwargs['classifier_history'] == [
        {'role' : 'user', 'text' : 'u0', 'user' : None}, {'role' : 'assistant', 'text' : 'answer to u0', 'user' : None}
    ]
    assert result.message == str(turn.message.id) and result.time == T0 + 1


# --- prompts : byte-identical to v0 ------------------------------------------------

_EXCHANGES  = {
    'first turn'    : {'classifier_history' : [], 'text' : 'Retiens 4827', 'classifier_answer' : 'Noté !'},
    'with history'  : {
        'classifier_history' : [{'role' : 'user', 'text' : 'u0 '}, {'role' : 'assistant', 'text' : ' a0'}],
        'text' : 'u1', 'classifier_answer' : 'a1'
    },
    'no answer'     : {'classifier_history' : [{'role' : 'user', 'text' : 'u0'}], 'text' : 'u1', 'classifier_answer' : ''}
}

def _render(classifier, context, lang):
    """ `(system, query)` of the classifier on `context`, as `BaseLLM.infer` renders them (the
        query `format` applied by `PromptFormatter.prepare_query`) """
    kwargs = classifier.get_prompt_kwargs(context, lang)
    return kwargs.pop('system'), format_text(kwargs.pop('format'), text = context['text'], ** kwargs)

def _elided(text, lang, agent_name = None):
    """ The one change since v0 : the agent's name elided in French (« d'Assistant », « qu'Assistant ») """
    if lang != 'fr': return text
    name = agent_name or DEFAULT_AGENT
    return text.replace('mémoire de ' + name, 'mémoire ' + elide(name)).replace(
        'consigne que ' + name, 'consigne ' + elide(name, 'que')
    )

def _render_v0(question, context, lang, agent_name = None):
    variables = {** context, 'classifier_question' : question.name}
    if agent_name: variables['classifier_agent_name'] = agent_name
    return (
        _elided(format_text(V0_SYSTEM_FORMAT[lang], ** variables), lang, agent_name),
        _elided(format_text(V0_FORMAT[lang], ** variables), lang, agent_name)
    )

@pytest.mark.parametrize('agent_name', [None, 'Calcifer'])
@pytest.mark.parametrize('exchange', list(_EXCHANGES))
@pytest.mark.parametrize('question', [PIN, NEW_TOPIC, JOINT], ids = lambda q: q.name)
@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_prompts_are_byte_identical_to_v0(lang, question, exchange, agent_name):
    """ The questions moved into their memories, the frame into the classifier : the rendered
        system prompt and query must not move by a single byte (the runs made with the v0
        prompts stay replayable) """
    context = _EXCHANGES[exchange]
    assert _render(Classifier(question, agent_name = agent_name), context, lang) == _render_v0(
        question, context, lang, agent_name
    )

@pytest.mark.parametrize('agent_name', [None, 'Calcifer'])
@pytest.mark.parametrize('question', [PIN, NEW_TOPIC, JOINT], ids = lambda q: q.name)
@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_prompts_through_infer_are_byte_identical_to_v0(make_llm, monkeypatch, lang, question, agent_name):
    """ End to end through `BaseLLM.infer` (default templates, prompt formatter, chat template) :
        the v0 prompt task (registered for the test) and the classifier kwargs render the same
        prompt """
    from models.nlu.prompts import templates

    monkeypatch.setitem(templates._templates, 'v0_turn_classifier', {
        # `system` only had to be truthy : its text is the one of `system_format`
        'system'        : {lang : 'v0'},
        'system_format' : {lang : V0_SYSTEM_FORMAT[lang]},
        'format'        : {lang : V0_FORMAT[lang]}
    })
    llm     = make_llm()
    context = _EXCHANGES['with history']
    common  = {'lang' : lang, 'now' : T0, 'save' : False, 'max_new_tokens' : 1}
    agent   = {'classifier_agent_name' : agent_name} if agent_name else {}

    v0 = llm.infer(
        context['text'], task = 'v0_turn_classifier', conv = Conversation(), classifier_question = question.name,
        ** {k : v for k, v in context.items() if k != 'text'}, ** agent, ** common
    )['prompt']
    v0 = _elided(v0, lang, agent_name)
    new = llm.infer(
        context['text'], conv = Conversation(),
        ** Classifier(question, agent_name = agent_name).get_prompt_kwargs(context, lang), ** common
    )['prompt']

    assert new == v0
    assert (agent_name or DEFAULT_AGENT) in new

@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_prompts_share_the_exchange_prefix(lang):
    """ The exchange is rendered before the question : the questions asked on the same turn share
        it (KV cache reuse), and the joint question renders both at once """
    context = _EXCHANGES['with history']
    pin, new_topic, joint = (_render(Classifier(q), context, lang)[1] for q in (PIN, NEW_TOPIC, JOINT))

    exchange = joint[: joint.index('a1') + len('a1')]
    assert pin.startswith(exchange) and new_topic.startswith(exchange)
    assert pin != new_topic and '0 =' in pin and '0 =' in new_topic and '4 =' in joint

@pytest.mark.parametrize('lang', ['fr', 'en'])
def test_agent_name_is_rendered(lang):
    """ The system prompt, the exchange and the questions name the agent ; `DEFAULT_AGENT` by default """
    context = _EXCHANGES['with history']
    for question in (PIN, NEW_TOPIC, JOINT):
        default = ''.join(_render(Classifier(question), context, lang))
        named   = ''.join(_render(Classifier(question, agent_name = 'Calcifer'), context, lang))
        assert 'Calcifer' not in default and DEFAULT_AGENT not in named and 'Calcifer' in named

def test_question_text_falls_back_to_english():
    assert PIN.get_text('de') == PIN.get_text('en')
    assert Classifier(PIN).get_prompt_kwargs(_EXCHANGES['first turn'], 'de')['system'].startswith('You are')

def test_question_without_text_cannot_be_rendered():
    question = Question('q', answers = {'1' : {}}, default = '1')
    with pytest.raises(ValueError):
        question.render('fr')


# --- prompt_version / config / agent name ------------------------------------------

def test_prompt_version_is_deterministic_and_per_language():
    classifier = Classifier(JOINT)
    assert classifier.prompt_version('en') == classifier.prompt_version('en')
    assert len(classifier.prompt_version('en')) == 12
    assert classifier.prompt_version('en') != classifier.prompt_version('fr')

def test_prompt_version_depends_on_the_question_only():
    """ The digest covers the frame and the question's own text : the questions are versioned
        independently of each other """
    assert Classifier(PIN).prompt_version('fr') != Classifier(JOINT).prompt_version('fr')

    edited = Question('new_topic', answers = NEW_TOPIC.answers, default = NEW_TOPIC.default, text = {'fr' : 'edited'})
    assert Classifier(edited).prompt_version('fr') != Classifier(NEW_TOPIC).prompt_version('fr')
    same   = Question('pin', answers = PIN.answers, default = PIN.default, text = PIN.text)
    assert Classifier(same).prompt_version('fr') == Classifier(PIN).prompt_version('fr')

def test_get_config():
    assert Classifier(JOINT, context_turns = 2, max_new_tokens = 3, lang = 'fr').get_config() == {
        'context_turns' : 2, 'max_new_tokens' : 3, 'model' : None, 'lang' : 'fr', 'agent_name' : None
    }
    assert Classifier(JOINT, model = FakeModel(name = 'small')).get_config()['model'] == 'small'
    assert Classifier(JOINT, model = 'some-model').get_config()['model'] == 'some-model'

def test_agent_name_reaches_the_prompt_kwargs():
    model = FakeModel('0')
    Classifier(PIN, agent_name = 'Calcifer')(model, history = _history(1), message = _msg('user', 'x'), answer = 'y', now = T0)
    Classifier(PIN)(model, history = _history(1), message = _msg('user', 'x'), answer = 'y', now = T0)

    assert [kwargs['classifier_agent'] for _, kwargs in model.calls] == ['Calcifer', DEFAULT_AGENT]
    assert 'Calcifer' in model.calls[0][1]['system'] and 'Calcifer' in model.calls[0][1]['classifier_question_text']

def test_the_agent_of_the_turn_reaches_the_prompt_kwargs():
    """ The `agent` of the turn names the agent, the `agent_name` of the classifier overrides it """
    model = FakeModel('0')
    kwargs = dict(history = _history(1), message = _msg('user', 'x'), answer = 'y', now = T0, agent = 'Totoro')
    Classifier(PIN)(model, ** kwargs)
    Classifier(PIN, agent_name = 'Calcifer')(model, ** kwargs)

    assert [call[1]['classifier_agent'] for call in model.calls] == ['Totoro', 'Calcifer']
    assert 'Totoro' in model.calls[0][1]['system'] and 'Totoro' in model.calls[0][1]['classifier_question_text']

def test_agent_name_changes_the_prompt_version():
    assert Classifier(JOINT, agent_name = 'Calcifer').prompt_version('fr') != Classifier(JOINT).prompt_version('fr')

def test_classifier_prompt_leaves_the_other_prompts_alone(make_llm):
    """ The classifier passes its frame explicitly : no other prompt sees it """
    llm   = make_llm()
    other = llm.infer('Salut', lang = 'fr', conv = Conversation(), save = False, max_new_tokens = 1)['prompt']
    assert 'triage' not in other


