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

""" Tests for ``models.nlu.memory.utils.summarizer`` : ``Summarizer`` and ``Summary``.

The summarizer **summarizes, it never writes** : it renders a block of turns (``render_block``)
in the common frame (system prompt, previous summary as context, excerpt, instructions) and asks the
model, on a fresh, never-persisted ``Conversation`` with ``memory = None`` and no reasoning (the
kwargs are observed through a :class:`FakeModel`). The summaries of several blocks are **chained**
(each receives the previous one) ; it never raises : the chain stops at the first failure.
"""


from utils.text import format_text
from models.nlu.conversations import Conversation, Message
from models.nlu.memory import DEFAULT_AGENT, Summarizer, Summary
from models.nlu.memory.utils import summarizer as summarizer_module

from .._helpers import T0


class FakeModel:
    """ `BaseLLM` stand-in : `infer` records its call and answers `answers` in order (then
        `summary {n}`) ; an excerpt containing a text of `fail_on` raises. The number of generated
        tokens is reported like `BaseLLM` does (the metadata of the answer in the output session) """
    def __init__(self, answers = (), *, fail_on = (), n_tokens = 10, name = 'fake-llm', lang = 'fr'):
        self.answers    = list(answers)
        self.fail_on    = set(fail_on)
        self.n_tokens   = n_tokens
        self.name   = name
        self.lang   = lang
        self.calls  = []

    def infer(self, text, ** kwargs):
        self.calls.append((text, kwargs))
        if any(fail in text for fail in self.fail_on): raise RuntimeError('LLM failure (test)')

        answer  = self.answers.pop(0) if self.answers else 'summary {}'.format(len(self.calls))
        return {'predicted' : answer, 'n_output_tokens' : self.n_tokens}

def _msg(role, text, *, user = None, time = T0):
    return Message(role = role, content = text, user = user, time = time)

def _block(* texts, start = 0):
    """ A block of turns : `u`, `answer to u` for each text """
    messages = []
    for i, text in enumerate(texts):
        messages += [_msg('user', text, time = T0 + start + i), _msg('assistant', 'answer to ' + text, time = T0 + start + i)]
    return messages


# --- rendering ---------------------------------------------------------------------

def test_render_block():
    summarizer = Summarizer(agent_name = 'Calcifer')
    messages   = [
        _msg('user', 'Salut'), _msg('assistant', 'Coucou !'), _msg('user', 'Moi aussi', user = 'Anna'),
        _msg('assistant', '  '), _msg('system', 'ignored')
    ]

    assert summarizer.render_block(messages, 'fr') == 'Utilisateur : Salut\nCalcifer : Coucou !\nAnna : Moi aussi'
    assert summarizer.render_block(messages[:2], 'en') == 'User: Salut\nCalcifer: Coucou !'

def test_render_block_drops_the_reasoning():
    answer = Message(role = 'assistant', content = [
        {'type' : 'reasoning', 'text' : 'hidden'}, {'type' : 'text', 'text' : 'visible'}
    ])
    assert Summarizer().render_block([answer], 'en') == DEFAULT_AGENT + ': visible'
    # the agent of the turn names the speaker, the `agent_name` of the summarizer overrides it
    assert Summarizer().render_block([answer], 'en', agent = 'Totoro') == 'Totoro: visible'
    assert Summarizer(agent_name = 'Calcifer').render_block([answer], 'en', agent = 'Totoro') == 'Calcifer: visible'

def test_the_format_renders_the_previous_summary_and_the_instructions():
    kwargs = Summarizer().get_prompt_kwargs('Avant : le code est JC-215.', 'fr')
    frame  = kwargs.pop('format')
    query  = format_text(frame, text = 'Utilisateur : Salut', ** kwargs)

    assert query.startswith('Résumé de la partie précédente')
    assert 'Avant : le code est JC-215.' in query and 'Extrait à résumer :\nUtilisateur : Salut' in query
    assert query.endswith('Réponds uniquement par le résumé.')
    # no previous summary : no context section
    assert format_text(frame, text = 'x', summarizer_previous = '').startswith('Extrait à résumer')


def test_extra_instructions_close_the_instructions():
    """ The `instructions` of an agent : appended to the frame's, in the language of the call """
    instructions = {'fr' : '- Note aussi le ton.', 'en' : '- Also note the tone.'}
    summarizer   = Summarizer(instructions = instructions)
    for lang in ('fr', 'en'):
        kwargs = summarizer.get_prompt_kwargs(None, lang)
        frame  = kwargs.pop('format')
        query  = format_text(frame, text = 'x', ** kwargs)
        base   = format_text(frame, text = 'x', ** {** kwargs, 'summarizer_instructions' : ''})

        lines, base_lines = query.split('\n'), base.split('\n')
        # the frame unchanged, the extra line right before its last one (the answer format)
        assert lines[-2] == instructions[lang] and lines[:-2] + lines[-1:] == base_lines
    # a plain `str` : whatever the language
    assert Summarizer(instructions = '- x').get_prompt_kwargs(None, 'en')['summarizer_instructions'] == '- x'
    assert Summarizer().get_prompt_kwargs(None, 'fr')['summarizer_instructions'] == ''

def test_extra_instructions_are_part_of_the_prompt_version():
    base = Summarizer()
    assert Summarizer(instructions = {'fr' : '- a'}).prompt_version('fr') != base.prompt_version('fr')
    # the frame alone : an empty option is no option
    assert Summarizer(instructions = None).prompt_version('fr') == base.prompt_version('fr')
    assert Summarizer(instructions = '').prompt_version('fr') == base.prompt_version('fr')
    assert Summarizer(instructions = {'fr' : '- a'}).get_config()['instructions'] == {'fr' : '- a'}


# --- call --------------------------------------------------------------------------

def test_call_kwargs():
    model   = FakeModel(['Résumé.'])
    summary = Summarizer(agent_name = 'Calcifer').summarize(model, blocks = [_block('a', 'b')], lang = 'fr')[0]

    text, kwargs = model.calls[0]
    assert text == 'Utilisateur : a\nCalcifer : answer to a\nUtilisateur : b\nCalcifer : answer to b'
    assert isinstance(kwargs['conv'], Conversation) and kwargs['save'] is False and kwargs['memory'] is None
    assert kwargs['reasoning'] is False and kwargs['max_new_tokens'] == 512
    assert kwargs['add_answer_start'] is False and kwargs['lang'] == 'fr'
    assert 'Calcifer' in kwargs['system'] and kwargs['summarizer_previous'] == ''
    # the injectable time of the call : the last message of the block
    assert kwargs['now'] == T0 + 1

    assert summary == Summary(
        text = 'Résumé.', model = 'fake-llm', prompt_version = Summarizer(agent_name = 'Calcifer').prompt_version('fr')
    )

def test_language_fallback():
    model = FakeModel(lang = 'en')
    Summarizer().summarize(model, blocks = [_block('a')])
    Summarizer(lang = 'fr').summarize(model, blocks = [_block('a')])
    assert [kwargs['lang'] for _, kwargs in model.calls] == ['en', 'fr']

def test_summaries_are_chained():
    model     = FakeModel(['first', 'second'])
    summaries = Summarizer().summarize(model, blocks = [_block('a'), _block('b', start = 1)], previous = 'zero')

    assert [s.text for s in summaries] == ['first', 'second']
    assert [kwargs['summarizer_previous'] for _, kwargs in model.calls] == ['zero', 'first']

def test_the_chain_stops_at_the_first_failure():
    model     = FakeModel(fail_on = {'b'})
    summaries = Summarizer().summarize(model, blocks = [_block('a'), _block('b'), _block('c')])
    assert len(summaries) == 1 and len(model.calls) == 2

def test_empty_answer_is_a_failure():
    assert Summarizer().summarize(FakeModel(['  ']), blocks = [_block('a')]) == []
    # an empty excerpt is never asked
    model = FakeModel()
    assert Summarizer()(model, messages = [_msg('assistant', ' ')]) is None and model.calls == []

def test_truncation_is_flagged():
    summary = Summarizer(max_new_tokens = 10)(FakeModel(n_tokens = 10), messages = _block('a'))
    assert summary.truncated
    assert not Summarizer(max_new_tokens = 10)(FakeModel(n_tokens = 9), messages = _block('a')).truncated

def test_unknown_token_count_is_not_a_truncation():
    model = FakeModel()
    model.infer = lambda text, ** kwargs: {'predicted' : 'ok'}
    assert Summarizer()(model, messages = _block('a')) == Summary(
        text = 'ok', model = 'fake-llm', prompt_version = Summarizer().prompt_version('fr')
    )

def test_job_is_a_snapshot():
    model = FakeModel()
    block = _block('a')
    job   = Summarizer().job([block], model = model, previous = 'p', lang = 'en')
    block.append(_msg('user', 'late'))

    summaries = job()
    assert len(summaries) == 1 and 'late' not in model.calls[0][0]
    assert model.calls[0][1]['summarizer_previous'] == 'p' and model.calls[0][1]['lang'] == 'en'

def test_own_model():
    own = FakeModel(['mine'], name = 'own')
    summaries = Summarizer(model = own).summarize(FakeModel(), blocks = [_block('a')])
    assert summaries[0].text == 'mine' and summaries[0].model == 'own'


# --- prompt version / config -------------------------------------------------------

def test_prompt_version():
    assert Summarizer().prompt_version('fr') == Summarizer().prompt_version('fr')
    assert Summarizer().prompt_version('fr') != Summarizer().prompt_version('en')
    assert Summarizer().prompt_version('fr') != Summarizer(agent_name = 'Calcifer').prompt_version('fr')

def test_get_config():
    assert Summarizer(max_new_tokens = 256, lang = 'fr').get_config() == {
        'max_new_tokens' : 256, 'model' : None, 'lang' : 'fr', 'agent_name' : None, 'instructions' : None
    }

def test_frames_exist_in_both_languages():
    for frame in (summarizer_module._SYSTEM, summarizer_module._FORMAT, summarizer_module._USER):
        assert set(frame) == {'fr', 'en'}
