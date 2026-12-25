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

""" `CardWriter` on a fake LLM : the shown cards (pinned, named, nearest by embedding from `min_score` and
within `margin`, budgets), the default `user` / identity cards committed at their first need, the passes of
the review loop through `BaseLLM.infer` (one assistant message continued by the outputs and the leads), a block
cut by `max_new_tokens` (continued, or not without statement), the budgets of the prompt and of the loop, and
the record of a `WriteResult` """

import pytest

from utils.text import format_text
from models.nlu.memory.cards import AGENT, CardStore, CardWriter, WriteResult
from models.nlu.memory.cards.writer.writer import ANSWER_START

from .._helpers import CharCounter, KeywordEmbedder, indexed, seeded_store, unicode_tool_llm, unit

@pytest.fixture
def llm(tool_llm):
    return tool_llm

@pytest.fixture
def unicode_llm(make_llm):
    """ Every character of the prompts is decoded : the prompts are compared whole """
    return unicode_tool_llm('fr')

def _commit(store, result):
    return store.commit(result.operations, unit = result.unit, t = 1., base = result.base, prompts = result.prompts)

def _prompts(llm):
    """ The decoded prompt of each pass """
    return [llm.tokenizer.decode(list(call['inputs'][0])) for call in llm.model.calls]

##############################
#        Shown cards         #
##############################

def test_shown_cards():
    store = seeded_store((AGENT, 'Totoro'), ('user', 'anna'), ('jiji', 'le chat'), ('potager', 'le jardin'), ('velo', 'le velo'), ('japon', 'le japon'))
    embedder = indexed(store)

    texts   = ('Mon velo est cassé.', 'Oh non.', 'Et mon jardin a besoin d eau.')
    context = CardWriter(max_shown = 2).context(unit(* texts), store, embedder = embedder)
    assert context.shown == [AGENT, 'user', 'velo', 'potager']   # pinned, named, then nearest
    assert '[topic]\n- japon — le japon' in context.index and '- agent' not in context.index
    assert context.cards == '\n\n'.join(context.rendered[name] for name in context.shown)

    # the neighbours by embedding (the named card excluded) and their scores ; shown from `min_score`
    assert list(context.neighbours) == ['potager', 'japon'] and context.neighbours['potager'] > 0.99
    assert all(isinstance(score, float) for score in context.neighbours.values())
    context = CardWriter(max_shown = 3, min_score = 0.9).context(unit(* texts), store, embedder = embedder)
    assert context.shown == [AGENT, 'user', 'velo', 'potager'] and len(context.neighbours) == 3
    context = CardWriter(max_shown = 3, min_score = None, margin = None).context(unit(* texts), store, embedder = embedder)
    assert len(context.shown) == 5
    # `margin` : only the neighbours close to the nearest one (`potager`), whatever `min_score`
    context = CardWriter(max_shown = 3, min_score = None).context(unit(* texts), store, embedder = embedder)
    assert context.shown == [AGENT, 'user', 'velo', 'potager']
    # the budget of the shown cards ; the cards to show given explicitly (the pinned ones added)
    assert CardWriter(max_shown = 6, max_shown_tokens = 0).context(unit('Mon velo'), store).shown == [AGENT, 'user']
    assert CardWriter().context(unit('x'), store, shown = ['japon', 'absent']).shown == [AGENT, 'user', 'japon']

def test_the_default_user_card_is_created_at_its_first_need(llm):
    store   = seeded_store((AGENT, 'Totoro'))
    writer  = CardWriter()
    context = writer.context(unit('Je suis infirmière.'), store)
    assert context.shown == [AGENT, 'user'] and context.state.cards['user'].version == 0

    llm.model.reply_text = ['edit("user", old=None, new="- Infirmiere.", evidence=[T1])\n```', '# rien a corriger\n```']
    result = writer.run(context, llm)
    assert _commit(store, result) == ([], [])
    assert store.get('user').content == '- Infirmiere.' and store.get('user').version == 1

def test_the_default_identity_card_is_created_at_its_first_need(llm):
    """ No identity card yet : it is shown empty under the slug of the agent's name, and an `edit` of the
        agent (its turn in evidence, a `reason`) creates it at the commit """
    store   = seeded_store(('user', 'anna'))
    writer  = CardWriter()
    context = writer.context(unit('Tu aimes la pluie ?', 'Oui, j adore la pluie.', agent = 'Totoro'), store)
    assert context.shown == [AGENT, 'user'] and context.rendered[AGENT].startswith('### totoro (agent) — ')

    llm.model.reply_text = [
        'edit("totoro", old=None, new="- Adore la pluie.", evidence=[T2], reason="elle le dit")\n```', '# rien a corriger\n```'
    ]
    result = writer.run(context, llm)
    assert [op.op for op in result.accepted] == ['edit'] and _commit(store, result) == ([], [])
    card = store.get(AGENT)
    assert (card.content, card.kind, card.version) == ('- Adore la pluie.', 'agent', 1)

##############################
#      The review loop       #
##############################

def test_the_passes_of_the_review_loop(unicode_llm):
    """ The program is forced, then each pass continues the same assistant message : the blocks, their
        ```output and the lead of the review """
    writer  = CardWriter()
    context = writer.context(unit('Je suis infirmière.'), seeded_store(('user', 'anna')))
    blocks  = ['edit("user", old="- absent.", new="x", evidence=[T1])\n```', 'edit("user", old=None, new="- Infirmiere.", evidence=[T1])\n```']
    unicode_llm.model.reply_text = list(blocks)
    result  = writer.run(context, unicode_llm)
    prompts = _prompts(unicode_llm)
    assert len(prompts) == len(result.rounds) == 2

    assert prompts[0].endswith(ANSWER_START)
    head = prompts[0][: -len(ANSWER_START)]
    assert prompts[1] == head + ANSWER_START + blocks[0] + '\n```output\n' + result.rounds[0]['output'] + '\n```\n' + context.prompts.review_start
    # the program pass : the system frame and the query of the writer
    kwargs = writer.prompt_kwargs(context)
    assert kwargs['system'] in head and context.excerpt in head and kwargs['writer_cards'] in head

def test_the_writer_renders_its_own_api_section(llm):
    writer  = CardWriter()
    context = writer.context(unit('Bonjour'), seeded_store(('user', 'anna')))
    llm.model.reply_text = ['# rien a retenir\n```', '# rien a corriger\n```']
    result  = writer.run(context, llm)

    prompt = _prompts(llm)[0]
    assert '```python\ndef write(' in prompt and 'def before(' in prompt
    assert len(llm.model.calls) == 1 and len(result.rounds) == 1    # an empty program is never reviewed

def test_the_review_loop_executes_at_most_max_rounds_blocks(llm):
    writer  = CardWriter(max_rounds = 3)
    context = writer.context(unit('Bonjour'), seeded_store(('user', 'anna')))
    failing = 'edit("user", old="- absent.", new="x", evidence=[T1])\n```'
    llm.model.reply_text = [failing] * 4
    result  = writer.run(context, llm)
    assert len(llm.model.calls) == 3 and len(result.rounds) == 3
    assert [r['output'] is None for r in result.rounds] == [False, False, True]
    with pytest.raises(ValueError): CardWriter(max_rounds = 0)

def test_a_review_raising_a_point_to_check_is_reviewed(llm):
    writer  = CardWriter(max_rounds = 3)
    program = 'edit("user", old=None, new="- Infirmiere.", evidence=[T1])\n```'
    llm.model.reply_text = [program, 'edit("user", old=None, new="- Partie hier.", evidence=[T1])\n```', '# rien a corriger\n```']
    result  = writer.run(writer.context(unit('Bonjour'), seeded_store(('user', 'anna'))), llm)
    # the review wrote a relative date : its output is shown, then reviewed
    assert len(llm.model.calls) == 3 and len(result.rounds) == 3 and '⚠' in result.rounds[1]['output']

    llm.model.calls.clear()
    llm.model.reply_text = [program, 'edit("user", old=None, new="- Travaille de nuit.", evidence=[T1])\n```', 'never generated']
    result  = writer.run(writer.context(unit('Bonjour'), seeded_store(('user', 'anna'))), llm)
    assert len(llm.model.calls) == 2 and len(result.rounds) == 2      # a successful review raising nothing ends the loop

def test_a_block_cut_by_the_budget_is_continued(llm):
    """ The program is cut by `max_new_tokens` : its complete statements are applied, the next block
        continues it after its last processed message, and the whole program is reviewed once """
    writer  = CardWriter()
    context = writer.context(unit('Je suis infirmière.', 'Super !', 'J habite a Lyon.'), seeded_store(('user', 'anna')))
    llm.model.reply_text = [
        '# T1 : infirmiere -> user\nedit("user", old=None, new="- Infirmiere.", evidence=[T1])\n# T3 : Lyon -> user\nedit("user", old=None, new="- Habi',
        'edit("user", old=None, new="- Habite a Lyon.", evidence=[T3])\n```',
        '# rien a corriger\n```'
    ]
    result  = writer.run(context, llm)
    assert result.truncated and len(llm.model.calls) == 3 and len(result.rounds) == 3
    assert [op.args['new'] for op in result.accepted] == ['- Infirmiere.', '- Habite a Lyon.']

    prompts = context.prompts
    cut, rest, review = result.rounds
    assert cut['truncated'] and cut['dropped'] == 'edit("user", old=None, new="- Habi' and 'truncated' not in rest
    assert prompts.message('truncated_resume', turn = 'T1') in cut['output'] and prompts.message('truncated_dropped') in cut['output']
    # the continuation is reviewed with the cut part : both statements, the changes since the program
    assert '+ - Infirmiere.' in rest['output'] and '+ - Habite a Lyon.' in rest['output']
    assert review['output'] is None and _prompts(llm)[1].endswith(prompts.continue_start)

def test_a_cut_block_without_statement_is_never_continued(llm):
    writer  = CardWriter()
    context = writer.context(unit('Je suis infirmière.'), seeded_store(('user', 'anna')))
    llm.model.reply_text = ['# T1 : Anna est infirmiere, elle travaille de nuit\nedit("user", old=None, new="- Infir']
    result  = writer.run(context, llm)
    assert result.truncated and len(llm.model.calls) == 1 and len(result.rounds) == 1
    assert not result.operations and result.rounds[0]['output'] is None

def test_a_review_over_the_budget_keeps_the_program(llm):
    """ The prompt of a review exceeds the budget of the model : the unit keeps its program """
    writer  = CardWriter()
    program = 'edit("user", old=None, new="- Infirmiere.", evidence=[T1])\n```'
    llm.model.reply_text = [program, '# rien a corriger\n```']
    writer.run(writer.context(unit('Je suis infirmière.'), seeded_store(('user', 'anna'))), llm)
    llm._max_input_length = len(llm.model.calls[0]['inputs'][0])

    llm.model.reply_text = [program, 'never generated']
    llm.model.calls.clear()
    result  = writer.run(writer.context(unit('Je suis infirmière.'), seeded_store(('user', 'anna'))), llm)
    assert len(llm.model.calls) == 1 and result.budget_stopped and result.to_record()['budget_stopped']
    assert [op.op for op in result.accepted] == ['edit'] and len(result.rounds) == 1 and not result.truncated

@pytest.mark.parametrize('closed', [True, False])
def test_a_plain_string_is_read_as_an_f_string(llm, closed):
    """ A forgotten `f` : the date of the field is computed, in a closed block as in a block cut by the
        budget (continued) ; another field stays literal """
    writer  = CardWriter()
    context = writer.context(unit('Je pars le mois prochain.'), seeded_store(('user', 'anna')))
    program = 'edit("user", old=None, new="- Part en {after(T1, \'mois\')} ({inconnu}).", evidence=[T1])\n'
    llm.model.reply_text = (
        [program + '```', '# rien a corriger\n```'] if closed else [program, '# fin du programme\n```', '# rien a corriger\n```']
    )
    result  = writer.run(context, llm)
    assert result.truncated == (not closed)
    assert [op.args['new'] for op in result.accepted] == ['- Part en 2026-11 ({inconnu}).']

##############################
#        The result          #
##############################

def test_the_record_of_a_result(llm):
    writer  = CardWriter()
    context = writer.context(unit('Je suis infirmière.'), seeded_store(('user', 'anna')))
    llm.model.reply_text = ['edit("user", old=None, new="- Infirmiere.", evidence=[T1])\n```', '# rien a corriger\n```']
    result  = writer.run(context, llm)

    record = result.to_record()
    assert record['id'] == 'write:c/s/m1' and record['unit'] == 'c/s/m1' and record['lang'] == 'fr'
    assert record['shown'] == {AGENT : 0, 'user' : 1} and record['prompt_version'] == writer.prompt_version(context.prompts)
    # the live objects are never recorded, the optional fields only when set
    assert not {'base', 'prompts', 'budget_stopped', 'trimmed'} & set(record)
    assert result.base is context.state and result.prompts is context.prompts

    restored = WriteResult.from_record(record)
    assert restored.to_record() == record and restored.base is None and restored.accepted[0].op == 'edit'

##############################
#     The prompt budget      #
##############################

def _budget_context(store, budget, ** kwargs):
    return CardWriter(** kwargs).context(
        unit('Mon velo est cassé.', 'Oh non.', 'Et mon jardin a besoin d eau.'), store, embedder = KeywordEmbedder(),
        budget = budget, counter = CharCounter()
    )

def _indexed_store(n_others = 0):
    cards = [(AGENT, 'Totoro'), ('user', 'anna'), ('velo', 'le velo'), ('potager', 'le jardin')]
    store = seeded_store(* cards + [('carte-{:02d}'.format(i), 'une carte de bruit numero {}'.format(i)) for i in range(n_others)])
    indexed(store)
    return store

def test_the_prompt_within_its_budget_is_unchanged():
    store = _indexed_store()
    full  = _budget_context(store, None)
    fit   = _budget_context(store, 10 ** 6)
    assert (fit.shown, fit.index, fit.cards, fit.trimmed) == (full.shown, full.index, full.cards, {})

def test_the_shown_cards_are_dropped_first_then_the_oldest_index_entries():
    store = _indexed_store(n_others = 30)
    full  = _budget_context(store, None, max_shown = 2)
    assert full.shown == [AGENT, 'user', 'velo', 'potager']

    # just under the full cost : the last shown card goes, the index is intact
    prompts = full.prompts
    fixed   = sum(len(t) for t in (format_text(prompts.system, ** full.variables), prompts.tools, prompts.query, full.agenda, full.excerpt)) + 600
    fit     = _budget_context(store, fixed + len(full.index) + len(full.cards) - 1, max_shown = 2)
    assert fit.shown == [AGENT, 'user', 'velo'] and fit.index == full.index and fit.trimmed == {'cards' : ['potager']}

    # far under : every non-pinned shown card goes, then the index keeps the whole entries that fit
    fit = _budget_context(store, fixed + 200, max_shown = 2)
    assert fit.shown == [AGENT, 'user'] and fit.trimmed['cards'] == ['velo', 'potager'] and fit.trimmed['index'] > 0
    assert fit.index.endswith(prompts.message('index_omitted', n = fit.trimmed['index'])) and len(fit.index) < len(full.index)

    # the whole entries that fit, never a part of one : here 300 characters for the index
    fit     = _budget_context(store, fixed + len(fit.cards) + 300, max_shown = 2)
    entries = [line for line in fit.index.split('\n') if line.startswith('- ')]
    assert 0 < len(entries) == 32 - fit.trimmed['index'] and all(line in full.index.split('\n') for line in entries)
    assert len(fit.index) <= 300

def test_the_budget_is_derived_from_the_model():
    class _Model:
        max_input_length = 8192
        max_seq_len = None
    # the first review : the program (`max_new_tokens` 1536) and its output (`feedback_tokens` 1024)
    assert CardWriter().prompt_budget(_Model()) == 8192 - 1536 - 1024
    assert CardWriter(review_tokens = 1000).prompt_budget(_Model()) == 7192
    # its generation within `max_seq_len` too (12288 : no bound tighter than the forward)
    _Model.max_seq_len = 12288
    assert CardWriter().prompt_budget(_Model()) == 8192 - 1536 - 1024
    # chunked prefill : the prompt is bound by `max_seq_len` only
    _Model.max_input_length = 12288
    assert CardWriter().prompt_budget(_Model()) == 12288 - 2 * 1536 - 1024
    _Model.max_input_length, _Model.max_seq_len = None, None
    assert CardWriter().prompt_budget(_Model()) is None

##############################
#           Views            #
##############################

def _long_store():
    """ `velo` : 8 lines, those about the garden in the middle ; `velo-pieces` its child (pointed) """
    store = CardStore(None)
    lines = ['- Ligne {} sur le velo bleu.'.format(i) for i in range(3)] + ['- Le velo reste dans le jardin.', '- Le jardin est loin.'] + \
            ['- Ligne {} sur le velo rouge.'.format(i) for i in range(2)] + ['- Pieces : fiche velo-pieces.']
    store.seed([
        {'name' : AGENT, 'description' : 'Totoro'}, {'name' : 'user', 'description' : 'anna'},
        {'name' : 'velo', 'description' : 'le velo', 'content' : '\n'.join(lines)},
    ])
    store.seed([{'name' : 'velo-pieces', 'description' : 'les pieces', 'content' : '- Un pneu.', 'parent' : 'velo'}])
    indexed(store)
    return store

def test_a_long_card_is_shown_by_its_view():
    store   = _long_store()
    writer  = CardWriter(view_tokens = 90, max_shown = 3, min_score = None, margin = None)
    context = writer.context(unit('Mon jardin a besoin d eau.'), store, embedder = KeywordEmbedder(), counter = CharCounter())
    assert 'velo' in context.shown and context.partial['velo'] == 5
    rendered = context.rendered['velo']
    # the lines nearest to the unit and the pointer to its child, in card order, then the marker
    assert '- Le velo reste dans le jardin.' in rendered and '- Pieces : fiche velo-pieces.' in rendered
    assert '- Ligne 0 sur le velo bleu.' not in rendered
    assert rendered.endswith(context.prompts.message('hidden_lines', n = 5))
    # the toolkit : `edit` accepted, `write` refused on the card shown by its view
    api = writer.toolkit(context)
    assert api.is_visible('velo') and not api.is_whole('velo') and api.is_whole('user')
    # without view : the card shown whole
    whole = CardWriter(view_tokens = None, max_shown = 3, min_score = None, margin = None).context(
        unit('Mon jardin a besoin d eau.'), store, embedder = KeywordEmbedder(), counter = CharCounter()
    )
    assert whole.partial == {} and '- Ligne 0 sur le velo bleu.' in whole.rendered['velo']

def test_a_card_shown_by_its_view_in_the_record(llm):
    store   = _long_store()
    writer  = CardWriter(view_tokens = 90, max_shown = 3, min_score = None, margin = None)
    context = writer.context(unit('Mon jardin a besoin d eau.'), store, embedder = KeywordEmbedder(), counter = CharCounter())
    llm.model.reply_text = [
        'edit("velo", old=None, new="- Arrose le jardin.", evidence=[T1])\nwrite("velo", "x", "- y", evidence=[T1])\n```',
        '# rien a corriger\n```'
    ]
    result = writer.run(context, llm)
    assert [op.error for op in result.operations] == [None, 'unseen_write']
    assert result.operations[0].warnings == ['partial_card'] and result.partial == {'velo' : 5}
    assert result.to_record()['partial'] == {'velo' : 5}

##############################
#          Anchors           #
##############################

def _anchored_store():
    """ `user` : two lines and the pointers to its two children """
    store = CardStore(None)
    store.seed([
        {'name' : AGENT, 'description' : 'Totoro'},
        {'name' : 'user', 'description' : 'anna', 'content' : '\n'.join([
            '- Ligne 0 sur le velo bleu.', '- Velo : fiche user-velo.', '- Jardin : fiche user-jardin.', '- Le jardin est loin.'
        ])}
    ])
    store.seed([
        {'name' : 'user-velo', 'description' : 'son velo', 'content' : '- Un pneu.', 'parent' : 'user'},
        {'name' : 'user-jardin', 'description' : 'son jardin', 'content' : '- Des tomates.', 'parent' : 'user'}
    ])
    indexed(store)
    return store

def _anchored(writer, store):
    return writer.context(unit('Mon jardin a besoin d eau.'), store, embedder = KeywordEmbedder(), counter = CharCounter())

def test_an_anchor_without_its_pointers():
    """ The index lists the children : the pointers of an anchor are not shown, a `write` on it is `unseen_write` """
    store = _anchored_store()
    whole = _anchored(CardWriter(), store)
    assert 'user' not in whole.partial and '- Velo : fiche user-velo.' in whole.rendered['user']

    writer  = CardWriter(anchor_pointers = False)
    context = _anchored(writer, store)
    rendered = context.rendered['user']
    assert 'fiche user-' not in rendered and '- Le jardin est loin.' in rendered and context.partial['user'] == 2
    assert rendered.endswith(context.prompts.hidden_pointers.format(n = 2))
    assert '- user-velo — son velo' in context.index
    api = writer.toolkit(context)
    assert api.is_visible('user') and not api.is_whole('user')
    # what « same prompt » means : the anchors are part of it
    assert writer.prompt_version(context.prompts) != CardWriter().prompt_version(context.prompts)
    assert CardWriter().get_config() == CardWriter(anchor_pointers = True).get_config()

def test_an_anchor_within_its_budget():
    """ Beyond `anchor_tokens`, an anchor is shown by its view : its lines nearest to the unit """
    store   = _anchored_store()
    context = _anchored(CardWriter(anchor_pointers = False, anchor_tokens = len('- Le jardin est loin.')), store)
    rendered = context.rendered['user']
    assert '- Le jardin est loin.' in rendered and '- Ligne 0 sur le velo bleu.' not in rendered
    assert context.partial['user'] == 3 and rendered.split('\n')[-2 :] == [
        context.prompts.message('hidden_lines', n = 1), context.prompts.hidden_pointers.format(n = 2)
    ]
    # with its pointers : kept first, then the nearest lines
    context = _anchored(CardWriter(anchor_tokens = len('- Velo : fiche user-velo.\n- Jardin : fiche user-jardin.')), store)
    assert context.partial['user'] == 2 and 'fiche user-velo' in context.rendered['user']
    assert context.rendered['user'].endswith(context.prompts.message('hidden_lines', n = 2))

def test_the_index_trimmed_by_relevance():
    """ With `index_relevance`, the index trimmed by `fit` keeps the entries nearest to the unit, not the most recent """
    store = _indexed_store(n_others = 30)
    store.seed([{'name' : 'jiji', 'description' : 'le chat', 'content' : '- Le chat dort.'}], t = 0.)
    indexed(store)
    def context(budget, ** kwargs):
        return CardWriter(max_shown = 0, ** kwargs).context(
            unit('Le chat dort sur le canape.', 'Il est mignon.'), store, embedder = KeywordEmbedder(), budget = budget,
            counter = CharCounter()
        )
    full    = context(None, index_relevance = True)
    assert full.index_order[0] == 'jiji' and context(None).index_order == []
    prompts = full.prompts
    fixed   = sum(len(t) for t in (
        format_text(prompts.system, ** full.variables), prompts.tools, prompts.query, full.agenda, full.excerpt
    )) + 600
    budget  = fixed + len(full.cards) + 200
    recent, relevant = context(budget), context(budget, index_relevance = True)
    assert 'jiji' not in recent.index and recent.index.endswith(prompts.message('index_omitted', n = recent.trimmed['index']))
    assert '- jiji — le chat' in relevant.index
    assert relevant.index.endswith(prompts.message('index_omitted_other', n = relevant.trimmed['index']))

def test_the_agenda_within_its_past_days():
    """ With `agenda_past`, the agenda of the pass shows the entries to come and the recent past ones, the older ones
        counted by a closing line ; without it, every planned entry (the default prompt unchanged) """
    store = CardStore(None)
    store.seed(agenda = [
        {'when' : '2020-01-01', 'text' : 'Vieux concert.'},
        {'when' : '2026-01-01', 'text' : 'Ancien diner.'},
        {'when' : '2099-01-01', 'text' : 'Voyage lointain.'}
    ], t = 0.)
    full = CardWriter().context(unit('Bonjour.'), store)
    assert all(text in full.agenda for text in ('Vieux concert.', 'Ancien diner.', 'Voyage lointain.'))

    writer  = CardWriter(agenda_past = 7)
    context = writer.context(unit('Bonjour.'), store)
    assert 'Voyage lointain.' in context.agenda and 'Vieux concert.' not in context.agenda
    assert context.agenda.endswith(context.prompts.agenda_hidden.format(n = 2))
    # what « same prompt » means : the window is part of it
    assert writer.prompt_version(context.prompts) != CardWriter().prompt_version(context.prompts)
    assert writer.get_config()['agenda_past'] == 7 and 'agenda_past' not in CardWriter().get_config()
