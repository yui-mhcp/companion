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

""" `CardLens`, a writing pass owning a family of cards (a fake lens : the family `lens-x`, the texts of a test
template) — the main writer blind to the family (its prompt byte-identical to the one of a store without it, its
writes `owned`, at the commit too), the scope of the lens (its family only, its tools, the parent of its sub-cards),
the prompts of a template (its texts, its languages, the registered tasks), the context of the lens (its root created
at its first need, its index and its cards, its blocks : the diff of the main pass derived from the journal without
the groups, the pinned cards read-only, the budget) and its result (keyed `{unit}~{lens}`, its record). """

from dataclasses import replace

import pytest

from utils.text import format_text
from models.nlu.prompts import set_template
from models.nlu.memory.cards import (
    AGENT, OWNED, CardFamily, CardLens, CardScope, CardStore, CardToolkit, CardWriter, Grouping, base_state, get_prompts
)
from models.nlu.memory.cards import scope as scope_module
from models.nlu.memory.cards.writer.lens import LENS_TOOLS, MESSAGES
from models.nlu.memory.cards.writer.prompts import TEMPLATE_KEYS
from models.nlu.memory.cards.writer.toolkit import tool_classes

from .._helpers import (
    LENS_TEMPLATE, PROMPTS, T, CharCounter, card, codes, errors, indexed, run, seeded_store, state, text, toolkit, unicode_tool_llm, unit
)

FAMILY  = CardFamily('lens-x', kind = 'relation', description = 'la famille de test')

def _lens(** kwargs):
    return CardLens(** {'name' : 'x', 'template' : LENS_TEMPLATE, 'family' : FAMILY, ** kwargs})

def _unit(id, * texts, ** kwargs):
    return replace(unit(* texts, ** kwargs), id = id)

def _main(store, unit_, code, *, cap = None):
    """ The main pass of `unit_` : the program `code` run on the state of `store`, committed (the themes of a root
        over `cap` characters grouped) """
    api = toolkit(base_state(store, 'anna', PROMPTS), unit_)
    round_ = run(api, code)
    assert not errors(round_), errors(round_)
    grouping = Grouping(count = CharCounter().count_text, cap = lambda c: cap if c.parent is None else None)
    store.commit(api.accepted, unit = unit_.id, t = T, base = api.base, prompts = PROMPTS, grouping = grouping)
    return api

def _store(* cards):
    store = CardStore(None)
    store.seed(list(cards), t = T - 100)
    return store

def _family_store(* extra):
    """ A store of the main cards, plus the cards of the family `lens-x` (`extra`) """
    return seeded_store(
        (AGENT, 'Totoro'), ('user', 'anna'), ('velo', 'le velo bleu'), ('potager', 'le jardin'), * extra
    )

##############################
#    The main writer blind   #
##############################

@pytest.fixture
def unicode_llms(make_llm):
    return unicode_tool_llm('fr'), unicode_tool_llm('fr')

def _prompts(llm):
    return [llm.tokenizer.decode(list(call['inputs'][0])) for call in llm.model.calls]

def test_the_main_prompt_ignores_the_family(unicode_llms):
    """ The family in the store : the prompt of the main writer hiding it is byte-identical to the one of the
        store without it — its index, its cards (the name `lens x` in the excerpt, the nearest lines), its
        neighbours, its tools """
    texts   = ('Mon velo est cassé, lens x le sait.', 'Oh non.', 'Et mon jardin a besoin d eau.')
    plain   = _family_store()
    family  = _family_store(('lens-x', 'un velo au jardin'), ('lens-x-films', 'le velo du film'))
    for store in (plain, family): indexed(store)

    # without hiding it, the family would be shown (named, and nearest) : the test bites
    assert 'lens-x' in CardWriter(max_shown = 3).context(unit(* texts), family, embedder = indexed(family)).shown

    blind   = CardWriter(max_shown = 3, hidden = [FAMILY])
    context = blind.context(unit(* texts), family, embedder = indexed(family))
    reference = CardWriter(max_shown = 3).context(unit(* texts), plain, embedder = indexed(plain))
    assert (context.shown, context.neighbours, context.index) == (reference.shown, reference.neighbours, reference.index)
    assert not [name for name in context.state.cards if FAMILY.contains(name)]
    assert blind.prompt_kwargs(context) == CardWriter(max_shown = 3).prompt_kwargs(reference)

    # the whole prompt of the model, and the version of the prompt
    for llm, writer, ctx in zip(unicode_llms, (blind, CardWriter(max_shown = 3)), (context, reference)):
        llm.model.reply_text = ['# rien a retenir\n```']
        writer.run(ctx, llm)
    assert _prompts(unicode_llms[0]) == _prompts(unicode_llms[1])
    assert blind.prompt_version(context.prompts) == CardWriter().prompt_version(reference.prompts)

def test_the_main_writer_never_writes_the_family():
    api = toolkit(state(card('lens-x', '- Un moment.'), card('velo', '- Bleu.')), scope = CardScope(hidden = [FAMILY]))
    round_ = run(api, '\n'.join([
        'edit("lens-x", old=None, new="- Autre.", evidence=[T1])',
        'write("lens-x-films", "Films", "- Un film.", evidence=[T1])',
        'edit("velo", old=None, new="- Rapide.", evidence=[T1])'
    ]))
    assert codes(api) == [OWNED, OWNED] and len(api.accepted) == 1
    assert api.state.cards['lens-x'].content == '- Un moment.' and 'lens-x-films' not in api.state.cards
    # an unknown card : the close names are those it may write
    api = toolkit(state(card('lens-x', '- Un moment.'), card('lensx', '- Autre.')), scope = CardScope(hidden = [FAMILY]))
    run(api, 'edit("lens-y", old=None, new="- x.", evidence=[T1])')
    assert codes(api) == ['unknown_card'] and "'lens-x'" not in api.rejected[0].message

def test_the_commit_checks_the_scope_again():
    """ A decision committed with the scope of its pass (e.g. again, after a change of the configuration) : its
        operations out of the scope are rejected `owned`, the others applied """
    store = _family_store()
    api   = toolkit(base_state(store, 'anna', PROMPTS))
    run(api, '\n'.join([
        'write("lens-x-films", "Les films", "- Un film.", evidence=[T1])',
        'edit("velo", old=None, new="- Rapide.", evidence=[T1])',
        'plan(on="2026-10-10", text="Un dîner", evidence=[T1])'
    ]))
    assert len(api.accepted) == 3
    rejected, _ = store.commit(api.accepted, unit = 'u1', t = T, base = api.base, prompts = PROMPTS, scope = CardScope(hidden = [FAMILY]))
    assert [(op.op, op.error) for op in rejected] == [('write', OWNED)] and 'lens-x-films' not in store.state.cards
    assert store.get('velo').lines[-1] == '- Rapide.' and len(store.state.agenda) == 1

    rejected, _ = store.commit(api.accepted, unit = 'u2', t = T, base = api.base, prompts = PROMPTS, scope = CardScope(family = FAMILY))
    assert [(op.op, op.error) for op in rejected] == [('edit', OWNED), ('plan', OWNED)] and 'lens-x-films' in store.state.cards

##############################
#     The scope of a lens    #
##############################

def test_a_lens_writes_only_in_its_family():
    api = toolkit(state(card('velo', '- Bleu.'), card('lens-x', '- Un moment. #lens-x')), scope = CardScope(family = FAMILY), tools = LENS_TOOLS)
    assert [tool.name for tool in api.leaves()] == list(LENS_TOOLS)

    run(api, '\n'.join([
        'edit("velo", old=None, new="- Rapide.", evidence=[T1])',
        'write("user", "anna", "- Infirmiere.", evidence=[T1])',
        'edit("lens-x", old=None, new="- Un film ensemble. #films", evidence=[T1])',
        'write("lens-x-photos", "Les photos", "- Une photo. #photos", evidence=[T1])'
    ]))
    assert codes(api) == [OWNED, OWNED] and len(api.accepted) == 2
    assert api.rejected[0].message == text(scope_module.MESSAGES['outside'], name = 'velo', root = 'lens-x')
    # the themes canonical in the family, a sub-card written directly joins it
    assert api.state.cards['lens-x'].lines[-1] == '- Un film ensemble. #lens-x-films'
    photos = api.state.cards['lens-x-photos']
    assert photos.parent == 'lens-x' and photos.lines == ['- Une photo. #lens-x-photos']

def test_the_agenda_is_out_of_the_scope_of_a_lens():
    api = toolkit(state(card('lens-x')), scope = CardScope(family = FAMILY))
    run(api, 'plan(on="2026-10-10", text="Un dîner", evidence=[T1])')
    assert codes(api) == [OWNED] and not api.state.agenda

def test_the_tools_offered():
    assert [tool.name for tool in tool_classes(['edit', 'write'])] == ['write', 'edit']
    with pytest.raises(ValueError): tool_classes(['write', 'oublie'])
    assert set(CardToolkit.describe(LENS_TOOLS)['tools']) == set(LENS_TOOLS)
    assert CardToolkit.describe() == CardToolkit.describe(None)

##############################
#   The prompts of a template #
##############################

def test_the_prompts_of_a_template():
    base    = get_prompts('fr', agent = 'Totoro')
    prompts = get_prompts('fr', agent = 'Totoro', template = LENS_TEMPLATE)
    assert (prompts.system, prompts.tools, prompts.query) == tuple(LENS_TEMPLATE[k]['fr'] for k in ('system', 'tools', 'query'))
    assert prompts.review_start == LENS_TEMPLATE['review_start']['fr'] and prompts.family_description == LENS_TEMPLATE['family_description']['fr']
    # the texts the template does not give stay the writer's
    assert (prompts.feedback, prompts.continue_start, prompts.messages) == (base.feedback, base.continue_start, base.messages)
    assert prompts.agent_card == base.agent_card and prompts.lang == 'fr'
    assert prompts.parts()['family_description'] == LENS_TEMPLATE['family_description']['fr'] and 'family_description' not in base.parts()

    # its languages : `en` given (without `review_start` : the writer's), another one -> French
    english = get_prompts('en', template = LENS_TEMPLATE)
    assert english.lang == 'en' and english.system == LENS_TEMPLATE['system']['en'] and english.review_start == get_prompts('en').review_start
    assert get_prompts('de', template = LENS_TEMPLATE).system == LENS_TEMPLATE['system']['fr']
    only_en = {key : {'en' : texts['en']} for key, texts in LENS_TEMPLATE.items() if 'en' in texts}
    assert get_prompts('fr', template = only_en).lang == 'en'

def test_a_registered_template():
    set_template({'test_cards_lens' : LENS_TEMPLATE})
    assert get_prompts('fr', template = 'test_cards_lens').parts() == get_prompts('fr', template = LENS_TEMPLATE).parts()
    assert get_prompts('fr', template = 'test_cards_lens').template == 'test_cards_lens'
    with pytest.raises(ValueError): get_prompts('fr', template = 'test_cards_lens_unknown')

@pytest.mark.parametrize('template', [
    {** LENS_TEMPLATE, 'reminder' : {'fr' : 'x'}},                              # an unknown key
    {k : v for k, v in LENS_TEMPLATE.items() if k != 'query'},                  # a required key missing
    {** LENS_TEMPLATE, 'tools' : {'de' : 'x'}},                               # no language with every required text
    3
])
def test_an_invalid_template(template):
    with pytest.raises(ValueError): get_prompts('fr', template = template)

def test_the_keys_of_a_template_are_texts_of_the_writer():
    prompts = get_prompts('fr')
    assert all(hasattr(prompts, key) for key in TEMPLATE_KEYS)

##############################
#    The context of a lens   #
##############################

def test_the_root_is_created_at_its_first_need():
    lens    = _lens()
    context = lens.context(unit('Bonjour', 'Salut', agent = 'Totoro'), _family_store())
    root    = context.state.cards['lens-x']
    assert context.shown == ['lens-x'] and root.version == 0 and root.kind == 'relation'
    assert root.description == LENS_TEMPLATE['family_description']['fr'].format(user = 'anna', agent = 'Totoro')
    # its index : the family only
    assert 'lens-x' in context.index and 'velo' not in context.index and 'potager' not in context.index
    # the family's description without one in the template
    template = {k : v for k, v in LENS_TEMPLATE.items() if k != 'family_description'}
    context  = _lens(template = template).context(unit('Bonjour'), _family_store())
    assert context.state.cards['lens-x'].description == 'la famille de test'

def test_the_shown_sub_cards():
    """ The root always, then the sub-cards of the family : named (unless never linked), nearest by embedding —
        never another card """
    store    = _family_store(('lens-x', 'nous deux'), ('lens-x-films', 'les films'), ('lens-x-velo', 'un velo partage'))
    embedder = indexed(store)

    context = _lens().context(unit('Mon velo est casse, et lens x films ?'), store, embedder = embedder)
    assert context.shown == ['lens-x', 'lens-x-films', 'lens-x-velo'] and 'velo' not in context.neighbours
    context = _lens(family = CardFamily('lens-x', name_bonus = 0)).context(unit('Et lens x films ?'), store)
    assert context.shown == ['lens-x']
    assert _lens().context(unit('x'), store, shown = ['velo', 'lens-x-velo']).shown == ['lens-x', 'lens-x-velo']

def test_the_diff_of_the_main_pass():
    """ Derived from the journal : the lines the main pass wrote (themes masked), not the lines its commit grouped
        into a sub-card ; nothing written -> the `no_diff` message """
    store = _family_store()
    first = _unit('c/s/m1', 'J aime le jazz, le blues et la soul.', 'Super.')
    _main(store, first, 'edit("user", old=None, new="- Aime le jazz. #musique\\n- Aime le blues. #musique\\n- Aime la soul. #musique", evidence=[T1])', cap = 40)
    assert 'user-musique' in store.state.cards                         # grouped at the commit

    lens    = _lens()
    context = lens.context(first, store)
    diff    = context.blocks['diff']
    assert list(context.blocks) == ['pinned', 'diff']
    assert '+ - Aime le jazz.' in diff.text and '#musique' not in diff.text and 'user-musique' not in diff.text
    assert diff.stats == {'diff_lines' : 3} and context.variables['writer_family'] == 'lens-x'
    kwargs = lens.prompt_kwargs(context)
    assert kwargs['writer_diff'] == diff.text and kwargs['writer_agenda'] == '' and kwargs['writer_pinned'] == ''
    assert kwargs['system'] == format_text(LENS_TEMPLATE['system']['fr'], ** context.variables)

    nothing = _lens().context(_unit('c/s/m3', 'Bonjour'), store).blocks['diff']
    assert nothing.text == text(MESSAGES['no_diff']) and nothing.stats == {'diff_lines' : 0}
    assert _lens(diff = False).context(first, store).blocks['diff'].text == ''

def test_the_pinned_cards_read_only():
    store   = _store(
        {'name' : AGENT, 'kind' : 'agent', 'description' : 'Totoro', 'content' : '- Aime la pluie. #totoro-gouts'},
        {'name' : 'user', 'kind' : 'user', 'description' : 'anna', 'content' : '- Infirmiere. #travail'}
    )
    context = _lens(show_pinned = True).context(unit('Bonjour', agent = 'Totoro'), store)
    pinned  = context.blocks['pinned'].text
    assert '- Aime la pluie.' in pinned and '- Infirmiere.' in pinned and pinned.index('pluie') < pinned.index('Infirmiere')
    assert '#totoro' not in pinned and '#travail' not in pinned and context.shown == ['lens-x']
    assert _lens().prompt_kwargs(context)['writer_pinned'] == pinned
    assert _lens().context(unit('Bonjour'), store).blocks['pinned'].text == ''

def test_the_budget_of_a_lens():
    """ The shown sub-cards go first, then the pinned cards, then the context of the diff ; the root, the changed
        lines and the excerpt stay """
    store = _store(
        {'name' : AGENT, 'kind' : 'agent', 'description' : 'Totoro', 'content' : '- Aime la pluie.'},
        {'name' : 'user', 'kind' : 'user', 'description' : 'anna', 'content' : '\n'.join('- Ligne {}. #user'.format(i) for i in range(5))},
        {'name' : 'lens-x-films', 'description' : 'les films', 'content' : '- Un film.'}
    )
    first = _unit('c/s/m1', 'Je fais du piano, lens x films.', 'Super.')
    _main(store, first, 'edit("user", old=None, new="- Fait du piano.", evidence=[T1])')

    lens, counter = _lens(show_pinned = True), CharCounter()
    full = lens.context(first, store, counter = counter)
    pinned  = lambda c: c.blocks['pinned'].text
    diff    = lambda c: c.blocks['diff'].text
    assert full.shown == ['lens-x', 'lens-x-films'] and pinned(full)
    prompts = full.prompts
    fixed   = sum(len(t) for t in (format_text(prompts.system, ** full.variables), prompts.tools, prompts.query, full.excerpt)) + 600
    cost    = lambda c: fixed + sum(len(t) for t in (c.index, c.cards, pinned(c), diff(c)))

    assert lens.context(first, store, budget = cost(full), counter = counter).trimmed == {}
    fit = lens.context(first, store, budget = cost(full) - 1, counter = counter)
    assert fit.shown == ['lens-x'] and fit.trimmed == {'cards' : ['lens-x-films']} and pinned(fit) == pinned(full)

    fit = lens.context(first, store, budget = cost(fit) - 1, counter = counter)
    assert fit.trimmed == {'cards' : ['lens-x-films'], 'pinned' : True} and pinned(fit) == '' and diff(fit) == diff(full)

    fit = lens.context(first, store, budget = cost(fit) - 1, counter = counter)
    assert fit.trimmed['diff_context'] and len(diff(fit)) < len(diff(full)) and '+ - Fait du piano.' in diff(fit)
    assert fit.shown == ['lens-x']

##############################
#      The result of a lens  #
##############################

def test_the_result_of_a_lens(tool_llm):
    store = _family_store()
    first = _unit('c/s/m1', 'Regarde la neige !', 'Merci, ça me touche.', agent = 'Totoro')
    _main(store, first, 'edit("totoro", old=None, new="- Touchee par la neige.", evidence=[T2], reason="elle le dit")')

    lens    = _lens()
    context = lens.context(first, store)
    tool_llm.model.reply_text = ['edit("lens-x", old=None, new="- La neige ensemble. #photos", evidence=[T1, T2])\n```', '# rien a corriger\n```']
    result  = lens.run(context, tool_llm)
    diff_lines = context.blocks['diff'].stats['diff_lines']
    assert (result.unit, result.pass_name, result.diff_lines) == ('c/s/m1~x', 'x', diff_lines) and diff_lines > 0
    assert result.prompt_version != CardWriter().prompt_version(get_prompts('fr', agent = 'Totoro'), 'Totoro')

    record = result.to_record()
    assert record['id'] == 'write:c/s/m1~x' and record['pass_name'] == 'x' and record['diff_lines'] == result.diff_lines
    # its commit : keyed by the pass (the main pass has already consolidated the unit), the root created
    assert store.is_consolidated('c/s/m1')
    rejected, _ = store.commit(result.operations, unit = result.unit, t = T, base = result.base, prompts = result.prompts)
    root = store.get('lens-x')
    assert rejected == [] and root.version == 1 and root.lines == ['- La neige ensemble. #lens-x-photos']
    assert root.description == LENS_TEMPLATE['family_description']['fr'].format(user = 'anna', agent = 'Totoro')
    assert [r['id'] for r in store.records() if r['unit'] == result.unit] == ['c/s/m1~x#0']

def test_the_record_of_a_main_result_is_unchanged(tool_llm):
    context = CardWriter().context(unit('Bonjour'), _family_store())
    tool_llm.model.reply_text = ['# rien a retenir\n```']
    record  = CardWriter().run(context, tool_llm).to_record()
    assert 'pass_name' not in record and 'diff_lines' not in record and 'budget_stopped' not in record

def test_the_configuration_of_a_lens():
    lens   = _lens(show_pinned = True, max_shown = 2)
    config = lens.get_config()
    assert config['template'] == LENS_TEMPLATE and config['family'] == FAMILY.get_config() and config['tools'] == list(LENS_TOOLS)
    assert config['show_pinned'] and config['max_shown'] == 2 and 'hidden' not in config
    rebuilt = CardLens(name = 'x', ** config)
    assert rebuilt.family == FAMILY and rebuilt.get_config() == config
    for name in ('', 'a~b', None):
        with pytest.raises(ValueError): _lens(name = name)

def test_the_toolkit_of_a_pass_holds_the_variables_of_its_prompts():
    """ The review of a pass renders the variables of its prompts (`writer_agent`, `writer_family`, …) """
    from models.nlu.memory.cards import CardWriter

    store   = seeded_store(('user', 'anna'))
    lens    = CardLens(name = 'lens', template = LENS_TEMPLATE, family = {'name' : 'nous'})
    context = lens.context(unit('Je suis infirmière.', 'Super.', agent = 'Totoro'), store)
    assert lens.toolkit(context).variables == context.variables
    assert context.variables['writer_agent'] == 'Totoro' and context.variables['writer_family'] == 'nous'
    writer  = CardWriter()
    context = writer.context(unit('Je suis infirmière.'), store)
    assert writer.toolkit(context).variables == context.variables
