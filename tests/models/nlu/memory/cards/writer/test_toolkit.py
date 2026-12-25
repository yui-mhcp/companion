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

""" `CardToolkit` on hand-written programs : the tools in prompt order, the validation of a call (its codes :
`duplicate`, evidence, `unseen_write`, `unknown_card`, `protected`, `reserved`, dates), the working copy, the
themes written canonical and the family of a new card, the identity card under its displayed name, the agenda
(ids re-bound between the blocks), the turns (`T1.month`, `T1[:7]`, a turn named between quotes), a week written twice """

import pytest

from models.nlu.memory.cards import AGENT, CardStore, CardToolkit, get_prompts, summary_of
from models.nlu.memory.cards.render import render_entry
from models.nlu.memory.cards.tools.agenda import Cancel, Plan, Reschedule
from models.nlu.memory.cards.tools.edit import Edit
from models.nlu.memory.cards.tools.write import Write

from .._helpers import PROMPTS, TZ, card, codes, entry, errors, run, state, text, toolkit, unit

def _state():
    return state(
        card('user', '- Habite à Paris.', kind = 'user', description = 'anna'),
        card('velo', '- Bleu.', description = 'Le vélo'),
        card(AGENT, '- Aime la pluie.', kind = 'agent', description = 'Totoro'),
        agenda = [entry('A1', '2026-10-10', 'Garage')]
    )

def _api(shown = (AGENT, 'user'), ** kwargs):
    return toolkit(_state(), shown = shown, ** kwargs)

def _summaries(round_):
    return [summary_of(statement, 'fr') for statement in round_.statements]

def test_the_tools_in_prompt_order():
    api = _api()
    assert list(api.tools_by_name) == ['write', 'edit', 'plan', 'reschedule', 'cancel', 'before', 'after']
    signature = list(api.leaves())[1].to_signature('fr')
    assert signature.startswith('def edit(name: str, old: Optional[str], new: str, *, description: str = None, evidence: list, reason: str = None):')
    described = CardToolkit.describe()
    assert set(described) == {'tools', 'messages', 'special'} and set(described['tools']) == set(api.tools_by_name)

def test_write_and_edit_on_the_working_copy():
    api = _api()
    round_ = run(api, '\n'.join([
        'write("nausicaa", "Nausicaä", "- Soeur.", kind="person", evidence=[T1])',
        'edit("user", old="- Habite à Paris.", new="- Habite à Lyon (avant : Paris).", evidence=[T1])',
        'edit("nausicaa", old=None, new="- Pharmacienne.", description="Nausicaä, pharmacienne", evidence=[T1])'
    ]))
    assert _summaries(round_) == [
        text(Write.messages['created'], name = 'nausicaa'), text(Edit.messages['edited'], name = 'user'),
        text(Edit.messages['appended'], name = 'nausicaa') + text(Edit.messages['described'])
    ]
    assert api.state.cards['nausicaa'].content == '- Soeur.\n- Pharmacienne.' and api.base.cards['user'].content == '- Habite à Paris.'
    assert round_.changed() == ['user', 'nausicaa'] and [op.rank for op in api.accepted] == [0, 1, 2]
    assert api.state.cards['nausicaa'].description == 'Nausicaä, pharmacienne' and api.accepted[0].evidence == ['T1']

def test_a_turn_named_between_quotes_is_the_turn():
    api = _api()
    run(api, 'edit("velo", old=None, new="- Neuf.", evidence=["T1"])')
    assert api.accepted and api.accepted[0].evidence == ['T1'] and api.state.cards['velo'].content == '- Bleu.\n- Neuf.'
    other = _api()
    run(other, 'edit("velo", old=None, new="- Neuf.", evidence=["T9"])')
    assert codes(other) == ['unknown_turn']

def test_rejections_by_code():
    api = _api()
    round_ = run(api, '\n'.join([
        'write("velo", "Le vélo", "- Rouge.", evidence=[T1])',
        'edit("veloo", old=None, new="x", evidence=[T1])',
        'edit("velo", old="- Vert.", new="- Rouge.", evidence=[T1])',
        'edit("totoro", old=None, new="- Aime le soleil.", evidence=[T1])',
        'write("agenda", "x", "x", evidence=[T1])',
        'edit("velo", old=None, new="- Rapide.", evidence=[])',
        'edit("velo", old=None, new="- Rapide.", evidence="T1")',
        'edit("velo", old=None, new="- Rapide.", evidence=[T9])',
        'plan(on="jeudi prochain", text="Dentiste", evidence=[T1])',
        'write("Pas Un Slug", "x", "x", evidence=[T1])',
    ]))
    assert codes(api) == [
        'unseen_write', 'unknown_card', 'no_match', 'protected', 'reserved', 'missing_evidence', 'bad_evidence',
        'bad_date', 'bad_name'
    ]
    assert not api.accepted and api.rejected[2].args['best_candidate'] == '- Bleu.'
    # the error of a rejected call is the error of its statement ; a name that is not bound is a Python error
    found = errors(round_)
    assert found[0].startswith('CardError: unseen_write : ') and found[7] == "NameError: name 'T9' is not defined"
    assert "['velo']" in found[1]                                                  # the close names

def test_a_card_neither_shown_nor_written_is_edited_with_a_warning():
    api = _api()
    run(api, 'edit("velo", old=None, new="- Rapide.", evidence=[T2])')
    (op, ) = api.accepted
    assert op.warnings == ['no_user_turn', 'unseen_card']

def test_a_replayed_call_is_a_duplicate():
    api  = _api()
    code = 'edit("user", old=None, new="- Joue au tennis.", evidence=[T1])'
    run(api, code)
    run(api, code)
    assert codes(api) == ['duplicate']

##############################
#      Themes / families     #
##############################

def test_the_themes_are_written_canonical():
    api = _api()
    run(api, '\n'.join([
        'write("nausicaa", "Nausicaä", "- Soeur. #nausicaa\\n- Pharmacienne. #Travail", kind="person", evidence=[T1])',
        'edit("user", old=None, new="- Aime Satie. #musique", evidence=[T1])'
    ]))
    assert api.state.cards['nausicaa'].lines == ['- Soeur. #nausicaa', '- Pharmacienne. #nausicaa-travail']
    assert api.state.cards['user'].lines[-1] == '- Aime Satie. #user-musique'
    # the call as written is its identity, the applied text is canonical
    assert api.accepted[1].args['new'] == '- Aime Satie. #musique'

def test_a_card_written_in_the_namespace_of_a_pinned_one_joins_its_family():
    api = _api()
    run(api, '\n'.join([
        'write("user-piano", "anna : piano", "- Joue du piano. #user-piano", evidence=[T1])',
        'write("totoro-tenues", "Totoro : tenues", "- Porte du noir. #tenues", evidence=[T2], reason="elle le dit")'
    ]))
    assert api.state.cards['user-piano'].parent == 'user'
    tenues = api.state.cards['totoro-tenues']
    assert tenues.parent == AGENT and tenues.lines == ['- Porte du noir. #totoro-tenues']
    # the policy of the identity card covers its family
    run(api, 'write("totoro-gouts", "Totoro : goûts", "- Aime le thé.", evidence=[T1])')
    assert codes(api) == ['protected']

##############################
#      The identity card     #
##############################

def test_the_identity_card_changes_with_a_turn_of_the_agent_and_a_reason():
    api = _api()
    round_ = run(api, '\n'.join([
        'edit("totoro", old=None, new="- Aime le soleil.", evidence=[T2], reason="a changé d\'avis")',
        'edit("totoro", old=None, new="- Aime la neige.", evidence=[T2])'
    ]))
    assert _summaries(round_)[0] == text(Edit.messages['appended'], name = 'totoro')
    assert api.state.cards[AGENT].content.endswith('- Aime le soleil.') and 'totoro' not in api.state.cards
    assert [(op.op, op.target) for op in api.accepted] == [('edit', AGENT)] and codes(api) == ['protected']
    assert 'Totoro' in errors(round_)[0]                                          # the agent named in the error

def test_an_unknown_card_suggests_the_displayed_name():
    api = _api()
    round_ = run(api, 'edit("totoroo", old=None, new="- x", evidence=[T1])')
    assert codes(api) == ['unknown_card'] and "['totoro']" in errors(round_)[0]

def test_the_commit_keeps_the_name_of_the_store():
    api = _api()
    run(api, 'edit("totoro", old=None, new="- Aime le soleil.", evidence=[T2], reason="a changé d\'avis")')
    store = CardStore(None)
    store.seed([api.base.cards[AGENT]], t = 1.)
    assert store.commit(api.operations, unit = 'u1', t = 2., base = api.base, prompts = api.prompts) == ([], [])
    assert store.get(AGENT).content.endswith('- Aime le soleil.') and store.get(AGENT).version == 2 and store.get('totoro') is None

def test_the_identity_card_of_an_agent_without_name():
    api = toolkit(_state(), prompts = get_prompts('fr'))
    run(api, 'edit("agent", old=None, new="- Aime le soleil.", evidence=[T2], reason="elle le dit")')
    assert api.state.cards[AGENT].lines[-1] == '- Aime le soleil.'

##############################
#     Agenda / turns         #
##############################

def test_agenda_and_rebound_entries():
    api   = _api()
    first = run(api, 'plan(on=after(T1, "jeudi", at="09:00"), text="Dentiste", evidence=[T1])')
    planned = api.state.agenda['A2']
    assert planned.when == '2026-10-08 09:00'
    assert _summaries(first) == [text(Plan.messages['planned'], id = 'A2', line = render_entry(planned, PROMPTS, tz = TZ))]

    second = run(api, 'reschedule(A2, on="2026-10-09", evidence=[T1])\ncancel(A1, evidence=[T1])')
    moved  = api.state.agenda['A2']
    assert _summaries(second) == [
        text(Reschedule.messages['rescheduled'], id = 'A2', line = render_entry(moved, PROMPTS, tz = TZ)),
        text(Cancel.messages['cancelled'], id = 'A1')
    ]
    assert [op.target for op in api.accepted] == ['A2', 'A2', 'A1'] and not api.state.agenda['A1'].is_planned
    run(api, 'cancel("A9", evidence=[T1])')
    assert codes(api) == ['unknown_entry']

def test_an_entry_of_a_week():
    api = _api()
    run(api, 'plan(on=after(T1, "semaine"), text="Vacances", evidence=[T1])')
    planned = api.state.agenda['A2']
    assert (planned.when, planned.until) == ('2026-10-05', '2026-10-11')     # from its Monday to its Sunday
    run(api, 'plan(on="2026-10-07", until="semaine du 2026-10-12", text="Stage", evidence=[T1])')
    assert (api.state.agenda['A3'].when, api.state.agenda['A3'].until) == ('2026-10-07', '2026-10-18')
    run(api, 'reschedule(A2, on="week of 2026-10-21", evidence=[T1])')
    assert (api.state.agenda['A2'].when, api.state.agenda['A2'].until) == ('2026-10-19', '2026-10-25')
    assert codes(api) == []

def test_turns_and_relative_dates():
    api = _api()
    round_ = run(api, '\n'.join([
        'edit("user", old=None, new=f"- Depuis le {before(T1, \'lundi\')} ; en {T1.month}.", evidence=[T1])',
        'edit("user", old=None, new=f"- {T1[:7]}", evidence=[T1])'
    ]))
    assert api.state.cards['user'].content.endswith('- Depuis le 2026-09-28 ; en 2026-10.')
    assert errors(round_) == ['TypeError: ' + text(CardToolkit.messages['turn_subscript']).format('T1')]

def test_the_fields_of_a_turn_under_an_integer_format():
    """ `T1.month` / `T1.year` written as `datetime` fields (`:02d`) : their numbers """
    api = _api()
    round_ = run(api, 'edit("user", old=None, new=f"- Vu en {T1.year}-{T1.month:02d} ({T1.year:d}).", evidence=[T1])')
    assert not errors(round_) and api.state.cards['user'].content.endswith('- Vu en 2026-10 (2026).')

@pytest.mark.parametrize('lang, code, line', [
    ('fr', 'edit("user", old=None, new=f"- Vélo volé la semaine du {before(T1, \'semaine\')}.", evidence=[T1])',
     '- Vélo volé la semaine du 2026-09-21.'),
    ('en', 'edit("user", old=None, new=f"- Bike stolen the week of {before(T1, \'week\')}.", evidence=[T1])',
     '- Bike stolen the week of 2026-09-21.'),
    ('fr', 'write("trottinette", "La trottinette", f"- Volé la semaine du {before(T1, \'semaine\')}.", evidence=[T1])',
     '- Volé la semaine du 2026-09-21.')
])
def test_a_week_written_twice_is_written_once(lang, code, line):
    api = toolkit(_state(), unit('x', lang = lang), shown = (AGENT, 'user'), prompts = get_prompts(lang, agent = 'Totoro'))
    run(api, code)
    (op, ) = api.accepted
    assert line in api.state.cards[op.target].lines
    # the call as written is kept (its identity), the applied content is fixed
    assert 'du semaine du' in str(op.args) or 'of week of' in str(op.args)

def test_a_card_written_in_the_namespace_of_a_card_is_its_child():
    current = state(
        card('user', '- Habite à Paris.', kind = 'user'), card('user-projet', '- Un projet. #user-projet', parent = 'user'),
        card('velo', '- Bleu.'), card(AGENT, '- Aime la pluie.', kind = 'agent')
    )
    api = toolkit(current, shown = (AGENT, 'user'))
    run(api, '\n'.join([
        'write("user-projet-tenues", "x", "- Des tenues. #tenues", evidence=[T1])',
        'write("velo-pieces", "x", "- Un pneu. #pieces", evidence=[T1])',
        'write("user-projet-{}", "x", "- y", evidence=[T1])'.format('x' * 30),
        'write("{}", "x", "- y", evidence=[T1])'.format('r' * 41),
    ]))
    tenues = api.state.cards['user-projet-tenues']
    # the longest existing name : its parent ; a short theme of its own end is its core
    assert tenues.parent == 'user-projet' and tenues.lines == ['- Des tenues. #user-projet-tenues']
    pieces = api.state.cards['velo-pieces']
    assert pieces.parent == 'velo' and pieces.lines == ['- Un pneu. #velo-pieces']
    # the slug of a child is bounded, the name of a root too
    assert codes(api) == ['bad_slug', 'bad_name']
    assert api.rejected[0].message == text(
        Write.messages['bad_slug'], name = 'user-projet-' + 'x' * 30, parent = 'user-projet', slug = 'x' * 30,
        max = api.slug_length, length = 30
    )

def test_a_card_shown_by_its_view_is_edited_never_replaced():
    api = _api(shown = (AGENT, 'user', 'velo'), partial = ['velo'])
    run(api, '\n'.join([
        'edit("velo", old=None, new="- Rapide.", evidence=[T1])',
        'write("velo", "Le vélo", "- Rouge.", evidence=[T1])',
    ]))
    assert codes(api) == ['unseen_write'] and api.accepted[0].warnings == ['partial_card']
    assert api.state.cards['velo'].lines == ['- Bleu.', '- Rapide.']

def test_plan_a_weekend_and_a_season():
    """ A weekend is read as its days (its Saturday and its Sunday, like a week), a season kept as written (a date at its
        own precision) """
    from .._helpers import run, state, toolkit

    api = toolkit(state())
    run(api, '\n'.join([
        'plan(on=after(T1, "week-end"), text="Randonnée", evidence=[T1])',
        'plan(on=after(T1, "été"), text="Voyage en France", evidence=[T1])'
    ]))
    weekend, season = api.state.agenda['A1'], api.state.agenda['A2']
    assert (weekend.when, weekend.until) == ('2026-10-10', '2026-10-11')
    assert (season.when, season.until) == ('été 2027', None)
