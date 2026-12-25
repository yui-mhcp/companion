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

""" The English card writer (`get_prompts('en')`) : no French left in its texts nor in the whole prompt of a
run, the deterministic checks use the English patterns (and only them), the relative dates accept the English
units and render a week in English, and a run end to end (the outputs of the review loop, the commit) """

import re

import pytest

from models.nlu.memory.cards import AGENT, CardStore, CardWriter, check_round, get_prompts

from ._helpers import TODAY, card, run, state, tool_texts, toolkit, unicode_tool_llm, unit

EN = get_prompts('en', agent = 'Totoro')

# typical French words / characters : none may remain in an English prompt
_FRENCH = re.compile(
    r"fiches?\b|l'utilisateur|avant :|rien à|\bligne|\bdepuis\b|\bsemaine|\bmois\b|\bannée|"
    r"\b(?:le|la|les|des|une|du|au|et|est|pour|dans|avec|qui)\b|[éèêàùçôî«»]", re.I
)

def _api(prompts = EN):
    current = state(
        card('user', '- Lives in Leeds.', kind = 'user', description = 'anna'),
        card('maya', '- Lives in Leeds.', '- Pharmacist.', kind = 'person', description = 'Maya, the sister of anna'),
        card(AGENT, '- Likes the rain.', kind = 'agent', description = 'Totoro')
    )
    return toolkit(current, unit('My sister Maya is moving to Vienna.', 'Great!', lang = prompts.lang), prompts = prompts)

def _checks(round_, prompts = EN):
    return [message for _, message in check_round(round_, prompts, today = TODAY)]

def test_english_texts_have_no_french_left():
    texts  = [EN.system, EN.tools, EN.query, EN.feedback, EN.review_start, EN.continue_start]
    texts += list(EN.messages.values()) + list(EN.user_card.values()) + list(EN.agent_card_data.values())
    texts += [t['en'] for _, t in tool_texts()]
    for text in texts:
        assert not _FRENCH.search(text), (_FRENCH.search(text).group(0), text[:80])
    # the probe does catch the French texts
    assert all(_FRENCH.search(getattr(get_prompts('fr'), part)) for part in ('system', 'tools', 'query', 'feedback'))

##############################
#      Relative dates        #
##############################

def test_relative_dates_with_english_units():
    api = _api()
    round_ = run(api, 'edit("user", old=None, new=f"- {before(T1, \'monday\')} | {after(T1, \'January\')} | {before(T1, \'day\', 3)} | '
                      '{before(T1, \'week\')} | {after(T1, \'month\')} | {after(T1, \'year\')} | {after(T1, \'friday\', at=\'10:00\')} | '
                      '{before(T1, \'semaine\')}", evidence=[T1])')
    assert [s.error for s in round_.statements if s.error] == []
    assert api.state.cards['user'].lines[-1] == (
        '- 2026-09-28 | 2027-01 | 2026-09-30 | week of 2026-09-21 | 2026-11 | 2027 | 2026-10-09 10:00 | week of 2026-09-21'
    )
    # the French writer : the same units, a week in French
    api = _api(get_prompts('fr'))
    run(api, 'edit("user", old=None, new=f"- {before(T1, \'week\')} ; {before(T1, \'semaine\')}", evidence=[T1])')
    assert api.state.cards['user'].lines[-1] == '- semaine du 2026-09-21 ; semaine du 2026-09-21'

def test_an_unknown_unit_lists_the_units_of_the_language():
    round_ = run(_api(), 'edit("user", old=None, new=f"- {after(T1, \'century\')}", evidence=[T1])')
    assert round_.statements[0].error.startswith("ValueError: unknown unit 'century'")

##############################
#          Checks            #
##############################

@pytest.mark.parametrize('line, expected', [
    ('- Started tennis last week.', [('relative_date', {'text' : 'last week'})]),
    ('- Moved three days ago.', [('relative_date', {'text' : 'three days ago'})]),
    ('- Will leave in two weeks.', [('relative_date', {'text' : 'in two weeks'})]),
    ('- Came back yesterday, leaves next Monday.', [('relative_date', {'text' : 'yesterday'}), ('relative_date', {'text' : 'next Monday'})]),
    ('- Holidays the last week of June.', []),
    ('- Met in 2026-09-28.', [('day_preposition', {'date' : '2026-09-28'})]),
    ('- Met on 2026-09-28.', []),
    ('- Left on 2026-09.', [('month_preposition', {'date' : '2026-09'})]),
    ('- Left in 2026-09.', []),
    ('- Trip in the week of 2026-09-21.', [('week_preposition', {'date' : 'week of 2026-09-21'})]),
    ('- Trip the week of 2026-09-21.', []),
    ('- Lives in Vienna since 2026-11.', [('future_since', {'date' : '2026-11'})]),
    ('- Lives in Vienna since 2026-09.', []),
    ('- Since 2027, likes jazz.', [('future_since', {'date' : '2027'})]),
    ('- Defense planned in 2026-09.', [('future_past', {'date' : '2026-09'})]),
    ('- Will move to Vienna in 2027-01.', []),
    ('- Plays tennis (before: climbing).', [('before_addition', {})]),
    # the French patterns are not those of an English writer
    ('- Parti hier, depuis le 2026-11, en 2026-09-28 (avant : Paris).', []),
])
def test_check_round_english_patterns(line, expected):
    round_ = run(_api(), 'edit("maya", old=None, new={!r}, evidence=[T1])'.format(line))
    assert _checks(round_) == [EN.message(key, ** {'line' : line, ** fields}) for key, fields in expected]

def test_a_french_writer_ignores_the_english_patterns():
    fr     = get_prompts('fr')
    round_ = run(_api(fr), 'edit("maya", old=None, new="- Left yesterday, in 2026-09-28 (before: Leeds).", evidence=[T1])')
    assert _checks(round_, fr) == []

##############################
#     The writer, end to end #
##############################

@pytest.fixture
def llm(make_llm):
    # the French characters stay in the vocabulary : a French residue would be decoded, and seen
    return unicode_tool_llm('en')

def test_an_english_writer_end_to_end(llm):
    store = CardStore(None)
    store.seed([{'name' : AGENT, 'kind' : 'agent', 'description' : 'Totoro', 'content' : '- Likes the rain.'}], t = 1.)
    writer  = CardWriter()
    context = writer.context(unit('I took up tennis on Monday. I see the dentist on Thursday at 9.', 'Good luck!', lang = 'en', agent = 'Totoro'), store)
    assert context.prompts.lang == 'en' and context.prompts.agent_card == 'totoro' and context.shown == [AGENT, 'user']

    llm.model.reply_text = [
        '\n'.join([
            '# T1: tennis since Monday; the dentist on Thursday',
            'edit("user", old="- Absent.", new="- Nurse.", evidence=[T1])',
            'plan(on=after(T1, "thursday", at="09:00"), text="Dentist", evidence=[T1])',
            'edit("user", old=None, new=f"- Plays tennis since {before(T1, \'monday\')}.", evidence=[T1])',
            '```'
        ]),
        '# user: ok\n# nothing to correct\n```'
    ]
    result = writer.run(context, llm)
    assert result.lang == 'en' and len(result.rounds) == 2
    assert [(op.op, op.status, op.error) for op in result.operations] == [
        ('edit', 'rejected', 'no_match'), ('plan', 'ok', None), ('edit', 'ok', None)
    ]
    output = result.rounds[0]['output']
    assert EN.message('agenda_title') in output and '+ - Plays tennis since 2026-09-28.' in output

    # the whole prompt of the last pass : no French, ending with the output of the program and the review lead
    prompt = llm.tokenizer.decode(list(llm.model.calls[-1]['inputs'][0]))
    assert prompt.endswith(output + '\n```\n' + EN.review_start)
    assert not _FRENCH.search(prompt), _FRENCH.search(prompt).group(0)

    # committed with the English messages
    assert store.commit(result.operations, unit = result.unit, t = 2., base = result.base, prompts = result.prompts) == ([], [])
    assert store.get('user').lines == ['- Plays tennis since 2026-09-28.'] and store.state.agenda['A1'].when == '2026-10-08 09:00'
