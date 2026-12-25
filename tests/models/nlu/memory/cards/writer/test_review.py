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

""" The review loop (`cards/review.py`) : a `Round` (the cards / agenda entries it changed), the output of a
block (the result of each statement, the cards as diffs, those of a failed call, the agenda, the points to
check), the deterministic checks of the added lines (French patterns), the stop rule and the continuation
of a block cut by `max_new_tokens` """

import pytest

from models.nlu.memory.cards import AGENT, check_round, format_feedback, stop_after, summary_of
from models.nlu.memory.cards.writer.review import format_continuation, last_processed_turn

from .._helpers import PROMPTS, TODAY, TZ, card, entry, errors, run, state, toolkit

def _api(shown = None):
    current = state(
        card('user', '- Habite à Paris.', kind = 'user', description = 'anna'),
        card('velo', '- Bleu.', description = 'Le vélo'),
        card(AGENT, '- Aime la pluie.', kind = 'agent', description = 'Totoro'),
        agenda = [entry('A1', '2026-10-10', 'Garage')]
    )
    return toolkit(current, shown = shown)

def _checks(round_):
    return [message for _, message in check_round(round_, PROMPTS, today = TODAY)]

##############################
#           Rounds           #
##############################

def test_a_round_knows_what_it_changed():
    api = _api()
    round_ = run(api, 'edit("user", old=None, new="- x.", evidence=[T1])\nplan(on="2026-10-20", text="Dentiste", evidence=[T1])')
    assert round_.changed() == ['user'] and [e.id for e in round_.agenda_changed()] == ['A2']
    assert round_.index == 0 and not round_.is_review and not round_.failed
    review = run(api, 'edit("velo", old="- Vert.", new="x", evidence=[T1])')
    assert review.is_review and review.failed and review.changed() == []
    assert review.to_record()['operations'][0]['error'] == 'no_match'

##############################
#          Feedback          #
##############################

def test_the_output_of_a_block():
    api = _api()
    round_ = run(api, '\n'.join([
        'edit("velo", old="- Vert.", new="- Rouge.", evidence=[T1])',
        'edit("user", old=None, new="- A déménagé en 2026-10-01 (avant : Paris).", evidence=[T1])',
        'cancel(A1, evidence=[T1])'
    ]))
    output = format_feedback(round_, PROMPTS, tz = TZ, today = TODAY)
    failed, ok = round_.statements[0], round_.statements[1]

    # the result of each statement : ✗ its source and its error, ✓ the summary of its tool
    error = errors(round_)[0].split('CardError: ', 1)[1]
    assert PROMPTS.message('failed_statement', lineno = 1, source = failed.source.strip(), error = error) in output
    assert PROMPTS.message('ok_statement', lineno = 2, text = summary_of(ok, 'fr')) in output
    # the changed card as a diff, the current state of the card of the failed call, the agenda, the checks
    assert '+ - A déménagé en 2026-10-01 (avant : Paris).' in output
    assert PROMPTS.message('failed_cards') + '\n### velo (topic) — Le vélo\n- Bleu.' in output
    assert PROMPTS.message('agenda_title') + '\n' + PROMPTS.message('cancelled_entry', id = 'A1', text = 'Garage') in output
    assert PROMPTS.message('check', name = 'user', message = PROMPTS.message('day_preposition', date = '2026-10-01')) in output

def test_the_output_of_an_empty_block():
    output = format_feedback(run(_api(), '# rien à retenir'), PROMPTS, tz = TZ)
    for key in ('no_statement', 'no_card', 'no_check'):
        assert PROMPTS.message(key) in output

def test_the_identity_card_in_the_output_under_its_displayed_name():
    api = _api()
    round_ = run(api, 'edit("totoro", old=None, new="- Aime le soleil.", evidence=[T2], reason="elle le dit")')
    output = format_feedback(round_, PROMPTS, tz = TZ)
    assert '### totoro (agent) — Totoro' in output and '### agent' not in output

def test_the_diff_context_of_the_output():
    api = _api()
    round_ = run(api, 'edit("user", old=None, new="- Aime le thé.", evidence=[T1])')
    assert '  - Habite à Paris.\n+ - Aime le thé.' in format_feedback(round_, PROMPTS, tz = TZ, diff_context = 0)

##############################
#          Checks            #
##############################

@pytest.mark.parametrize('line, key, fields', [
    ('- Est parti hier.', 'relative_date', {'text' : 'hier', 'line' : '- Est parti hier.'}),
    ('- Partira la semaine prochaine.', 'relative_date', {'text' : 'la semaine prochaine', 'line' : '- Partira la semaine prochaine.'}),
    ('- Rencontré en 2026-09-28.', 'day_preposition', {'date' : '2026-09-28'}),
    ('- Parti le 2026-09.', 'month_preposition', {'date' : '2026-09'}),
    ('- Voyage en semaine du 2026-09-21.', 'week_preposition', {'date' : 'semaine du 2026-09-21'}),
    ('- Vit à Vienne depuis 2026-11.', 'future_since', {'date' : '2026-11', 'line' : '- Vit à Vienne depuis 2026-11.'}),
    ('- Défense prévue en 2026-09.', 'future_past', {'date' : '2026-09', 'line' : '- Défense prévue en 2026-09.'}),
    ('- Partira à Lisbonne en 2025.', 'future_past', {'date' : '2025', 'line' : '- Partira à Lisbonne en 2025.'}),
    ('- Joue au tennis (avant : escalade).', 'before_addition', {'line' : '- Joue au tennis (avant : escalade).'}),
])
def test_the_checks_of_an_added_line(line, key, fields):
    round_ = run(_api(), 'edit("user", old=None, new={!r}, evidence=[T1])'.format(line))
    assert _checks(round_) == [PROMPTS.message(key, ** fields)]

@pytest.mark.parametrize('line', [
    '- Rencontré le 2026-09-28.', '- Parti en 2026-09.', '- Voyage la semaine du 2026-09-21.', '- Vit à Vienne depuis 2026-09.',
    '- Défense prévue en 2027-09.', '- Résultats (2026-09-30) ; analyse prévue le 2026-10-05.',
    '- Aura 1000 abonnés en 2027.', '- Commencera en 2026-10.', '- A galéré plus que prévu (2026-09-29).'
])
def test_a_well_written_line_has_no_check(line):
    assert _checks(run(_api(), 'edit("user", old=None, new={!r}, evidence=[T1])'.format(line))) == []

def test_an_old_state_written_after_the_unchanged_line_is_checked():
    line = '- Habite à Paris. (avant : Habite à Lyon.)'
    round_ = run(_api(), 'edit("user", old="- Habite à Paris.", new={!r}, evidence=[T1])'.format(line))
    assert _checks(round_) == [PROMPTS.message('before_unchanged', line = line)]

    # the new state leading, the replaced line in parentheses : no check
    line = '- Habite à Lyon (avant : Paris).'
    assert _checks(run(_api(), 'edit("user", old="- Habite à Paris.", new={!r}, evidence=[T1])'.format(line))) == []

def test_the_checks_of_a_new_card_and_of_an_erased_line():
    round_ = run(_api(), '\n'.join([
        'write("code", "Le code", "- Fait 2 h de code par jour (avant : 1 h).", evidence=[T1])',
        'edit("user", old="- Habite à Paris.", new="", evidence=[T1])'
    ]))
    assert _checks(round_) == [                                                 # in state order
        PROMPTS.message('dropped_line', line = '- Habite à Paris.'),
        PROMPTS.message('before_new_card', line = '- Fait 2 h de code par jour (avant : 1 h).')
    ]

##############################
#   Stop rule / continuation #
##############################

def test_stop_rule():
    assert stop_after(run(_api(), '# rien à retenir'), 3)                      # an empty program : nothing to review
    api = _api()
    assert not stop_after(run(api, 'edit("user", old=None, new="- x.", evidence=[T1])'), 3)   # a program is always reviewed
    assert not stop_after(run(api, 'edit("velo", old="- Vert.", new="x", evidence=[T1])'), 3)  # a failed review : once more
    assert stop_after(run(api, '# rien à corriger'), 3)                          # nothing to correct
    api = _api()
    run(api, 'edit("user", old=None, new="- x.", evidence=[T1])')
    assert stop_after(run(api, 'edit("user", old=None, new="- y.", evidence=[T1])'), 3)        # all ✓
    assert stop_after(run(_api(), 'edit("user", old=None, new="- x.", evidence=[T1])'), 1)     # the budget
    # a successful review whose added lines raise a point to check is reviewed too, within the budget
    api = _api()
    run(api, 'edit("user", old=None, new="- x.", evidence=[T1])')
    review = run(api, 'edit("user", old=None, new="- Parti hier.", evidence=[T1])')
    assert check_round(review, PROMPTS, today = TODAY) and not stop_after(review, 3, checked = True)
    assert stop_after(review, 2, checked = True)

def test_a_cut_block_and_its_continuation():
    api = _api()
    cut = run(api, '# T1 : dentiste\nedit("user", old=None, new="- x.", evidence=[T1])', truncated = True)
    assert cut.truncated and not stop_after(cut, 3) and api.lead == PROMPTS.continue_start
    assert last_processed_turn(cut) == 'T1'
    assert format_continuation(cut, PROMPTS).endswith(PROMPTS.message(
        'truncated_block', dropped = '', resume = PROMPTS.message('truncated_resume', turn = 'T1')
    ))
    rest = run(api, 'edit("user", old=None, new="- y.", evidence=[T1])')
    # the parts of the program : reviewed as a whole (not a review, all its statements, the changes since its start)
    assert (rest.first, rest.is_review, len(rest.block_statements)) == (0, False, 2) and not stop_after(rest, 3)
    assert rest.before is api.rounds[0].before and api.lead == PROMPTS.review_start
    # a cut block without statement is never continued, nor one cut at the last round
    assert stop_after(run(_api(), '# T1 : dentiste, rien', truncated = True), 3)
    assert stop_after(run(_api(), 'edit("user", old=None, new="- x.", evidence=[T1])', truncated = True), 1)

def test_the_summary_of_a_statement():
    round_ = run(_api(), 'after(T1, "mois")\nedit("user", old=None, new="- x.", evidence=[T1])')
    assert summary_of(round_.statements[0], 'fr') == '2026-11' and summary_of(round_.statements[1], 'fr')

def test_the_review_renders_the_variables_of_the_writer():
    """ A review text using a variable of the writer (`{{ writer_agent }}`, a template of a lens) renders it, the names of
        the output prevailing ; a review text without variable (the writer's) is unchanged by them """
    import copy

    round_ = run(_api(), 'edit("velo", old=None, new="- Rapide.", evidence=[T1])')
    plain  = format_feedback(round_, PROMPTS, tz = TZ, today = TODAY)
    assert format_feedback(round_, PROMPTS, tz = TZ, today = TODAY, variables = {'writer_agent' : 'Totoro', 'statements' : 'x'}) == plain

    templated = copy.copy(PROMPTS)
    templated.feedback = 'AU NOM {{ writer_agent | elide }} / {{ statements }}'
    output = format_feedback(round_, templated, tz = TZ, today = TODAY, variables = {'writer_agent' : 'Totoro', 'statements' : 'x'})
    assert output.startswith('AU NOM de Totoro / ') and 'x' != output.split(' / ')[1]
    assert format_feedback(round_, templated, tz = TZ, today = TODAY).startswith('AU NOM de  / ')
