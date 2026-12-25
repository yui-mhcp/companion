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

""" Consolidation units (``models.nlu.memory.utils.units``) : the unit and its queries, the
excerpt rendering, the messages of a unit and the split of a long segment. """

import datetime

import pytest

from models.nlu.conversations import Conversation
from models.nlu.memory.utils import ExcerptTurn, Unit, dates, render_excerpt, unit_messages, split_unit

def ts(text):
    return datetime.datetime.fromisoformat(text).timestamp()

def make_session(messages, *, conv_id = 'c1'):
    """ A fresh session of `conv_id` holding the `(role, text, iso time)` messages """
    conv = Conversation(id = conv_id)
    session, _ = conv.resolve_session(ts(messages[0][2]))
    for role, text, time in messages:
        session.add_message(text = text, role = role, time = ts(time))
    return session

def make_unit(messages, *, lang = 'fr'):
    session = make_session(messages)
    first   = session.messages[0].id
    return Unit(
        id = 'c1/{}/{}'.format(session.id, first), conv = 'c1', session = str(session.id),
        messages = list(session.messages), lang = lang
    )

MOVE_UNIT   = [
    ('user', "Ça y est, j'ai emménagé à Bruxelles le 1er septembre ! Mon chef, Alex, m'a laissé ma semaine.", '2026-09-02T14:03:00'),
    ('assistant', 'Félicitations ! Moi je fête ça avec un thé, comme toujours.', '2026-09-02T14:03:30'),
    ('user', "Et j'ai acheté un vélo cargo il y a trois jours.", '2026-09-02T14:05:00'),
    ('assistant', 'Génial pour les trajets !', '2026-09-02T14:05:20')
]

def test_unit_turns_and_bounds():
    unit  = make_unit(MOVE_UNIT)
    turns = unit.turns()
    assert [t.var for t in turns] == ['T1', 'T2', 'T3', 'T4'] and [t.role for t in turns][:2] == ['user', 'assistant']
    assert [t.message for t in turns] == [str(m.id) for m in unit.messages] and repr(turns[2]) == 'T3'
    assert unit.t_start == ts(MOVE_UNIT[0][2]) and unit.t_end == ts(MOVE_UNIT[-1][2])

def test_unit_queries_one_per_message():
    long = '\n\n'.join('Paragraphe {} : '.format(i) + 'x' * 400 for i in range(5))
    unit = make_unit([('user', 'Court.', '2026-09-02T14:03:00'), ('assistant', long, '2026-09-02T14:03:30'), ('user', '  ', '2026-09-02T14:04:00')])
    queries = unit.queries()
    assert queries[0] == 'Court.' and len(queries) == 1 + 3      # 2 + 2 + 1 paragraphs of ~415 chars
    assert all(len(q) <= 1000 for q in queries[1:]) and '\n\n'.join(queries[1:]) == long
    assert unit.queries(max_chars = None) == ['Court.', long]

def test_render_excerpt():
    unit    = make_unit(MOVE_UNIT)
    excerpt = render_excerpt(unit, user_name = 'Anna', agent_name = 'Totoro')
    # the day of the week grounds the relative days (« lundi »), in the language of the unit
    assert excerpt.split('\n')[0].startswith('[T1] 2026-09-02 14:03 (mercredi) — Anna : Ça y est')
    assert excerpt.split('\n')[1].startswith('[T2] 2026-09-02 14:03 (mercredi) — Totoro : ')
    assert render_excerpt(unit, user_name = 'Anna', lang = 'en').split('\n')[0].startswith('[T1] 2026-09-02 14:03 (Wednesday) — Anna')
    assert render_excerpt(unit, only = {3}).startswith('[T3]') and '[…]' in render_excerpt(unit, max_turn_chars = 10)
    # default speakers
    assert ' — Utilisateur : ' in render_excerpt(unit) and ' — Assistant : ' in render_excerpt(unit)

def test_unit_messages_skip_copies_and_other_turns():
    session = make_session(MOVE_UNIT)
    users   = [m for m in session.messages if m.role == 'user']
    assert [m.text for m in unit_messages(session, [users[1].id])] == [MOVE_UNIT[2][1], MOVE_UNIT[3][1]]
    assert len(unit_messages(session, [str(m.id) for m in users])) == 4
    assert unit_messages(session, []) == []

def test_unit_messages_take_the_heard_messages_of_an_exchange():
    from models.nlu.conversations import HEARD

    session = make_session(MOVE_UNIT[:2])
    session.add_message(text = 'aside', role = 'user', user = 'pazu', time = ts('2026-09-02T14:04:00'), metadata = {HEARD : True})
    for role, text, time in MOVE_UNIT[2:]:
        session.add_message(text = text, role = role, time = ts(time))
    session.add_message(text = 'later', role = 'user', user = 'pazu', time = ts('2026-09-02T14:06:00'), metadata = {HEARD : True})

    users = [m for m in session.messages if m.role == 'user']
    # the exchange of the second turn : the heard message before it, the turn and its answer
    assert [m.text for m in unit_messages(session, [users[2].id])] == ['aside', MOVE_UNIT[2][1], MOVE_UNIT[3][1]]
    # the heard message ending the session : an exchange of its own, keyed by itself
    assert [m.text for m in unit_messages(session, [users[3].id])] == ['later']
    # a heard message is never the key of the exchange it joins
    assert unit_messages(session, [users[1].id]) == []

@pytest.mark.parametrize('n, max_turns, sizes', [
    (3, None, [3]), (3, 3, [3]), (15, 10, [8, 7]), (7, 3, [3, 2, 2]), (1, 1, [1]), (0, 5, [])
])
def test_split_unit_in_balanced_chunks(n, max_turns, sizes):
    turns  = ['m{}'.format(i) for i in range(n)]
    chunks = split_unit('conv/sess/m0', turns, max_turns)
    assert [len(chunk) for _, chunk in chunks] == sizes
    assert [t for _, chunk in chunks for t in chunk] == turns
    # the first chunk keeps the segment id, the next ones are named after their first message
    assert [unit for unit, _ in chunks] == (['conv/sess/m0'] if turns else []) + ['conv/sess/{}'.format(chunk[0]) for _, chunk in chunks[1:]]

@pytest.mark.parametrize('tokens, max_turns, max_tokens, sizes', [
    ([10] * 4, None, 100, [4]),                         # within the budget : as is
    ([10] * 4, None, 40, [4]),                          # the budget is inclusive
    ([10] * 4, None, 39, [2, 2]),
    ([10] * 6, None, 25, [2, 2, 2]),
    ([50, 10, 10, 10, 10, 10], None, 60, [1, 5]),       # balanced by tokens, not by turns
    ([10] * 15, 10, 1000, [8, 7]),                      # the turn budget still applies
    ([10] * 6, 4, 30, [3, 3]),                          # both budgets
    ([10, 500, 10], None, 100, [1, 1, 1]),              # a turn longer than the budget : alone
    ([500], None, 100, [1]),
    ([0, 0, 0], 2, 100, [2, 1])                         # empty turns : balanced by turns
])
def test_split_unit_by_tokens(tokens, max_turns, max_tokens, sizes):
    turns  = ['m{}'.format(i) for i in range(len(tokens))]
    chunks = split_unit('conv/sess/m0', turns, max_turns, tokens = tokens, max_tokens = max_tokens)
    assert [len(chunk) for _, chunk in chunks] == sizes
    assert [t for _, chunk in chunks for t in chunk] == turns
    assert [unit for unit, _ in chunks] == ['conv/sess/m0'] + ['conv/sess/{}'.format(chunk[0]) for _, chunk in chunks[1:]]

    lengths = dict(zip(turns, tokens))
    for _, chunk in chunks:
        assert not max_turns or len(chunk) <= max_turns
        assert len(chunk) == 1 or sum(lengths[t] for t in chunk) <= max_tokens

def test_split_unit_by_tokens_requires_the_turn_lengths():
    with pytest.raises(ValueError):
        split_unit('conv/sess/m0', ['m0', 'm1'], max_tokens = 10)
    with pytest.raises(ValueError):
        split_unit('conv/sess/m0', ['m0', 'm1'], tokens = [1], max_tokens = 10)
    # without `max_tokens`, the lengths are ignored
    assert split_unit('conv/sess/m0', ['m0', 'm1'], tokens = [100, 100]) == [('conv/sess/m0', ['m0', 'm1'])]


def test_excerpt_turn_calendar():
    time = dates.to_timestamp(datetime.datetime.fromisoformat('2026-10-01T23:30:00'), 'UTC')
    turn = ExcerptTurn(index = 1, message = 'm1', role = 'user', time = time, tz = 'Europe/Paris')
    assert (turn.date, turn.month, turn.year) == ('2026-10-02', '2026-10', '2026')
    assert turn == ExcerptTurn(index = 1, message = 'm1', role = 'user', time = turn.time)    # `tz` not compared
