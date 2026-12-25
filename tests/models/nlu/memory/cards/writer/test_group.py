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

""" The writer of a unit of a room (a conversation of kind ``group``) : its texts (the card of the room read and
written under its displayed name, the messages of a room), its context (the card of the room created at its first
need, the members and their cards, the cards of the members shown first, the heard messages marked in the excerpt),
the commit binding the cards of the members, the ``hearsay`` check of the review — and a DM unchanged """

import pytest

from models.nlu.memory.cards import AGENT, CardStore, CardWriter, WriteResult, get_prompts
from models.nlu.memory.cards.card import USER
from models.nlu.memory.cards.people import BIND
from models.nlu.memory.cards.special import room_card_name
from models.nlu.memory.cards.writer.review import check_round

from .._helpers import PROMPTS, card, run, state, toolkit, unit
from ..test_people import room_unit

GROUP_PROMPTS = get_prompts('fr', agent = 'Totoro', kind = 'group')

@pytest.fixture
def llm(tool_llm):
    return tool_llm

def _seeded(* cards):
    store = CardStore(None)
    store.seed(list(cards), t = 1.)
    return store

def _room():
    return room_unit(
        ('Nausicaä', 'u1', 'Totoro, je viens de finir mon premier semi-marathon !'),
        (None, None, 'Bravo Nausicaä !'),
        ('Haku', 'u2', 'Elle a mis 1h52, elle me l a dit hier', 'heard')
    )

##############################
#           Texts            #
##############################

def test_the_texts_of_a_room():
    assert GROUP_PROMPTS.is_group and not PROMPTS.is_group
    assert GROUP_PROMPTS.user_card_name == room_card_name('fr') and get_prompts('en', kind = 'group').user_card_name == room_card_name('en')
    assert GROUP_PROMPTS.display(USER) == room_card_name('fr') and GROUP_PROMPTS.resolve(room_card_name('fr')) == USER
    assert GROUP_PROMPTS.display(AGENT) == 'totoro' and GROUP_PROMPTS.resolve('totoro') == AGENT
    # a DM : the `user` card under its own name, the texts and their digest without the room
    assert PROMPTS.display(USER) == USER and PROMPTS.resolve(room_card_name('fr')) == room_card_name('fr')
    assert 'kind' not in PROMPTS.parts() and GROUP_PROMPTS.parts()['kind'] == 'group'
    assert 'hearsay' not in PROMPTS.messages and 'hearsay' in GROUP_PROMPTS.messages
    assert set(PROMPTS.messages) < set(GROUP_PROMPTS.messages)
    assert GROUP_PROMPTS.system != PROMPTS.system and GROUP_PROMPTS.tools != PROMPTS.tools
    assert get_prompts('fr', agent = 'Totoro', kind = 'dm').parts() == PROMPTS.parts()
    assert '{user}' not in GROUP_PROMPTS.user_card['description']

def test_the_prompt_version_of_a_room_differs():
    writer = CardWriter()
    assert writer.prompt_version(GROUP_PROMPTS, 'Totoro') != writer.prompt_version(PROMPTS, 'Totoro')
    assert writer.prompt_version(writer.get_prompts('fr', 'Totoro'), 'Totoro') == writer.prompt_version(PROMPTS, 'Totoro')

##############################
#          Context           #
##############################

def test_the_context_of_a_unit_of_a_room():
    store   = _seeded(
        {'name' : AGENT, 'description' : 'Totoro', 'content' : '- Aime la course.', 'kind' : 'agent'},
        {'name' : 'nausicaa', 'description' : 'Nausicaä, membre du salon', 'content' : '- Court le dimanche.', 'kind' : 'person', 'person' : 'u1'},
        {'name' : 'velo', 'description' : 'Le vélo de Haku', 'content' : '- Bleu.', 'kind' : 'object'}
    )
    context = CardWriter().context(_room(), store)

    assert context.prompts.is_group
    # the card of the room created at its first need, without the name of a member
    assert context.state.cards[USER].version == 0
    assert context.state.cards[USER].description == GROUP_PROMPTS.user_card['description']
    assert context.user_name == GROUP_PROMPTS.message('room_owner')
    # the members and their cards : the bound card shown first after the pinned cards, the new one announced
    assert [(p.name, p.card, p.exists) for p in context.participants] == [('Nausicaä', 'nausicaa', True), ('Haku', 'haku', False)]
    assert context.shown[: 3] == [AGENT, USER, 'nausicaa']
    block = context.blocks['participants'].text
    assert GROUP_PROMPTS.message('participant', name = 'Nausicaä', card = 'nausicaa') in block
    assert GROUP_PROMPTS.message('participant_new', name = 'Haku', card = 'haku') in block
    assert context.people == {'nausicaa' : ('u1', 'Nausicaä'), 'haku' : ('u2', 'Haku')}
    assert context.variables['writer_room_card'] == room_card_name('fr')
    # the excerpt : the authors, the heard message marked
    lines = context.excerpt.split('\n')
    assert '— Nausicaä :' in lines[0] and '— Haku (écouté) :' in lines[2]
    # the card of the room is shown under its displayed name
    assert '### {} '.format(room_card_name('fr')) in context.rendered[USER]

def test_the_context_of_a_dm_is_unchanged():
    store   = _seeded({'name' : 'user', 'description' : 'anna', 'content' : '- Infirmière.', 'kind' : 'user'})
    context = CardWriter().context(unit('Je cours le dimanche.', 'Super !'), store)
    assert not context.prompts.is_group and context.blocks == {} and context.participants == []
    assert 'writer_room_card' not in context.variables and context.user_name == 'anna'
    assert '(écouté)' not in context.excerpt

##############################
#        Run, commit         #
##############################

_PROGRAM = '\n'.join([
    'write("haku", "Haku, membre du salon", "- Membre du salon.", kind="person", evidence=[T3])',
    'edit("nausicaa", old=None, new="- A couru son premier semi-marathon en 1h52, selon Haku.", evidence=[T1, T3])',
    'edit("{}", old=None, new="- Les membres parlent de course a pied.", evidence=[T1])'.format(room_card_name('fr')),
    '```'
])

def test_the_commit_binds_the_cards_of_the_members(llm):
    store   = _seeded({'name' : 'nausicaa', 'description' : 'Nausicaä', 'content' : '- Court.', 'kind' : 'person'})
    writer  = CardWriter()
    context = writer.context(_room(), store)
    assert [(p.card, p.exists) for p in context.participants] == [('nausicaa', True), ('haku', False)]

    llm.model.reply_text = [_PROGRAM, '# rien a corriger\n```']
    result  = writer.run(context, llm)
    assert [op.error for op in result.rejected] == []
    assert result.kind == 'group' and result.people == [['u1', 'Nausicaä', 'nausicaa'], ['u2', 'Haku', 'haku']]

    rejected, _ = store.commit(
        result.operations, unit = result.unit, t = 2., base = result.base, prompts = result.prompts, people = result.people
    )
    assert rejected == []
    assert store.get('nausicaa').person == 'u1' and store.get('haku').person == 'u2'
    assert store.get(USER).lines == ['- Les membres parlent de course a pied.']
    binds = [record for record in store.journal if record['op'] == BIND]
    assert sorted(record['card'] for record in binds) == ['haku', 'nausicaa']
    # the record of the result keeps the kind and the members (the commit of a decision again)
    restored = WriteResult.from_record(result.to_record())
    assert restored.kind == 'group' and restored.people == result.people
    # a second commit of the unit : nothing
    assert store.commit(result.operations, unit = result.unit, t = 3., base = result.base, prompts = result.prompts, people = result.people) == ([], [])

def test_a_new_name_of_a_member_is_an_alias(llm):
    store = _seeded({'name' : 'nausicaa', 'description' : 'Nausicaä', 'content' : '- Court.', 'kind' : 'person', 'person' : 'u1'})
    unit_ = room_unit(('Nausi', 'u1', 'Totoro, j ai changé de pseudo !'), (None, None, 'Joli !'))
    context = CardWriter().context(unit_, store)
    assert [(p.name, p.card) for p in context.participants] == [('Nausi', 'nausicaa')]

    llm.model.reply_text = ['edit("nausicaa", old=None, new="- A changé de pseudo pour Nausi.", evidence=[T1])\n```', '# rien a corriger\n```']
    result = CardWriter().run(context, llm)
    store.commit(result.operations, unit = result.unit, t = 2., base = result.base, prompts = result.prompts, people = result.people)
    assert store.get('nausicaa').aliases == ['Nausi'] and store.get('nausicaa').person == 'u1'

##############################
#          Review            #
##############################

def _hearsay(code):
    s   = state(card('nausicaa', '- Court.', kind = 'person'), card('haku', '- Kiné.', kind = 'person'))
    api = toolkit(s, _room(), prompts = GROUP_PROMPTS, people = {'nausicaa' : ('u1', 'Nausicaä'), 'haku' : ('u2', 'Haku')})
    round_ = run(api, code)
    return [message for _, message in check_round(round_, GROUP_PROMPTS, people = api.people, speakers = api.speakers)]

def test_the_hearsay_check():
    line = '- A couru en 1h52.'
    warned = _hearsay('edit("nausicaa", old=None, new="{}", evidence=[T3])'.format(line))
    assert warned == [GROUP_PROMPTS.message('hearsay', line = line, name = 'Nausicaä')]
    # attributed, or with a message of the member in evidence : nothing
    assert _hearsay('edit("nausicaa", old=None, new="- A couru en 1h52, selon Haku.", evidence=[T3])') == []
    assert _hearsay('edit("nausicaa", old=None, new="{}", evidence=[T1, T3])'.format(line)) == []
    # a card that is not a member's
    assert _hearsay('write("course", "La course", "- Semi en 1h52.", evidence=[T3])') == []

def test_the_hearsay_check_is_judged_per_operation():
    """ A line of another member about a card written from the member's own message is still warned """
    warned = _hearsay('\n'.join([
        'write("course", "La course", "- Un semi en avril.", evidence=[T1])',
        'edit("nausicaa", old=None, new="- A un chat.", evidence=[T3])'
    ]))
    assert warned == [GROUP_PROMPTS.message('hearsay', line = '- A un chat.', name = 'Nausicaä')]
    warned = _hearsay('\n'.join([
        'edit("nausicaa", old=None, new="- Court le dimanche.", evidence=[T1])',
        'edit("nausicaa", old=None, new="- A couru en 1h52.", evidence=[T3])'
    ]))
    assert warned == [GROUP_PROMPTS.message('hearsay', line = '- A couru en 1h52.', name = 'Nausicaä')]

def test_the_hearsay_check_on_an_absent_person():
    """ In a room, what is said of an absent person (a card of a person bound to no member) is always reported """
    warned = _hearsay('write("seiji", "Seiji", "- S est casse le poignet.", kind="person", evidence=[T3])')
    assert warned == [GROUP_PROMPTS.message('hearsay', line = '- S est casse le poignet.', name = 'seiji')]
    assert _hearsay('write("seiji", "Seiji", "- S est casse le poignet, selon Haku.", kind="person", evidence=[T3])') == []
    assert _hearsay('write("ski", "Le ski", "- Station de Tignes.", evidence=[T3])') == []
