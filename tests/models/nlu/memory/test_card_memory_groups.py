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

""" The ``cards`` memory in a room (a conversation of kind ``group``, written with ``groups``) : its units recorded
with their kind and written with the texts of a room, the cards of its members bound to them by the commit, the card
of the room read under its displayed name, the card of the author of a message linked by the prefetch — and a DM
unchanged (its units without kind, its prompt without the texts of a room) """

from types import SimpleNamespace

from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.card import USER
from models.nlu.memory.cards.special import room_card_name
from models.nlu.memory.cards.writer.prompts import get_prompts

from ._helpers import REVIEW, T0, card_memories, close_session, hear, play_turn, program

_PROGRAM = program(
    'write("pazu", "Pazu, membre du salon", "- Membre du salon.", kind="person", evidence=[T3])',
    'edit("anna", old=None, new="- Fait du velo.", evidence=[T1])'
)

def _prompts(llm):
    return [llm.tokenizer.decode(list(call['inputs'][0])) for call in llm.model.calls]

def _room(model, ** cards):
    seed = {'cards' : [{'name' : 'anna', 'description' : 'Anna', 'content' : '- Membre du salon.', 'kind' : 'person'}]}
    return card_memories(model, kind = 'group', groups = True, seed = seed, writer = {'max_turns' : 10}, ** cards)

def test_a_room_is_written_with_the_texts_of_a_room(tool_llm):
    memories = _room(tool_llm)
    tool_llm.model.calls.clear()
    tool_llm.model.reply_text = [_PROGRAM, REVIEW]
    play_turn(memories, 'Totoro, je fais du velo tous les jours', T0, user = 'anna')
    hear(memories, 'Moi je suis nouveau ici', T0 + 30, user = 'pazu')
    play_turn(memories, 'Bienvenue pazu', T0 + 60, user = 'anna')
    close_session(memories.conv, memories, now = T0 + 120)

    cards = memories['cards']
    assert [record.get('kind', None) for record in cards.unit_log] == ['group']
    prompt = _prompts(tool_llm)[0]
    assert 'Participants' in prompt and '`{}`'.format(room_card_name('fr')) in prompt
    # the cards of the members bound to them (their `user`, the harness passing no `user_id`)
    assert cards.store.get('anna').person == 'anna' and cards.store.get('pazu').person == 'pazu'
    decision = list(cards.decisions)[-1]
    assert decision['kind'] == 'group' and [member[2] for member in decision['people']] == ['anna', 'pazu']

    # the reader : the card of the room under its displayed name, the card of the author linked
    turn = SimpleNamespace(session = memories.session, kwargs = {'user' : 'pazu'}, message = None)
    assert cards.display_names(turn)[USER] == room_card_name('fr')
    assert cards.author_card(turn, cards.store.state.cards) == 'pazu'
    CardStore.release(None)

def test_a_dm_is_unchanged(tool_llm):
    memories = card_memories(tool_llm, writer = {'max_turns' : 10})
    tool_llm.model.calls.clear()
    tool_llm.model.reply_text = [program('edit("user", old=None, new="- Fait du velo.", evidence=[T1])'), REVIEW]
    play_turn(memories, 'Je fais du velo tous les jours', T0, user = 'anna')
    close_session(memories.conv, memories, now = T0 + 120)

    cards = memories['cards']
    assert [record.get('kind', None) for record in cards.unit_log] == [None]
    prompt = _prompts(tool_llm)[0]
    assert 'Participants' not in prompt
    decision = list(cards.decisions)[-1]
    assert 'kind' not in decision and 'people' not in decision
    assert cards.store.get('user').person is None
    turn = SimpleNamespace(session = memories.session, kwargs = {'user' : 'anna'}, message = None)
    assert cards.display_names(turn)[USER] == 'anna' and cards.author_card(turn, cards.store.state.cards) is None
    assert get_prompts('fr').display(USER) == USER
