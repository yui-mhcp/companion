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

""" The cards borrowed from the other conversations (option ``elsewhere`` of the ``cards`` memory) : the roots of their
families in a conversation the reader may read (the rule of the audience) listed in its index under a prefix, read by
``read('{prefix}:{name}')`` within their family only (their pointers prefixed), never mixed with the cards of the reader,
their lines in the provenance of the turn — nothing without the option (byte-identical), nothing from a conversation
the reader may not read. """

from types import SimpleNamespace

import pytest

from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.elsewhere import elsewhere_options, render
from models.nlu.memory.library import DocumentLibrary

from ._helpers import T0, card_memories

ELSEWHERE   = {'families' : ['nous']}
ROOM_CARDS  = [
    {'name' : 'nous', 'kind' : 'relation', 'description' : 'Totoro et le salon', 'content' : '- On rit beaucoup ensemble.\n- Voir nous-moments pour nos souvenirs.'},
    {'name' : 'nous-moments', 'kind' : 'relation', 'description' : 'Nos moments', 'content' : '- La soirée jeux du vendredi.', 'parent' : 'nous'},
    {'name' : 'haku', 'kind' : 'person', 'description' : 'Haku', 'content' : '- Aime le jazz.'},
]
DM_CARDS    = [{'name' : 'nous', 'kind' : 'relation', 'description' : 'Totoro et Claude', 'content' : '- Nos longues discussions du soir.'}]

def _turn(memories, now = T0 + 3600):
    return SimpleNamespace(session = memories.session, kwargs = {'user' : 'Claude', 'agent' : 'Totoro'}, now = now, message = None)

def _room(model, directory, conv_id = 'nausicaa', *, audience = ('claude', 'nausicaa'), speakers = (('Claude', 'claude'), ('Nausicaä', 'nausicaa')),
          name = 'Serveur / #stats', description = 'révisions', cards = ROOM_CARDS, t = T0):
    """ A room of the agent : its cards seeded, its audience, a session of its `speakers` at `t`, persisted """
    memories = card_memories(model, conv_id = conv_id, directory = directory, kind = 'group', seed = {'cards' : cards})
    conv, session = memories.conv, memories.session
    conv.declare_audience(list(audience) if audience is not None else None)
    conv.rename(name)
    conv.describe(description)
    for i, (user, user_id) in enumerate(speakers):
        session.add_message(text = 'salut', role = 'user', user = user, user_id = user_id, time = t + i)
    session.save(conv.get_session_dir(session.id))
    conv.save()
    return memories

def _dm(model, directory, ** cards):
    memories = card_memories(model, conv_id = 'claude', directory = directory, kind = 'dm', seed = {'cards' : DM_CARDS}, ** cards)
    memories.conv.add_participant('claude')
    memories.conv.save()
    return memories

def _release(* memories):
    for memory in memories:
        CardStore.release(memory.conv.conv_dir)
        DocumentLibrary.release(memory.conv.conv_dir)

def _index(memories):
    return memories['cards'].frozen(_turn(memories)).items['memory_index']['text']

def test_the_roots_of_a_readable_room_are_listed_and_read(tool_llm, tmp_path):
    directory = str(tmp_path)
    room = _room(tool_llm, directory)
    dm   = _dm(tool_llm, directory, elsewhere = ELSEWHERE)
    try:
        cards, turn = dm['cards'], _turn(dm)
        texts = render.get_texts('fr')
        index = _index(dm)
        assert '[{}]'.format(texts['group']) in index and 'stats:nous' in index and 'Nausicaä' in index and 'révisions' in index
        # the other cards of the room are never listed
        assert 'haku' not in index and 'stats:nous-moments' not in index

        text = cards.read_card(turn, 'stats:nous')
        assert 'On rit beaucoup' in text and 'stats:nous-moments' in text
        # the header tells where the card comes from, its handle included
        assert texts['handle'].format(handle = 'stats') in text
        # its own `nous` stays the card of the conversation
        assert 'longues discussions' in cards.read_card(turn, 'nous') and 'On rit' not in cards.read_card(turn, 'nous')
        assert 'soirée jeux' in cards.read_card(turn, 'stats:nous-moments')
        # out of the borrowed families, or an unknown prefix : never read
        refused = cards.read_card(turn, 'stats:haku')
        assert 'jazz' not in refused and 'stats:nous' in refused
        assert 'jazz' not in cards.read_card(turn, 'porco:haku')

        # a borrowed card unknown : a read without card
        reads = {read['name'] : (read['card'], read['outcome']) for read in cards.surface()['cards_reads']}
        assert reads['stats:nous'] == ('stats:nous', 'found') and reads['stats:haku'] == (None, 'unknown')
        surface = cards.surface()['cards_elsewhere']
        assert surface['sources'] == [{'prefix' : 'stats', 'conv' : 'nausicaa', 'roots' : ['nous']}]
        assert [read['card'] for read in surface['reads']] == ['nous', 'nous-moments', None]
        origins = {origin for origin, _ in cards.rendered.blocks.get('read', [])}
        assert '@nausicaa' in origins
        assert cards.get_config()['elsewhere'] == {'families' : ['nous'], 'max_conversations' : 3, 'max_names' : 5}
    finally:
        _release(room, dm)

def test_only_the_rooms_the_reader_may_read(tool_llm, tmp_path):
    directory = str(tmp_path)
    rooms = [
        _room(tool_llm, directory, 'porco', audience = ('porco', 'satsuki'), speakers = (('Porco', 'porco'), )),
        _room(tool_llm, directory, 'unknown', audience = None),
    ]
    dm = _dm(tool_llm, directory, elsewhere = ELSEWHERE)
    try:
        assert dm['cards'].sources() == []
        assert '[{}]'.format(render.get_texts('fr')['group']) not in (_index(dm) or '')
    finally:
        _release(dm, * rooms)

def test_the_prefix_of_a_room(tool_llm, tmp_path):
    directory = str(tmp_path)
    # the same handle twice : numbered in the order of the ids, whatever the most recent ; then the description, then
    # the first speaker out of the audience of the reader
    rooms = [
        _room(tool_llm, directory, 'a', name = 'Serveur / #general', t = T0 + 100),
        _room(tool_llm, directory, 'b', name = 'Autre / #general'),
        _room(tool_llm, directory, 'c', name = None, description = 'Aide aux révisions'),
        _room(tool_llm, directory, 'd', name = None, description = None),
    ]
    dm = _dm(tool_llm, directory, elsewhere = {** ELSEWHERE, 'max_conversations' : 4})
    try:
        prefixes = {source['conv'] : source['prefix'] for source, _ in dm['cards'].sources()}
        assert prefixes == {'a' : 'general', 'b' : 'general2', 'c' : 'aide-aux-revisions', 'd' : 'nausicaa'}
    finally:
        _release(dm, * rooms)

def test_nothing_without_the_option(tool_llm, tmp_path):
    directory = str(tmp_path)
    room  = _room(tool_llm, directory)
    plain = _dm(tool_llm, directory)
    try:
        cards = plain['cards']
        assert cards.elsewhere is None and cards.sources() == [] and 'elsewhere' not in cards.get_config()
        assert 'cards_elsewhere' not in cards.surface() and 'nausicaa:nous' not in _index(plain)
        assert 'On rit' not in cards.read_card(_turn(plain), 'nausicaa:nous')
    finally:
        _release(room, plain)

def test_the_index_is_unchanged_without_a_readable_room(tool_llm, tmp_path):
    plain   = _dm(tool_llm, str(tmp_path / 'plain'))
    reading = _dm(tool_llm, str(tmp_path / 'reading'), elsewhere = ELSEWHERE)
    try:
        assert reading['cards'].frozen(_turn(reading)).items == plain['cards'].frozen(_turn(plain)).items
    finally:
        _release(plain, reading)

def test_a_store_of_the_agent_borrows_nothing(tool_llm, tmp_path):
    with pytest.raises(ValueError):
        card_memories(tool_llm, directory = str(tmp_path), store = 'agent', elsewhere = ELSEWHERE)

@pytest.mark.parametrize('value', [True, {}, {'families' : []}, {'families' : ['nous'], 'max_conversations' : 0}, {'other' : 1}])
def test_invalid_options(value):
    with pytest.raises(ValueError):
        elsewhere_options(value)
    assert elsewhere_options(None) is None and elsewhere_options(False) is None
    assert elsewhere_options({'families' : 'nous'})['families'] == ['nous']
