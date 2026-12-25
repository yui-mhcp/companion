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

""" The skills of the ``cards`` memory (its face ``CardMemorySkills``, presenting the offer of the turn) : inert without
its option or without skills in the turn ; the skills presented as deferred tools ; a card per skill (``skill-echo``),
never in the store, readable (``read``, the prefetch within its quota, its line scored on its descriptions and
examples), merged with the card of the same name of the store (the memory of its workshop), out of the index like its
whole family (the entry ``skills`` standing for them) ; ``read('skills')`` lists them with their calls and the workshops
without skill ; ``open`` a skill (its schema), else a document, else why not ; the skills of a workshop offered in it
only ; the family of the skills owned by no pass ; the source of the skills never an option of the memory. """

import sys
import json

from types import SimpleNamespace

import pytest

from models.nlu.conversations import Conversation, InnerConversation, InnerPolicy
from models.nlu.memory import build_memories
from models.nlu.memory.cards import Card
from models.nlu.memory.cards.reader.render import FOUND
from models.nlu.memory.cards.reader import OpenTool
from models.nlu.memory.cards.reader.open import UNKNOWN
from models.nlu.memory.cards.skills import FAMILY_KEY, SKILLS_OPTIONS, render, skills_options
from models.nlu.tools.skills import SkillLibrary, SkillTool, beta_key, types_note
from models.nlu.memory.cards.reader.render import _more_lines, get_texts

from ._helpers import T0, FakeEmbedder
from ..tools.skills._helpers import write_skill

FR      = render.get_texts('fr')
# every line a candidate of the prefetch
EVERY_LINE  = {'threshold' : None, 'margin' : None}

@pytest.fixture
def skills_dir(tmp_path):
    root = tmp_path / 'skills'
    write_skill(root, 'echo')
    write_skill(root, 'broken', code = 'def echo(*args):\n    return 1\n')
    yield root
    SkillLibrary.release()

def _options(root, ** kwargs):
    return {'directory' : str(root), 'python' : sys.executable, 'timeout' : 10, ** kwargs}

def _memory(tmp_path, conv = None, *, skills = None, present = True, seed = None, ** options):
    """ The memories of `conv` : its `cards` presenting the skills (`present`, its option `skills`) — the library of
        `skills` (its source) given to its turns, as the model does (`memories.library`) """
    if conv is None: conv = Conversation(id = 'dm', directory = str(tmp_path / 'agent'), kind = 'dm')
    session, _ = conv.resolve_session(T0)
    cards = {'writer' : False, 'embedder' : FakeEmbedder(), 'prefetch' : EVERY_LINE, ** options}
    if present: cards['skills'] = present
    if seed: cards['seed'] = {'cards' : seed}
    memories = build_memories(conv, session, {'cards' : cards})
    memories.load()
    memories.library = SkillLibrary.open(skills, agent_dir = conv.directory)
    return memories, memories['cards']

def _turn(memories, text, now = T0):
    """ A turn : its skills offered (`Turn.skills`), then its tools, those of the memories before the skills """
    session = memories.session
    offer   = memories.library.offer(memories.conv, now = now) if memories.library is not None else None
    turn    = SimpleNamespace(session = session, message = None, pred = None, now = now, query = text, skills = offer, kwargs = {
        'user' : 'anna', 'lang' : 'fr', 'agent' : 'Totoro'
    })
    memories.emit('turn_begin', turn)
    tools = list(memories.get_tools(turn)) + (offer.tools() if offer is not None else [])
    turn.tools      = {tool.name : tool for tool in tools}
    turn.selectors  = memories.get_selectors(turn)
    turn.message    = session.add_message(text = text, role = 'user', user = 'anna', time = now)
    session.add_message(text = 'ok', role = 'assistant', time = now)
    memories.emit('turn_end', turn)
    return turn

def _index(turn):
    selector = turn.selectors.get('memory_index_selector', None)
    return selector['items'][0]['text'] if selector else ''

def _prefetched(turn):
    selector = turn.selectors.get('cards_selector', None)
    return {item['title'] : item for item in (selector or {}).get('items', ())}

def test_options():
    assert skills_options(None) is None and skills_options(False) is None and skills_options(True) == SKILLS_OPTIONS
    options = skills_options({'prefetch' : {'max_lines' : 2}})
    assert options['prefetch'] == {'max_lines' : 2} and options['family'] == SKILLS_OPTIONS['family']
    for value in ({'unknown' : 1}, '~/skills'):
        with pytest.raises(ValueError): skills_options(value)

def test_the_source_of_the_skills_is_never_an_option_of_the_memory():
    """ Where the skills live is the option `skills` of the request : an option of the source is refused """
    for key in ('repository', 'directory', 'python', 'timeout'):
        with pytest.raises(ValueError): skills_options({key : 1})

def test_inert_without_skills(tmp_path, skills_dir):
    memories, memory = _memory(tmp_path, present = None)
    turn = _turn(memories, 'répète bonjour trois fois')
    assert 'skills' not in memory.get_config() and 'cards_skills' not in memory.surface()
    assert not any(isinstance(tool, SkillTool) for tool in turn.tools.values()) and 'open' not in turn.tools
    assert not any(key.startswith(FAMILY_KEY) for key in memory.families)
    # presenting the skills of a turn without skills : nothing
    memories, memory = _memory(tmp_path / 'none')
    turn = _turn(memories, 'bonjour')
    assert 'cards_skills' not in memory.surface() and 'open' not in turn.tools and '[skills]' not in _index(turn)

def test_the_skills_are_deferred_tools(tmp_path, skills_dir):
    memories, memory = _memory(tmp_path, skills = _options(skills_dir))
    turn  = _turn(memories, 'bonjour')
    tools = turn.tools
    assert isinstance(tools['echo'], SkillTool) and tools['echo'].deferred and 'broken' not in tools
    assert isinstance(tools['open'], OpenTool) and not tools['open'].deferred
    assert tools['open'].to_json('fr')['function']['parameters']['required'] == ['name']

    surface = memory.surface()['cards_skills']
    assert surface['offered'] == {'echo' : tools['echo'].version} and list(surface['invalid']) == ['broken']
    assert memory.get_config()['skills'] == SKILLS_OPTIONS

def test_skills_without_presentation_are_declared(tmp_path, skills_dir):
    """ A memory not presenting the skills : declared tools, neither card, nor index entry, nor `open` """
    memories, memory = _memory(tmp_path, skills = _options(skills_dir), present = None)
    turn = _turn(memories, 'bonjour')
    assert not turn.tools['echo'].deferred and turn.tools['echo'].aliases == () and 'open' not in turn.tools
    assert '[skills]' not in _index(turn) and 'cards_skills' not in memory.surface()

def test_index_entry_and_listing(tmp_path, skills_dir):
    seed = [
        {'name' : 'skill-echo', 'kind' : 'topic', 'description' : 'atelier echo', 'content' : '- Choisi avec Nausicaä.'},
        {'name' : 'skill-old', 'kind' : 'topic', 'description' : 'un vieil atelier', 'content' : '- Abandonné.'},
        {'name' : 'jardin', 'kind' : 'topic', 'description' : 'le potager', 'content' : '- Tomates.'}
    ]
    memories, memory = _memory(tmp_path, skills = _options(skills_dir), seed = seed)
    turn  = _turn(memories, 'bonjour')
    index = _index(turn)
    assert '[skills]' in index and render.index_line(['echo'], 1, FR) in index
    assert 'jardin' in index and 'skill-echo' not in index and 'skill-old' not in index

    listing = memory.read_card(turn, 'skills')
    call    = turn.tools['echo'].call_text()
    assert '`{}`'.format(call) in listing and 'Répète un texte.' in listing
    assert FR['workshops_title'] in listing and '`skill-old`' in listing and '`skill-echo`' not in listing
    assert memory.read_card(turn, 'compétences') == listing
    assert memory.surface()['cards_skills']['listed']

def test_the_index_entry_names_the_skills_within_its_budget():
    names = ['alpha', 'beta', 'gamma', 'delta']
    line  = render.index_line(names, 0, FR)
    assert all(name in line for name in names)
    # the budget of the names (one token per word) : the names beyond it counted
    short = render.index_line(names, 0, FR, count = lambda text: len(text.split()), max_tokens = 2)
    assert 'alpha' in short and 'beta' in short and 'delta' not in short and FR['index_more'].format(n = 2) in short
    # the workshops without skill only
    assert render.index_line([], 2, FR) is not None and render.index_line([], 0, FR) is None

def test_the_card_of_a_skill(tmp_path, skills_dir):
    seed = [{'name' : 'skill-echo', 'kind' : 'topic', 'description' : 'atelier echo', 'content' : '- Choisi avec Nausicaä.'}]
    memories, memory = _memory(tmp_path, skills = _options(skills_dir), seed = seed)
    turn = _turn(memories, 'bonjour')
    text = memory.read_card(turn, 'skill-echo')
    line = render.call_line(turn.tools['echo'].call_text(), FR)
    # the line of the skill first, then the memory of its workshop
    assert text.index(line) < text.index('Choisi avec Nausicaä.') and 'Répète un texte.' in text
    assert '({})'.format(FR['kind']) in text
    # never written in the store
    assert memory.store.state.cards['skill-echo'].lines == ['- Choisi avec Nausicaä.']

def test_open(tmp_path, skills_dir):
    seed = [{'name' : 'skill-echo', 'kind' : 'topic', 'description' : 'atelier echo', 'content' : '- Choisi avec Nausicaä.'}]
    memories, memory = _memory(tmp_path, skills = _options(skills_dir), seed = seed)
    turn = _turn(memories, 'bonjour')
    open_ = turn.tools['open']
    view  = open_(name = 'echo')
    assert json.dumps(turn.tools['echo'].to_json('fr'), ensure_ascii = False) in view
    assert 'Use it to repeat a text.' in view and FR['view_card'].format(card = 'skill-echo') in view
    assert open_(name = 'skill-echo') == view and open_(name = 'Echo') == view
    # `read` of the name of a skill : its view ; of the name of its card : the card
    assert memory.read_card(turn, 'echo') == view and memory.read_card(turn, '`echo`') == view
    assert memory.read_card(turn, 'skill-echo') != view and 'Choisi avec Nausicaä.' in memory.read_card(turn, 'skill-echo')
    assert open_(name = 'météo') == UNKNOWN['skills'].get('fr').format(name = 'météo')
    assert memory.surface()['cards_skills']['opened'] == ['echo'] * 5
    # the card of its workshop before its schema, its call last (no date : no note)
    call = render.call_line(turn.tools['echo'].call_text(), FR)
    assert view.index(FR['view_card'].format(card = 'skill-echo')) < view.index(FR['view_schema'])
    assert view.rstrip().endswith(call)

def test_prefetch(tmp_path, skills_dir):
    memories, memory = _memory(tmp_path, skills = _options(skills_dir), seed = [
        {'name' : 'jardin', 'kind' : 'topic', 'description' : 'le potager', 'content' : '- Tomates et courgettes.'}
    ])
    turn  = _turn(memories, 'tu peux répète bonjour trois fois')
    items = _prefetched(turn)
    assert 'skill-echo' in items and items['skill-echo']['lines'] == [0]
    assert render.call_line(turn.tools['echo'].call_text(), FR) in items['skill-echo']['text']
    # the extract shows the skill under the name of its tool, never the name of its card
    assert 'skill-echo' not in items['skill-echo']['text'] and 'echo' in items['skill-echo']['text'].split('\n')[0]
    # a call by the name of its card runs it
    assert turn.tools['echo'].aliases == ('skill-echo', )

def test_the_prefetch_shows_the_call_of_a_skill_only(tmp_path, skills_dir):
    # the memory of the workshop of `echo` and an abandoned workshop, written with the words of a message far from the
    # skill : without the rule, they would take the single line of the family
    text = 'les tomates du potager sont rouges et sucrées'
    seed = [
        {'name' : 'skill-echo', 'kind' : 'topic', 'description' : 'atelier echo', 'content' : '- {}'.format(text)},
        {'name' : 'skill-old', 'kind' : 'topic', 'description' : 'un vieil atelier', 'content' : '- {}'.format(text)}
    ]
    memories, memory = _memory(tmp_path, skills = _options(skills_dir), seed = seed)
    turn  = _turn(memories, text)
    items = _prefetched(turn)
    assert 'skill-old' not in items and items['skill-echo']['lines'] == [0]
    assert render.call_line(turn.tools['echo'].call_text(), FR) in items['skill-echo']['text']
    assert text not in items['skill-echo']['text']
    # the score of each skill offered, observed
    assert set(memory.surface()['cards_skills']['scores']) == {'echo'}

def test_prefetch_threshold_and_quota(tmp_path, skills_dir):
    write_skill(skills_dir, 'echo_two', metadata = {'entry' : 'skill.py:echo'})
    memories, memory = _memory(tmp_path, skills = _options(skills_dir), prefetch = {'threshold' : 0.3, 'margin' : None})
    assert 'skill-echo' not in _prefetched(_turn(memories, 'les tomates du potager sont rouges'))
    items = _prefetched(_turn(memories, 'répète bonjour trois fois', now = T0 + 10))
    # the quota of the family : a single line of a skill
    assert len([name for name in items if name.startswith('skill-')]) == 1

def test_workshop(tmp_path, skills_dir):
    agent  = str(tmp_path / 'agent')
    parent = Conversation(id = 'dm', directory = agent, kind = 'dm')
    session, _ = parent.resolve_session(T0)
    parent.save(session)
    inner  = InnerConversation(
        parent = 'dm', inner_id = 'create_skill-1', directory = agent, opener = {'kind' : 'tool', 'tool' : 'create_skill'},
        policy = InnerPolicy(family = 'skill').resolve()
    )
    beta = skills_dir / 'beta' / beta_key(inner.id)
    write_skill(beta, 'echo', code = 'def echo(text: str) -> str:\n    return text\n', test = None)
    write_skill(beta, 'shout', code = 'def shout(text: str) -> str:\n    return text.upper()\n', test = None,
                entry = 'skill.py:shout')

    memories, memory = _memory(tmp_path, inner, skills = _options(skills_dir))
    turn = _turn(memories, 'bonjour')
    assert turn.tools['echo'].beta and turn.tools['echo'].call_text() == 'echo(text: str)'
    assert turn.tools['shout']('a') == 'A' and FR['beta'] in memory.read_card(turn, 'skills')
    assert memory.surface()['cards_skills']['beta'] == ['echo', 'shout']
    # the family of the inner conversation holds the family of the skills : no family of its own
    assert not any(key.startswith(FAMILY_KEY) for key in memory.families)

    # elsewhere, the active skills only
    other, _ = _memory(tmp_path, Conversation(id = 'other', directory = agent, kind = 'dm'), skills = _options(skills_dir))
    tools = _turn(other, 'bonjour').tools
    assert not tools['echo'].beta and 'shout' not in tools

def test_a_workshop_opened_again_shows_its_memory(tmp_path, skills_dir):
    """ In its own workshop, the card of a skill is a card like any other : what was decided before in the prefetch (beside
        its call, out of the quota of the family), under the name to `read` for its other lines """
    agent  = str(tmp_path / 'agent')
    parent = Conversation(id = 'dm', directory = agent, kind = 'dm')
    session, _ = parent.resolve_session(T0)
    parent.save(session)
    inner  = InnerConversation(
        parent = 'dm', inner_id = 'create_skill-1', name = 'echo', directory = agent,
        opener = {'kind' : 'tool', 'tool' : 'create_skill'}, policy = InnerPolicy(family = 'skill').resolve()
    )
    write_skill(skills_dir / 'beta' / beta_key(inner.id), 'echo')
    decided = 'Nausicaä veut une réponse courte pour le potager.'
    seed    = [{
        'name' : 'skill-echo', 'kind' : 'topic', 'description' : 'atelier echo',
        'content' : '- {}\n- Le ton reste neutre.'.format(decided)
    }]
    options = {'skills' : _options(skills_dir), 'seed' : seed, 'writer' : {}, 'inner_name' : 'echo'}

    # the nearest line only : a line of the workshop, then every line (the call and the memory)
    memories, memory = _memory(tmp_path, inner, prefetch = {** EVERY_LINE, 'max_lines' : 1}, ** options)
    turn = _turn(memories, decided)
    item = _prefetched(turn)['skill-echo']
    assert item['lines'] == [1] and decided in item['text'] and not item['complete']
    assert 'cards_prefetch_failed' not in memory.surface()
    # the marker of the other lines names the card, whose `read` gives them all
    assert _more_lines(get_texts('fr'), 2, 'skill-echo', True) in item['text']
    text = memory.read_card(turn, 'skill-echo')
    assert decided in text and turn.tools['echo'].call_text() in text

    memories, _ = _memory(tmp_path, inner, ** options)
    item = _prefetched(_turn(memories, decided))['skill-echo']
    assert item['lines'] == [0, 1, 2] and item['complete']

def test_the_family_of_the_skills_is_owned_by_no_pass(tmp_path, skills_dir):
    _, memory = _memory(tmp_path, skills = _options(skills_dir))
    family = memory.families[FAMILY_KEY + 'skill']
    assert family.contains('skill-echo') and family.name_bonus == 0
    assert memory.family_of('skill-echo') is family

def test_documents_and_skills_share_open(tmp_path, skills_dir):
    folder = tmp_path / 'agent' / 'documents'
    folder.mkdir(parents = True)
    (folder / 'notes.txt').write_text('Le chat dort sur le canapé tout l\'après-midi.', encoding = 'utf-8')
    memories, memory = _memory(
        tmp_path, skills = _options(skills_dir), store = 'agent', documents = {'cards' : False, 'max_wait' : 1}
    )
    turn = _turn(memories, 'bonjour')
    tool = turn.tools['open']
    assert isinstance(tool, OpenTool) and list(turn.tools).count('open') == 1
    assert 'compétence' in tool.get_description('fr') and 'document' in tool.get_description('fr')
    assert 'Use it to repeat a text.' in tool(name = 'echo')
    assert 'notes' in tool(name = 'notes.txt')
    # each face keeps its own listing
    assert 'notes' in memory.read_card(turn, 'documents') and '`echo(' in memory.read_card(turn, 'skills')

DATED = '''
import datetime
from typing import Optional

def echo(when: Optional[tuple[datetime.date, datetime.date]] = None, today: datetime.date = None) -> dict:
    return {'when' : list(when) if when else None, 'today' : today}
'''

def test_the_dates_of_a_skill_are_read_from_the_turn(tmp_path):
    root = tmp_path / 'dated'
    write_skill(root, 'echo', code = DATED, test = None)
    try:
        memories, memory = _memory(tmp_path, skills = _options(root))
        turn = _turn(memories, 'bonjour')
        today = __import__('models.nlu.dates', fromlist = ['x']).to_datetime(T0, memory.tz).date()
        tomorrow = (today + __import__('datetime').timedelta(days = 1)).isoformat()
        assert turn.tools['echo'](when = 'demain') == {'when' : [tomorrow, tomorrow], 'today' : today.isoformat()}

        iso_memories, _ = _memory(tmp_path / 'iso', skills = _options(root, soft_dates = False))
        assert not _turn(iso_memories, 'bonjour').tools['echo'].soft_dates
    finally:
        SkillLibrary.release()

DAY = '''
import datetime

def echo(day: datetime.date, today: datetime.date = None) -> str:
    return day
'''

def test_the_note_of_the_dates_comes_once_after_the_calls(tmp_path):
    """ A skill taking a date : its view ends with its call then the note, `read('skills')` and the `cards` block hold
        the note once, after the calls, whatever the number of dated skills ; the extract of a skill with the memory of
        its workshop is its line alone (no marker asking for a `read`) """
    root = tmp_path / 'dated'
    write_skill(root, 'echo', code = DATED, test = None)
    write_skill(root, 'echo_day', code = DAY, test = None, metadata = {'entry' : 'skill.py:echo'})
    seed = [{'name' : 'skill-echo', 'kind' : 'topic', 'description' : 'atelier echo', 'content' : '- Choisi avec Nausicaä.\n- En dix minutes.'}]
    try:
        memories, memory = _memory(tmp_path, skills = _options(root), seed = seed, present = {'prefetch' : {'max_lines' : 2}})
        turn  = _turn(memories, 'répète bonjour trois fois')
        note  = types_note(['period'], 'fr')
        view  = turn.tools['open'](name = 'echo')
        assert view.endswith(render.call_line(turn.tools['echo'].call_text(), FR) + '\n' + note)

        listing = memory.read_card(turn, 'skills')
        both    = types_note(['date', 'period'], 'fr')
        assert listing.count(both) == 1 and listing.index(both) > listing.index(FR['listing_hint'])

        items = _prefetched(turn)
        assert {'skill-echo', 'skill-echo-day'} <= set(items)
        texts = [item['text'] for item in items.values()]
        assert sum(text.count(both) for text in texts) == 1 and texts[-1].rstrip().endswith(both)
        text = items['skill-echo']['text']
        assert 'Choisi avec Nausicaä.' not in text and _more_lines(memory._texts, 2, 'echo', True) not in text
        assert items['skill-echo']['complete'] and items['skill-echo']['lines'] == [0]
    finally:
        SkillLibrary.release()

def test_read_keeps_a_card_named_like_a_skill(tmp_path, skills_dir):
    seed = [{'name' : 'echo', 'kind' : 'topic', 'description' : "l'écho de la montagne", 'content' : '- Il résonne trois fois.'}]
    memories, memory = _memory(tmp_path, skills = _options(skills_dir), seed = seed)
    turn = _turn(memories, 'bonjour')
    assert 'Il résonne trois fois.' in memory.read_card(turn, 'echo')
