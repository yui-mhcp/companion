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

""" The queue of the gate (`cards/gate/context.py`) : the cards to ask (an undecided sub-card, a theme waiting for a card,
never the root of the layers), a card sealed by the filter, the lines of a sealed card left aside, a line waiting for the
level of its card, the cap of a line, the previous status of a changed line (a change asks a confirmation), the levels of
the cards at the application. """

from models.nlu.memory.cards import CardSpace, CardStore, Layer
from models.nlu.memory.cards.gate import GateLog, card_level, compile_caps, gate_queue, line_key
from models.nlu.memory.cards.gate.context import decision
from models.nlu.memory.cards.store.apply import record
from models.nlu.memory.cards.writer.prompts import get_prompts

LAYERS = [Layer('public'), Layer('protected', access = 'announced')]

def _space(* cards):
    own   = CardStore(None)
    space = CardSpace(own, [(layer, CardStore(None, line_ids = True)) for layer in LAYERS])
    own.append([
        record('u{}#0'.format(n), 'edit', name, None, {'content' : content, ** fields}, version = n, t = float(n), unit = 'u{}'.format(n))
        for n, (name, content, fields) in enumerate(cards, start = 1)
    ])
    return space

def _queue(space, log, ** kwargs):
    return gate_queue(space, log, layers = LAYERS, prompts = get_prompts('fr', agent = 'Totoro'), agent = 'Totoro',
                      people = ['anna'], ** kwargs)

def test_the_cards_and_the_lines_of_the_queue():
    space = _space(
        ('agent', "- Aime l'automne.\n- Aime la pluie. #totoro-meteo", {}),
        ('totoro-gouts', '- Aime le jazz.\n- Joue avec anna.', {'parent' : 'agent', 'description' : 'Totoro : gouts'}),
        ('totoro-reves', '- Un reve.', {'parent' : 'agent', 'description' : 'Totoro : reves intimes'}),
    )
    log   = GateLog(None)
    queue = _queue(space, log, caps = compile_caps({'private' : ['*intim*']}, LAYERS), names = 'announced')
    assert [item.name for item in queue.cards] == ['totoro-gouts', 'totoro-meteo']
    assert queue.cards[1].parent == 'agent' and queue.cards[1].lines == ['Aime la pluie.']
    assert [(c['name'], c['stage']) for c in queue.sealed] == [('totoro-reves', 'filter')]
    # the root is open : its line without theme is decided at once, the others wait for their card
    assert [(item.line, item.cap) for item in queue.lines] == [("- Aime l'automne.", 'open')]
    assert queue.levels['agent'] == 'open' and not queue.filtered

    log.append({'id' : 'gate:s', 'unit' : 'gate:s', 'kind' : 'cards', 'session' : 's', 't' : 0., 'cards' : [
        {'name' : 'totoro-gouts', 'digest' : queue.cards[0].digest, 'layer' : 'public', 'stage' : 'llm'},
        {'name' : 'totoro-meteo', 'digest' : queue.cards[1].digest, 'layer' : 'protected', 'stage' : 'llm'}
    ] + queue.sealed})
    queue = _queue(space, log, caps = compile_caps({'private' : ['*intim*']}, LAYERS), names = 'announced')
    assert not queue.cards and not queue.sealed
    assert {item.line : item.cap for item in queue.lines} == {
        "- Aime l'automne." : 'open', '- Aime la pluie. #totoro-meteo' : 'announced', '- Aime le jazz.' : 'open',
        '- Joue avec anna.' : 'announced'
    }
    assert card_level(space, log, 'totoro-gouts', layers = LAYERS) == 'open'
    assert card_level(space, log, 'totoro-reves', layers = LAYERS) is None

def test_a_line_decided_private_then_changed():
    space = _space(('agent', '- Aime le the avec anna.', {}), ('agent', '- Aime le the noir.', {}))
    log   = GateLog(None)
    log.append({'id' : 'gate:s', 'unit' : 'gate:s', 'kind' : 'pass', 'session' : 's', 't' : 0., 'decisions' : [
        {'key' : line_key('- Aime le the avec anna.'), 'card' : 'agent', 'line' : '- Aime le the avec anna.', 'layer' : None, 'stage' : 'filter'}
    ]})
    item, = _queue(space, log).lines
    assert (item.previous, item.replaces, item.before) == ('private', None, '- Aime le the avec anna.')
    assert decision(item, 'public', 'llm')['confirm'] == 'pending' and decision(item, None, 'llm')['confirm'] is None

def test_the_ids_of_the_people_are_terms_only():
    """ The other identifiers of the people (a platform id) cap a line naming them, never shown to the gate """
    space = _space(('agent', '- Garde le code 4242 secret.\n- Aime la pluie.', {}))
    queue = _queue(space, GateLog(None), ids = ['4242'])
    assert queue.people == ['anna'] and '4242' in queue.terms
    assert [d['line'] for d in queue.filtered] == ['- Garde le code 4242 secret.']
    assert [item.line for item in queue.lines] == ['- Aime la pluie.']
