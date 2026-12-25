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

"""
    The reads of the administration of the memory cards of an agent, from the disk without the model
    (`models.nlu.memory.cards.admin`). Blocking : run off the event loop.
"""

from datetime import datetime

from ...core.events import UNKNOWN_CONVERSATION
from ...core.exchange import ExchangeError

# how many events of the journal of the shared layers are given back by default, and at most
JOURNAL_LIMIT   = 200
MAX_JOURNAL_LIMIT   = 2000

def spaces(agent_dir, *, agent, known_names):
    """ The spaces of the agent without the cards of its conversations (their counts only), each conversation with the
        known names of its participants (`known_names(participants)`) """
    from models.nlu.memory.cards.admin import agent_spaces

    result = agent_spaces(agent_dir, cards = False, agent = agent)
    for conv in result.get('conversations', None) or []:
        conv['names'] = known_names(conv.get('participants', None))
    return result

def conversation(agent_dir, conv_id, *, agent, known_names):
    """ The cards of the conversation `conv_id`, with the known names of its participants (`unknown_conversation`) """
    from models.nlu.memory.cards.admin import conversation_cards

    cards = conversation_cards(agent_dir, str(conv_id), agent = agent)
    if cards is None: raise ExchangeError(UNKNOWN_CONVERSATION, 'No conversation {}'.format(conv_id))
    cards['names'] = known_names(cards.get('participants', None))
    return cards

def room_memory(agent_dir, conv_id, *, agent, known_names):
    """ What the members of the room `conv_id` read of its memory : its cards (`conversation`) without what the gate
        decided — `{name, description, participants, names, agent_card, cards : [{name, parent, kind, description,
        lines, shared}]}`, `shared` the lines of the card the room shared. A room without memory yet has no card """
    from models.nlu.memory.cards.admin import conversation_cards

    cards = conversation_cards(agent_dir, str(conv_id), agent = agent) or {'cards' : [], 'participants' : []}
    return {
        'name'  : cards.get('name', None),
        'description'   : cards.get('description', None),
        'participants'  : list(cards.get('participants', None) or []),
        'names' : known_names(cards.get('participants', None)),
        'agent_card'    : cards.get('agent_card', None),
        'cards' : [{
            'name' : card['name'], 'parent' : card.get('parent', None), 'kind' : card.get('kind', None),
            'description' : card.get('description', None), 'lines' : list(card.get('lines', None) or []),
            'shared' : [shared['line'] for shared in card.get('shared', None) or []]
        } for card in cards.get('cards', [])]
    }

def journal(agent_dir, limit = None):
    """ `{events, total}` : the `limit` last events of the journal of the shared layers, oldest first """
    from models.nlu.memory.cards.admin import identity_journal

    limit  = max(1, min(int(limit or JOURNAL_LIMIT), MAX_JOURNAL_LIMIT))
    events = identity_journal(agent_dir)
    return {'events' : events[- limit :], 'total' : len(events)}

def journal_line(event):
    """ A line of the `journal` command for an event of the journal """
    source = event.get('source', None) or {}
    when   = datetime.fromtimestamp(event['t']).strftime('%Y-%m-%d %H:%M') if event.get('t', None) is not None else '?'
    if source.get('kind', None) == 'gate':
        decision = source.get('decision', None) or {}
        by = 'gate {} ({}{})'.format(source.get('conv', None), decision.get('stage', '?'),
                                    ', {}'.format(decision['answer']) if decision.get('answer', None) is not None else '')
    elif source.get('kind', None) == 'share':
        by = 'share {}'.format(source.get('conv', None))
    else:
        by = source.get('kind', None) or '?'
    text = event['after'] if event.get('after', None) is not None else event.get('before', None)
    return '{} `{}` {} {} : {} — {}'.format(when, event['key'], event['op'], event['card'], text, by)
