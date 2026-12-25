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

""" Tests for `bots.features.llm_feature.sessions` : the persisted messages of a session as exchanges. """

from types import SimpleNamespace

from bots.features.llm_feature.sessions import history_exchanges

UPLOAD  = 'b' * 64

def _msg(role, text, ** metadata):
    return SimpleNamespace(
        role = role, text = text, content = text, attachments = metadata.pop('attachments', []),
        id = metadata.pop('id', 'm-' + text), time = metadata.pop('time', 0.), metadata = metadata
    )

def test_history_groups_the_messages_by_exchange():
    exchanges = history_exchanges([
        _msg('system', 'ignored'),
        _msg('user', 'Salut', exchange_id = 'e1', time = 1.),
        _msg('assistant', 'Je regarde.', exchange_id = 'e1'),
        _msg('assistant', 'Voilà.', exchange_id = 'e1'),
        _msg('user', 'Et ça ?', exchange_id = 'v2', is_vocal = True, attachments = ['x/{}.jpg'.format(UPLOAD)]),
        _msg('assistant', 'Un chat.', exchange_id = 'v2')
    ])

    assert [(e['exchange_id'], e['modality'], e['status']) for e in exchanges] == [
        ('e1', 'text', 'done'), ('v2', 'voice', 'done')
    ]
    assert exchanges[0]['created'] == 1.
    assert [(m['role'], m['index'], m['text'], m['final']) for m in exchanges[0]['messages']] == [
        ('user', 0, 'Salut', True), ('assistant', 0, 'Je regarde.', True), ('assistant', 1, 'Voilà.', True)
    ]
    assert exchanges[1]['messages'][0]['attachments'] == [UPLOAD]
    assert all(m['exchange_id'] == 'e1' and m['type'] == 'message' for m in exchanges[0]['messages'])

def test_history_describes_the_attached_files():
    """ The files of a message : its images, and the documents rendered by the memory (their `file`), with their name """
    document = 'x/{}/Rapport annuel.pdf'.format(UPLOAD)
    message  = _msg('user', 'Lis ça', exchange_id = 'e1', attachments = ['x/{}.jpg'.format('c' * 64)])
    message.content = [
        {'type' : 'document', 'document' : 'e1/Rapport annuel.pdf', 'file' : document, 'text' : '[Document joint]'},
        {'type' : 'text', 'text' : 'Lis ça'}
    ]
    (exchange, ) = history_exchanges([message])
    (user, ) = exchange['messages']

    assert user['text'] == 'Lis ça' and user['attachments'] == ['c' * 64, UPLOAD]
    assert user['files'] == [
        {'id' : 'c' * 64, 'name' : '{}.jpg'.format('c' * 64), 'kind' : 'image'},
        {'id' : UPLOAD, 'name' : 'Rapport annuel.pdf', 'kind' : 'document'}
    ]

def test_history_without_exchange_ids():
    exchanges = history_exchanges([
        _msg('user', 'Ancien', id = 'u1'), _msg('assistant', 'Réponse'), _msg('user', 'Encore', id = 'u2')
    ])

    assert [e['exchange_id'] for e in exchanges] == ['h-u1', 'h-u2']
    assert [len(e['messages']) for e in exchanges] == [2, 1]


def test_the_history_of_a_room_names_its_authors():
    """ In a room : a user message names its author, a heard one (without answer) is an exchange `heard` """
    def message(role, text, user = None, user_id = None, ** metadata):
        msg = _msg(role, text, ** metadata)
        msg.user, msg.user_id = user, user_id
        return msg

    messages = [
        message('user', 'Bonjour à tous', 'Nausicaä', 'nausicaa', exchange_id = 'h1', heard = True),
        message('user', 'Totoro, ça va ?', 'Pazu', 'pazu', exchange_id = 'e2'),
        message('assistant', 'Oui !', exchange_id = 'e2')
    ]
    exchanges = history_exchanges(messages, authors = True)
    assert [(e['exchange_id'], e['status']) for e in exchanges] == [('h1', 'heard'), ('e2', 'done')]
    assert [(m.get('user'), m.get('user_id')) for e in exchanges for m in e['messages']] == [
        ('Nausicaä', 'nausicaa'), ('Pazu', 'pazu'), (None, None)
    ]
    # a DM : no author, no heard exchange
    assert all('user' not in m for e in history_exchanges(messages) for m in e['messages'])
    assert history_exchanges(messages)[0]['status'] == 'done'

def test_history_of_a_resumed_exchange():
    """ The answer ending on the call names the inner conversation it opened (without its empty text), the resumption
        is an exchange of its own, without user message nor the outcome given back to the memories """
    call = _msg('assistant', '', suspended = {'inner_id' : 'skill-x', 'call_id' : 'call_1'})
    call.content = [{'type' : 'tool_call', 'id' : 'call_1', 'name' : 'learn', 'text' : 'learn(x)'}]
    resumed = _msg('assistant', 'Status: delivered\nJe sais faire x.', resumes = ['m-call'], call_id = 'call_1')
    resumed.content = [
        {'type' : 'tool_result', 'id' : 'call_1', 'text' : 'Status: delivered', 'visible' : True},
        {'type' : 'text', 'text' : 'Je sais faire x.'}
    ]
    exchanges = history_exchanges([_msg('user', 'Apprends x', exchange_id = 'e1'), call, resumed])

    assert [(e['exchange_id'], e.get('opens', None)) for e in exchanges] == [('e1', 'skill-x'), ('resume-call_1', None)]
    assert [e.get('resumes', None) for e in exchanges] == [None, 'skill-x']
    assert [m['role'] for m in exchanges[0]['messages']] == ['user']
    assert [(m['role'], m['text']) for m in exchanges[1]['messages']] == [('assistant', 'Je sais faire x.')]

def test_history_of_an_inner_conversation():
    """ Its authors are named, the copies of its parent and the messages telling the agent its events or the notices of
        its tool are left out """
    copy  = _msg('user', 'Ancien', exchange_id = 'e0')
    copy.copied_from = 'u0'
    event = _msg('user', '[Anna a ouvert le fil.]', inner_event = 'approve_open', heard = True)
    notice = _msg('user', '[x est prête.]', inner_notice = 'skill:x()', heard = True)
    asked = _msg('user', 'Quelle API ?', exchange_id = 'w1')
    asked.user, asked.user_id = 'Anna', 'anna'
    exchanges = history_exchanges([copy, event, notice, asked, _msg('assistant', 'Open-Meteo.')], authors = True)

    assert [e['exchange_id'] for e in exchanges] == ['w1']
    assert exchanges[0]['messages'][0]['user_id'] == 'anna'

def test_the_view_of_an_inner_conversation_gives_its_journal():
    """ The events of its journal its clients see : their fields, never the previous status nor an unknown record """
    from bots.features.llm_feature.sessions import inner_view

    inner = SimpleNamespace(
        inner_id = 'learn-1', name = 'skill-x', status = 'open', description = 'learn x', speakers = ['anna'], agents = [],
        policy = {'approve_close' : ['anna'], 'budget' : {'max_agent_exchanges' : 2}}, opener = {'tool' : 'learn'},
        events = [
            {'event' : 'open', 'by' : None, 'time' : 1., 'from' : None, 'status' : 'open'},
            {'event' : 'refuse_close', 'by' : 'anna', 'time' : 2., 'from' : 'pending_validation', 'status' : 'open',
             'reason' : 'not yet'},
            'not a record'
        ]
    )
    view = inner_view(inner)
    assert view['events'] == [
        {'event' : 'open', 'time' : 1., 'status' : 'open'},
        {'event' : 'refuse_close', 'by' : 'anna', 'time' : 2., 'status' : 'open', 'reason' : 'not yet'}
    ]
    assert view['approvers'] == {'open' : None, 'close' : ['anna']} and view['exchange_id'] is None
    assert view['inner'] == 'learn-1' and view['name'] == 'skill-x' and view['budget'] == {'max_agent_exchanges' : 2}

def test_history_keeps_what_the_calls_showed():
    """ The views of the calls (the metadata of the answer) belong to its exchange, even without a word """
    def shown(call_id, * blocks):
        return {'call_id' : call_id, 'tool' : 'get_weather', 'display' : {'title' : 'Lyon', 'summary' : None, 'blocks' : list(blocks)}}
    note = {'type' : 'note', 'text' : 'Sunny', 'warn' : False}
    exchanges = history_exchanges([
        _msg('user', 'Beau ?', exchange_id = 'e1'), _msg('assistant', '', exchange_id = 'e1', displays = [shown('c1', note), shown('c2')]),
        _msg('user', 'Merci', exchange_id = 'e2'), _msg('assistant', 'De rien', exchange_id = 'e2')
    ])
    assert [e.get('displays', None) for e in exchanges] == [[shown('c1', note)], None]
