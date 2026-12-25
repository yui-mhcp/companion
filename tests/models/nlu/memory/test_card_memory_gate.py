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

""" The publication face of the ``cards`` memory (`CardMemoryGate`, option ``publish``) : the gate of a publisher (the
deterministic filter, the second stage on a fake LLM, the moves into the layers, the journal in the folder of the
conversation, a line decided never proposed again, the dry run) — at the **handover** under ``exclusive`` (never at the
close of a session : the agent stays with its conversation), at each close under ``parallel`` —, the options, the policy
of the agent (a contradiction refused), and the exclusivity of the publishers (the occupant, freed by its handover, kept
by a failed gate ; the readers never held ; through `infer` : a conversation still active refuses a turn of another
one, an inactive one is closed and handed over first, the admission atomic with the session ; the command
`hand_over`). """

import os
import threading

import pytest

from models.nlu.request_controller import END_OF_REQUEST
from models.nlu.memory import ConversationBusy, HandoverFailed, MemoryAdmissionError, MemoryManager
from models.nlu.memory.cards import CardStore
from models.nlu.memory.cards.gate import GateLog
from models.nlu.memory.cards.gate import GateQuestions
from models.nlu.memory.cards.space import LayerSet
from models.nlu.memory.library import DocumentLibrary

from ._helpers import REVIEW, T0, card_memories, play_turn, program

LAYERS  = {'public' : {'access' : 'open'}, 'protected' : {'access' : 'announced'}}
PUBLISH = {'publishers' : 'all', 'concurrency' : 'exclusive'}

def _memories(tool_llm, directory, conv_id = 'a', ** cards):
    return card_memories(tool_llm, conv_id = conv_id, directory = directory, memory_dir = os.path.join(directory, conv_id),
                         store = 'conversation', layers = LAYERS, ** {'publish' : PUBLISH, 'writer' : {'max_turns' : 2}, ** cards})

def _close(memories, now, *, handover = True, keep = False):
    """ The structural close of the session, as `MemoryManager.close_session` does it, then its handover (as
        `MemoryManager.handover` does it) ; `keep` : the list is not closed (a handover to come) """
    session = memories.conv.close_session(now)
    memories.flush()
    memories.emit('session_close', session)
    memories.flush()
    memories.emit('session_closed', session)
    if handover: memories.emit('handover', session)
    if not keep: memories.close()
    return session

def _release(directory, * convs):
    LayerSet.release(directory)
    for conv in convs:
        CardStore.release(conv)
        DocumentLibrary.release(conv)

def _session(tool_llm, memories, replies, ** kwargs):
    """ Two turns written as one unit (the identity of the agent), then the close (and the handover : the gate) """
    tool_llm.model.calls.clear()
    tool_llm.model.reply_text = replies
    os.makedirs(memories.directory, exist_ok = True)
    play_turn(memories, 'Tu aimes quelle saison ?', T0, agent = 'Totoro', answer = "L'automne. Et j'adore discuter avec anna.")
    play_turn(memories, 'Et le the ?', T0 + 60, agent = 'Totoro', answer = 'Oui, le the vert.')
    return _close(memories, T0 + 120, ** kwargs)

_WRITE = program(
    'edit("totoro", old=None, new="- Aime l\'automne.\\n- Aime discuter avec anna.\\n- Aime le the vert.", '
    'evidence=[T1, T2], reason="Elle le dit.")'
)
# the answers of the gate to the two lines asked (the line naming the user is capped private by the filter, never asked)
_GATE  = ['a', 'b']

def _fail(* args, ** kwargs):
    raise RuntimeError('the engine is down')

##############################
#            Gate            #
##############################

def test_the_gate_publishes_at_the_handover(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory)
    b = _memories(tool_llm, directory, conv_id = 'b')
    try:
        _session(tool_llm, a, [_WRITE, REVIEW, * _GATE])
        cards = a['cards']
        public, protected = (store for _, store in cards.store.layers)
        assert public.get('agent').lines == ["- Aime l'automne."]
        assert protected.get('agent').lines == ['- Aime le the vert.']
        # the line naming the user never reached the second stage : it stays private
        assert cards.store.own.get('agent').lines == ['- Aime discuter avec anna.']
        # two questions after the writer : the filtered line is never asked
        assert len(tool_llm.model.calls) == 4

        record, = cards.gate_log.records()
        assert {d['line'] : (d['stage'], d['layer']) for d in record['decisions']} == {
            '- Aime discuter avec anna.' : ('filter', None), "- Aime l'automne." : ('llm', 'public'),
            '- Aime le the vert.' : ('llm', 'protected')
        }
        # a question per line (the line alone, with its card), its answer recorded with the letters offered
        assert [(a['ref'], a['answer'], a['parsed'], a['allowed']) for a in record['answers']] == [
            ('L1', 'a', True, 'abcd'), ('L2', 'b', True, 'abcd')
        ]
        assert os.path.isfile(os.path.join(a.conv.conv_dir, 'memory', 'cards', 'gate', 'data.jsonl'))
        assert a.surface()['cards_gate']['shared'] == 2

        # the other conversation : the public line in its view, the protected one announced
        assert b['cards'].store.get('agent').lines == ["- Aime l'automne."]
        assert b['cards'].store.announced.cards['agent'].lines == ['- Aime le the vert.']
        # a line decided is never proposed again
        assert a['cards'].gate_queue().empty
    finally:
        _release(directory, a.conv.conv_dir, b.conv.conv_dir)

def test_a_line_answered_private_or_unsure(tool_llm, tmp_path):
    """ `c` : private (stage `llm`), `d` : unsure, an unparseable answer : private """
    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory, publish = {** PUBLISH, 'gate' : {'dry_run' : True}})
    try:
        _session(tool_llm, a, [_WRITE, REVIEW, 'd', 'zz'])
        record, = a['cards'].gate_log.records()
        assert {d['line'] : (d['stage'], d['layer']) for d in record['decisions'] if d['stage'] != 'filter'} == {
            "- Aime l'automne." : ('unsure', None), '- Aime le the vert.' : ('llm', None)
        }
        assert [a['parsed'] for a in record['answers']] == [True, False]
        assert a.surface()['cards_gate']['unsure'] == 1
    finally:
        _release(directory, a.conv.conv_dir)

def test_no_gate_at_the_close_of_a_session_under_exclusive(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory)
    try:
        _session(tool_llm, a, [_WRITE, REVIEW, * _GATE], handover = False)
        cards = a['cards']
        assert len(tool_llm.model.calls) == 2 and not cards.gate_log.records()
        assert cards.store.layers[0][1].get('agent') is None and len(cards.store.own.get('agent').lines) == 3
    finally:
        _release(directory, a.conv.conv_dir)

def test_the_gate_at_each_close_under_parallel(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory, publish = {'publishers' : ['a']})
    try:
        _session(tool_llm, a, [_WRITE, REVIEW, * _GATE], handover = False)
        assert a['cards'].store.layers[0][1].get('agent').lines == ["- Aime l'automne."]
    finally:
        _release(directory, a.conv.conv_dir)

def test_the_dry_run_moves_nothing(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory, publish = {** PUBLISH, 'gate' : {'dry_run' : True}})
    try:
        _session(tool_llm, a, [_WRITE, REVIEW, 'a', 'c'])
        cards = a['cards']
        assert cards.store.layers[0][1].get('agent') is None and len(cards.store.own.get('agent').lines) == 3
        record, = cards.gate_log.records()
        assert record['dry_run'] and any(d['layer'] == 'public' for d in record['decisions'])
    finally:
        _release(directory, a.conv.conv_dir)

def test_the_gate_in_batches(tool_llm, tmp_path):
    """ A budget of one line per pass : two passes, each deciding its line (the filtered one decided by the first) """
    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory, publish = {** PUBLISH, 'gate' : {'batch_tokens' : 20}})
    try:
        _session(tool_llm, a, [_WRITE, REVIEW, * _GATE])
        cards = a['cards']
        assert [record['id'] for record in cards.gate_log.records()] == ['gate:{0}'.format(a.session.id), 'gate:{0}#1'.format(a.session.id)]
        assert [len([d for d in record['decisions'] if d['stage'] == 'llm']) for record in cards.gate_log.records()] == [1, 1]
        public, protected = (store for _, store in cards.store.layers)
        assert public.get('agent').lines == ["- Aime l'automne."] and protected.get('agent').lines == ['- Aime le the vert.']
        assert cards.gate_queue().empty
        assert a.surface()['cards_gate']['passes'] == 2 and a.surface()['cards_gate']['shared'] == 2
    finally:
        _release(directory, a.conv.conv_dir)

def test_the_publish_options(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    # the options of the archived program of the lines (`lines`, `max_rounds`) are unknown options of the gate
    for publish in ({'publishers' : 'all'}, {'publishers' : 'all', 'concurrency' : 'other'}, {'concurrency' : 'exclusive'},
                    {** PUBLISH, 'gate' : {'unknown' : 1}}, {** PUBLISH, 'gate' : {'lines' : 'program'}},
                    {** PUBLISH, 'gate' : {'max_rounds' : 2}}):
        with pytest.raises(ValueError): _memories(tool_llm, directory, publish = publish)
    with pytest.raises(ValueError):
        card_memories(tool_llm, store = 'conversation', publish = PUBLISH)
    leader = _memories(tool_llm, directory, conv_id = 'admin', publish = {'publishers' : ['admin']})
    other  = _memories(tool_llm, directory, conv_id = 'b', publish = {'publishers' : ['admin']})
    try:
        assert leader['cards'].gate is not None and other['cards'].gate is None
        # the gate is a source of units of the writer
        with pytest.raises(ValueError, match = 'writer'):
            _memories(tool_llm, directory, conv_id = 'admin', publish = {'publishers' : ['admin']}, writer = False)
    finally:
        _release(directory, leader.conv.conv_dir, other.conv.conv_dir)

def test_a_configuration_contradicting_the_policy_is_refused(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    manager = MemoryManager()
    config  = lambda ** cards: {'cards' : {'store' : 'conversation', 'layers' : LAYERS, 'publish' : PUBLISH, ** cards}}
    a = _memories(tool_llm, directory)
    try:
        assert manager.admit(a.conv, config(), now = T0) is None
        for other in (config(layers = {'protected' : {'access' : 'open'}}), config(publish = {'publishers' : ['a']})):
            with pytest.raises(MemoryAdmissionError) as error: manager.admit(a.conv, other, now = T0)
            assert error.value.code == 'policy'
        with pytest.raises(ValueError, match = 'policy'): _memories(tool_llm, directory, publish = {'publishers' : ['a']})
        # a part of the layers, without publication : a reader
        assert manager.admit(a.conv, config(layers = {'public' : LAYERS['public']}, publish = None), now = T0) is None
    finally:
        _release(directory, a.conv.conv_dir)

##############################
#         Exclusivity        #
##############################

def test_one_publisher_at_a_time(tool_llm, tmp_path):
    """ The occupant of the agent keeps it across its sessions (no gate), until its handover (its gate, then freed) """
    directory = str(tmp_path / 'agent')
    manager = MemoryManager()
    config  = {'cards' : {'store' : 'conversation', 'layers' : LAYERS, 'publish' : PUBLISH}}
    a = _memories(tool_llm, directory)
    try:
        assert manager.admit(a.conv, config, now = T0) is None and LayerSet.open(directory).occupant == 'a'
        b = _memories(tool_llm, directory, conv_id = 'b')
        assert manager.admit(b.conv, config, now = T0).conv_id == 'a'
        session = _session(tool_llm, a, [_WRITE, REVIEW, 'a', 'c'], handover = False, keep = True)
        assert LayerSet.open(directory).occupant == 'a' and manager.admit(a.conv, config, now = T0 + 200) is None

        a.emit('handover', session)
        a.close()
        assert LayerSet.open(directory).occupant is None and len(a['cards'].gate_log.records()) == 1
        assert manager.admit(b.conv, config, now = T0 + 200) is None and LayerSet.open(directory).occupant == 'b'
    finally:
        _release(directory, a.conv.conv_dir, os.path.join(directory, 'conversations', 'b'))

def test_a_reader_is_never_held(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    manager = MemoryManager()
    config  = {'cards' : {'store' : 'conversation', 'layers' : LAYERS, 'publish' : PUBLISH}}
    reader  = {'cards' : {'store' : 'conversation', 'layers' : LAYERS}}
    a = _memories(tool_llm, directory)
    b = _memories(tool_llm, directory, conv_id = 'b', publish = None)
    try:
        assert manager.admit(a.conv, config, now = T0) is None
        assert manager.admit(b.conv, reader, now = T0) is None and LayerSet.open(directory).occupant == 'a'
        assert not manager.serial(b.conv, reader) and manager.serial(a.conv, config)
        # a conversation out of the publishers is a reader too
        leader = {'cards' : {** config['cards'], 'publish' : {'publishers' : ['x'], 'concurrency' : 'exclusive'}}}
        assert not manager.serial(b.conv, leader)
    finally:
        _release(directory, a.conv.conv_dir, b.conv.conv_dir)

def test_a_failed_gate_keeps_the_agent(tool_llm, tmp_path, monkeypatch):
    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory)
    try:
        LayerSet.open(directory).occupy('a')
        session = _session(tool_llm, a, [_WRITE, REVIEW], handover = False, keep = True)
        monkeypatch.setattr(GateQuestions, 'lines', _fail)
        a.emit('handover', session)
        a.flush()
        assert LayerSet.open(directory).occupant == 'a' and not a['cards'].gate_log.records()

        # the next handover tries again
        monkeypatch.undo()
        tool_llm.model.calls.clear()
        tool_llm.model.reply_text = list(_GATE)
        a.emit('handover', session)
        a.close()
        assert LayerSet.open(directory).occupant is None and len(a['cards'].gate_log.records()) == 1
    finally:
        _release(directory, a.conv.conv_dir)

##############################
#     End to end (`infer`)   #
##############################

def _config(** cards):
    return {
        'cards' : {'store' : 'conversation', 'layers' : LAYERS, 'publish' : PUBLISH, 'writer' : {'max_turns' : 2}, ** cards},
        'memory_workers' : 0
    }

def _infer(tool_llm, directory, conv, now, text = 'Bonjour', ** kwargs):
    return tool_llm.infer(text, conv_id = conv, directory = directory, now = now, memory = _config(), lang = 'fr',
                          agent = 'Totoro', user = 'anna', inactivity = 600, ** kwargs)

def _first_conversation(tool_llm, directory):
    """ Two scripted turns of `a` : nothing is generated before its close """
    tool_llm.model.calls.clear()
    tool_llm.model.reply_text = [_WRITE, REVIEW, * _GATE, 'Bonjour !']
    _infer(tool_llm, directory, 'a', T0, 'Tu aimes quelle saison ?', scripted_answer = "L'automne. Et j'adore discuter avec anna.")
    _infer(tool_llm, directory, 'a', T0 + 60, 'Et le the ?', scripted_answer = 'Oui, le the vert.')

def test_exclusivity_through_infer(tool_llm, tmp_path):
    """ A turn of `b` while `a` is active : refused ; once `a` is inactive : `a` is closed and handed over first (its
        writer, then its gate), then `b` is served on the latest layers """
    directory = str(tmp_path / 'agent')
    try:
        _first_conversation(tool_llm, directory)
        stream = []
        with pytest.raises(ConversationBusy) as error: _infer(tool_llm, directory, 'b', T0 + 120, stream_callback = stream.append)
        assert error.value.occupant.conv_id == 'a' and not isinstance(error.value, HandoverFailed)
        # the time `a` becomes inactive : its last activity plus its inactivity gap
        gap = tool_llm.conv_manager.get_inactivity(tool_llm.conv_manager.get_conv(conv_id = 'a', directory = directory))
        assert error.value.until == T0 + 60 + gap
        # the refused request is ended (a consumer waiting for it is released)
        assert stream == [END_OF_REQUEST]

        out = _infer(tool_llm, directory, 'b', T0 + 3600, return_output = True)
        assert len(tool_llm.model.calls) == 5                       # the writer and its review, two lines asked, the answer
        conv_a = tool_llm.conv_manager.get_conv(conv_id = 'a', directory = directory)
        assert conv_a.active_session is None and LayerSet.open(directory).occupant == 'b'
        assert LayerSet.open(directory).store('public').get('agent').lines == ["- Aime l'automne."]
        assert "Aime l'automne" in out['prompt'] and 'Aime le the vert' not in out['prompt']
    finally:
        _release(directory, *(os.path.join(directory, 'conversations', c) for c in 'ab'))

class _Events:
    """ A request manager recording the events of the turn (`Turn.notify`) """
    def __init__(self):
        self.events = []

    def __call__(self, item, request_id = None):
        return True

    def notify(self, event, request_id = None):
        self.events.append(event)
        return True

def test_a_turn_tells_the_conversations_it_took_the_agent_from(tool_llm, tmp_path):
    """ The admission of `b` hands `a` over (inactive) : its turn notifies the handover, with the closed session """
    from models.nlu.base_llm import HANDOVER

    directory = str(tmp_path / 'agent')
    try:
        _first_conversation(tool_llm, directory)
        session_a = tool_llm.conv_manager.get_conv(conv_id = 'a', directory = directory).active_session.id
        events = _Events()
        _infer(tool_llm, directory, 'b', T0 + 3600, request_manager = events, request_id = 'r1')
        (handover, ) = [event[HANDOVER] for event in events.events if isinstance(event, dict) and HANDOVER in event]
        assert handover['handed'] == ['a'] and [closed['session_id'] for closed in handover['closed']] == [session_a]

        # `b` holds the agent : its next turn hands nothing over
        events = _Events()
        _infer(tool_llm, directory, 'b', T0 + 3660, request_manager = events, request_id = 'r2')
        assert not [event for event in events.events if isinstance(event, dict) and HANDOVER in event]
    finally:
        _release(directory, *(os.path.join(directory, 'conversations', c) for c in 'ab'))

def test_a_failed_handover_through_infer(tool_llm, tmp_path, monkeypatch):
    directory = str(tmp_path / 'agent')
    try:
        _first_conversation(tool_llm, directory)
        monkeypatch.setattr(GateQuestions, 'lines', _fail)
        with pytest.raises(HandoverFailed) as error: _infer(tool_llm, directory, 'b', T0 + 3600)
        assert error.value.code == 'handover' and LayerSet.open(directory).occupant == 'a'

        monkeypatch.undo()
        tool_llm.model.calls.clear()
        tool_llm.model.reply_text = [* _GATE, 'Bonjour !']
        _infer(tool_llm, directory, 'b', T0 + 3700)
        assert LayerSet.open(directory).occupant == 'b'
        assert LayerSet.open(directory).store('public').get('agent').lines == ["- Aime l'automne."]
    finally:
        _release(directory, *(os.path.join(directory, 'conversations', c) for c in 'ab'))

def test_a_failed_application_keeps_the_agent_then_is_applied_again(tool_llm, tmp_path, monkeypatch):
    """ The moves of a pass raise once journaled : the gate failed (the agent kept), then the next handover applies the
        record again without asking the lines again """
    from models.nlu.memory.cards.gate import effects

    directory = str(tmp_path / 'agent')
    try:
        _first_conversation(tool_llm, directory)
        monkeypatch.setattr(effects, 'publish', _fail)
        with pytest.raises(HandoverFailed): _infer(tool_llm, directory, 'b', T0 + 3600)
        assert LayerSet.open(directory).occupant == 'a' and LayerSet.open(directory).store('public').get('agent') is None

        monkeypatch.undo()
        tool_llm.model.calls.clear()
        tool_llm.model.reply_text = ['Bonjour !']
        _infer(tool_llm, directory, 'b', T0 + 3700)
        assert len(tool_llm.model.calls) == 1                       # the answer only : the record applied again
        assert LayerSet.open(directory).occupant == 'b'
        assert LayerSet.open(directory).store('public').get('agent').lines == ["- Aime l'automne."]
    finally:
        _release(directory, *(os.path.join(directory, 'conversations', c) for c in 'ab'))

def test_the_people_of_every_session_since_the_last_pass(tool_llm, tmp_path):
    """ Two sessions of `a` before its handover : a line naming the user of the first one stays private """
    directory = str(tmp_path / 'agent')
    write = lambda line: program('edit("totoro", old=None, new="{}", evidence=[T1, T2], reason="Elle le dit.")'.format(line))
    infer = lambda now, user: tool_llm.infer(
        'Bonjour', conv_id = 'a', directory = directory, now = now, memory = _config(writer = {'max_turns' : 1}), lang = 'fr',
        agent = 'Totoro', user = user, inactivity = 600, scripted_answer = 'Bonjour !'
    )
    try:
        tool_llm.model.calls.clear()
        tool_llm.model.reply_text = [write('- Aime le the vert.'), REVIEW, write('- Aime discuter avec pazu.'), REVIEW, 'a']
        infer(T0, 'pazu')
        infer(T0 + 3600, 'anna')
        tool_llm.hand_over(conv_id = 'a', directory = directory)
        assert len(tool_llm.model.calls) == 5
        log = GateLog.open(CardStore.open(os.path.join(directory, 'conversations', 'a')))
        decisions = {d['line'] : (d['stage'], d['layer']) for record in log.records() for d in record['decisions']}
        assert decisions == {'- Aime discuter avec pazu.' : ('filter', None), '- Aime le the vert.' : ('llm', 'public')}
    finally:
        _release(directory, os.path.join(directory, 'conversations', 'a'))

def test_the_name_of_a_participant_is_blocked_beyond_its_platform_id(tool_llm, tmp_path, monkeypatch):
    """ A participant known by a platform id (`user_id`) and named by its account (`user`) : a line naming it stays private,
    the gate is shown its name only """
    directory = str(tmp_path / 'agent')
    people, lines = [], GateQuestions.lines
    monkeypatch.setattr(GateQuestions, 'lines', lambda self, context, ** kwargs: people.append(list(context.people)) or lines(self, context, ** kwargs))
    try:
        tool_llm.model.calls.clear()
        tool_llm.model.reply_text = [
            program('edit("totoro", old=None, new="- Aime discuter avec pazu.\\n- Aime le the vert.", evidence=[T1, T2], reason="Elle le dit.")'),
            REVIEW, 'a'
        ]
        tool_llm.infer('Bonjour', conv_id = 'a', directory = directory, now = T0, memory = _config(writer = {'max_turns' : 1}),
                       lang = 'fr', agent = 'Totoro', user = 'pazu', user_id = '4242', scripted_answer = 'Bonjour !')
        tool_llm.hand_over(conv_id = 'a', directory = directory)
        log = GateLog.open(CardStore.open(os.path.join(directory, 'conversations', 'a')))
        decisions = {d['line'] : (d['stage'], d['layer']) for record in log.records() for d in record['decisions']}
        assert decisions == {'- Aime discuter avec pazu.' : ('filter', None), '- Aime le the vert.' : ('llm', 'public')}
        assert people == [['pazu']]
    finally:
        _release(directory, os.path.join(directory, 'conversations', 'a'))

def test_the_people_of_a_readable_room_are_blocked(tool_llm, tmp_path, monkeypatch):
    """ The DM of anna may read a room of anna and nausicaa (what it shows may reach a line of the DM) : a line naming nausicaa
    stays private, the gate is never shown her name """
    from models.nlu.conversations import Conversation

    directory = str(tmp_path / 'agent')
    room = Conversation(id = 'room', kind = 'group', directory = directory, audience = ['anna', 'nausicaa'])
    session, _ = room.resolve_session(T0 - 7200)
    session.add_message(text = 'Salut', role = 'user', user = 'Nausicaa', user_id = 'nausicaa', time = T0 - 7200)
    room.close_session()
    session.save(room.get_session_dir(session.id))
    room.save()

    people, lines = [], GateQuestions.lines
    monkeypatch.setattr(GateQuestions, 'lines', lambda self, context, ** kwargs: people.append(list(context.people)) or lines(self, context, ** kwargs))
    try:
        tool_llm.model.calls.clear()
        tool_llm.model.reply_text = [
            program('edit("totoro", old=None, new="- Aime discuter avec Nausicaa.\\n- Aime le the vert.", evidence=[T1, T2], reason="Elle le dit.")'),
            REVIEW, 'a'
        ]
        tool_llm.infer('Bonjour', conv_id = 'a', directory = directory, now = T0, memory = _config(writer = {'max_turns' : 1}),
                       lang = 'fr', agent = 'Totoro', user = 'anna', kind = 'dm', scripted_answer = 'Bonjour !')
        tool_llm.hand_over(conv_id = 'a', directory = directory)
        log = GateLog.open(CardStore.open(os.path.join(directory, 'conversations', 'a')))
        decisions = {d['line'] : (d['stage'], d['layer']) for record in log.records() for d in record['decisions']}
        assert decisions == {'- Aime discuter avec Nausicaa.' : ('filter', None), '- Aime le the vert.' : ('llm', 'public')}
        assert people == [['anna']]
    finally:
        _release(directory, os.path.join(directory, 'conversations', 'a'))

def test_the_hand_over_command(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    try:
        _first_conversation(tool_llm, directory)
        result = tool_llm.handle_request(action = 'hand_over', conv_id = 'a', directory = directory)
        assert result['conv_id'] == 'a' and result['session_id'] is not None
        assert result['surface']['cards_gate']['shared'] == 2 and result['surface']['cards_occupant'] is None
        # nothing left to do : a second handover publishes nothing
        again = tool_llm.hand_over(conv_id = 'a', directory = directory)
        assert again['session_id'] is None and LayerSet.open(directory).occupant is None
    finally:
        _release(directory, *(os.path.join(directory, 'conversations', c) for c in 'a'))

def test_the_occupant_is_read_without_change(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    try:
        _first_conversation(tool_llm, directory)
        assert tool_llm.handle_request(action = 'occupant', conv_id = 'b', directory = directory, memory = _config()) == 'a'
        # held by the conversation itself, or no memory : no occupant
        assert tool_llm.occupant(conv_id = 'a', directory = directory, memory = _config()) is None
        assert tool_llm.occupant(conv_id = 'b', directory = directory) is None
        assert LayerSet.open(directory).occupant == 'a'
    finally:
        _release(directory, *(os.path.join(directory, 'conversations', c) for c in 'ab'))

def test_a_claim_hands_an_active_occupant_over(tool_llm, tmp_path):
    """ `a` still active : a turn of `b` is refused, a claim of `b` closes `a` now and hands it over (its gate) """
    directory = str(tmp_path / 'agent')
    try:
        _first_conversation(tool_llm, directory)
        with pytest.raises(ConversationBusy): _infer(tool_llm, directory, 'b', T0 + 120)

        result = tool_llm.handle_request(
            action = 'claim', conv_id = 'b', directory = directory, memory = _config(), now = T0 + 130, kind = 'group',
            conv_name = 'PWA / #b'
        )
        conv_a = tool_llm.conv_manager.get_conv(conv_id = 'a', directory = directory)
        (closed, ) = result['closed']
        assert result['conv_id'] == 'b' and closed['conv_id'] == 'a' and closed['session_id'] is not None
        assert result['handed'] == ['a']
        assert conv_a.active_session is None and LayerSet.open(directory).occupant == 'b'
        assert LayerSet.open(directory).store('public').get('agent').lines == ["- Aime l'automne."]
        conv_b = tool_llm.conv_manager.get_conv(conv_id = 'b', directory = directory)
        assert conv_b.kind == 'group' and conv_b.name == 'PWA / #b'

        # held already : nothing to close
        again = tool_llm.claim(T0 + 140, conv_id = 'b', directory = directory, memory = _config())
        assert (again['closed'], again['handed']) == ([], [])

        # `b` claimed without a session of its own : a turn of `a` takes the agent back, `b` handed over without close
        from models.nlu.base_llm import HANDOVER
        events = _Events()
        _infer(tool_llm, directory, 'a', T0 + 150, request_manager = events, request_id = 'r3', scripted_answer = 'Oui.')
        (handover, ) = [event[HANDOVER] for event in events.events if isinstance(event, dict) and HANDOVER in event]
        assert (handover['handed'], handover['closed']) == (['b'], [])
        assert LayerSet.open(directory).occupant == 'a'
    finally:
        _release(directory, *(os.path.join(directory, 'conversations', c) for c in 'ab'))

def test_the_admission_is_atomic_with_the_session(tool_llm, tmp_path, monkeypatch):
    """ `b` admitted, its session not resolved yet : a turn of `c` meanwhile waits, then finds `b` active (never two
    conversations holding the agent) """
    directory = str(tmp_path / 'agent')
    memory = {
        'cards' : {'store' : 'conversation', 'layers' : LAYERS, 'publish' : {** PUBLISH, 'gate' : False}, 'writer' : False},
        'memory_workers' : 0
    }
    entered, go, errors = threading.Event(), threading.Event(), {}
    resolve = tool_llm.conv_manager.resolve_session
    def slow_resolve(conv, * args, ** kwargs):
        if conv.id == 'b':
            entered.set()
            go.wait(5)
        return resolve(conv, * args, ** kwargs)
    monkeypatch.setattr(tool_llm.conv_manager, 'resolve_session', slow_resolve)

    def infer(conv, now):
        try:
            tool_llm.infer('Bonjour', conv_id = conv, directory = directory, now = now, memory = memory, lang = 'fr',
                           inactivity = 600)
        except Exception as e:
            errors[conv] = e
    try:
        b = threading.Thread(target = infer, args = ('b', T0))
        b.start()
        assert entered.wait(5)
        c = threading.Thread(target = infer, args = ('c', T0 + 1))
        c.start()
        c.join(0.3)
        go.set()
        b.join(5)
        c.join(5)
        assert 'b' not in errors and isinstance(errors.get('c', None), ConversationBusy)
        assert LayerSet.open(directory).occupant == 'b'
    finally:
        go.set()
        _release(directory, *(os.path.join(directory, 'conversations', c) for c in 'bc'))

##############################
#   Cards, changes, deletions #
##############################

from ._helpers import NOTHING

def test_the_levels_of_the_cards(tool_llm, tmp_path):
    """ A card sealed by a `private` pattern (no question), a card asked open (its line then decided), a card asked private (its line
        never asked) ; the root of the identity is open without question """
    directory = str(tmp_path / 'agent')
    seed = {'cards' : [
        {'name' : 'totoro-gouts', 'description' : 'Totoro : gouts', 'parent' : 'agent', 'content' : '- Aime le jazz.'},
        {'name' : 'totoro-fantasmes', 'description' : 'Totoro : reves', 'parent' : 'agent', 'content' : '- Un reve.'},
        {'name' : 'totoro-relations', 'description' : 'Totoro : relations', 'parent' : 'agent', 'content' : '- Un lien.'}
    ]}
    a = _memories(tool_llm, directory, seed = seed, publish = {** PUBLISH, 'gate' : {'caps' : {'private' : ['*fantasm*']}}})
    try:
        _session(tool_llm, a, [NOTHING, 'a', 'c', 'a'])
        cards = a['cards']
        assert len(tool_llm.model.calls) == 4                       # the writer, two cards asked, one line asked
        record = cards.gate_log.records()[0]
        levels = {c['name'] : (c['stage'], c['layer']) for c in record['cards']}
        assert levels == {'totoro-fantasmes' : ('filter', None), 'totoro-gouts' : ('llm', 'public'), 'totoro-relations' : ('llm', None)}
        public = cards.store.layers[0][1]
        assert public.get('totoro-gouts').lines == ['- Aime le jazz.'] and public.get('totoro-gouts').description == 'Totoro : gouts'
        assert public.get('totoro-relations') is None and public.get('totoro-fantasmes') is None
        assert cards.gate_queue().empty and a.surface()['cards_gate']['sealed'] == 2
    finally:
        _release(directory, a.conv.conv_dir)

_SHARED = {'public' : [{'name' : 'agent', 'content' : "- Aime l'automne.\n- Aime le the.\n- Aime la mer."}]}
_EDITS  = program(
    'edit("totoro", old="- Aime l\'automne.", new="- Aime l\'hiver.", evidence=[T1, T2], reason="Elle le dit.")',
    'edit("totoro", old="- Aime le the.", new="- Aime le the avec anna.", evidence=[T1, T2], reason="Elle le dit.")',
    'edit("totoro", old="- Aime la mer.", new="", evidence=[T1, T2], reason="Elle le dit.")',
    'edit("totoro", old=None, new="- Aime la neige.", evidence=[T1, T2], reason="Elle le dit.")'
)

def test_the_changes_of_status(tool_llm, tmp_path):
    """ A shared line changed in the same status : replaced at once (its id kept) ; a shared line changed into a private
        one : retired once confirmed ; a shared line deleted : kept when the confirmation is refused ; a new line : added """
    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory, seed = {'shared' : _SHARED})
    b = _memories(tool_llm, directory, conv_id = 'b')
    try:
        public = a['cards'].store.layers[0][1]
        ids    = dict(public.get('agent').ids)
        _session(tool_llm, a, [_EDITS, REVIEW, 'a', 'a', 'a', 'b'])
        cards = a['cards']
        assert len(tool_llm.model.calls) == 6                       # the writer and its review, two lines, two confirmations
        assert public.get('agent').lines == ["- Aime l'hiver.", '- Aime la mer.', '- Aime la neige.']
        assert public.get('agent').ids["- Aime l'hiver."] == [ids["- Aime l'automne."][0], 2]

        passes  = cards.gate_log.records(kind = 'pass')
        changed = {d['line'] : (d['previous'], d['layer'], d['confirm']) for r in passes for d in r['decisions']}
        assert changed == {
            "- Aime l'hiver." : ('public', 'public', None), '- Aime la neige.' : (None, 'public', None),
            '- Aime le the avec anna.' : ('public', None, 'pending')
        }
        confirm, = cards.gate_log.records(kind = 'confirm')
        assert {(c['kind'], c['line'], c['answer']) for c in confirm['confirmations']} == {
            ('line', '- Aime le the avec anna.', True), ('hide', '- Aime la mer.', False)
        }
        # the conversation keeps its own view : the new private line, the deleted line still hidden
        assert cards.store.get('agent').lines == ["- Aime l'hiver.", '- Aime la neige.', '- Aime le the avec anna.']
        assert b['cards'].store.get('agent').lines == ["- Aime l'hiver.", '- Aime la mer.', '- Aime la neige.']
        assert cards.gate_queue().empty
        gate = a.surface()['cards_gate']
        assert (gate['confirmed'], gate['refused'], gate['retired']) == (1, 1, 1)
    finally:
        _release(directory, a.conv.conv_dir, b.conv.conv_dir)

def test_a_change_in_a_dry_run(tool_llm, tmp_path):
    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory, seed = {'shared' : _SHARED}, publish = {** PUBLISH, 'gate' : {'dry_run' : True}})
    try:
        public = a['cards'].store.layers[0][1]
        _session(tool_llm, a, [_EDITS, REVIEW, 'a', 'a', 'a', 'a'])
        assert public.get('agent').lines == ["- Aime l'automne.", '- Aime le the.', '- Aime la mer.']
        kinds = [r['kind'] for r in a['cards'].gate_log.records()]
        assert kinds == ['pass', 'confirm'] and all(r['dry_run'] for r in a['cards'].gate_log.records())
        assert a['cards'].gate_queue().empty
    finally:
        _release(directory, a.conv.conv_dir)

##############################
#   Cards described anew     #
##############################

# a card of the identity in the conversation and in the layer (under the root of the identity) : a line of each (the one
# of the layer : a seed)
_GOUTS = {
    'cards'  : [{'name' : 'totoro-gouts', 'description' : 'Totoro : gouts', 'parent' : 'agent', 'content' : '- Aime le jazz.'}],
    'shared' : {'public' : [
        {'name' : 'agent', 'kind' : 'agent', 'description' : 'Totoro', 'content' : ''},
        {'name' : 'totoro-gouts', 'description' : 'Totoro : gouts', 'parent' : 'agent', 'content' : '- Aime le rock.'}
    ]}
}

def _published(tool_llm, directory, ** kwargs):
    """ `a` shares its line of `totoro-gouts` (the card asked open, the line shared), its session kept for another handover """
    a = _memories(tool_llm, directory, seed = _GOUTS, ** kwargs)
    return a, _session(tool_llm, a, [NOTHING, 'a', 'a'], keep = True)

def _describe(memories, description, t):
    """ A new description of `totoro-gouts` in the store of the conversation (as a write of the writer would give it) """
    memories['cards'].store.own.put([{'name' : 'totoro-gouts', 'description' : description}], unit = 'describe@{}'.format(t), t = t)

def _hand_over(tool_llm, memories, session, replies):
    tool_llm.model.calls.clear()
    tool_llm.model.reply_text = list(replies)
    memories.emit('handover', session)
    memories.flush()

def test_a_card_described_anew(tool_llm, tmp_path):
    """ A card of a layer described anew by the conversation : asked again, its new description copied into the layer its
        level reaches (its lines untouched), once """
    directory = str(tmp_path / 'agent')
    a, session = _published(tool_llm, directory)
    try:
        cards  = a['cards']
        public = cards.store.layers[0][1]
        assert public.get('totoro-gouts').lines == ['- Aime le rock.', '- Aime le jazz.']
        _describe(a, 'Totoro : gouts musicaux', T0 + 200)
        _hand_over(tool_llm, a, session, ['a'])
        assert len(tool_llm.model.calls) == 1                       # the card asked again, no line to decide
        assert public.get('totoro-gouts').description == 'Totoro : gouts musicaux'
        assert public.get('totoro-gouts').lines == ['- Aime le rock.', '- Aime le jazz.']
        record = cards.gate_log.records(kind = 'pass')[-1]
        assert [(d['layer'], d['card']) for d in record['described']] == [('public', 'totoro-gouts')] and not record['decisions']
        assert cards.gate_queue().empty and a.surface()['cards_gate']['described'] == 1
    finally:
        a.close()
        _release(directory, a.conv.conv_dir)

def test_a_card_described_anew_in_a_dry_run(tool_llm, tmp_path):
    """ In a dry run : the new description recorded, never copied, and never proposed again """
    directory = str(tmp_path / 'agent')
    a, session = _published(tool_llm, directory, publish = {** PUBLISH, 'gate' : {'dry_run' : True}})
    try:
        public = a['cards'].store.layers[0][1]
        _describe(a, 'Totoro : gouts musicaux', T0 + 200)
        _hand_over(tool_llm, a, session, ['a'])
        assert public.get('totoro-gouts').description == 'Totoro : gouts'
        record = a['cards'].gate_log.records(kind = 'pass')[-1]
        assert record['dry_run'] and [d['card'] for d in record['described']] == ['totoro-gouts']
        assert a['cards'].gate_queue().empty
    finally:
        a.close()
        _release(directory, a.conv.conv_dir)

def test_a_card_sealed_since_it_was_shared(tool_llm, tmp_path):
    """ A card of a layer described anew and sealed : the lines the conversation shared in it are withdrawn once confirmed
        (back, intact, in the conversation, decided private), those of a seed kept, the new description never copied """
    directory = str(tmp_path / 'agent')
    a, session = _published(tool_llm, directory)
    try:
        cards  = a['cards']
        public = cards.store.layers[0][1]
        _describe(a, 'Totoro : ses gouts secrets', T0 + 200)
        _hand_over(tool_llm, a, session, ['c', 'a'])
        assert len(tool_llm.model.calls) == 2                       # the card asked again, one confirmation (none for the seed)
        assert public.get('totoro-gouts').lines == ['- Aime le rock.'] and public.get('totoro-gouts').description == 'Totoro : gouts'
        assert '- Aime le jazz.' in cards.store.own.get('totoro-gouts').lines
        confirm, = cards.gate_log.records(kind = 'confirm')
        assert [(c['kind'], c['line'], c['answer']) for c in confirm['confirmations']] == [('seal', '- Aime le jazz.', True)]
        assert [r['kind'] for r in cards.gate_log.records()][-1] == 'retract'
        assert cards.gate_queue().empty and a.surface()['cards_gate']['withdrawn'] == 1
    finally:
        a.close()
        _release(directory, a.conv.conv_dir)

def test_a_withdrawal_refused(tool_llm, tmp_path):
    """ A withdrawal refused : the line stays shared, and is not proposed again for this description """
    directory = str(tmp_path / 'agent')
    a, session = _published(tool_llm, directory)
    try:
        public = a['cards'].store.layers[0][1]
        _describe(a, 'Totoro : ses gouts secrets', T0 + 200)
        _hand_over(tool_llm, a, session, ['c', 'b'])
        assert public.get('totoro-gouts').lines == ['- Aime le rock.', '- Aime le jazz.']
        assert a['cards'].gate_queue().empty and a.surface()['cards_gate']['refused'] == 1
    finally:
        a.close()
        _release(directory, a.conv.conv_dir)

def test_a_line_shared_by_the_admin_out_of_a_sealed_card(tool_llm, tmp_path):
    """ A line of a sealed card shared by the admin : its card described anew and sealed again, the line stays in its layer
        (the admin's decision prevails over the level of its card : no withdrawal asked) """
    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory, seed = _GOUTS)
    try:
        session = _session(tool_llm, a, [NOTHING, 'c'], keep = True)      # the card asked private : sealed
        cards   = a['cards']
        public  = cards.store.layers[0][1]
        assert '- Aime le jazz.' in cards.store.own.get('totoro-gouts').lines and cards.gate_queue().empty

        tool_llm.share('public', conv_id = 'a', card = 'totoro-gouts', line = '- Aime le jazz.', directory = directory,
                       agent = 'Totoro', now = T0 + 150)
        _describe(a, 'Totoro : ses gouts secrets', T0 + 200)
        _hand_over(tool_llm, a, session, ['c'])
        assert len(tool_llm.model.calls) == 1                       # the card asked again, no withdrawal
        assert public.get('totoro-gouts').lines == ['- Aime le rock.', '- Aime le jazz.']
        assert not cards.gate_log.records(kind = 'confirm') and cards.gate_queue().empty
    finally:
        a.close()
        _release(directory, a.conv.conv_dir)

##############################
#        Administration      #
##############################

def test_the_administration_of_the_agent(tool_llm, tmp_path):
    """ The spaces and the journal of the identity read from the disk (each change with the decision of the gate of its
        conversation), then the retract of a line by the action of the model (back in its conversation, never proposed
        again) """
    from models.nlu.conversations import Conversation
    from models.nlu.memory.cards.admin import agent_spaces, conversation_cards, identity_journal, line_origin

    directory = str(tmp_path / 'agent')
    try:
        _first_conversation(tool_llm, directory)
        _infer(tool_llm, directory, 'b', T0 + 3600)

        spaces = agent_spaces(directory)
        assert [conv['id'] for conv in spaces['conversations']] == ['a', 'b'] and spaces['occupant'] == 'b'
        assert [conv['name'] for conv in spaces['conversations']] == [None, None]
        public = next(layer for layer in spaces['layers'] if layer['name'] == 'public')
        assert public['access'] == 'open' and [card['lines'] for card in public['cards']] == [["- Aime l'automne."]]
        own = {card['name'] : card for card in spaces['conversations'][0]['cards']}
        # the line naming the user stays private, the two others are shared (moved, never copied)
        assert own['agent']['lines'] == ['- Aime discuter avec anna.']

        journal = identity_journal(directory)
        assert [(e['layer'], e['op'], e['after']) for e in journal] == [
            ('public', 'add', "- Aime l'automne."), ('protected', 'add', '- Aime le the vert.')
        ]
        source = journal[0]['source']
        assert source['kind'] == 'gate' and source['conv'] == 'a' and source['decision']['answer'] == 'a'
        key = journal[0]['key']
        assert line_origin(directory, key) == 'a'

        assert public['cards'][0]['origins'] == {"- Aime l'automne." : 'a'}
        assert [conv['occupant'] for conv in spaces['conversations']] == [False, True]
        summary = agent_spaces(directory, cards = False)['conversations'][0]
        assert summary['cards'] == [] and summary['counts']['lines'] == sum(len(card['lines']) for card in own.values())
        # the line naming the user : decided private by the gate of its conversation
        cards = conversation_cards(directory, 'a')
        agent = next(card for card in cards['cards'] if card['name'] == 'agent')
        assert agent['gate']['- Aime discuter avec anna.']['status'] == 'private' and summary['counts']['gate']['private'] >= 1
        assert conversation_cards(directory, 'z') is None and conversation_cards(directory, '..') is None

        # the live conversation renders its frozen sections again after the retract
        memories = tool_llm.memory_manager.shared_memories(Conversation(id = 'b', directory = directory))
        reader   = next(memory for _, memory in memories.values() if hasattr(memory, 'on_layers_changed'))
        reader._stale = False
        assert tool_llm.retract(key, directory = directory, reason = 'test', now = T0 + 4000) == {
            'key' : key, 'conv' : 'a', 'card' : 'agent', 'line' : "- Aime l'automne."
        }
        assert reader._stale
        assert LayerSet.open(directory).store('public').get('agent').lines == []
        assert "- Aime l'automne." in CardStore.open(os.path.join(directory, 'conversations', 'a')).get('agent').lines
        assert [(e['op'], e['source']['kind']) for e in identity_journal(directory, layers = ['public'])] == [
            ('add', 'gate'), ('remove', 'retract')
        ]
        assert tool_llm.retract(key, directory = directory) is None
    finally:
        _release(directory, *(os.path.join(directory, 'conversations', c) for c in 'ab'))

def test_a_line_shared_by_the_admin(tool_llm, tmp_path):
    """ The line the filter kept private shared by the admin through the action of the model : moved into its layer, seen
        by the other conversation, decided by the admin (never proposed again, never replayed by the gate) ; then moved
        into the other layer """
    from models.nlu.memory.cards.admin import conversation_cards, identity_journal

    directory = str(tmp_path / 'agent')
    a = _memories(tool_llm, directory)
    b = _memories(tool_llm, directory, conv_id = 'b')
    try:
        _session(tool_llm, a, [_WRITE, REVIEW, * _GATE])
        cards = a['cards']
        public, protected = (store for _, store in cards.store.layers)
        line  = '- Aime discuter avec anna.'
        agent = next(card for card in conversation_cards(directory, 'a', agent = 'Totoro')['cards'] if card['name'] == 'agent')
        assert (agent['gate'][line]['stage'], agent['level'], agent['shareable']) == ('filter', 'open', ['public', 'protected'])

        result = tool_llm.share('public', conv_id = 'a', card = 'agent', line = line, directory = directory, agent = 'Totoro',
                                reason = 'test', now = T0 + 300)
        assert result['previous'] == 'private' and result['key'] == 'public:S2'
        assert line in public.get('agent').lines and line not in cards.store.own.get('agent').lines
        assert line in b['cards'].store.get('agent').lines
        cards._replay_gate()
        assert line in public.get('agent').lines and cards.gate_queue().empty and not cards._gate_failed

        moved = tool_llm.share('protected', key = result['key'], directory = directory, agent = 'Totoro', now = T0 + 400)
        assert moved['previous'] == 'public' and line in protected.get('agent').lines and line not in public.get('agent').lines
        assert line not in b['cards'].store.get('agent').lines and line in b['cards'].store.announced.cards['agent'].lines
        assert [(e['layer'], e['op'], e['source']['kind']) for e in identity_journal(directory) if line in (e['after'], e['before'])] == [
            ('public', 'add', 'share'), ('public', 'remove', 'share'), ('protected', 'add', 'share')
        ]
    finally:
        _release(directory, a.conv.conv_dir, b.conv.conv_dir)
