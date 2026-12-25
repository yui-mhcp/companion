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

""" Tests for :class:`bots.features.speech.SpeechRule`, the decision of speech of an agent on a chat platform. """

from bots.features.speech import DM, MENTION, NAME, REPLY, THREAD, SpeechRule
from bots.core.message import Message

T0 = 1_000_000.

def _message(user_id, text = 'Bonjour', *, channel_id = 'room', is_dm = False, ** kwargs):
    return Message(
        context = None, text = text, user = user_id.capitalize(), user_id = user_id, channel = channel_id,
        channel_id = channel_id, is_dm = is_dm, ** kwargs
    )

def _rule(** kwargs):
    return SpeechRule(['Totoro'], ** kwargs)

def test_an_explicit_address_is_answered():
    rule = _rule()
    assert rule.decide(_message('pazu', 'Salut', channel_id = 'pazu', is_dm = True), T0) == DM
    assert rule.decide(_message('pazu', 'tu en penses quoi ?', mentions_agent = True), T0) == MENTION
    assert rule.decide(_message('pazu', 'oui', reply_to_agent = True), T0) == REPLY
    for text in ('Totoro, tu es là ?', 'Dis Totoro, une question', 'hé totoro : ça va ?', '  TOTORO ?'):
        assert rule.decide(_message('pazu', text), T0) == NAME, text

def test_a_message_not_addressed_is_left():
    rule = _rule()
    for text in ('Bonjour à tous', 'Tu connais Totoro ?', 'Novak est là', 'Disons que Totoro a raison'):
        assert rule.decide(_message('pazu', text), T0) is None, text

def test_the_thread_of_the_exchange():
    """ The interlocutor of the agent, right after its answer : answered ; the thread then stays as long as it goes on """
    rule = _rule()
    assert rule.decide(_message('pazu', 'Totoro, ta saison préférée ?'), T0) == NAME
    rule.answered('room', 'pazu', T0 + 5)
    assert rule.decide(_message('pazu', 'Et pourquoi ?'), T0 + 30) == THREAD
    rule.answered('room', 'pazu', T0 + 35)
    assert rule.decide(_message('pazu', 'Moi aussi'), T0 + 60) == THREAD

def test_the_thread_is_broken():
    def answered():
        rule = _rule()
        rule.decide(_message('carl', 'Salut'), T0 - 10)
        rule.decide(_message('pazu', 'Totoro, ta saison préférée ?'), T0)
        rule.answered('room', 'pazu', T0 + 5)
        return rule

    # another user speaks in between, then the interlocutor
    rule = answered()
    assert rule.decide(_message('carl', 'Pareil'), T0 + 10) is None
    assert rule.decide(_message('pazu', 'Et toi ?'), T0 + 20) is None
    # another user right after the answer : not its interlocutor
    assert answered().decide(_message('carl', 'Et pourquoi ?'), T0 + 10) is None
    # beyond the delay of the thread
    assert answered().decide(_message('pazu', 'Et pourquoi ?'), T0 + 5 + 301) is None
    # the interlocutor addresses someone else : a mention, a reply to another one's message, the name of a speaker
    assert answered().decide(_message('pazu', 'tu viens ?', mentions = ['carl']), T0 + 10) is None
    assert answered().decide(_message('pazu', 'oui', reply_to = 'carl'), T0 + 10) is None
    assert answered().decide(_message('pazu', 'Et toi Carl ?'), T0 + 10) is None
    # its own message replied to, or a mention of itself, keeps the thread
    assert answered().decide(_message('pazu', 'oui', reply_to = 'pazu'), T0 + 10) == THREAD

def test_a_message_during_the_answer_breaks_the_thread():
    """ Someone else speaks while the agent answers (decided before its answer ends) : the answer opens no thread, the
    interlocutor addresses the agent explicitly again ; its own message meanwhile keeps the thread """
    rule = _rule()
    rule.decide(_message('pazu', 'Totoro, ta saison préférée ?'), T0)
    assert rule.decide(_message('carl', 'Moi je préfère l\'été'), T0 + 2) is None
    rule.answered('room', 'pazu', T0 + 5, since = T0)
    assert rule.decide(_message('pazu', 'Et toi ?'), T0 + 20) is None
    assert rule.decide(_message('pazu', 'Totoro, et toi ?'), T0 + 25) == NAME

    rule = _rule()
    rule.decide(_message('pazu', 'Totoro, ta saison préférée ?'), T0)
    rule.decide(_message('pazu', 'Moi c\'est l\'hiver'), T0 + 2)
    rule.answered('room', 'pazu', T0 + 5, since = T0)
    assert rule.decide(_message('pazu', 'Et pourquoi ?'), T0 + 20) == THREAD

def test_without_thread_window_only_an_explicit_address():
    rule = _rule(thread_window = None)
    rule.decide(_message('pazu', 'Totoro ?'), T0)
    rule.answered('room', 'pazu', T0 + 5)
    assert rule.decide(_message('pazu', 'Et pourquoi ?'), T0 + 10) is None

def test_the_channels_are_apart():
    rule = _rule()
    rule.decide(_message('pazu', 'Totoro ?', channel_id = 'a'), T0)
    rule.answered('a', 'pazu', T0 + 5)
    assert rule.decide(_message('pazu', 'Et pourquoi ?', channel_id = 'b'), T0 + 10) is None
    assert rule.decide(_message('pazu', 'Et pourquoi ?', channel_id = 'a'), T0 + 10) == THREAD

def test_without_names_no_address_by_name():
    rule = SpeechRule()
    assert rule.decide(_message('pazu', 'Totoro, tu es là ?'), T0) is None
    assert rule.decide(_message('pazu', 'oui', mentions_agent = True), T0) == MENTION

def test_a_pause_breaks_the_thread():
    """ After a pause, the agent answers only an address : the interlocutor's next message is left, an address resumes
        the exchange (and its thread) """
    rule = _rule()
    rule.decide(_message('pazu', 'Totoro, ta saison préférée ?'), T0)
    rule.answered('room', 'pazu', T0 + 5)
    rule.pause('room', 'pazu', T0 + 10)
    assert rule.decide(_message('pazu', 'Claude, tu en penses quoi ?'), T0 + 20) is None
    assert rule.decide(_message('pazu', 'Totoro, et toi ?'), T0 + 30) == NAME
    rule.answered('room', 'pazu', T0 + 35, since = T0 + 30)
    assert rule.decide(_message('pazu', 'Pourquoi ?'), T0 + 40) == THREAD

def test_a_pause_during_an_answer_opens_no_thread():
    """ The answer in progress goes, but the message after it is not for the agent """
    rule = _rule()
    rule.decide(_message('pazu', 'Totoro, ta saison préférée ?'), T0)
    rule.pause('room', 'pazu', T0 + 2)
    rule.answered('room', 'pazu', T0 + 5, since = T0)
    assert rule.decide(_message('pazu', 'Merci, et Claude ?'), T0 + 10) is None

def test_an_inner_conversation_has_its_own_thread():
    """ The state of a channel is kept by its key : an inner conversation of the channel is a channel of its own """
    rule = _rule()
    rule.decide(_message('pazu', 'Totoro, une question ?'), T0)
    rule.answered('room', 'pazu', T0 + 5)
    assert rule.decide(_message('pazu', 'Et là ?', inner = 'skill-x'), T0 + 10) is None
    assert rule.decide(_message('pazu', 'Et pourquoi ?'), T0 + 20) == THREAD

def test_the_kind_of_the_speech_is_given_for_an_inner_conversation():
    rule = _rule()
    dm_thread = _message('pazu', 'On commence ?', channel_id = 'pazu', is_dm = True, inner = 'skill-x')
    assert rule.decide(dm_thread, T0) == DM
    assert rule.decide(dm_thread, T0, kind = 'group') is None
    assert rule.decide(_message('pazu', 'Salut', inner = 'post-1'), T0, kind = 'dm') == DM

def test_an_agent_is_a_speaker_answered_by_its_address_only():
    """ Howl, the agent of the bot (Totoro) and a coding agent (Claude) : Howl answers Claude, then calls Totoro """
    rule, key = _rule(), 'pazu~skill-x'
    claude = dict(user_id = 'pazu', inner = 'skill-x', agent = 'agent:claude', is_dm = True, channel_id = 'pazu')
    rule.decide(_message('pazu', 'Totoro, il nous faut la météo', channel_id = 'pazu', is_dm = True, inner = 'skill-x'),
                T0, kind = 'group')
    rule.answered(key, 'pazu', T0 + 5)
    # Claude answers Howl : Totoro stays silent, and Howl's answer to Claude is not for Totoro
    claude_message = Message(context = None, text = 'Je propose Open-Meteo.', user = 'Claude', ** claude)
    assert rule.decide(claude_message, T0 + 10, kind = 'group') is None
    assert rule.decide(_message('pazu', 'Vas-y, montre', channel_id = 'pazu', is_dm = True, inner = 'skill-x'),
                       T0 + 15, kind = 'group') is None
    assert rule.decide(_message('pazu', 'Claude, implémente', channel_id = 'pazu', is_dm = True, inner = 'skill-x'),
                       T0 + 16, kind = 'group') is None
    assert rule.decide(_message('pazu', 'Totoro, ça te va ?', channel_id = 'pazu', is_dm = True, inner = 'skill-x'),
                       T0 + 20, kind = 'group') == NAME

    # an agent is never answered by the thread of the exchange : by its address only
    rule.answered(key, 'agent:claude', T0 + 25)
    assert rule.decide(Message(context = None, text = 'Et ensuite ?', user = 'Claude', ** claude), T0 + 30,
                       kind = 'group') is None
    assert rule.decide(Message(context = None, text = 'Totoro, tu valides ?', user = 'Claude', ** claude), T0 + 35,
                       kind = 'group') == NAME

def test_the_last_paragraph_of_an_agent_may_address_the_agent():
    """ A message of an agent answering someone else, ending with a paragraph that calls the agent : addressed to it.
        Never for a person, never a name in the middle of the message """
    rule  = _rule()
    agent = dict(user_id = 'pazu', inner = 'skill-x', agent = 'agent:claude', is_dm = True, channel_id = 'pazu')
    def claude(text):
        return Message(context = None, text = text, user = 'Claude', ** agent)

    assert rule.decide(claude('Pazu, le skill est prêt.\n\nTotoro, peux-tu essayer `roll(2)` ?'), T0, kind = 'group') == NAME
    assert rule.decide(claude('Pazu, le skill est prêt.\n  \nTotoro, essaie.\n'), T0, kind = 'group') == NAME
    assert rule.decide(claude('Pazu, le skill est prêt.\n\nTotoro, essaie.\n\nPazu, tu valides ?'), T0,
                       kind = 'group') is None
    assert rule.decide(claude('Pazu, le skill est prêt. Totoro, essaie.'), T0, kind = 'group') is None
    person = _message('pazu', 'Le plan me va.\n\nTotoro, tu en penses quoi ?', channel_id = 'pazu', is_dm = True,
                      inner = 'skill-x')
    assert rule.decide(person, T0, kind = 'group') is None
