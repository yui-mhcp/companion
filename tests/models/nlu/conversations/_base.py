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

""" Shared, dependency-light helpers for the ``models.nlu.conversations`` test-suite.

The whole suite is **keras-free** (unmarked) : the conversation layer (``Message`` / ``Session`` /
``Conversation`` / ``ConversationManager``) is pure Python (dataclasses + json files).

Every time is **injected** (the ``now`` of ``resolve_session``, the ``time`` of the messages), so
the session ids are deterministic : :data:`T0` is a fixed timestamp whose session id is
:data:`T0_ID`. The builders below only rely on the public API (``resolve_session`` /
``add_message``), exactly like ``BaseLLM.infer`` does.
"""

from models.nlu.conversations import Message, Session, Conversation

# 2027-01-15 08:00:00 UTC (a whole second : `make_session_id(T0) == T0_ID`)
T0      = 1_800_000_000.0
T0_ID   = '2027-01-15_08-00-00'

MINUTE  = 60.
HOUR    = 3600.


# --- builders ----------------------------------------------------------------------

def make_message(role = 'user', content = 'hello', ** kwargs):
    """ Build a :class:`Message`. Extra ``kwargs`` map to fields / metadata as usual. """
    return Message(role = role, content = content, ** kwargs)

def make_session(session_id = T0_ID, *, conv_id = 'c1', start = T0, ** kwargs):
    """ Build an empty, open :class:`Session` of the conversation ``conv_id``. """
    return Session(id = session_id, conv_id = conv_id, start = start, ** kwargs)

def fill_session(session, turns = 2, *, start = None, user = 'anna', prefix = ''):
    """ Append ``turns`` alternating user / assistant messages to ``session``.

        Times increase by 1 second from ``start`` (default : the session start), user messages
        carry ``user = 'anna'`` and texts are ``'{prefix}user message {i}'`` /
        ``'{prefix}assistant message {i}'``.
    """
    t = session.start if start is None else start
    for i in range(turns):
        session.add_message(
            text = '{}user message {}'.format(prefix, i), role = 'user', user = user, time = t
        )
        t += 1.
        session.add_message(
            text = '{}assistant message {}'.format(prefix, i), role = 'assistant', time = t
        )
        t += 1.
    return session

def make_conv(n_sessions = 2, turns = 2, *, conv_id = 'c1', directory = None, start = T0, gap = HOUR,
              close_last = False, ** kwargs):
    """ Build a :class:`Conversation` holding ``n_sessions`` sessions of ``turns`` turns each.

        Session ``i`` is opened at ``start + i * gap`` with ``new_session = True`` (so the
        previous one is closed ``explicit``) and its texts are prefixed with ``'s{i} '``. The
        last session stays active unless ``close_last``. Nothing is persisted (see
        :func:`persist`), even when ``directory`` is set.
    """
    conv = Conversation(id = conv_id, directory = directory, ** kwargs)
    for i in range(n_sessions):
        now = start + i * gap
        session, _ = conv.resolve_session(now, new_session = True)
        fill_session(session, turns, start = now, prefix = 's{} '.format(i))

    if close_last: conv.close_session()
    return conv

def persist(conv):
    """ Save every loaded session of ``conv`` in its own directory, then the conversation config. """
    for session in list(conv._sessions.values()):
        session.save(conv.get_session_dir(session.id))
    conv.save()
    return conv

def texts(messages):
    """ The texts of ``messages`` (any iterable of :class:`Message`), in order. """
    return [message.text for message in messages]


# --- multimodal content shorthands -------------------------------------------------

def text_item(text):
    return {'type' : 'text', 'text' : text}

def image_item(url = 'img.png', ** extra):
    return {'type' : 'image', 'image' : url, ** extra}

def audio_item(url = 'sound.wav', ** extra):
    return {'type' : 'audio', 'audio' : url, ** extra}

def screenshot_item(url = 'screen.png', ** extra):
    """ A screenshot is an ``image`` flagged with ``screenshot = True``. """
    return {'type' : 'image', 'image' : url, 'screenshot' : True, ** extra}

def types(message):
    """ The content types of a (multimodal) message, in order. """
    return [item['type'] for item in message['content']]
