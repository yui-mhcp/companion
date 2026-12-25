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
    The conversations of an agent read from the disk, without the model (`models.nlu.conversations`) : the exchanges of
    an active session, its boundary, its working memory, the inner conversations of a conversation (the inner conversations of the
    model, the copies they were opened with) and the conversations suspended on one. Blocking : run off the event loop.
"""

from ...core.displays import call_display
from ...core.document_manager import DocumentManager
from ...core.events import ASSISTANT, DONE, HEARD, TEXT, USER, VOICE, MessageEvent

# how many exchanges of the active session the history gives back
MAX_HISTORY = 100

# the id of the exchange of the resumption of a conversation after its inner conversation (the call it resumes after)
RESUME_EXCHANGE = 'resume-{}'
# the fields of an event of the journal of an inner conversation its clients see
EVENT_FIELDS    = ('event', 'by', 'time', 'status', 'reason', 'edits', 'edited_by')
# the metadata of the messages of an inner conversation told to its agent alone (`BaseLLM` : its events, the notices of
# its tool), never shown by a client
AGENT_NOTES     = ('inner_event', 'inner_notice')

def load_conversation(agent_dir, conv_id, inner = None):
    """ The conversation `conv_id` of the agent `agent_dir`, or its inner conversation `inner` (`None` : unknown) """
    from models.nlu.conversations import Conversation, InnerConversation

    if not agent_dir: return None
    if inner is None: return Conversation.load(agent_dir, conv_id)
    return InnerConversation.load_inner(agent_dir, conv_id, inner)

def active_session(agent_dir, conv_id, inner = None):
    """ `(conversation, session)` of the conversation `conv_id` of the agent `agent_dir` (or of its inner conversation
        `inner`), `(conv, None)` without active session """
    conv = load_conversation(agent_dir, conv_id, inner)
    return conv, (conv.active_session if conv is not None else None)

def load_history(agent_dir, conv_id, *, inner = None, limit = MAX_HISTORY):
    """ The `limit` last exchanges of the active session of `conv_id` (or of its inner conversation `inner`, see
        `history_exchanges`), `[]` without session """
    conv, session = active_session(agent_dir, conv_id, inner)
    if session is None: return []

    authors   = bool(getattr(conv, 'is_group', False) or getattr(conv, 'is_inner', False))
    exchanges = history_exchanges(session.messages, authors = authors)
    return exchanges[- limit :] if limit else exchanges

def suspended_conversations(agent_dir):
    """ `{conv_id : suspended}` : the conversations of the agent suspended on an inner conversation (their record, see
        `Conversation.suspended` : `inner_id`, `call_id`, `tool`, `session`, `message`), read from their configuration only """
    from models.nlu.conversations.storage import conversation_dir, conversation_ids, load_config

    if not agent_dir: return {}
    suspended = {}
    for conv_id in conversation_ids(agent_dir):
        config = load_config(conversation_dir(agent_dir, conv_id)) or {}
        if config.get('suspended', None): suspended[str(conv_id)] = dict(config['suspended'])
    return suspended

def inner_conversations(agent_dir, conv_id, *, since = None):
    """
        The inner conversations of `conv_id` (see `inner_view`) : the active ones, and those opened since `since` (e.g.
        the start of the active session of the conversation : their call is in its history) — `None` : every one
    """
    from models.nlu.conversations import Conversation, InnerConversation

    conv = Conversation.load(agent_dir, conv_id) if agent_dir else None
    if conv is None: return []
    if since is None and conv.active_session is not None: since = conv.active_session.start

    from models.nlu.conversations.storage import inner_ids

    views = []
    for name in inner_ids(conv.conv_dir):
        inner = InnerConversation.load_inner(agent_dir, conv_id, name)
        if inner is None: continue
        opened = _opened_at(inner)
        if inner.is_closed and since is not None and (opened is None or opened < since): continue
        views.append(inner_view(inner, conv))
    return views

def inner_view(inner, parent = None):
    """ The state of the inner conversation `inner` a client shows (the fields of an `InnerEvent`) : `{inner, name,
        status, tool, description, exchange_id, speakers, approvers, events}`, plus the `arguments` and the id
        (`call_id`) of the call that opened it, its `agents`, its `idle_timeout` and its `budget`. `exchange_id` (the exchange of its call) is known while `parent` is suspended on it, `events` is its
        journal (see `event_record`, without the names of their authors) """
    policy, opener = inner.policy or {}, inner.opener or {}
    return {
        'inner'     : inner.inner_id,
        'name'      : inner.name,
        'status'    : inner.status,
        'tool'      : opener.get('tool', None),
        'arguments' : dict(opener.get('arguments', None) or {}),
        'description'   : inner.description,
        'exchange_id'   : _call_exchange(parent, inner),
        'speakers'  : inner.speakers,
        'approvers' : {'open' : policy.get('approve_open', None), 'close' : policy.get('approve_close', None)},
        'events'    : [record for record in map(event_record, inner.events) if record is not None],
        'agents'    : list(inner.agents),
        'call_id'   : opener.get('call_id', None),
        'idle_timeout'  : policy.get('idle_timeout', None),
        'budget'    : policy.get('budget', None)
    }

def event_record(record):
    """ The part of an event of the journal of an inner conversation its clients see (`EVENT_FIELDS`), `None` for
        anything else """
    if not isinstance(record, dict) or not record.get('event', None): return None
    return {key : record[key] for key in EVENT_FIELDS if record.get(key, None) is not None}

def load_inner(agent_dir, conv_id, inner):
    """ The view of the inner conversation `inner` of `conv_id` (see `inner_view`), `None` when unknown """
    from models.nlu.conversations import Conversation, InnerConversation

    found = InnerConversation.load_inner(agent_dir, conv_id, inner) if agent_dir else None
    if found is None: return None
    return inner_view(found, Conversation.load(agent_dir, conv_id))

def inner_copies(agent_dir, conv_id, inner, *, agent, user, last = False):
    """ The copies of the conversation `conv_id` its inner conversation `inner` was opened from (`[{author, text}]` :
        the messages of the agent by `agent`, those without author by `user`), when its policy shows them to its agents
        (`agent_context = copies`, else `[]`) : those of its first session, or of its last one (`last`) """
    found = load_conversation(agent_dir, conv_id, inner)
    if found is None or (found.policy or {}).get('agent_context', None) != 'copies' or not found.session_ids: return []
    session = found.get_session(found.session_ids[-1 if last else 0])
    return [
        {'author' : agent if message.role == 'assistant' else (message.user or user), 'text' : message.text.strip()}
        for message in getattr(session, 'messages', None) or ()
        if message.copied_from is not None and (message.text or '').strip()
    ]

def _call_exchange(parent, inner):
    """ The id of the exchange of the call that opened `inner`, while `parent` is suspended on it (`None` otherwise) """
    suspended = getattr(parent, 'suspended', None) or {}
    if suspended.get('inner_id', None) != inner.inner_id or suspended.get('session', None) is None: return None
    session = parent.get_session(suspended['session'])
    message = session.get_message(suspended['message']) if session is not None else None
    return (message.metadata or {}).get('exchange_id', None) if message is not None else None

def _opened_at(inner):
    """ When `inner` was opened the last time (`None` : unknown) """
    opened = [event.get('time', None) for event in inner.events if event.get('event', None) == 'open']
    return opened[-1] if opened else None

def session_boundary(agent_dir, conv_id, now = None, *, inactivity = None):
    """
        `{session_id, end}` of the active session of `conv_id` (`end` : its last activity), `None` without active
        session. With `now`, only when a turn at `now` closes it for inactivity — the rule of
        `Conversation.resolve_session`, with the gap of `ConversationManager.get_inactivity` (`inactivity`, else the
        conversation's, the agent's, then the models' default)
    """
    from models.nlu.base_llm import BaseLLM
    from models.nlu.conversations import ConversationManager

    conv, session = active_session(agent_dir, conv_id)
    if session is None: return None

    if now is not None:
        gap = ConversationManager(inactivity = BaseLLM.session_inactivity).get_inactivity(conv, inactivity)
        if gap is None or now - session.last_time <= gap: return None

    return {'session_id' : session.id, 'end' : session.last_time}

def load_working_memory(agent_dir, conv_id, memory_config):
    """ `(session_id, [pinned texts])` of the working memory of the active session of `conv_id`, rebuilt read-only
        from its persisted data (no model call, nothing saved), `None` without active session """
    from models.nlu.memory import DEFAULT_CONFIG, WorkingMemory, build_memories, get_memory_dir, resolve_config

    conv, session = active_session(agent_dir, conv_id)
    if session is None: return None

    if not isinstance(memory_config, dict): memory_config = DEFAULT_CONFIG
    memory_config = resolve_config(memory_config, conv)
    memories = build_memories(conv, session, memory_config, directory = get_memory_dir(conv, session)).load()

    texts = []
    for memory in memories:
        if isinstance(memory, WorkingMemory): texts = [item.text for item in memory.items()]
    return session.id, texts

def history_exchanges(messages, *, authors = False):
    """
        The persisted `messages` of a session as exchanges, in the shape of `ExchangeRegistry.snapshot` :
        `{exchange_id, status, modality, created, messages}`, each message a final `message` event

        A user message opens an exchange, the answers that follow belong to it. Its id is the `exchange_id` persisted
        with its messages, else derived from the id of its user message. With `authors` (a room, an inner conversation),
        a user message names its author (`user`, `user_id`), and a heard one (left without answer) is an exchange of
        status `heard`.

        The inner conversations : an answer ending on the call that opened one names it (`opens`, in the snapshot of its
        exchange), the resumption after it is an exchange of its own without user message (`resume-{call id}`), naming
        it (`resumes`) when its call is in `messages`. The views the calls of its answers showed are its `displays`
        (`[{call_id, tool, display}]`). In an
        inner conversation, the copies of the messages of its parent and the messages telling the agent its events or
        the notices of its tool are left out (the client shows its state)
    """
    exchanges, opened = [], {}
    for message in messages:
        if message.role not in (USER, ASSISTANT): continue

        metadata    = message.metadata or {}
        # the copies of the parent, and what the agent hears of its inner conversation (its events, the notices of its tool)
        if getattr(message, 'copied_from', None) is not None or any(metadata.get(key, None) for key in AGENT_NOTES): continue

        exchange_id = metadata.get('exchange_id', None)
        current     = exchanges[-1] if exchanges else None
        resumes     = message.role == ASSISTANT and metadata.get('resumes', None) and metadata.get('call_id', None)
        if resumes: exchange_id = RESUME_EXCHANGE.format(metadata['call_id'])

        if message.role == USER or current is None or resumes or (
            exchange_id is not None and current['exchange_id'] != exchange_id
        ):
            current = {
                'exchange_id'   : exchange_id or 'h-{}'.format(message.id),
                'status'    : HEARD if authors and metadata.get('heard', False) else DONE,
                'modality'  : VOICE if metadata.get('is_vocal', False) else TEXT,
                'created'   : message.time,
                'messages'  : []
            }
            exchanges.append(current)

        suspended = metadata.get('suspended', None) if message.role == ASSISTANT else None
        if suspended and suspended.get('inner_id', None):
            current['opens'] = suspended['inner_id']
            if suspended.get('call_id', None): opened[suspended['call_id']] = suspended['inner_id']
        if resumes and opened.get(metadata['call_id'], None): current['resumes'] = opened[metadata['call_id']]

        displays = metadata.get('displays', None) if message.role == ASSISTANT else None
        displays = [shown for shown in map(call_display, displays or ()) if shown is not None]
        if displays: current.setdefault('displays', []).extend(displays)

        text = _thread_text(message)
        if message.role == ASSISTANT and not text.strip() and not resumes: continue

        files  = _upload_files(message)
        author = authors and message.role == USER
        current['messages'].append(MessageEvent(
            current['exchange_id'], message.role, text,
            final   = True,
            index   = sum(1 for m in current['messages'] if m['role'] == message.role),
            attachments = [info['id'] for info in files] or None,
            files   = files or None,
            user    = getattr(message, 'user', None) if author else None,
            user_id = _optional_str(getattr(message, 'user_id', None)) if author else None
        ).to_dict())

    return exchanges

def _optional_str(value):
    return None if value is None else str(value)

def _thread_text(message):
    """ The text of `message` in the thread of its channel : without its attached documents (rendered for the model
        only), nor the outcome of an inner conversation given back to the memories (a visible tool result) """
    if not isinstance(message.content, list): return message.text or ''
    from models.nlu.conversations import content_text

    return content_text([item for item in message.content if item.get('type', 'text') != 'document'], visible = False)

def _upload_files(message):
    """ `[{id, name, kind}]` of the uploads of `message` (its attachments, its images, its documents), once each """
    paths = list(message.attachments or [])
    if isinstance(message.content, list):
        for item in message.content:
            if not isinstance(item, dict): continue
            if item.get('type', None) == 'image': paths.append(item.get('image', None))
            elif item.get('type', None) == 'document': paths.append(item.get('file', None))

    files = {}
    for path in paths:
        info = DocumentManager.upload_info(path)
        if info is not None: files.setdefault(info['id'], info)
    return list(files.values())
