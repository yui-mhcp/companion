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
    The **audience** of a conversation, and the rule of a conversation reading another one.

    The audience of a conversation (`Conversation.known_audience`) is the people who may read its whole history : the
    members of a room (declared by the caller, e.g. a bot from the members of a channel whose history they read), the
    single participant of a `dm`. Unknown (`None`) : a room whose caller never declared its members.

    The rule (`can_read`) : a conversation `reader` may read what another conversation `source` holds (e.g. its
    summaries, the cards a memory lends) iff **every person of its audience may read the source** — `audience(reader)
    ⊆ audience(source)`, both known and not empty. What a reader shows was readable by each of its members on its own :
    nothing reaches someone absent from the source. The rule is evaluated when a memory reads, with the current
    audiences (a person added to a source reads its whole history on its platform anyway, a person removed no longer
    reads it), and it is transitive (what a source shows from its own sources stays readable by its readers).

    A `dm` is read by a `dm` only : what a reader reads stays in its history (the answers of the agent, its summaries,
    its cards), which the people added to the reader later read too — the audience of a `dm` never grows, the one of a
    room does (e.g. a room whose single member is the person of a `dm`, before the others join it).

    An **inner conversation** (an `InnerConversation`) reads as its parent does : the inner conversation of a `dm` is
    read like a `dm` (its audience is the parent's, it never grows). It never reads its own parent, whose store it
    shares (its cards) and whose summaries it is given apart.

    The helpers read the other conversations of the agent from the disk (their `config.json` and their sessions'),
    never through a `ConversationManager` : a reader never loads another conversation into the cache of the turns.
"""

from .conversation import DM, INNER, Conversation
from .storage import conversation_ids, load_config

def audience_of(conv):
    """ The known audience of `conv` (a `Conversation`, or an iterable of ids) as a `frozenset` of `str`, `None` : unknown
        or empty """
    if conv is None: return None
    audience = conv.known_audience if isinstance(conv, Conversation) else [str(person) for person in conv]
    return frozenset(audience) if audience else None

def can_read(reader, source):
    """ Whether the conversation `reader` may read the conversation `source` (see the module docstring) : both
        audiences known and `audience(reader) ⊆ audience(source)` — a conversation never reads itself, a `dm` is read by
        a `dm` only (`reader` / `source` given as ids : the inclusion alone) """
    if isinstance(reader, Conversation) and isinstance(source, Conversation):
        if reader.directory == source.directory and str(reader.id) == str(source.id): return False
        if source.kind == DM and reading_kind(reader) != DM: return False
        # an inner conversation shares the store of its parent : never read through the rule
        parent = getattr(reader, 'parent', None)
        if parent is not None and reader.directory == source.directory and str(parent) == str(source.id): return False
    readers, sources = audience_of(reader), audience_of(source)
    return readers is not None and sources is not None and readers <= sources

def reading_kind(conv):
    """ The kind `conv` reads as : its `kind`, the kind of its parent for an inner conversation (`None` : unknown) """
    if conv.kind == INNER: return getattr(conv, 'parent_kind', None)
    return conv.kind

def readable_sources(conv):
    """ The other conversations of the agent of `conv` it may read (`can_read`), loaded from the disk (`Conversation.load`,
        never cached) — `[]` for an in-memory conversation or an unknown audience """
    if not conv.directory or audience_of(conv) is None: return []

    sources = []
    for conv_id in conversation_ids(conv.directory):
        if conv_id == str(conv.id): continue
        source = Conversation.load(conv.directory, conv_id)
        if source is not None and can_read(conv, source): sources.append(source)
    return sources

def closed_sessions(conv, *, since = None, until = None):
    """ Yields `{id, start, end}` : the closed sessions of `conv` ended after `since` and at the latest at `until` (`None`
        : no bound), the most recent first — read from their `config.json` (their messages are not loaded). The sessions
        of a conversation follow each other : the reading stops at the first one ended at `since` or before """
    for session_id in reversed(conv.session_ids):
        directory = conv.get_session_dir(session_id)
        config    = load_config(directory) if directory else None
        if not config or config.get('end', None) is None: continue
        if until is not None and config['end'] > until: continue
        if since is not None and config['end'] <= since: return
        yield {'id' : str(session_id), 'start' : config.get('start', None), 'end' : config['end']}

def speaker_names(conv, session_ids, *, exclude = (), max_names = None):
    """ `(names, n_more)` : the names of the users who spoke in the sessions `session_ids` of `conv` (heard messages
        included), in order of appearance — the people of `exclude` (stable ids, e.g. the audience of a reader) left
        out — at most `max_names` (`n_more` : the other ones) """
    exclude = {str(person) for person in exclude}
    names   = []
    for session_id in session_ids:
        session = conv.get_session(session_id)
        if session is None: continue
        for message in session.messages:
            if message.role != 'user' or not message.user: continue
            if str(message.user_id if message.user_id is not None else message.user) in exclude: continue
            if message.user not in names: names.append(message.user)
    if max_names is None or len(names) <= max_names: return names, 0
    return names[: max_names], len(names) - max_names
