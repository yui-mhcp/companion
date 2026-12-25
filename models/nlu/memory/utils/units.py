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
    Consolidation units : the batch of turns a background writer consolidates at once — a closed
    segment (`segment_close`, or a `Segmenter` of the memory itself), split into balanced chunks
    when it is too long (in turns or in tokens). Pure code (no LLM, no clock : the time is the
    messages').

    - `Unit`    : a unit (its id, conversation, session and messages : user and assistant, copies
      excluded, in order), with its search queries (`queries`, one per message, and their embeddings
      `query_vectors`, computed once per unit) and its turns (`turns`, the `ExcerptTurn`s `T1…` of the
      excerpt)
    - `ExcerptTurn` : a turn of the excerpt (`T{index}`), the evidence a model cites and the
      reference of the relative dates (`dates.shift_days(T4, -7)`)
    - `render_excerpt`  : the excerpt given to the model, one line per message,
      `[T3] 2026-09-02 14:03 (mercredi) — Anna : …` (the day of the week grounds the relative
      days : « lundi », « hier »)
    - `unit_messages` / `split_unit` / `unit_id` : the messages of a unit, and the split of a long
      segment

    Unit id = segment id (`{conv}/{session}/{first user message}`, see `Segmenter`) : stable,
    derived from the log, it is the idempotence key of what the writer journals.
"""

from dataclasses import dataclass, field

from ... import dates
from .turns import DEFAULT_AGENT, exchange_key, group_turns, is_heard

# the longest query of a unit (characters) : a longer message is split by paragraphs
QUERY_CHARS = 1000

_USER   = {'fr' : 'Utilisateur', 'en' : 'User'}
# the mark of a heard message in the excerpt of a room (`render_excerpt`)
_HEARD  = {'fr' : 'écouté', 'en' : 'heard'}

# the kind of conversation of a room (`Conversation.kind`) : its excerpt marks the heard messages
GROUP   = 'group'

class CalendarField(str):
    """ A field of the date of a message (`T1.month` = `"2026-10"`) : its ISO form, which an integer format
        reads as the number of the field (`number`) — `f"{T1.year}-{T1.month:02d}"` = `"2026-10"`, what a model
        writing `datetime` code expects (the plain ISO string would fail on `:02d`) """
    def __new__(cls, iso, number):
        field = super().__new__(cls, iso)
        field.number = number
        return field

    def __format__(self, spec):
        if spec and spec[-1] in 'bcdoxXn': return format(self.number, spec)
        return super().__format__(spec)

@dataclass(frozen = True)
class ExcerptTurn:
    """
        A turn of the excerpt : `index` (1-based, `T{index}`), its message id, role, time and user
        name, and the time zone of the unit (`tz`, the calendar of `date` / `month` / `year` : what a
        model reaches for when it needs « the day of the message », e.g. `f"… en {T1.month}"`) ;
        `speaker` : the stable key of the author of a user message (`message_speaker` : its `user_id`, else its
        `user`)
    """
    index   : int
    message : str
    role    : str
    time    : float
    user    : str   = None
    tz      : object    = field(default = None, compare = False)
    speaker : str   = field(default = None, compare = False)

    @property
    def var(self):
        return 'T{}'.format(self.index)

    @property
    def date(self):
        """ The ISO day of the message (`"2026-10-02"`) """
        return dates.format_iso(self.time, 'day', tz = self.tz)

    @property
    def month(self):
        """ The ISO month of the message (`"2026-10"`, `10` under an integer format) """
        iso = dates.format_iso(self.time, 'month', tz = self.tz)
        return CalendarField(iso, int(iso[-2 :]))

    @property
    def year(self):
        """ The year of the message (`"2026"`, `2026` under an integer format) """
        iso = dates.format_iso(self.time, 'year', tz = self.tz)
        return CalendarField(iso, int(iso))

    def __repr__(self):
        return self.var

@dataclass
class Unit:
    """ A consolidation unit : `messages` are `Message` objects (user and assistant), in order ;
        `tz` : the time zone of the agent (the calendar of the dates, `None` = the machine's) ;
        `agent` : the name given to the agent in its turns (`None` : none) ; `kind` : the kind of its conversation
        (`GROUP` : a room, `None` : a DM) """
    id      : str
    conv    : str
    session : str
    messages    : list
    lang    : str   = None
    tz      : object    = None
    agent   : str   = None
    kind    : str   = None
    # `{id(embedder) : vectors}` : the embeddings of the queries (`query_vectors`)
    _vectors    : dict  = field(default_factory = dict, init = False, repr = False, compare = False)

    @property
    def t_start(self):
        return self.messages[0].time if self.messages else None

    @property
    def t_end(self):
        return self.messages[-1].time if self.messages else None

    @property
    def is_group(self):
        """ Whether the unit is a unit of a room """
        return self.kind == GROUP

    @property
    def text(self):
        return '\n'.join(msg.text for msg in self.messages if msg.text)

    def speakers(self):
        """ `[(key, name)]` : the authors of the user messages of the unit, in the order of their first message (`key` :
            `message_speaker`, `name` : their `user`, else the key) """
        found = {}
        for msg in self.messages:
            if msg.role != 'user': continue
            key = message_speaker(msg)
            if key is not None and key not in found: found[key] = getattr(msg, 'user', None) or key
        return list(found.items())

    def queries(self, max_chars = QUERY_CHARS):
        """ The queries of a search on the unit : one per message (the agent's included : they
            carry information too) — a single query of the whole unit dilutes its topics ; a
            message longer than `max_chars` is split into chunks of whole paragraphs """
        queries = []
        for msg in self.messages:
            text = (msg.text or '').strip()
            if not text: continue
            if not max_chars or len(text) <= max_chars:
                queries.append(text)
                continue

            chunk = ''
            for paragraph in (p.strip() for p in text.split('\n\n')):
                if not paragraph: continue
                if chunk and len(chunk) + len(paragraph) + 2 > max_chars:
                    queries.append(chunk)
                    chunk = ''
                chunk = paragraph if not chunk else chunk + '\n\n' + paragraph
            if chunk: queries.append(chunk)
        return queries

    def query_vectors(self, embedder):
        """ The `(n, dim)` embeddings of the `queries` by `embedder`, computed once per unit and embedder : the
            writing passes of a unit share them """
        key = id(embedder)
        if key not in self._vectors:
            from .embedding import embed_texts

            self._vectors[key] = embed_texts(embedder, self.queries())
        return self._vectors[key]

    def turns(self):
        """ The `ExcerptTurn`s of the excerpt, one per message (`T1…`), in the calendar of the unit """
        return [
            ExcerptTurn(
                index = i, message = str(msg.id), role = msg.role, time = msg.time, user = getattr(msg, 'user', None),
                tz = self.tz, speaker = message_speaker(msg) if msg.role == 'user' else None
            )
            for i, msg in enumerate(self.messages, start = 1)
        ]

def render_excerpt(unit, *, user_name = None, agent_name = None, max_turn_chars = None, only = None, lang = None):
    """
        The excerpt of `unit` : one line per message, `[T3] 2026-09-02 14:03 (mercredi) — Anna : …`,
        in the calendar of `unit.tz`.

        The speaker of a user message is its own `user` (multi-user conversations), else
        `user_name` ; the agent's is `agent_name`. In a room (`Unit.is_group`), a heard message is marked
        (`Nausicaä (écouté)`). `max_turn_chars` truncates a long message (marked `[…]`) ; `only` : the indices of the
        turns to render (e.g. the evidence of a fact)
    """
    lang  = lang or unit.lang or 'en'
    user_name   = user_name or _USER.get(lang, _USER['en'])
    agent_name  = agent_name or DEFAULT_AGENT

    lines = []
    for turn, message in zip(unit.turns(), unit.messages):
        if only is not None and turn.index not in only: continue
        speaker = agent_name if turn.role == 'assistant' else (turn.user or user_name)
        if unit.is_group and turn.role == 'user' and is_heard(message):
            speaker = '{} ({})'.format(speaker, _HEARD.get(lang, _HEARD['en']))
        text    = (message.text or '').strip()
        if max_turn_chars and len(text) > max_turn_chars:
            text = text[: max_turn_chars].rstrip() + ' […]'
        lines.append('[{}] {} ({}) — {} : {}'.format(
            turn.var, dates.format_iso(turn.time, 'minute', tz = unit.tz),
            dates.weekday(turn.time, lang, tz = unit.tz), speaker, text
        ))
    return '\n'.join(lines)

def message_speaker(message):
    """ The stable key of the author of a message : its `user_id` (the participant of the conversation), else its
        `user` (`None` : none) """
    key = getattr(message, 'user_id', None) or getattr(message, 'user', None)
    return str(key) if key is not None else None

def unit_messages(session, turns):
    """ The messages of a unit : the exchange of each key of `turns` (ids, see `exchange_key`) — the heard messages
        before its turn, its user message and the answers following it (copies excluded) """
    wanted   = {str(t) for t in turns}
    messages = []
    for exchange in group_turns(session.messages):
        key = exchange_key(exchange)
        if str(key.id) not in wanted or key.copied_from is not None: continue
        messages.extend(msg for msg in exchange if msg.role in ('user', 'assistant') and msg.text)
    return messages

def split_unit(segment, turns, max_turns = None, *, tokens = None, max_tokens = None):
    """
        `[(unit id, turns)]` : the segment `segment` (its user message ids `turns`) as is, or
        split into the fewest balanced chunks within the budgets :
            - `max_turns`   : at most `max_turns` turns per chunk, balanced by turns (15 -> 8 + 7) ;
            - `max_tokens`  : at most `max_tokens` tokens per chunk, `tokens` being the length of
              each turn (e.g. measured by a `TokenCounter`) : the chunks are then balanced by
              tokens (then by turns), and a turn longer than the budget forms a chunk of its own.
        The first chunk keeps the segment id, the next ones are named like a segment (`unit_id`)
    """
    if not turns: return []
    turns = list(turns)

    if max_tokens:
        if tokens is None or len(tokens) != len(turns):
            raise ValueError('`max_tokens` requires the length of each turn (`tokens`), got {} for {} turns'.format(
                None if tokens is None else len(tokens), len(turns)
            ))
        bounds = _token_bounds(list(tokens), max_turns, max_tokens)
    else:
        bounds = _turn_bounds(len(turns), max_turns)

    return [
        (segment if i == 0 else unit_id(segment, turns[start]), turns[start : stop])
        for i, (start, stop) in enumerate(bounds)
    ]

def _turn_bounds(n, max_turns):
    """ The `(start, stop)` bounds of the fewest chunks of at most `max_turns` turns, balanced (the
        first chunks are the larger ones : 15 -> 8 + 7, 7 -> 3 + 2 + 2) """
    if not max_turns or n <= max_turns: return [(0, n)]

    n_chunks = -(-n // max_turns)
    size, extra = divmod(n, n_chunks)

    bounds, start = [], 0
    for i in range(n_chunks):
        stop = start + size + (1 if i < extra else 0)
        bounds.append((start, stop))
        start = stop
    return bounds

def _token_bounds(tokens, max_turns, max_tokens):
    """ The `(start, stop)` bounds of the fewest chunks within both budgets, balanced by tokens """
    n = len(tokens)
    n_chunks = max(-(-n // max_turns) if max_turns else 1, -(-sum(tokens) // max_tokens), 1)
    for n_chunks in range(n_chunks, n):
        bounds = _balanced_bounds(tokens, n_chunks)
        if all(
            (not max_turns or stop - start <= max_turns)
            and (stop - start == 1 or sum(tokens[start : stop]) <= max_tokens)
            for start, stop in bounds
        ):
            return bounds
    # one turn per chunk : the budgets always hold (a long turn forms a chunk of its own)
    return [(i, i + 1) for i in range(n)]

def _balanced_bounds(sizes, n_chunks):
    """
        The `(start, stop)` bounds of `n_chunks` non-empty contiguous chunks of `sizes`, each cut
        at the boundary closest to its share of the total (ties : closest to its share of the
        items, then the later one)
    """
    n, total = len(sizes), sum(sizes)
    cumul = [0]
    for size in sizes: cumul.append(cumul[-1] + size)

    cuts = [0]
    for k in range(1, n_chunks):
        target, share = total * k / n_chunks, n * k / n_chunks
        cuts.append(min(
            range(cuts[-1] + 1, n - (n_chunks - k) + 1),
            key = lambda i: (abs(cumul[i] - target), abs(i - share), -i)
        ))
    cuts.append(n)
    return list(zip(cuts[:-1], cuts[1:]))

def unit_id(segment, first):
    """ The id of a unit of `segment` starting at the user message `first` : named like a segment
        (`{conv}/{session}/{first message}`, the prefix of `segment`) """
    prefix = str(segment).rsplit('/', 1)[0] if str(segment).count('/') >= 2 else str(segment)
    return '{}/{}'.format(prefix, first)
