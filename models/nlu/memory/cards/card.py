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
    The data model of the memory cards :
        - `Card`        : an entity or a topic, in short markdown — the unit of reading and writing
        - `AgendaEntry` : an entry of the `agenda` special card (a dated event to come)
        - `CardState`   : the cards and the agenda at a given time — the current state of the store,
                          a snapshot given to the writer, or its working copy
        - `Operation`   : an operation proposed by the writer (`write`, `edit`, `plan`, ...), its
                          outcome (accepted / rejected with an error code) and its identity
        - `CardError`   : the rejection of an operation (`code` + an actionable message, shown to
                          the model : the messages are an interface)

    A card and an entry are `Versioned` : the store derives their `version`, `created` / `updated`
    (times of the units, never the clock) and `sources` (`[{unit, messages}]`, the provenance of each
    version) from its journal.

    The objects of a state are **never mutated** once in a state shared with another thread (the
    store replaces its state as a whole at a commit) : an operation builds new objects (`next`).
"""

import json

from dataclasses import dataclass, field, fields, asdict, replace

from ...tools import ToolError

# `AgendaEntry.status`
PLANNED     = 'planned'
CANCELLED   = 'cancelled'

# `Operation.status`
OK          = 'ok'
REJECTED    = 'rejected'

# the reserved names of the special cards (see `special/`) : the identity of the agent (shown under
# the slug of its name, see `special.agent_card_name`), the profile of the user, the agenda, the documents
AGENT       = 'agent'
USER        = 'user'
AGENDA      = 'agenda'
DOCUMENTS   = 'documents'

@dataclass(kw_only = True)
class Versioned:
    """ What the store derives from its journal : `version` (0 = never committed, e.g. a default
        special card), `created` / `updated` and `sources` """
    version : int   = 0
    created : float = None
    updated : float = None
    sources : list  = field(default_factory = list)

    def copy(self, ** kwargs):
        """ A copy (its list and dict fields copied) with `kwargs` changed """
        copies = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, (list, dict)): copies[f.name] = type(value)(value)
        return replace(self, ** {** copies, ** kwargs})

    def next(self, *, t, source, ** changes):
        """ The next version, made at the time `t` by `source` (`{unit, messages}`) """
        return self.copy(
            ** changes, version = self.version + 1, created = self.created if self.created is not None else t,
            updated = t, sources = self.sources + [source]
        )

    @classmethod
    def new(cls, *, t, source, ** fields):
        """ The first version, made at the time `t` by `source` """
        return cls(** fields, version = 1, created = t, updated = t, sources = [source])

    @classmethod
    def from_journal(cls, previous, record, ** key):
        """ The version written by the journal `record` (`previous` : the version before it, `None` for
            the first one) ; `key` : its identity (`name` / `id`). The keys of `record['state']` that are
            not fields are ignored (a record written by an older store) """
        state  = {k : v for k, v in record['state'].items() if k in cls.__dataclass_fields__}
        source = {'unit' : record.get('unit', None), 'messages' : list(record.get('messages', None) or [])}
        return cls(
            ** key, ** state, version = record['version'],
            created = previous.created if previous is not None and previous.created is not None else record['t'],
            updated = record['t'], sources = (previous.sources if previous is not None else []) + [source]
        )


@dataclass
class Card(Versioned):
    """
        A card : `name` (stable slug, the key of `edit` and of the index), `kind` (free label),
        `description` (its index entry), `aliases` (surface forms), `content` (markdown, one piece of
        information per line, ended by its theme : see `themes.py`), `parent` (its **direct** parent in
        the tree of cards — a sub-card made of the lines of a theme of its parent, see `store/grouping.py`, or a
        card written in the namespace of an existing one ; `None` : a root ; the root of a card is
        `CardState.root_of`), `themes` (`{theme : description}` : the descriptions of the themes waiting
        in the card for a card of their own, see `grouping.group`).
        The **layers** of a composite store (`space/`) : `ids` (`{line : [id, version]}`, the identity of the lines
        of a card of a shared layer, assigned by its store) and `overrides` (`{'{layer}:{id}' : [mode, version]}`,
        the marks of a card of a conversation on shared lines : `hide` / `show`, and the version it saw).
        `person` : the stable key of the member of a room the card describes (its `user_id`, else its name), bound by
        the commit, never by a writer (see `people.py`)
    """
    name    : str
    kind    : str   = 'topic'
    description : str   = ''
    content : str   = ''
    aliases : list  = field(default_factory = list)
    parent  : str   = None
    themes  : dict  = field(default_factory = dict)
    ids     : dict  = field(default_factory = dict)
    overrides   : dict  = field(default_factory = dict)
    person  : str   = None

    @property
    def lines(self):
        """ The non-blank lines of the content """
        return [line for line in self.content.split('\n') if line.strip()]

    def state(self):
        """ What an operation changes (journaled as is) : `kind`, `description`, `aliases`, `content`,
            the `parent` of a sub-card, the `themes` waiting in it, its `ids` and `overrides`, the `person` it is bound
            to (when there are some) """
        return {
            'kind' : self.kind, 'description' : self.description, 'aliases' : list(self.aliases),
            'content' : self.content, ** ({'parent' : self.parent} if self.parent else {}),
            ** ({'themes' : dict(self.themes)} if self.themes else {}),
            ** ({'ids' : {line : list(value) for line, value in self.ids.items()}} if self.ids else {}),
            ** ({'overrides' : {key : list(value) for key, value in self.overrides.items()}} if self.overrides else {}),
            ** ({'person' : self.person} if self.person else {})
        }


@dataclass
class AgendaEntry(Versioned):
    """ An entry of the agenda : `id` (`A{n}`, stable), `when` / `until` (ISO dates at their precision,
        `until` exclusive, see `models.nlu.dates`), `text` and `status` (`planned` / `cancelled`) """
    id      : str
    when    : str
    text    : str
    until   : str   = None
    status  : str   = PLANNED

    @property
    def is_planned(self):
        return self.status == PLANNED

    def state(self):
        return {'when' : self.when, 'until' : self.until, 'text' : self.text, 'status' : self.status}


@dataclass
class CardState:
    """ The cards (`{name : Card}`, in insertion order) and the agenda (`{id : AgendaEntry}`, cancelled
        ones included : the ids are numbered on all of them) """
    cards   : dict  = field(default_factory = dict)
    agenda  : dict  = field(default_factory = dict)

    def copy(self):
        """ A copy whose dicts can be modified (the objects are shared : never mutate them) """
        return CardState(cards = dict(self.cards), agenda = dict(self.agenda))

    def children(self, name):
        """ The direct children of the card `name`, in insertion order """
        return [card for card in self.cards.values() if card.parent == name]

    def family(self, name):
        """ The descendants of the card `name` (its children, then theirs : depth first), in insertion order """
        result, seen = [], {name}
        def walk(parent):
            for child in self.children(parent):
                if child.name in seen: continue
                seen.add(child.name)
                result.append(child)
                walk(child.name)
        walk(name)
        return result

    def root_of(self, name):
        """ The name of the root of the card `name` : its farthest ancestor (its own name for a root or an unknown
            card) """
        seen = {name}
        card = self.cards.get(name, None)
        while card is not None and card.parent is not None and card.parent not in seen:
            name = card.parent
            seen.add(name)
            card = self.cards.get(name, None)
        return name

    def depth(self, name):
        """ The depth of the card `name` in its tree (0 : a root) """
        depth, seen = 0, {name}
        card = self.cards.get(name, None)
        while card is not None and card.parent is not None and card.parent not in seen:
            depth += 1
            seen.add(card.parent)
            card = self.cards.get(card.parent, None)
        return depth

    def planned(self):
        """ The planned agenda entries, in id order """
        return [entry for entry in self.agenda.values() if entry.is_planned]

    def next_entry_id(self):
        """ `A{n}` after every existing id (a seeded agenda may have explicit, non contiguous ids) """
        numbers = [int(entry_id[1:]) for entry_id in self.agenda if entry_id[:1] == 'A' and entry_id[1:].isdigit()]
        return 'A{}'.format(max(numbers + [len(self.agenda)]) + 1)

    def versions(self):
        """ `{name : version}` of the cards (what the writer was shown, see the commit) """
        return {name : card.version for name, card in self.cards.items()}


class CardError(ToolError):
    """ The rejection of an operation : `code` (`no_match`, `unseen_write`, `protected`...) and an
        actionable message (a `str` or a `Translation`) — `'{code} : {message}'`, what the model reads.
        `details` : recorded with the rejected operation (e.g. the best candidate of a `no_match`) """


@dataclass
class Operation:
    """
        An operation of the writer :
            - op / target   : the operation (`write`, `edit`, `plan`, `reschedule`, `cancel`) and its
              target (a card name, an agenda entry id)
            - args      : its arguments, as written (json-able : a turn is its name `'T3'`) — its
              identity, see `key` ; `data` : the normalized values applied (an ISO date for a turn,
              the resolved entry id, ...), what the commit replays
            - evidence / messages   : its turns (`['T1', 'T3']`) and their message ids (the
              provenance) ; `reason` : its justification
            - status / error / message  : `ok`, or `rejected` with the `CardError` code and message
            - warnings  : observations of the analysis, never shown to the model (`fuzzy_match`,
              `dropped_line`, `unseen_card`, `no_user_turn`, ...)
            - summary   : the summary the tool logged (`"marc : fiche créée"`)
            - round     : the block of the review loop that made it (0 = the program)
            - rank      : the rank of the accepted operation in the unit (its journal id is
              `{unit}#{rank}`), `None` for a rejected one
            - key       : the identity of the call (`call_key`), fixed when it is made (a `plan` gets
              its target once accepted)
    """
    op      : str
    target  : str
    args    : dict  = field(default_factory = dict)
    data    : dict  = field(default_factory = dict)
    evidence    : list  = field(default_factory = list)
    messages    : list  = field(default_factory = list)
    reason  : str   = None
    status  : str   = OK
    error   : str   = None
    message : str   = None
    warnings    : list  = field(default_factory = list)
    summary : str   = None
    round   : int   = 0
    rank    : int   = None
    key     : str   = field(default = None, repr = False)

    def __post_init__(self):
        if self.key is None: self.key = call_key(self.op, self.target, self.args)

    @property
    def accepted(self):
        return self.status == OK

    def reject(self, error, lang = 'en'):
        """ Marks the operation as rejected by the `CardError` `error` (its message in `lang`, its
            details joining `args`) """
        self.status, self.error, self.message = REJECTED, error.code, error.get_message(lang)
        self.rank = None
        if error.details: self.args.update(error.details)

    def to_record(self):
        return asdict(self)

    @classmethod
    def from_record(cls, record):
        return cls(** {k : v for k, v in record.items() if k in cls.__dataclass_fields__})

def call_key(op, target, args):
    """ The identity of a call (operation, target, arguments — the evidence excluded) : a call
        identical to an accepted one of the same unit is a `duplicate` (a block replayed by a review) """
    return json.dumps([op, target, args], ensure_ascii = False, sort_keys = True)
