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
    `CardMemoryElsewhere` : the **elsewhere face** of the `cards` memory — the cards a conversation borrows, read only,
    from the other conversations it may read (the rule of `conversations.audience` : every person of its audience may
    read them). Inert without `elsewhere` (everything is then byte-identical to a memory without it).

    `elsewhere = {families, max_conversations, max_names}` : the roots of the `families` (e.g. `nous`, the relation of
    the agent with a room) in the store of each readable conversation — the `max_conversations` most recently active —
    are listed in the index of the memory, in a group of their own (`index_extras`), each under a **prefix** of its
    conversation (`revisions:nous` : its `handle`, else the slug of its description, else the first speaker of its last
    session out of the audience of this conversation ; a prefix taken twice numbered in the order of the ids of the
    conversations), with where it comes from (its kind, its handle, its speakers — at most `max_names` —, its
    description). The agent reads them by `read('revisions:nous')` (`read_special`) : a card of the family of a borrowed
    root only, its pointers to its children prefixed too (a `read` of a child never reaches a card of this
    conversation). Never in the prefetch, the writing passes nor the gate : nothing is written from them.

    The sources are found at the first rendering of a session (the frozen sections, `index_extras`), read from the disk
    (`CardStore.read` : the open store of a live conversation as it is, else a private copy of its journal).

    Observability (`surface`) : `cards_elsewhere` (the sources of the session, the reads of the turn) ; the lines read
    join the provenance of the turn (`cards_rendered`, `['@{conv}', key]`, see `provenance_tracked`).
"""

import os

from ...utils import CONVERSATION_SCOPE, get_memory_dir
from ....conversations.audience import audience_of, readable_sources, speaker_names
from ..base import CardMemoryBase
from ..options import resolve_options
from ..store.index import line_key
from ..store.store import CardStore
from ..reader import render as reader_render
from ..themes import slugify
from . import render
from .render import SEPARATOR

# the defaults of `elsewhere` (`families` : required)
ELSEWHERE   = {'families' : None, 'max_conversations' : 3, 'max_names' : 5}

# the folder of the store of a conversation, in its memory folder
_STORE_DIR  = 'cards'
# the longest prefix of a conversation named by its description
_PREFIX_LENGTH  = 24
# the provenance of a line of another conversation : `@{conv}`
_ORIGIN     = '@{}'

class CardMemoryElsewhere(CardMemoryBase):
    """
        Arguments :
            - elsewhere : the cards borrowed from the other conversations (see the module docstring) : a `dict` overriding
              `ELSEWHERE` (`families` required), `None` / `False` : none
            - kwargs    : see `CardMemoryBase`
    """
    def __init__(self, conv, session, *, elsewhere = None, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.elsewhere  = elsewhere_options(elsewhere)
        if self.elsewhere is not None and self.placement.is_agent_store:
            raise ValueError('`elsewhere` reads the cards of the other conversations : it needs `store : conversation`')

        self._sources   = None          # `[(source, store)]` of the session (`None` : not found yet)
        self._elsewhere_reads   = []    # the reads of the turn

    ##############################
    #           Events           #
    ##############################

    def on_session_open(self, session):
        super().on_session_open(session)
        self._sources = None

    def on_turn_begin(self, turn):
        super().on_turn_begin(turn)
        self._elsewhere_reads = []

    ##############################
    #      Extension points      #
    ##############################

    def provenance_tracked(self):
        return super().provenance_tracked() or self.elsewhere is not None

    def index_extras(self, turn):
        extras = super().index_extras(turn)
        if self.elsewhere is None: return extras
        texts = render.get_texts(self.text_lang)
        entry = render.index_entry([(source, store.state) for source, store in self.sources()], texts)
        return extras + ([(texts['group'], entry)] if entry else [])

    def read_special(self, turn, name):
        """ `read('{prefix}:{name}')` : a card borrowed from another conversation (`UNKNOWN` : none of its borrowed
            cards, the text naming them) """
        special = super().read_special(turn, name)
        if special is not None or self.elsewhere is None: return special
        prefix, separator, card_name = str(name).strip().partition(SEPARATOR)
        if not separator or not card_name.strip(): return None
        found = next((item for item in self.sources() if item[0]['prefix'] == prefix.strip().lower()), None)
        if found is None: return None

        source, store = found
        state   = store.state
        counter = self.token_counter().count_text
        card, text = render.read_source(
            state, source, card_name.strip(), render.get_texts(self.text_lang), reader_render.get_texts(self.text_lang),
            budget = self.views['read_tokens'], count = counter, recent = self.views['recent'], lang = self.text_lang,
            tz = self.tz, compact = self.compact['pointers']
        )
        self._elsewhere_reads.append({
            'name' : str(name).strip(), 'conv' : source['conv'], 'card' : card.name if card is not None else None
        })
        if card is None: return reader_render.UNKNOWN, text
        self.record_rendered('read', [[_ORIGIN.format(source['conv']), line_key(card.name, line)] for line in card.lines])
        return reader_render.FOUND, text

    ##############################
    #          Sources           #
    ##############################

    def sources(self):
        """ `[(source, store)]` : the conversations whose cards are borrowed in this session (found once per session) """
        if self.elsewhere is None: return []
        if self._sources is None: self._sources = self._find_sources()
        return self._sources

    def _find_sources(self):
        """ The readable conversations with a root of `families` holding lines, the most recently active first, their
            prefix given (unique) """
        readers, found = audience_of(self.conv) or (), []
        for source in readable_sources(self.conv):
            directory = get_memory_dir(source, scope = CONVERSATION_SCOPE)
            path      = os.path.join(directory, _STORE_DIR) if directory else None
            live      = CardStore.opened(source.conv_dir)
            if live is None and (path is None or not os.path.isdir(path)): continue

            store = live if live is not None else CardStore.read(path)
            state = store.state
            roots = [
                name for name in self.elsewhere['families']
                if name in state.cards and state.cards[name].parent is None
                and any(state.cards[card].lines for card in render.readable_names(state, [name]))
            ]
            if not roots: continue
            names, more = speaker_names(source, source.session_ids[-1 :], exclude = readers, max_names = self.elsewhere['max_names'])
            found.append((source.last_time or 0., {
                'conv' : str(source.id), 'kind' : source.kind, 'handle' : source.handle, 'description' : source.description,
                'names' : names, 'more' : more, 'roots' : roots
            }, store))

        found = sorted(found, key = lambda item: -item[0])[: self.elsewhere['max_conversations']]
        used  = set()
        # a prefix taken twice : numbered in the order of the ids (the same in every session)
        for _, source, _ in sorted(found, key = lambda item: item[1]['conv']):
            source['prefix'] = _unique(_prefix(source), used)
        return [(source, store) for _, source, store in found]

    ##############################
    #    State / storage / misc  #
    ##############################

    def surface(self):
        surface = super().surface()
        if self.elsewhere is None: return surface
        return {** surface, 'cards_elsewhere' : {
            'sources'   : [
                {'prefix' : source['prefix'], 'conv' : source['conv'], 'roots' : list(source['roots'])}
                for source, _ in (self._sources or [])
            ],
            'reads'     : [dict(read) for read in self._elsewhere_reads]
        }}

    def get_config(self):
        config = super().get_config()
        if self.elsewhere is None: return config
        return {** config, 'elsewhere' : {** self.elsewhere, 'families' : list(self.elsewhere['families'])}}

def elsewhere_options(elsewhere):
    """ The options of `elsewhere` (see `CardMemoryElsewhere`) : `None` for none """
    if elsewhere is None or elsewhere is False: return None
    options  = resolve_options('elsewhere', elsewhere, ELSEWHERE)
    families = options['families']
    if isinstance(families, str): families = [families]
    if not families or not all(isinstance(name, str) and name for name in families):
        raise ValueError('`elsewhere.families` lists the names of the roots borrowed, got {!r}'.format(options['families']))
    for key in ('max_conversations', 'max_names'):
        if not isinstance(options[key], int) or options[key] < 1:
            raise ValueError('`elsewhere.{}` must be an integer >= 1, got {!r}'.format(key, options[key]))
    return {** options, 'families' : list(dict.fromkeys(families))}

def _prefix(source):
    """ The prefix of a conversation : its handle, else the slug of its description, else of its first speaker, else
        `conv` """
    for prefix in (
        source.get('handle', None),
        slugify(source['description'])[: _PREFIX_LENGTH].strip('-') if source['description'] else None,
        slugify(source['names'][0]) if source['names'] else None
    ):
        if prefix: return prefix
    return 'conv'

def _unique(prefix, used):
    """ `prefix`, else `{prefix}2`, `{prefix}3`, … : never one of `used` (added to it) """
    candidate, n = prefix, 1
    while candidate in used:
        n += 1
        candidate = '{}{}'.format(prefix, n)
    used.add(candidate)
    return candidate
