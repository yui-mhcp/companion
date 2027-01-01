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
    `CardMemoryBase` : the common base of the faces of the `cards` memory (see `card_memory.py`). It owns :
        - the **store** of the cards, placed by `placement` (`placement.py`) : the conversation's or the agent's
          `CardStore`, or a `CardSpace` (`space/`) merging the store of the conversation with the shared layers of the
          agent. The faces write `store.own` only ;
        - the **index** of the lines : embedded by background jobs after each commit (`embed_missing`), saved at the
          end of a session close ;
        - the **admission** of a turn on a store of the agent (`admit`) ;
        - the **caps** of the cards (`card_cap`, measured by `card_tokens`) and the grouping of their themes at a commit
          (`grouping`), the **views** of the long cards (`views`) ;
        - the embedder, and the speakers of the last turn (`lang`, `tz`, `agent`), restored by `load` so that a session
          closed after a restart keeps them ;
        - the **families** of the writing passes (`families`, set by the writer face) ;
        - the **scheduler** of the background jobs (`scheduler.py`) and the extension points of the faces.

    The faces are cooperative mixins (see `base_memory.py`) : each one initializes and writes its own attributes, and
    its hooks call `super()`. An emitted event is handled by a single face (`summary` : the reader, `segment_close` : the
    writer), and the memory works without the memories that emit them.
"""

import os
import logging

from functools import partial

from ...conversations.storage import conversation_dir, conversations_dir
from ..admission import MemoryAdmissionError
from ..base_memory import Memory
from ..utils import TokenCounter, dates, embed_texts, embedder_key, last_user_metadata, resolve_embedder, turn_agent
from .card import AGENT, USER
from .compact import NONE, compact_lines, resolve_compact
from .family import family_of
from .options import resolve_options
from .store.grouping import GROUP_RATIO, MIN_LINES, Grouping, measured
from .scopes import layer_scope, own_scope
from .special import get_special, pinned_names
from .space import CardSpace, LayerSet
from .placement import DEFAULT_STORE, CardPlacement
from .store.store import CardStore
from .store.views import RECENT, VIEW_TOKENS
from .scheduler import UnitScheduler

logger = logging.getLogger(__name__)

# the default cap of each pinned card, in tokens : beyond, the reader shows its first and last lines, and the commit
# groups its themes
PINNED_MAX_TOKENS   = {AGENT : 800, USER : 600}

# the default cap of every other card (neither pinned nor the root of a family with its own cap), in tokens
CARD_MAX_TOKENS     = 1200

# the defaults of the `grouping` option : the lines from which a theme may become a card, the target of a card over
# its cap (a ratio of its cap), the longest slug of a child (its name without the name of its parent)
GROUPING    = {'min_lines' : MIN_LINES, 'group_ratio' : GROUP_RATIO, 'slug_length' : 24}

# the defaults of the `views` option : the budget of a card shown to a writing pass (`view_tokens`) and read by the
# agent (`read_tokens`), the quota of the most recent lines of a view (`recent`)
VIEWS       = {'view_tokens' : VIEW_TOKENS, 'read_tokens' : CARD_MAX_TOKENS, 'recent' : RECENT}

# the number of lines per embedding job
EMBED_BATCH = 128

class MigrationNeeded(RuntimeError):
    """ The decisions of a conversation are not in its store, which is empty : the store was moved (a change of
        `store`) without its data """

class CardMemoryBase(Memory):
    """
        Arguments :
            - embedder  : the text encoder of the index (a model name resolved at first use, or an object with an
              `embed` method), `None` : no index (the cards are linked by their names only)
            - seed  : the initial state, `{'cards' : [...], 'agenda' : [...], 'shared' : {layer : [...]}}` (see
              `CardStore.seed`, an ISO `updated` read in the time zone of the conversation)
            - pinned_max_tokens : the cap of the pinned cards (an `int`, or `{name : int}`), `None` : no cap
            - card_max_tokens   : the cap of the other cards, `None` : no cap
            - grouping  : the grouping of the themes (`dict` overriding `GROUPING`)
            - views     : the views of the long cards (`dict` overriding `VIEWS`, a `None` budget : the whole card)
            - compact   : the sub-cards named together on a single line, `{index, pointers}` : a mode for the index and one for
              the pointers of a card, among `none`, `plain` (those whose description only repeats their name) and `all`
              (`compact.py`), or one mode for both. The caps are measured so, the writing passes read every line
            - store / owner / groups / layers / publish : the placement (see `placement.py`)
            - kwargs    : see `Memory`
    """
    # the options of the agent : a level of the configuration (a kind of conversation, a conversation) never changes them
    agent_options   = (
        'store', 'owner', 'layers', 'publish.publishers', 'publish.concurrency', 'publish.gate.caps', 'publish.gate.names'
    )

    def __init__(self, conv, session, *, embedder = None, seed = None, pinned_max_tokens = PINNED_MAX_TOKENS,
                 card_max_tokens = CARD_MAX_TOKENS, grouping = None, views = None, compact = None,
                 store = DEFAULT_STORE, owner = None, groups = False, layers = None, publish = None, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.writer     = None                  # the `CardWriter` of the writer face (`None` : nothing is written)
        self.writer_kwargs  = None              # its kwargs, the defaults of the other background tasks
        self.families   = {}                    # `{pass : CardFamily}` (set by the writer face)
        self.scheduler  = UnitScheduler(
            submit = self.submit, sources = self.unit_sources, idle = self.idle, enabled = lambda: self.writer is not None,
            failed = self.job_failed
        )
        self.placement  = CardPlacement.of(
            {'store' : store, 'owner' : owner, 'groups' : groups, 'layers' : layers, 'publish' : publish}
        )
        self.layers     = list(self.placement.layers)
        self._embedder  = embedder
        self.embedding_model    = embedder_key(embedder)
        self.seed       = seed
        self._layer_set = None
        # a contradiction of the policy of the agent is a `ValueError` here (`PolicyMismatch`) : the turn is refused
        # before, by `admit`
        if self.layers: self.layer_set.declare(self.layers, publish = self.placement.publish)
        self.store      = self.open_store()
        self.pinned_max_tokens  = dict(pinned_max_tokens) if isinstance(pinned_max_tokens, dict) else pinned_max_tokens
        self.card_max_tokens    = card_max_tokens
        self.grouping_options   = resolve_options('grouping', grouping, GROUPING)
        self.views      = resolve_options('views', views, VIEWS)
        self.compact    = resolve_compact(compact)

        # the speakers of the last turn
        self.lang       = None
        self.tz         = conv.timezone
        self.agent      = None

        self._counter   = None
        self._sizes     = {}                    # `{key : tokens}` (`card_tokens`)
        self._save_index    = False             # the index is saved at the end of a session close

        if seed: self._seed(seed)

    @property
    def store_dir(self):
        """ The directory owning the store and the documents : the agent's, or the conversation's — the parent's for a
            inner conversation (its cards live with its parent's, see `inner/face.py`) — `None` : in memory """
        if self.placement.is_agent_store: return self.conv.directory
        parent = getattr(self.conv, 'parent', None)
        if getattr(self.conv, 'is_inner', False) and parent is not None:
            return conversation_dir(self.conv.directory, parent) if self.conv.directory else None
        return self.conv.conv_dir

    @property
    def layer_set(self):
        """ The `LayerSet` of the agent (`None` : no layer) """
        if not self.layers: return None
        if self._layer_set is None: self._layer_set = LayerSet.open(self.conv.directory)
        return self._layer_set

    @property
    def is_group(self):
        """ Whether the conversation is a room (its declared `kind`, never the participants of a session) """
        return bool(getattr(self.conv, 'is_group', False))

    @property
    def writes_layers(self):
        """ Whether the conversation may write the shared layers : it publishes into them (its gate neither switched off
            nor in a dry run) and, under `exclusive`, it holds the agent """
        publish = self.placement.publish
        if not self.layers or publish is None or publish['gate'] is False or not self.placement.is_publisher(self.conv): return False
        if (publish['gate'] or {}).get('dry_run', False): return False
        return not self.placement.is_exclusive(self.conv) or self.layer_set.occupant == str(self.conv.id)

    @property
    def handing_over(self):
        """ Whether the agent is being handed over to another conversation (nothing long may start) """
        return False

    @property
    def writes_session(self):
        """ Whether the turns of the conversation are written (a room : with `groups` only) """
        return self.placement.groups or not self.is_group

    @property
    def embedder(self):
        """ The embedder (resolved on first use : never call it in a job) """
        self._embedder = resolve_embedder(self._embedder)
        return self._embedder

    @property
    def text_lang(self):
        """ The language of the texts the agent reads (the language of the last turn, else English) """
        return self.lang or 'en'

    ##############################
    #           Events           #
    ##############################

    def on_event(self, name, data = None):
        """ Any event first resumes the work left by `load` (see `resume`) """
        if self.scheduler.due:
            self.scheduler.due = False
            self.resume()
        super().on_event(name, data)

    def on_turn_begin(self, turn):
        super().on_turn_begin(turn)
        self.lang   = turn.kwargs.get('lang', None) or getattr(self.model, 'lang', None)
        self.agent  = turn_agent(turn)
        if getattr(turn, 'tz', None) is not None: self.tz = turn.tz

    def on_session_close(self, session):
        super().on_session_close(session)
        self._save_index = True

    ##############################
    #       Caps and grouping    #
    ##############################

    def open_store(self):
        """ The store of the cards : a `CardSpace` with layers """
        own = CardStore.open(self.store_dir)
        if not self.layers: return own
        return CardSpace(own, self.layer_set.stores(self.layers))

    def token_counter(self):
        """ The `TokenCounter` of the model's tokenizer (created on first use) """
        if self._counter is None: self._counter = TokenCounter(getattr(self.model, 'tokenizer', None))
        return self._counter

    def family_of(self, name):
        """ The `CardFamily` of a writing pass the card `name` belongs to (`None` : none) """
        return family_of(name, self.families.values()) if self.families else None

    def card_cap(self, card):
        """ The cap of `card` in tokens (`None` : none) : the `cap` of the root of a family, else `card_cap` """
        family = self.family_of(card.name) if card.parent is None else None
        if family is not None and family.is_root(card):
            return family.cap if family.cap is not None else self.card_max_tokens
        return card_cap(card, pinned_max_tokens = self.pinned_max_tokens, card_max_tokens = self.card_max_tokens)

    def rendered_lines(self, card, state):
        """ The lines of `card` of `state` as the agent reads them : its pointers compacted (`compact`) """
        return compact_lines(card, state, self.text_lang, mode = self.compact['pointers'])

    def card_tokens(self, card, state):
        """ The tokens of the lines of `card` of `state` its cap is measured on, as they are rendered (`grouping.measured`,
            cached per version and rendering) """
        lines = measured(card, state, self.rendered_lines)
        text  = '\n'.join(lines)
        key   = (card.name, card.version, len(card.content), len(lines), len(text))
        if key not in self._sizes:
            if len(self._sizes) > 4096: self._sizes.clear()
            self._sizes[key] = self.token_counter().count_text(text)
        return self._sizes[key]

    def over_cap(self, state = None):
        """ `{name : tokens}` : the cards of `state` (default : the view of the conversation, its lines and those of the
            layers) over their cap, in state order — the pinned cards too, never the other special ones """
        state  = state if state is not None else self.store.state
        result = {}
        for card in state.cards.values():
            if not card.lines or (get_special(card.name) is not None and card.name not in pinned_names()): continue
            cap = self.card_cap(card)
            if cap is None: continue
            tokens = self.card_tokens(card, state)
            if tokens > cap: result[card.name] = tokens
        return result

    def grouping(self, user_name = None, owner = None):
        """ The `Grouping` of a commit (see `Grouping` for `user_name` / `owner`) """
        options = self.grouping_options
        return Grouping(
            count = self.token_counter().count_text, cap = self.card_cap, user_name = user_name,
            min_lines = options['min_lines'], group_ratio = options['group_ratio'], owner = owner,
            compact = self.rendered_lines
        )

    def write_scopes(self):
        """ The `WriteScope`s of a reorganization of the cards, in order : the layers the conversation may write
            (`writes_layers`), then its own lines (see `scopes.py`) """
        scopes = [
            layer_scope(self.store, layer, store, over = self.over_cap, size = self.card_tokens, grouping = self.grouping)
            for layer, store in self.store.layers
        ] if self.writes_layers else []
        return scopes + [own_scope(self.store, over = self.over_cap, grouping = self.grouping)]

    ##############################
    #           Index            #
    ##############################

    def embed_missing(self):
        """ Submits the embedding of the lines without a vector, `EMBED_BATCH` lines per job (claimed in the store : a
            line is embedded by one job, whatever the conversation) """
        if self._embedder is None: return
        while True:
            lines = self.store.claim_missing(self.embedding_model, limit = EMBED_BATCH)
            if not lines: return
            self.submit(partial(embed_texts, self.embedder, [text for _, _, text in lines]), partial(self._add_vectors, lines))

    def _add_vectors(self, lines, vectors):
        if vectors is None:
            logger.warning('[cards] {} line(s) not indexed : retried later'.format(len(lines)))
            self.store.release_pending(lines)
            return
        self.store.add_vectors(lines, vectors, self.embedding_model)

    ##############################
    #     Extension points       #
    ##############################

    def pass_families(self):
        """ `{pass : CardFamily}` : the families owned by the writing passes of a face (besides the lenses) — a family
            whose key names no pass is owned by none of them (hidden from every pass) """
        return {}

    def main_pass(self):
        """ The kwargs of the main writing pass a face sets (e.g. its family, its texts), `None` : no main pass """
        return {}

    def unit_sources(self):
        """ `[(priority, source)]` : the sources of the background jobs (see `scheduler.py`) """
        return []

    def resume(self):
        """ The work left by `load`, resumed at the first event : the jobs of the sources, the lines to embed """
        self.scheduler.pump()
        self.embed_missing()

    def idle(self):
        """ Called when no source has a job left """

    def job_failed(self, key):
        """ The job `key` failed (see `scheduler.py`) : never submitted again before the next `load` """

    def readable_state(self, state):
        """ `state` as the agent may read it (`read`, the prefetch) : every card by default """
        return state

    def index_state(self, state):
        """ `state` as the index of the memory lists it : the readable cards by default """
        return self.readable_state(state)

    def index_extras(self, turn):
        """ `[(group, line)]` : the entries of the index rendered by a face """
        return []

    def read_special(self, turn, name):
        """ `(outcome, text)` : the result of `read(name)` for a name a face renders itself (`outcome` : a code of
            `reader.render`, e.g. `FOUND`, `UNKNOWN`) — `None` : a card """
        return None

    def open_kinds(self):
        """ The kinds of things the faces of the configuration open with `open` (e.g. `documents`, `skills`) : the
            texts of the tool depend on them, never on what there is to open now """
        return ()

    def opens(self, turn):
        """ Whether a face has something to open now : the `open` tool is offered """
        return False

    def open_special(self, turn, name):
        """ The result (a text) of `open(name)` for a name a face opens itself — `None` : not its own (the next face is
            asked) """
        return None

    def extra_line_scores(self, vector, cards):
        """ `{card name : [(line index, line, score)]}` : the scores for the query `vector` of the lines of `cards` a
            face scores itself (the lines it adds to the readable cards, never embedded in the store) """
        return {}

    def prefetch_eligible(self, name, card):
        """ The indices of the lines of the readable card `name` the prefetch may show (e.g. a face showing only the
            lines it adds) — `None` : every line """
        return None

    def extract_titles(self):
        """ `{card name : title}` : the name an extract of the prefetch shows for a card of a face (e.g. a skill under the
            name of its tool) — the extract keeps the name of the card as its key """
        return {}

    def extract_card(self, name, card):
        """ The card an extract of the prefetch renders for the readable card `name` (e.g. the lines of a face alone,
            without the marker of the lines not shown) — its line indices those of `card` """
        return card

    def finish_extracts(self, items):
        """ The items of the `cards` block (the extracts, `{title, text, …}`), completed by the faces (e.g. a note once
            per block) """
        return items

    def provenance_tracked(self):
        """ Whether the provenance of the lines rendered is journaled (`cards_rendered`) : with shared layers """
        return bool(self.layers)

    def record_rendered(self, block, items):
        """ Adds `items` (`[[origin, key]]`) to the provenance of the turn in `block`, rendered by a face itself (a
            no-op without provenance) """

    def prefetch_quota(self, name):
        """ `(group, max_lines)` : the quota of the lines of the card `name` in the prefetch (`None` : none) """
        return None

    def relieved(self, name, store):
        """ The time of the last version of the card `name` of `store` (a store written) a pass after the rethemer brought back under its cap (`None` :
            none) """
        return None

    def reorganize_blocked(self, name):
        """ Whether the card `name` may not be reorganized now (see `reorganizer/face.py`) """
        return self.theme_blocked(name)

    def theme_blocked(self, name):
        """ Whether the card `name` may not be rethemed now """
        return False

    ##############################
    #          Admission         #
    ##############################

    @classmethod
    def admit(cls, conv, config, *, now, participant = None):
        """ The layers and the policy of publication of `config` agree with those of the agent (`policy`) ; a store of
            the agent admits no room and one participant per session, of `owner` when given (see `Memory.admit`) """
        occupant  = super().admit(conv, config, now = now, participant = participant)
        placement = CardPlacement.of(config)
        placement.admit(conv)
        if not placement.is_agent_store: return occupant
        if getattr(conv, 'is_group', False):
            raise MemoryAdmissionError('multi_users', 'a store of the agent admits no room (the conversation {} is a `group`)'.format(conv.id))
        if participant is None: return occupant

        owner = placement.owner
        if owner is not None and str(participant) not in {str(o) for o in owner}:
            raise MemoryAdmissionError('owner', 'the participant {!r} is not an owner of the cards of the agent'.format(participant))
        active = conv.active_session
        others = [other for other in (active.participants if active is not None else ()) if str(other) != str(participant)]
        if others:
            raise MemoryAdmissionError('multi_users', 'a store of the agent admits one participant per session (already : {})'.format(others))
        return occupant

    ##############################
    #    State / storage / misc  #
    ##############################

    def _seed(self, seed):
        cards = [self._seed_card(card) for card in seed.get('cards', None) or []]
        t = getattr(self.session, 'start', None)
        self.store.seed(cards, seed.get('agenda', None) or [], t = t)
        shared = seed.get('shared', None) or {}
        if shared and not self.layers: raise ValueError('`seed.shared` needs `layers`')
        for name, layer_cards in shared.items():
            self.store.seed_layer(name, [self._seed_card(card) for card in layer_cards], t = t)

    def _seed_card(self, card):
        card = dict(card)
        if isinstance(card.get('updated', None), str):
            card['updated'] = dates.parse_iso(card['updated'], tz = self.conv.timezone)[0]
        return card

    def load(self):
        """ Restores the speakers of the last turns ; the work it leaves is resumed at the next event """
        super().load()
        self.scheduler.due = True
        self.scheduler.retry()
        self.lang   = last_user_metadata(self.session, 'lang') or getattr(self.model, 'lang', None)
        self.agent  = last_user_metadata(self.session, 'agent')
        outdated = self.outdated()
        if outdated:
            logger.info('[cards] {} correction(s) of conversation {} on a line of a layer changed since : {}'.format(
                len(outdated), self.conv.id, [key for key, _, _ in outdated]
            ))

    def outdated(self):
        """ `[(key, seen, current)]` : the corrections of the conversation on a line of a layer changed since (see
            `CardSpace.outdated`), `[]` without layer """
        return self.store.outdated() if self.layers else []

    def surface(self):
        """ `cards_outdated` with layers : the keys of the outdated corrections """
        surface = super().surface()
        if self.layers: surface['cards_outdated'] = [key for key, _, _ in self.outdated()]
        return surface

    def save(self):
        """ Persists the logs and the store (its index at a session close) """
        super().save()
        self.store.save(index = self._save_index)
        self._save_index = False

    def get_config(self):
        return {
            ** super().get_config(),
            'embedder'  : self.embedding_model,
            'seed'      : self.seed,
            'pinned_max_tokens' : dict(self.pinned_max_tokens) if isinstance(self.pinned_max_tokens, dict) else self.pinned_max_tokens,
            'card_max_tokens'   : self.card_max_tokens,
            'grouping'  : dict(self.grouping_options),
            'views'     : dict(self.views),
            ** ({'compact' : dict(self.compact)} if set(self.compact.values()) != {NONE} else {}),
            ** self.placement.get_config()
        }

    @classmethod
    def release_directory(cls, directory):
        """ Forgets the stores of the agent `directory` and of its conversations, and its layers (persisted first) — a
            face releases its own registries before (`owner_directories`) """
        super().release_directory(directory)
        for owner in owner_directories(directory): CardStore.release(owner)
        LayerSet.release(directory)

def owner_directories(directory):
    """ The directories that may own a store of the agent `directory` : the agent's, and each of its conversations' """
    owners = [directory]
    conversations = conversations_dir(directory)
    if os.path.isdir(conversations):
        owners += [os.path.join(conversations, name) for name in os.listdir(conversations)]
    return owners

def card_cap(card, *, pinned_max_tokens = PINNED_MAX_TOKENS, card_max_tokens = CARD_MAX_TOKENS):
    """ The cap of `card` in tokens (`None` : none) : its pinned cap (`pinned_max_tokens`, an `int` or `{name : int}`),
        else `card_max_tokens` """
    if card.name in pinned_names():
        return pinned_max_tokens.get(card.name, None) if isinstance(pinned_max_tokens, dict) else pinned_max_tokens
    return card_max_tokens
