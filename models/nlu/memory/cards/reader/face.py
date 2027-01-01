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
    `CardMemoryReader` : the **read face** of the `cards` memory — what the agent sees of its cards (rendered by
    `render.py`) :
        - `pinned_cards` / `memory_index` : two sections of the system prompt, rendered **frozen** (`FrozenSections` :
          byte-identical between two refreshes — a session open, a `summary` event, the resumption after an inner
          conversation, every `refresh_turns` turns). They are rendered lazily, at the first `get_tools` /
          `get_selectors` of a turn : a `summary` dispatched after `turn_begin` still refreshes them ;
        - the `read(name)` tool, offered while the frozen sections offer it (`render.read_card`) : a card longer than
          `read_tokens` is read by its view (`store/views.py`), the lines already prefetched skipped ;
        - the `agenda` block of the last message : the planned entries of the calendar window around the turn ;
        - the **prefetch** (the `cards` block of the last message, `prefetch.py`) : the lines nearest to the query
          window of the turn (plus a `name_bonus` for a card named in it), or without embedder the first lines of the
          cards named in it. The lines without vector are embedded inline when at most `_SYNC_EMBED`. With shared
          layers, a card of announced lines near the query is **announced** (named, without its lines). Its failure is
          logged and never fails the turn : its message is answered without the block.

    Observability (`surface`) : `cards_index`, and the observations of the turn (`observation.new_observed` :
    `cards_reads`, `cards_agenda`, `cards_candidates`, `cards_prefetch_ms`, `cards_embedded`, `cards_prefetch_skipped`,
    `cards_query`, `cards_prefetch_failed` : the error of a failed prefetch) ; with shared layers, `cards_announced` ;
    with shared layers or the cards of other conversations (`provenance_tracked`), `cards_rendered`
    (`observation.RenderedLog`).
"""

import copy
import time
import logging

from functools import partial

from utils.translation import Translation
from ....tools import Tool
from ...utils import dates, embed_texts, is_short_query, query_messages, query_text, query_vector, turn_user
from .. import observation
from ..agenda import agenda_window
from ..options import resolve_options
from ..special import display_names, pinned_names, room_card_name
from ..base import CardMemoryBase
from ..compact import compact_pointers
from ..store.views import card_view, line_scores, pointer_lines
from . import render
from .prefetch import PREFETCH, announce, extracts, prefetched, select_lines

logger = logging.getLogger(__name__)

# the defaults of the window of the `agenda` block : the calendar days `[today - past, today + horizon]`
AGENDA_WINDOW   = {'horizon' : 7, 'past' : 1}

# the largest number of lines without vector embedded inline by the prefetch (`_embed_now`)
_SYNC_EMBED     = 128

# the number of candidate lines observed by the surface (`cards_candidates`)
_CANDIDATES     = 20

# the largest number of cards of announced lines announced by the prefetch of a turn
_ANNOUNCED      = 2

class ReadTool(Tool):
    """ The `read(name)` tool of the agent : the content of a card of its memory, or why it cannot be read """
    name        = 'read'
    description = Translation(
        fr = "Lit le contenu complet d'une fiche de ta mémoire (les faits, les dates, les noms). À appeler avant de répondre dès que la réponse dépend d'une fiche de l'index.",
        en = 'Reads the whole content of a card of your memory (the facts, the dates, the names). To call before answering as soon as the answer depends on a card of the index.'
    )
    parameters  = {'name' : Translation(
        fr = "le nom de la fiche, tel qu'il est écrit dans l'index (ex. « lea »)",
        en = 'the name of the card, as written in the index (e.g. "lea")'
    )}

    def __init__(self, memory, turn):
        super().__init__()
        self.memory = memory
        self.turn   = turn

    def call(self, name: str) -> str:
        return self.memory.read_card(self.turn, name)

class CardMemoryReader(CardMemoryBase):
    """
        Arguments :
            - read_tool : whether the agent may call `read(name)` (`False` : the sections only)
            - max_index_tokens  : the token budget of the index (the most recently updated entries), `None` : all
            - refresh_turns : the sections are rendered again every `refresh_turns` turns (`None` : only at a session
              open and at a `summary` event)
            - prefetch  : the prefetch (`dict` overriding `prefetch.PREFETCH`), `False` : none
            - agenda    : the window of the `agenda` block (`dict` overriding `AGENDA_WINDOW`), `False` : no block
            - kwargs    : see `CardMemoryBase`
    """
    def __init__(self, conv, session, *, read_tool = True, max_index_tokens = 1000, refresh_turns = 10, prefetch = None,
                 agenda = None, ** kwargs):
        super().__init__(conv, session, ** kwargs)
        self.read_tool  = bool(read_tool)
        self.max_index_tokens   = max_index_tokens
        self.refresh_turns  = refresh_turns
        self.prefetch   = resolve_options('prefetch', prefetch, PREFETCH, optional = True)
        self.agenda     = resolve_options('agenda', agenda, AGENDA_WINDOW, optional = True)
        weight = self.prefetch['query_weight'] if self.prefetch is not None else None
        if weight is not None and not 0. < weight <= 1.:
            raise ValueError('`prefetch.query_weight` must be in ]0, 1] (or `None`), got {}'.format(weight))

        self._sections  = None                  # the last `FrozenSections` (`None` : never rendered)
        self._stale     = True                  # rendered again at their next use (`frozen`)
        self._turns     = 0                     # the turns since the last rendering
        self._refreshes = 0
        self._observed  = observation.new_observed()    # the observations of the current turn
        # with shared layers (or another face rendering the lines of other stores), the provenance of the lines rendered
        # (persisted per turn : the audit of the leaks)
        self.rendered   = observation.RenderedLog(self.store) if self.provenance_tracked() else None

    @property
    def render_log(self):
        """ The log of the provenance of the turns (`None` : without layers, or in memory) """
        return self.rendered.log if self.rendered is not None else None

    @property
    def _texts(self):
        return render.get_texts(self.text_lang)

    ##############################
    #           Events           #
    ##############################

    def on_session_open(self, session):
        super().on_session_open(session)
        self._stale = True

    def on_summary(self, record):
        """ A fold of a memory of summaries : the sections are rendered again """
        self._stale = True

    def on_layers_changed(self, change):
        """ The shared layers changed outside of a turn (an admin's retract or share) : the sections are rendered again """
        if self.layers: self._stale = True

    def on_turn_begin(self, turn):
        super().on_turn_begin(turn)
        self._observed = observation.new_observed()
        if self.rendered is not None:
            self.rendered.begin_turn()
            self._observed['cards_rendered'] = self.rendered.blocks
        if self.refresh_turns and self._turns >= self.refresh_turns: self._stale = True
        # the resumption after an inner conversation : the cards it wrote (its root) are listed at once
        if getattr(turn, 'is_resume', False): self._stale = True

    def on_turn_end(self, turn):
        super().on_turn_end(turn)
        self._turns += 1
        if self.rendered is not None: self.rendered.end_turn(turn)

    ##############################
    #         Read face          #
    ##############################

    def record_rendered(self, block, items):
        super().record_rendered(block, items)
        if self.rendered is not None: self.rendered.extend(block, items)

    def get_tools(self, turn):
        """ `[read]` when the frozen sections offer it """
        tools = super().get_tools(turn)
        return tools + [ReadTool(self, turn)] if self.frozen(turn).offers_read else tools

    def get_selectors(self, turn):
        """ The frozen sections and the `agenda` block (single-item selections), and the `cards` block of the prefetch """
        selectors = super().get_selectors(turn)
        items = {** self.frozen(turn).items, 'agenda' : self._agenda_block(turn)}
        if self.rendered is not None: self.rendered.pinned()
        for key, item in items.items():
            if item is not None: selectors[key] = {'name' : 'last', 'items' : [item], 'max_items' : 1}

        selector = self._safe_prefetch(turn)
        if selector is not None: selectors['cards'] = selector
        return selectors

    def frozen(self, turn):
        """ The `FrozenSections` of the turn, rendered again when stale """
        if self._stale or self._sections is None:
            # fresh before the rendering : a change of the layers during it marks them stale again
            self._stale, self._turns = False, 0
            try:
                self._sections = render.freeze(
                    self.index_state(self.store.state), self._texts, names = self.display_names(turn),
                    read = self.read_tool, count = self.token_counter().count_text, pinned_max_tokens = self.pinned_max_tokens,
                    index_max_tokens = self.max_index_tokens, now = getattr(turn, 'now', None), lang = self.text_lang,
                    tz = self.tz, extras = self.index_extras(turn), compact = self.compact['index']
                )
            except Exception:
                self._stale = True
                raise
            self._refreshes += 1
            if self.rendered is not None: self.rendered.freeze(pinned_names())
        return self._sections

    def read_card(self, turn, name):
        """ The `read` tool : the card `name` (rendered), or why it cannot be read — a name a face renders itself first
            (`read_special`) """
        special = self.read_special(turn, name)
        if special is not None:
            outcome, text = special
            card = str(name).strip() if outcome == render.FOUND else None
            self._observed['cards_reads'].append({'name' : str(name).strip(), 'card' : card, 'outcome' : outcome})
            return text
        state, announced = self._read_state()
        outcome, card, text = render.read_card(
            state, name, self._texts, frozen = self.frozen(turn), names = self.display_names(turn),
            prefetched = {title : bool(item.get('complete', False)) for title, item in prefetched(turn).items()},
            now = getattr(turn, 'now', None), lang = self.text_lang, tz = self.tz, view = self._read_view(turn, state),
            compact = self.compact['pointers']
        )
        if outcome == render.FOUND and card in announced: text = '{}\n{}'.format(text, self._texts['discreet'])
        self._observed['cards_reads'].append({'name' : str(name).strip(), 'card' : card, 'outcome' : outcome})
        if outcome == render.FOUND and card in state.cards and self.rendered is not None:
            self.rendered.add('read', [state.cards[card]])
        return text

    def _read_state(self):
        """ `(state, announced)` : the cards `read` reads — the readable view, the announced lines appended to their card
            — and the names of the cards with announced lines """
        state     = self.readable_state(self.store.state)
        announced = getattr(self.store, 'announced', None)
        if announced is None or not announced.cards: return state, set()

        state = state.copy()
        for name, card in announced.cards.items():
            current = state.cards.get(name, None)
            state.cards[name] = card if current is None else current.copy(content = '\n'.join(current.lines + card.lines))
        return state, set(announced.cards)

    def _read_view(self, turn, state):
        """ `card -> (indices, n_skipped) | None` : the view of a card longer than `read_tokens` (`None` : whole), scored
            by the query window (without embedder : its first and last lines), the lines prefetched in the turn skipped """
        budget = self.views['read_tokens']
        count  = self.token_counter().count_text
        def view(card):
            pointers = compact_pointers(card, state, self.text_lang, mode = self.compact['pointers'])
            lines    = pointers.rendered if pointers is not None else card.lines
            if budget is None or count('\n'.join(lines)) <= budget: return None
            item   = prefetched(turn).get(card.name, None)
            skip   = set(item.get('lines', None) or ()) if item is not None and item.get('version', None) == card.version else set()
            # the line of the sub-cards names them all : shown even when the pointer to one of them was prefetched
            if pointers is not None: skip -= {pointers.first, * pointers.folded}
            vector = self.query_vector(turn) if self._embedder is not None else None
            scores = line_scores(self.store, card, vector) if vector is not None else None
            indices = card_view(
                pointers.lines if pointers is not None else card.lines, budget, count, scores = scores,
                recent = self.views['recent'], skip = skip | pointers.folded if pointers is not None else skip,
                keep = pointer_lines(card, state)
            )
            return indices, len(skip)
        return view

    ##############################
    #           Agenda           #
    ##############################

    def _agenda_block(self, turn):
        """ The `agenda` item of the turn : `{'text', 'today', 'entries'}` (`None` : no entry close to `now`) """
        now = getattr(turn, 'now', None)
        if self.agenda is None or now is None: return None

        entries = agenda_window(self.store.state.agenda.values(), now, tz = self.tz, ** self.agenda)
        self._observed['cards_agenda'] = [entry.id for entry in entries]
        if not entries: return None

        return {
            'text'  : render.render_agenda_block(entries, now, self._texts, lang = self.text_lang, tz = self.tz),
            'today' : dates.format_human(now, 'day', self.text_lang, tz = self.tz, with_weekday = True),
            'entries'   : [entry.id for entry in entries]
        }

    ##############################
    #          Prefetch          #
    ##############################

    def _safe_prefetch(self, turn):
        """ `_prefetch`, a failure logged and observed (`cards_prefetch_failed`) : the block is optional, and a turn that
            fails loses the message of its user """
        try:
            return self._prefetch(turn)
        except Exception as e:
            logger.error('[cards] The prefetch failed, the turn goes on without it : {}'.format(repr(e)), exc_info = True)
            self._observed['cards_prefetch_failed'] = repr(e)
            return None

    def _prefetch(self, turn):
        """ The `cards` selector of the turn : the `rag` selector over the extracts of the cards whose lines are selected
            (`None` : no prefetch, or nothing selected) """
        if self.prefetch is None: return None
        start  = time.perf_counter()
        config = self.prefetch
        if is_short_query(turn, config['min_query_words']):
            self._observed['cards_prefetch_skipped'] = True
            return None
        frozen = self.frozen(turn)

        cards = self._prefetch_cards(frozen)
        announced = getattr(self.store, 'announced', None)
        query = query_text(turn, config['query_turns']) if cards or (announced is not None and announced.cards) else None
        if not query: return None

        pinned   = set(pinned_names())
        linkable = [card for name, card in cards.items() if name not in pinned and self.name_bonus(name) is not None]
        linked   = set(self.store.link(query, cards = linkable)) if linkable else set()
        # in a room, the author of the message is named by it : the card bound to them is linked
        author   = self.author_card(turn, cards)
        if author is not None and self.name_bonus(author) is not None: linked.add(author)

        candidates = self._candidates(turn, cards, linked, frozen)
        thresholds = {'threshold' : config['threshold'], 'margin' : config['margin']} if self._embedder is not None else {}
        selected   = select_lines(
            candidates, max_lines = config['max_lines'], per_card = config['per_card'], quota = self.prefetch_quota, ** thresholds
        )

        candidates.sort(key = lambda c: (-c[0], c[1], c[2]))
        announced = self._announcements(turn, candidates[0][0] if candidates else None) if announced is not None else []
        self._observed['cards_candidates']  = [observation.candidate(c, linked) for c in candidates[: _CANDIDATES]]
        self._observed['cards_prefetch_ms'] = round(1000. * (time.perf_counter() - start), 2)
        if not selected and not announced: return None

        # each card as its face shows it in an extract, then the extracts completed by the faces
        shown = {name : self.extract_card(name, cards[name]) for _, name, _, _ in selected}
        items = self.finish_extracts(extracts(
            shown, selected, linked, self._texts, names = {** self.display_names(turn), ** self.extract_titles()},
            read = frozen.offers_read, lang = self.text_lang, tz = self.tz
        ))
        selector = {'name' : 'rag', 'items' : announced + items, 'order' : 'score'}
        if self.rendered is not None:
            picked = {}
            for _, name, i, _ in selected: picked.setdefault(name, []).append(i)
            self.rendered.add('cards', [cards[name] for name in picked], picked)
        if config['max_length'] is not None: selector['max_length'] = config['max_length']
        return selector

    def _announcements(self, turn, best = None):
        """ The items of the `cards` block announcing the cards of announced lines near the query (`best` : the best
            candidate of the view) — `[]` without embedder or announced line """
        announced = getattr(self.store, 'announced', None)
        if self._embedder is None or announced is None or not announced.cards: return []

        cards  = list(announced.cards.values())
        self._embed_now(cards)
        scores = {
            name : max(score for _, _, score in lines)
            for name, lines in self.store.line_scores(self.query_vector(turn), cards).items() if lines
        }
        chosen = announce(
            scores, best, threshold = self.prefetch['threshold'], margin = self.prefetch['margin'], limit = _ANNOUNCED
        )
        names  = self.display_names(turn)
        if self.layers: self._observed['cards_announced'] = [name for _, name in chosen]
        return [{
            'title' : name, 'version' : announced.cards[name].version, 'score' : score, 'lexical' : False, 'complete' : False,
            'lines' : [], 'announced' : True, 'text' : self._texts['announced'].format(name = names.get(name, name))
        } for score, name in chosen]

    def _prefetch_cards(self, frozen):
        """ `{name : card}` : the cards whose lines may be prefetched — the readable ones, and the pinned ones with a line
            out of the frozen section """
        state = self.store.state
        cards = {card.name : card for card in render.readable_cards(self.readable_state(state))}
        for name in pinned_names():
            card = state.cards.get(name, None)
            if card is not None and frozen.eligible(card): cards[name] = card
        return cards

    def _candidates(self, turn, cards, linked, frozen):
        """ The candidate lines `[(score, name, line index, line)]` : scored by embedding (the index of the store, and
            the faces for the lines they add, plus the `name_bonus` of a `linked` card), else the lines of the linked
            cards at their `name_bonus` — the lines a face withholds excepted (`prefetch_eligible`) """
        if self._embedder is None:
            return [
                (self.name_bonus(name), name, i, line) for name in linked for i, line in enumerate(cards[name].lines)
                if self._prefetchable(name, cards[name], i)
            ]

        self._embed_now(list(cards.values()))
        vector = self.query_vector(turn)
        scores = self.store.line_scores(vector, list(cards.values()))
        # the lines a face added to the readable cards, scored by it (see `extra_line_scores`)
        for name, lines in self.extra_line_scores(vector, cards).items():
            scores = {** scores, name : list(scores.get(name, [])) + list(lines)}
        candidates = []
        for name, lines in scores.items():
            eligible = frozen.eligible(cards[name])
            own      = self.prefetch_eligible(name, cards[name])
            if own is not None: eligible = eligible & set(own)
            extra    = self.name_bonus(name) if name in linked else 0.
            candidates.extend((score + extra, name, i, line) for i, line, score in lines if i in eligible)
        return candidates

    def _prefetchable(self, name, card, index):
        own = self.prefetch_eligible(name, card)
        return own is None or index in own

    def query_vector(self, turn):
        """ The `(1, dim)` vector of the query window of the turn (`utils.query.query_vector`, shared by the memories),
            `None` without message — observed as `cards_query` when its messages are mixed (`query_weight`) """
        config = self.prefetch if self.prefetch is not None else PREFETCH
        weight = config['query_weight']
        vector = query_vector(
            turn, partial(self.embed_query, self.embedder, key = self.embedding_model), config['query_turns'], weight
        )
        if weight is not None:
            self._observed['cards_query'] = {'weight' : weight, 'messages' : len(query_messages(turn, config['query_turns']))}
        return vector

    def display_names(self, turn):
        """ The displayed names of the pinned cards for `turn` : the `user` card under the name of the user of the turn,
            in a room under the name of the card of the room """
        if self.is_group: return display_names(self.agent, room_card_name(self.lang))
        return display_names(self.agent, turn_user(turn))

    def author_card(self, turn, cards):
        """ The name of the card of `cards` bound to the author of the message of `turn` in a room (`Card.person`),
            `None` : none (or a DM) """
        if not self.is_group: return None
        kwargs = getattr(turn, 'kwargs', None) or {}
        key    = kwargs.get('user_id', None) or kwargs.get('user', None)
        if key is None: return None
        return next((name for name, card in cards.items() if card.person == str(key)), None)

    def name_bonus(self, name):
        """ The bonus of the card `name` named in the query window : the `name_bonus` of its family (`0` : `None`, never
            linked), else the prefetch's (`None` : no lexical link) """
        family = self.family_of(name)
        if family is not None and family.name_bonus is not None: return family.name_bonus or None
        return self.prefetch['name_bonus']

    def _embed_now(self, cards):
        """ Embeds inline the lines of `cards` without a vector (a seed, a commit whose job is not done yet) when at most
            `_SYNC_EMBED` (more : left to the jobs) """
        missing = self.store.missing(self.embedding_model, cards)
        if not missing or len(missing) > _SYNC_EMBED: return
        try:
            vectors = embed_texts(self.embedder, [text for _, _, text in missing])
        except Exception:
            logger.warning('[cards] {} line(s) not embedded for the prefetch'.format(len(missing)), exc_info = True)
            return
        self.store.add_vectors(missing, vectors, self.embedding_model)
        self._observed['cards_embedded'] = len(missing)

    ##############################
    #    State / storage / misc  #
    ##############################

    def save(self):
        super().save()
        if self.rendered is not None: self.rendered.save()

    def surface(self):
        return {
            ** super().surface(), 'cards_index' : observation.index_surface(self._sections, self._refreshes),
            ** copy.deepcopy(self._observed)
        }

    def get_config(self):
        return {
            ** super().get_config(),
            'read_tool' : self.read_tool,
            'max_index_tokens'  : self.max_index_tokens,
            'refresh_turns' : self.refresh_turns,
            'prefetch'  : dict(self.prefetch) if self.prefetch is not None else False,
            'agenda'    : dict(self.agenda) if self.agenda is not None else False
        }
