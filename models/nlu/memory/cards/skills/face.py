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
    `CardMemorySkills` : the **skills face** of the `cards` memory — it **presents** the skills of the turn (the
    `SkillOffer` the model gives, `Turn.skills`, see `models/nlu/tools/skills/`) like the documents of the agent : a
    catalog it reads on demand, never a schema declared in its prompt. Inert without its option `skills`, and in a turn
    without skills (everything is then byte-identical to a memory without it).

    **The cards of the skills** : each skill offered is a **card** of the family `skill` (`skill-get-weather`) built
    from the offer, never written in the store — a line telling how to call it (`get_weather(place: str, days: int =
    1)`), its description as the description of the card. When the store holds a card of the same name (the memory of
    the workshop of the skill, written by its inner conversation), the line comes first in it, under the kind of a
    skill. These cards are :
        - readable (`readable_state`) : `read`, the **prefetch** — their line scored by the face on the description and
          the `examples` of the skill (`extra_line_scores`), within the quota of the family (`prefetch.max_lines`) like
          any line, under the same threshold and margin. The prefetch shows the line of a skill only, never the memory
          of its workshop nor a card of the family without a skill offered (`prefetch_eligible`) ;
        - out of the index (`index_state`), the whole family : its entry `skills` stands for them (`index_extras`),
          naming the skills ;
        - shown by an extract of the prefetch under the name of their tool (`extract_titles`), the line of the skill
          alone (`extract_card` : never the marker of the lines of its workshop, which would ask for a `read`), and
          callable by the name of their card too (an alias of their tool, `SkillOffer.present`).
      In its own workshop opened again, the card of a skill holds what was decided before : it is a card like any other
      (`_is_workshop_memory`), its lines in the prefetch out of the quota, under the name of the card (the one to `read`).

    **Dates** : wherever calls are shown (the extracts of the prefetch, `read('skills')`, the view of a skill), the
    sentence telling how their dates are written (`tools.skills.types_note`) comes once, after them, when one of them
    takes a date.

    **The agent** :
        - `read('skills')` : the listing, one line per skill with its call (the call needs no other step), then the
          cards of the workshops without an active skill ; `read` of the name of a skill : its view (as `open`) ;
        - `open(name)` : the view of a skill (the card of its workshop, its schema, its documentation, then its call),
          asked first by
          the `open` of every face (`open_special`, `reader/open.py`) : with documents, a name that is not a skill is a
          document ;
        - each skill is a **deferred** tool (the face presents the offer) : callable, never declared in the prompt, its
          prefix unchanged whatever the skills come and go — but a skill being tried in its workshop, declared there
          (`SkillOffer`).

    Observability (`surface`) : `cards_skills` — the surface of the offer (the skills offered and their versions, those
    being tried, the unusable ones, the calls with their arguments), their cards, the listings and openings of the turn,
    the prefetch score of each skill (`scores`).
"""

import logging

from functools import partial

import numpy as np

from ....tools.skills import SKILL_FAMILY, call_text, date_kinds, types_note
from ...utils import embed_texts
from ..base import CardMemoryBase
from ..card import Card
from ..family import CardFamily
from ..inner.face import INNER_PASS
from ..reader.render import FOUND
from ..store.index import line_text
from ..themes import normalize, slugify
from . import render

logger = logging.getLogger(__name__)

SKILLS      = 'skills'
# the names `read` answers with the listing
_LISTING_NAMES  = (SKILLS, 'skill', 'competences', 'competence')
# the key of the family of the skills among the families of the memory : owned by no writing pass
FAMILY_KEY  = 'skills:'

# the defaults of the option `skills` (how the skills are presented) :
#   - family        : the family of the cards of the skills (their names : `{family}-{slug of the skill}`)
#   - prefetch      : `{max_lines}`, the quota of the lines of the family in the prefetch
#   - listing_tokens    : the budget of `read('skills')`
#   - index_tokens  : the budget of the names of the skills in the entry of the index (the others counted)
SKILLS_OPTIONS  = {'family' : SKILL_FAMILY, 'prefetch' : {'max_lines' : 1}, 'listing_tokens' : 800, 'index_tokens' : 120}

class CardMemorySkills(CardMemoryBase):
    """
        Arguments :
            - skills    : how the skills are presented (`True`, or a `dict` overriding `SKILLS_OPTIONS`), `None` /
              `False` : never (the face is inert)
            - kwargs    : see `CardMemoryBase`
    """
    def __init__(self, conv, session, *, skills = None, ** kwargs):
        self.skills = skills_options(skills)
        self.skill_family = CardFamily(
            name = self.skills['family'], kind = SKILLS, roots = True, name_bonus = 0
        ) if self.skills else None
        self._offer = None      # the `SkillOffer` of the turn
        self._skills_observed   = _new_observed()
        super().__init__(conv, session, ** kwargs)

    @property
    def _skill_texts(self):
        return render.get_texts(self.text_lang)

    ##############################
    #          Skills            #
    ##############################

    def offered_skills(self):
        """ `{name : SkillEntry}` : the skills of the turn (see `SkillOffer.entries`) """
        return self._offer.entries if self._offer is not None else {}

    def skill_tool(self, entry):
        """ The `SkillTool` of `entry` in the offer of the turn """
        return self._offer.tool(entry.name)

    def skill_card_name(self, name):
        """ The name of the card of the skill `name` : `{family}-{slug}` """
        return '{}-{}'.format(self.skills['family'], slugify(name))

    def skill_cards(self, state):
        """ `{card name : Card}` : the card of each skill offered, merged with the card of the same name of `state` """
        cards = {}
        texts = self._skill_texts
        for entry in self.offered_skills().values():
            name = self.skill_card_name(entry.name)
            line = render.call_line(call_text(entry), texts, beta = entry.beta)
            description = entry.manifest.get_description(self.text_lang)
            existing = state.cards.get(name, None)
            if existing is not None:
                cards[name] = existing.copy(
                    content = '\n'.join([line, existing.content]), description = description, kind = texts['kind']
                )
            else:
                cards[name] = Card(name = name, kind = texts['kind'], description = description, content = line)
        return cards

    def skill_of_card(self, name):
        """ The `SkillEntry` of the card `name` (`None` : not the card of a skill offered) """
        if not self.skills or not self.skill_family.contains(name): return None
        return next((entry for entry in self.offered_skills().values() if self.skill_card_name(entry.name) == name), None)

    def resolve_skill(self, name):
        """ The skill offered named `name` (its name, its slug or the name of its card), `None` : none """
        if not isinstance(name, str) or not name.strip(): return None
        name   = name.strip().strip('`\'"')
        skills = self.offered_skills()
        if name in skills: return skills[name]
        slug = slugify(name)
        return next((
            entry for entry in skills.values() if slugify(entry.name) == slug or self.skill_card_name(entry.name) == slug
        ), None)

    ##############################
    #      Extension points      #
    ##############################

    def pass_families(self):
        """ The family of the skills, owned by no writing pass — unless a family already holds it (the family a tool
            opening the workshops declares, or the root of a workshop) """
        families = super().pass_families()
        family = self.skill_family
        if family is None: return families
        if any(other.contains(family.name) or family.contains(other.name) for other in families.values()):
            return families
        return {** families, FAMILY_KEY + family.name : family}

    def readable_state(self, state):
        """ The cards of the skills offered (see the module docstring) """
        state = super().readable_state(state)
        if self._offer is None: return state
        cards = self.skill_cards(state)
        if not cards: return state
        state = state.copy()
        state.cards.update(cards)
        return state

    def index_state(self, state):
        """ The family of the skills never listed by the index (its entry `skills` stands for it) """
        state = super().index_state(state)
        if not self.skills: return state
        names = [name for name in state.cards if self._hidden_skill_card(name)]
        if not names: return state
        state = state.copy()
        for name in names: del state.cards[name]
        return state

    def index_extras(self, turn):
        """ The entry `skills` : the names of the skills offered (within `index_tokens`), the workshops without skill """
        extras = super().index_extras(turn)
        if self._offer is None: return extras
        line = render.index_line(
            list(self.offered_skills()), len(self._workshop_cards()), self._skill_texts,
            count = self.token_counter().count_text, max_tokens = self.skills['index_tokens']
        )
        return extras + ([(SKILLS, line)] if line else [])

    def extract_titles(self):
        """ The card of a skill shown under the name of its tool (the name to call) — under its own name when it is the
            memory of the workshop (the name to `read` for its other lines) """
        titles = super().extract_titles()
        if self._offer is None: return titles
        names  = {self.skill_card_name(name) : name for name in self.offered_skills()}
        return {** titles, ** {card : name for card, name in names.items() if not self._is_workshop_memory(card)}}

    def extract_card(self, name, card):
        """ The card of a skill in an extract : its line alone (how to call it), never the lines of its workshop — but in
            this workshop, where any of its lines may be selected (`prefetch_eligible`) """
        card  = super().extract_card(name, card)
        entry = self.skill_of_card(name) if self._offer is not None else None
        if entry is None or self._is_workshop_memory(name): return card
        return card.copy(content = render.call_line(call_text(entry), self._skill_texts, beta = entry.beta))

    def finish_extracts(self, items):
        """ The note of the dates of the skills whose call is extracted (the first line of their card), once, after the
            last of their extracts """
        items   = super().finish_extracts(items)
        entries = [(i, self.skill_of_card(item.get('title', None))) for i, item in enumerate(items)] if self._offer is not None else []
        entries = [(i, entry) for i, entry in entries if entry is not None and 0 in items[i]['lines']]
        note    = self._dates_note([kind for _, entry in entries for kind in date_kinds(entry)])
        if not note: return items
        last    = entries[-1][0]
        items   = list(items)
        items[last] = {** items[last], 'text' : items[last]['text'].rstrip() + '\n' + note}
        return items

    def read_special(self, turn, name):
        """ `read('skills')` : the listing — `read` of the name of a skill (`get_weather`, never the name of its card nor
            of a card of the store) : its view, as `open` gives it """
        special = super().read_special(turn, name)
        if special is not None or self._offer is None: return special
        if normalize(str(name)) in _LISTING_NAMES:
            self._skills_observed['listed'] = True
            return FOUND, self.render_skills()

        entry = self.resolve_skill(name)
        if entry is None: return None
        key = str(name).strip().strip('`\'"')
        if slugify(key) in self.store.state.cards or key == self.skill_card_name(entry.name): return None
        self._skills_observed['opened'].append(entry.name)
        return FOUND, self.render_skill(entry)

    def open_kinds(self):
        kinds = tuple(super().open_kinds())
        return kinds + ((SKILLS, ) if self._offer is not None and SKILLS not in kinds else ())

    def opens(self, turn):
        return super().opens(turn) or bool(self.offered_skills())

    def open_special(self, turn, name):
        """ A skill : its view — else the next face """
        entry = self.resolve_skill(name) if self._offer is not None else None
        if entry is None: return super().open_special(turn, name)
        self._skills_observed['opened'].append(entry.name)
        return self.render_skill(entry)

    def prefetch_quota(self, name):
        quota = super().prefetch_quota(name)
        if quota is not None or not self.skills or not self.skill_family.contains(name): return quota
        if self._is_workshop_memory(name): return None
        return (SKILLS, self.skills['prefetch']['max_lines'])

    def prefetch_eligible(self, name, card):
        """ The card of a skill : its line only (how to call it, never the memory of its workshop) — a card of the
            family without a skill offered (a workshop without active skill, a sub-card) : none. The root of a workshop
            in its own inner conversation is a card like any other """
        eligible = super().prefetch_eligible(name, card)
        if not self.skills or not self._hidden_skill_card(name): return eligible
        own = {0} if self.skill_of_card(name) is not None else set()
        return own if eligible is None else set(eligible) & own

    def extra_line_scores(self, vector, cards):
        """ The line of the card of each skill among `cards` : its best score among its texts (its descriptions and its
            examples, see `skill_texts`), observed per skill (`scores` : the calibration of the threshold) """
        scores = super().extra_line_scores(vector, cards)
        if self._offer is None or vector is None or self._embedder is None: return scores
        query = _normalized(np.asarray(vector, dtype = 'float32').reshape(-1, np.asarray(vector).shape[-1]))
        for name, card in cards.items():
            entry = self.skill_of_card(name)
            if entry is None or not card.lines: continue
            vectors = self._offer.vectors(entry, self.skill_texts(entry), self.embedding_model, partial(embed_texts, self.embedder))
            if vectors is None: continue
            score = float(np.max(query @ _normalized(np.asarray(vectors, dtype = 'float32')).T))
            self._skills_observed['scores'][entry.name] = round(score, 4)
            scores = {** scores, name : list(scores.get(name, [])) + [(0, card.lines[0], score)]}
        return scores

    def skill_texts(self, entry):
        """ The texts the prefetch matches a skill on : its descriptions (as a line of its card) and its examples """
        name  = self.skill_card_name(entry.name)
        texts = [line_text(name, entry.manifest.get_description(lang)) for lang in ('fr', 'en')]
        texts.extend(entry.manifest.examples)
        return list(dict.fromkeys(text for text in texts if text))

    ##############################
    #           Events           #
    ##############################

    def on_turn_begin(self, turn):
        """ The skills of the turn (`Turn.skills`), presented : deferred, callable by the name of their card too """
        super().on_turn_begin(turn)
        if not self.skills: return
        self._skills_observed = _new_observed()
        self._offer = getattr(turn, 'skills', None)
        if self._offer is not None:
            self._offer.present(self, aliases = lambda name: (self.skill_card_name(name), ))

    ##############################
    #         Renderings         #
    ##############################

    def render_skills(self):
        texts = self._skill_texts
        lines = [
            (call_text(entry), entry.manifest.get_description(self.text_lang), entry.beta, date_kinds(entry))
            for entry in self.offered_skills().values()
        ]
        return render.listing(
            lines, self._workshop_cards(), texts, count = self.token_counter().count_text,
            max_tokens = self.skills['listing_tokens'], note = self._dates_note
        )

    def render_skill(self, entry):
        tool = self.skill_tool(entry)
        card = self.skill_card_name(entry.name)
        return render.view(
            entry.name, entry.manifest.get_description(self.text_lang), tool.to_json(self.text_lang), entry.manifest.body,
            self._skill_texts, call = call_text(entry), beta = entry.beta, card = card if card in self.store.state.cards else None,
            note = self._dates_note(date_kinds(entry))
        )

    def _dates_note(self, kinds):
        """ The sentence telling how the dates `kinds` are written, as the skills of the turn read them (`None` : none) """
        library = getattr(self._offer, 'library', None)
        return types_note(kinds, self.text_lang, soft = getattr(library, 'soft_dates', True))

    def _workshop_cards(self):
        """ The roots of the family in the store without a skill offered (the workshops of a skill not active here) """
        offered = {self.skill_card_name(name) for name in self.offered_skills()}
        state   = self.store.state
        return [
            name for name, card in state.cards.items()
            if self._hidden_skill_card(name) and card.parent is None and name not in offered
        ]

    def _hidden_skill_card(self, name):
        """ Whether the card `name` is of the family of the skills, out of the index — the root of the inner
            conversation itself excepted (the family its own pass writes) """
        if not self.skill_family.contains(name): return False
        own = self.families.get(INNER_PASS, None)
        return own is None or not own.contains(name)

    def _is_workshop_memory(self, name):
        """ Whether the card `name` of the family of the skills is a card of the store the current inner conversation
            writes (its root or a sub-card) : the memory of its previous sessions, a card like any other in it """
        return bool(self.skills) and self.skill_family.contains(name) and not self._hidden_skill_card(name) \
            and name in self.store.state.cards

    ##############################
    #    State / storage / misc  #
    ##############################

    def surface(self):
        surface = super().surface()
        if self._offer is None: return surface
        return {** surface, 'cards_skills' : {
            ** self._offer.surface(),
            'cards'     : {name : self.skill_card_name(name) for name in self.offered_skills()},
            'listed'    : self._skills_observed['listed'],
            'opened'    : list(self._skills_observed['opened']),
            'scores'    : dict(self._skills_observed['scores'])
        }}

    def get_config(self):
        config = super().get_config()
        if not self.skills: return config
        return {** config, 'skills' : dict(self.skills, prefetch = dict(self.skills['prefetch']))}

def skills_options(value):
    """ The options of the presentation of the skills (`SKILLS_OPTIONS` overridden by `value`), `None` : never — where
        the skills live is the option `skills` of the request (`SkillLibrary`), never an option of the memory """
    if value is None or value is False: return None
    if value is True: value = {}
    if not isinstance(value, dict): raise ValueError('`skills` is a `dict`, `True` or `None`, got {!r}'.format(value))
    unknown = set(value) - set(SKILLS_OPTIONS)
    if unknown: raise ValueError('Unknown option(s) of `cards.skills` : {}'.format(sorted(unknown)))
    return {** SKILLS_OPTIONS, ** value, 'prefetch' : {** SKILLS_OPTIONS['prefetch'], ** (value.get('prefetch', None) or {})}}

def _normalized(vectors):
    norms = np.linalg.norm(vectors, axis = -1, keepdims = True)
    return vectors / np.where(norms == 0, 1., norms)

def _new_observed():
    return {'opened' : [], 'listed' : False, 'scores' : {}}
