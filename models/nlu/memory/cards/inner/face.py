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
    `CardMemoryInner` : the face of the `cards` memory for the **inner conversations** of a conversation
    (`conversations/inner.py`) — the detail stays in the inner conversation, what it learns reaches its parent :

        - the families of the inner conversations (`families.py`) : each tool opening an inner conversation declares
          its family, a namespace of roots, the root of an inner conversation being `{family}-{its name}`
          (`inner_root_of` : its readable name, given by its tool, else its id). They are given to every conversation of
          the agent (the option `inner_families`, injected by `declared_kwargs` from the registry of the agent) ;
        - in a **parent** (any conversation) : the families of the inner conversations are owned by no pass of its own —
          hidden from its writers, never rethemed by it —, read like any card (index, prefetch, `read`) ;
        - a family with a label `index` (e.g. `posts`) is out of the index, a single entry standing for its cards
          (`render.index_line`), and `read('posts')` lists them (`render.listing`). They are still found by their name and
          by the prefetch. An inner conversation keeps the entry of its own root ;
        - in an **inner conversation** : its cards live in the store of its parent (`CardMemoryBase.store_dir`), its
          main pass writes its root and its sub-cards only (its family the root of the inner conversation, its texts the
          template of the option `inner`, `INNER_TASK` by default), it reads every card of its parent. The lenses are
          off (they would write the cards of the parent about the conversation). The documents are those of its parent
          (the library of the store, `open` / `search`) : a document read in an inner conversation is read into the
          cards of its document (`doc-*`), which are about the document, not about a conversation — as its parent would
          read it (`documents.cards : false` : the library and the search only). Its rethemer works on its family only.
          An inner conversation without family (its tool declares none) writes nothing with its main pass. An inner
          conversation opened again has the same root : its new sessions find its cards and edit them.
        - **the name of an inner conversation** (`inner_name`, injected by `declared_kwargs` from the inner
          conversation : an inner conversation named by its tool changes the configuration, its memories are rebuilt
          with its root) :
          its pass writes nothing while its inner conversation has no name and its session is open — its units wait,
          written under the name as soon as it has one, or under its id at the close of its session.

    Options : `inner` (the writing pass of an inner conversation : `template` and the kwargs of a `CardWriter`, e.g.
    `max_new_tokens`), `inner_families` and `inner_name` (given by the memory manager, never configured).
"""

from utils.translation import get_translation
from ..base import CardMemoryBase
from ..family import CardFamily
from ..observation import provenance
from ..themes import normalize, slugify
from ..reader.render import FOUND
from . import render
from .families import INDEX_KEY, check_spec, declare_families, declared_families, release_families
from .prompts import INNER_TASK

# the pass owning the root of an inner conversation (its key in `CardMemoryBase.families`), the prefix of the keys of
# the families of the inner conversations in a parent (owned by none of its passes)
INNER_PASS      = 'inner'
FAMILY_PREFIX   = 'inner:'

# the tools of the pass of an inner conversation : the cards and the dates, never the agenda
INNER_TOOLS     = ('write', 'edit', 'before', 'after')

# the budget of the listing of a family (`read('{label}')`), in tokens
LISTING_TOKENS  = 800

class CardMemoryInner(CardMemoryBase):
    """
        Arguments :
            - inner     : the writing pass of an inner conversation : `{template, ** CardWriter kwargs}` (`None` : the
                          defaults)
            - inner_families    : the families of the inner conversations of the agent (`[{name, kind, description, cap,
              name_bonus, index}]`, see `families.py`), given by `declared_kwargs`
            - inner_name    : the name of the inner conversation (`None` : none yet), given by `declared_kwargs`
            - kwargs    : see the other faces
    """
    def __init__(self, conv, session, *, inner = None, inner_families = None, inner_name = None, ** kwargs):
        self.inner_options  = dict(inner or {})
        self.inner_families = [check_spec(spec) for spec in inner_families or ()]
        self.inner_name     = inner_name if getattr(conv, 'is_inner', False) else None
        # no lens in an inner conversation : they would write the cards of its parent about the conversation
        if getattr(conv, 'is_inner', False): kwargs.update(lenses = None)
        super().__init__(conv, session, ** kwargs)

    @property
    def is_inner(self):
        return bool(getattr(self.conv, 'is_inner', False))

    @property
    def inner_family(self):
        """ The family of the root of the inner conversation (`None` : not an inner conversation, or an inner
            conversation without family) """
        return self.families.get(INNER_PASS, None) if self.is_inner else None

    ##############################
    #      Extension points      #
    ##############################

    def pass_families(self):
        """ The families of the inner conversations : owned by no pass of a parent (keys `inner:{name}`) — in an inner
            conversation, its own root owned by its pass (`INNER_PASS`), the other families hidden """
        families = super().pass_families()
        own = self._inner_family_name() if self.is_inner else None
        for spec in self.inner_families:
            if spec['name'] == own: continue
            families[FAMILY_PREFIX + spec['name']] = family_of_spec(spec)
        if own is not None:
            spec = next((spec for spec in self.inner_families if spec['name'] == own), {'name' : own})
            families[INNER_PASS] = family_of_spec(spec).root_family(inner_root(own, self.inner_name or self.conv.inner_id))
        return families

    def main_pass(self):
        """ In an inner conversation : its pass writes its root only, with its texts (`None` : an inner conversation
            without family writes nothing) """
        overrides = super().main_pass()
        if overrides is None or not self.is_inner: return overrides
        family = self.inner_family
        if family is None: return None
        options = dict(self.inner_options)
        return {
            ** overrides, 'tools' : INNER_TOOLS, ** options, 'template' : options.get('template', None) or INNER_TASK,
            'family' : family
        }

    def writing_held(self):
        """ Whether the pass of the inner conversation waits for its name : an inner conversation with a family, without
            name, its session open """
        if not self.is_inner or self.inner_name or self.inner_family is None: return False
        return self.session is not None and not self.session.is_closed

    def _next_pass(self):
        """ No pass while the inner conversation waits for its name (its units stay queued) """
        if self.writing_held(): return None
        return super()._next_pass()

    def on_session_close(self, session):
        """ The units of an inner conversation held for its name are written at the close of its session (under its id
            when it still has none) """
        super().on_session_close(session)
        if self.is_inner and getattr(self, '_queue', None) and self.scheduler is not None: self.scheduler.pump()

    def theme_blocked(self, name):
        """ The cards of the families of the inner conversations are rethemed by their inner conversation only, an inner
            conversation rethemes its own """
        if super().theme_blocked(name): return True
        if self.is_inner:
            family = self.inner_family
            return family is None or not family.contains(name)
        return any(key.startswith(FAMILY_PREFIX) and family.contains(name) for key, family in self.families.items())

    def reorganize_blocked(self, name):
        """ An inner conversation reorganizes nothing : its cards are about its own work """
        return self.is_inner or super().reorganize_blocked(name)

    def index_state(self, state):
        """ The cards of the families standing by a single entry never listed one by one """
        state = super().index_state(state)
        names = [name for name in state.cards if any(self._is_indexed(spec, name) for spec in self._indexed_families())]
        if not names: return state
        state = state.copy()
        for name in names: del state.cards[name]
        return state

    def index_extras(self, turn):
        """ One entry per family standing by its label """
        extras = super().index_extras(turn)
        specs  = self._indexed_families()
        if not specs: return extras
        texts, state = render.get_texts(self.text_lang), self.readable_state(self.store.state)
        for spec in specs:
            label = get_translation(spec[INDEX_KEY], self.text_lang)
            line  = render.index_line(label, self._family_roots(spec, state), texts, lang = self.text_lang, tz = self.tz)
            if line: extras = extras + [(label, line)]
        return extras

    def read_special(self, turn, name):
        """ `read('{label}')` : the listing of a family standing by its label (a card of this name comes first) """
        special = super().read_special(turn, name)
        if special is not None: return special
        key  = normalize(str(name))
        spec = next((spec for spec in self._indexed_families() if key in _labels(spec)), None)
        if spec is None: return None
        state = self.readable_state(self.store.state)
        if slugify(name) in state.cards: return None
        text, shown = render.listing(
            self._family_roots(spec, state), render.get_texts(self.text_lang), generic = _texts_of(spec.get('description', None)),
            count = self.token_counter().count_text, max_tokens = LISTING_TOKENS
        )
        if self.provenance_tracked():
            self.record_rendered('read', [item for card in shown for item in provenance(self.store, card.name, card.lines[: 1])])
        return FOUND, text

    def _indexed_families(self):
        return [spec for spec in self.inner_families if spec.get(INDEX_KEY, None)]

    def _is_indexed(self, spec, name):
        """ Whether the entry of the family `spec` stands for the card `name` (never for those of the inner conversation
            itself) """
        own = self.inner_family
        return name.startswith(spec['name'] + '-') and (own is None or not own.contains(name))

    def _family_roots(self, spec, state):
        return [card for name, card in state.cards.items() if card.parent is None and self._is_indexed(spec, name)]

    def get_config(self):
        return {
            ** super().get_config(),
            ** ({'inner' : dict(self.inner_options)} if self.inner_options else {}),
            ** ({'inner_families' : [dict(spec) for spec in self.inner_families]} if self.inner_families else {}),
            ** ({'inner_name' : self.inner_name} if self.inner_name else {})
        }

    def _inner_family_name(self):
        """ The name of the family of the inner conversation (its policy), `None` : none """
        family = (getattr(self.conv, 'policy', None) or {}).get('family', None)
        return family if isinstance(family, str) and family else None

    @classmethod
    def declared_kwargs(cls, kwargs, conv):
        """ `kwargs` with the families of the inner conversations declared to the agent of `conv` (`inner_families`) """
        kwargs = super().declared_kwargs(kwargs, conv)
        families = declared_families(getattr(conv, 'directory', None))
        if families: kwargs = {** kwargs, 'inner_families' : families}
        if getattr(conv, 'is_inner', False) and getattr(conv, 'name', None):
            kwargs = {** kwargs, 'inner_name' : conv.name}
        return kwargs

    @classmethod
    def declare_families(cls, directory, families):
        """ Declares the families of the inner conversations of the tools of a turn to the agent `directory` (see
            `families.py`) """
        changed = super().declare_families(directory, families)
        return declare_families(directory, families) or changed

    @classmethod
    def release_directory(cls, directory):
        """ Forgets the families of the inner conversations of the agent `directory` """
        release_families(directory)
        super().release_directory(directory)

def inner_root(family, inner_id):
    """ The root of the cards of the inner conversation `label` in the family `family` : `{family}-{slug of the
        label}` (the slug of the inner conversation as is when it starts with `{family}-`) """
    slug = slugify(inner_id)
    return slug if slug.startswith(family + '-') else '{}-{}'.format(family, slug)

def inner_root_of(family, inner):
    """ The root of the cards of the inner conversation `inner` in the family `family` : its name, else its id
        (`inner_root`) """
    return inner_root(family, getattr(inner, 'name', None) or inner.inner_id)

def family_of_spec(spec):
    """ The `CardFamily` of several roots of a family of the inner conversations """
    return CardFamily(** {** {key : value for key, value in spec.items() if key != INDEX_KEY}, 'roots' : True})

def _texts_of(value):
    """ The texts of a `str` or `{lang : text}` in every language """
    if value is None: return ()
    return tuple(value.values()) if isinstance(value, dict) else (str(value), )

def _labels(spec):
    """ The names `read` answers with the listing of the family `spec` : its label in every language, its name """
    return {normalize(text) for text in (* _texts_of(spec[INDEX_KEY]), spec['name'])}
