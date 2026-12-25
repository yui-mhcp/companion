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

from ..base import CardMemoryBase
from ..family import CardFamily
from ..themes import slugify
from .families import check_spec, declare_families, declared_families, release_families
from .prompts import INNER_TASK

# the pass owning the root of an inner conversation (its key in `CardMemoryBase.families`), the prefix of the keys of
# the families of the inner conversations in a parent (owned by none of its passes)
INNER_PASS      = 'inner'
FAMILY_PREFIX   = 'inner:'

# the tools of the pass of an inner conversation : the cards and the dates, never the agenda
INNER_TOOLS     = ('write', 'edit', 'before', 'after')

class CardMemoryInner(CardMemoryBase):
    """
        Arguments :
            - inner     : the writing pass of an inner conversation : `{template, ** CardWriter kwargs}` (`None` : the
                          defaults)
            - inner_families    : the families of the inner conversations of the agent (`[{name, kind, description, cap,
              name_bonus}]`, see `families.py`), given by `declared_kwargs`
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
    return CardFamily(** {** spec, 'roots' : True})
