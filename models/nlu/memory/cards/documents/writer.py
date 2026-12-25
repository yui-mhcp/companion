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
    `DocumentWriter` : the **documents pass** — a `CardWriter` (the same `infer`, the same review loop, the same
    commit and grouping) reading a document unit by unit (`units.DocumentUnit`) and keeping its reading cards. It
    differs from the passes of the conversations by :
        - its **scope, per document** : the pass owns the family `doc` of several roots (`CardFamily(roots =
          True)` : the main pass and the lenses never see it), and a unit writes only in the root `doc-<slug>` of
          its document and its sub-cards `doc-<slug>-…` (`unit_scope`, the `owned` rejections in the toolkit and
          at the commit) — it never sees another document, nor the cards of the conversations ;
        - the **root** of a document : created at its first need (`kind = document`), its description starting
          with the title of the document — imposed by the code (`DocToolkit.apply`, `root_description`) : the
          writer writes the rest, the name of the file is never shown to it ;
        - its **context** : the block of the document (its title, pages, language, the position of the unit) and
          its outline when it has one (dropped first when over budget), then the root and every sub-card shown, the
          nearest to the passages of the unit first (with an embedder : the score of their best line, a sub-card
          without embedded line first — written since the last embedding —, then the most recently updated : the
          units of a document share its time) — `fit` drops the last ones, and keeps its index in the same order —, a
          sub-card longer than `view_tokens` by its view, its lines nearest to the passages of the unit (see
          `store/views.py`) ; the excerpt is the passages of the unit (`[P3] (p. 4 · 2. Methods) …`) ;
        - its **toolkit** (`DocToolkit`) : the passages `P1…` as evidence (their own messages), `write` / `edit`
          only, the names of its cards up to `name_length` characters (the prefix `doc-<slug>-` takes up to 24),
          no warning of the dates relative to « today » (a document reports its own times) nor of the tense
          (`today = None`), a cut block resumed after its last `# Pn` comment ;
        - its texts : `prompts.DOCUMENT_TEMPLATE` by default (a `template` of the prompt templates replaces them).
    Its key on a unit : `doc:{sha}/{k}~{name}` (`pass_key`).
"""

import logging

from utils.translation import Translation, get_translation
from ..writer.prompts import get_prompts
from ..render import render_card, render_index
from ..scope import CardScope
from ..writer.toolkit import CardToolkit
from ..writer.writer import CardWriter, ContextBlock, WriterContext
from .prompts import DOCUMENT_TEMPLATE, EVIDENCE_MESSAGES, HEADER, PARTS, language_name

logger = logging.getLogger(__name__)

# the name of the pass, and its tools
DOCUMENTS_PASS  = 'documents'
DOCUMENT_TOOLS  = ('write', 'edit')

# the kind of the root of a document
DOCUMENT_KIND   = 'document'

# the longest name of a card of a document
NAME_LENGTH     = 64

# the longest title of a document as the owner of its sub-cards (in their default description)
OWNER_LENGTH    = 40

# the title of a document as the start of a description, and a description after it
_TITLE      = Translation(fr = '« {title} »', en = '"{title}"')
_DESCRIBED  = Translation(fr = '{prefix} : {text}', en = '{prefix}: {text}')

def title_prefix(title, lang):
    """ The start of the description of the root of a document : its title, quoted """
    return get_translation(_TITLE, lang).format(title = title)

def short_title(title, max_length = OWNER_LENGTH):
    """ `title` within `max_length` characters : cut after a whole word, then « … » """
    title = ' '.join(str(title or '').split())
    if len(title) <= max_length: return title
    cut = title[: max_length + 1].rsplit(' ', 1)[0] if ' ' in title[: max_length + 1] else title[: max_length]
    return cut.rstrip(' ,;:.—–-') + '…'

def owner_title(title, lang):
    """ The owner of the sub-cards of a document in their default description : its short title, quoted """
    return title_prefix(short_title(title), lang)

def root_description(title, text, lang):
    """ The description of the root of a document : its title (quoted), then what the writer wrote (its own copy of
        the title dropped) """
    prefix = title_prefix(title, lang)
    text   = (text or '').strip()
    for start in (prefix, title):
        if start and text.lower().startswith(start.lower()): text = text[len(start) :].lstrip(' :—–-,')
    return get_translation(_DESCRIBED, lang).format(prefix = prefix, text = text) if text else prefix

class DocToolkit(CardToolkit):
    """ The toolkit of the documents pass (see the module docstring) : `root` / `title` : the root and the title of
        the document of the unit """
    messages    = {** CardToolkit.messages, ** EVIDENCE_MESSAGES}
    ref_prefix  = 'P'
    relative_dates  = False

    def __init__(self, * args, root, title, name_length = NAME_LENGTH, ** kwargs):
        self.root_name  = root
        self.title      = title
        self.name_length    = name_length
        super().__init__(* args, ** kwargs)

    def unit_refs(self, unit):
        """ The passages `P1…` of the unit """
        return unit.refs()

    def apply(self, op):
        """ The root of the document : `kind = document`, its description starting with its title """
        data = op.data or {}
        if data.get('name', None) == self.root_name:
            if op.op == 'write': data['kind'] = DOCUMENT_KIND
            if data.get('description', None) is not None or op.op == 'write':
                data['description'] = root_description(self.title, data.get('description', None), self.lang)
        return super().apply(op)

class DocumentWriter(CardWriter):
    """
        Arguments :
            - family    : the `CardFamily` of several roots owned by the pass (the namespace `doc`, the cap of a
                          root, see `CardFamily.roots`)
            - name      : the name of the pass
            - template  : its texts (a task of the prompt templates, or `{key : {lang : text}}`), `None` : the
                          default ones (`prompts.DOCUMENT_TEMPLATE`)
            - name_length   : the longest name of one of its cards
            - kwargs    : see `CardWriter` (`max_new_tokens`, `max_rounds`, `hidden` : the families of the other
                          passes, ...)
    """
    def __init__(self, *, family, name = DOCUMENTS_PASS, template = None, name_length = NAME_LENGTH, tools = DOCUMENT_TOOLS,
                 ** kwargs):
        super().__init__(name = name, template = template, family = family, tools = tools, ** kwargs)
        if not self.family.roots: raise ValueError('The documents pass owns a family of several roots, got {}'.format(self.family))
        self.name_length    = name_length

    def __repr__(self):
        return '<DocumentWriter {} family={} max_rounds={}>'.format(self.name, self.family.name, self.max_rounds)

    def prompts_for(self, lang, agent, kind = None):
        return get_prompts(lang, agent = agent, template = self.template if self.template is not None else DOCUMENT_TEMPLATE)

    def describe(self):
        return {
            ** super().describe(), 'documents' : {
                'header' : HEADER.to_dict(), 'parts' : {k : v.to_dict() for k, v in PARTS.items()},
                'title' : _TITLE.to_dict(), 'described' : _DESCRIBED.to_dict(), 'name_length' : self.name_length
            }
        }

    def prompt_version(self, prompts, agent = None):
        return self.digest({
            ** prompts.parts(), 'card_tools' : DocToolkit.describe(self.tools), 'agent_name' : self.agent_name or agent,
            ** self.describe()
        })

    ##############################
    #           Scope            #
    ##############################

    def unit_scope(self, root, title = None, lang = 'fr'):
        """ The `CardScope` of a unit of the document whose root is `root` : the root and its sub-cards, the families
            of the other passes hidden """
        family = self.family.root_family(
            root, kind = DOCUMENT_KIND, description = _braces(title_prefix(title, lang)) if title else None
        )
        return CardScope(family = family, hidden = self.hidden)

    def unit_base(self, unit, store, user_name, prompts):
        """ The state the pass works on for `unit` (`CardScope.snapshot` of its scope) """
        return self.unit_scope(unit.root, unit.title, prompts.lang).snapshot(store, user_name, prompts)

    ##############################
    #          Context           #
    ##############################

    def context(self, unit, store, *, embedder = None, shown = None, budget = None, counter = None):
        """ The `WriterContext` of `unit` : the root and every sub-card of its document shown (the nearest to its passages
            first, see `order` : `fit` drops the last ones), its blocks, its passages as the excerpt """
        prompts = self.get_prompts(unit.lang, unit.agent)
        user    = prompts.message('default_user')
        scope   = self.unit_scope(unit.root, unit.title, prompts.lang)
        state   = scope.snapshot(store, user, prompts)
        root    = unit.root
        subs    = self.order(unit, store, [c for c in state.cards.values() if c.name != root and scope.writable(c.name)], embedder)
        names   = [root] + [c.name for c in subs]
        views   = self.viewer(unit, store, state, prompts, embedder = embedder, counter = counter or self._counter)

        rendered, partial = {}, {}
        for name in names:
            card = state.cards[name]
            view = views(card) if name != root else None
            if view is not None and len(view) < len(card.lines): partial[name] = len(card.lines) - len(view)
            else: view = None
            rendered[name] = render_card(card, prompts, tz = unit.tz, with_date = False, view = view)
        context = WriterContext(
            unit    = unit,
            state   = state,
            shown   = names,
            rendered    = rendered,
            partial = partial,
            index_order = [c.name for c in subs],
            prompts = prompts,
            user_name   = user,
            agent   = self.get_agent(unit.agent),
            index   = render_index(subs, prompts),
            agenda  = '',
            excerpt = unit.excerpt(),
            scope   = scope,
            blocks  = {block.name : block for block in self.blocks(unit, store, state, prompts)}
        )
        return self.fit(context, budget, counter or self._counter) if budget is not None else context

    def order(self, unit, store, cards, embedder = None):
        """ `cards` (the sub-cards of the document) in the order they are shown : the nearest to the passages of `unit`
            first (the score of their best line, `Unit.query_vectors`), a card without embedded line before them, then
            the most recently updated, then by name — without embedder : the most recently updated first """
        queries = unit.query_vectors(embedder) if embedder is not None and cards and unit.queries() else None
        scores  = store.line_scores(queries, cards) if queries is not None else {}
        best    = {name : max(score for _, _, score in lines) for name, lines in scores.items() if lines}
        if queries is None: return sorted(cards, key = lambda c: (-(c.updated or 0.), c.name))
        return sorted(cards, key = lambda c: (c.name in best, -best.get(c.name, 0.), -(c.updated or 0.), c.name))

    def index_cards(self, context):
        """ The sub-cards of the document (its root is always shown) """
        root = context.unit.root
        return [c for c in context.state.cards.values() if c.name != root and context.scope.writable(c.name)]

    def blocks(self, unit, store, state, prompts, ** kwargs):
        """ The document (its title, pages, language, the position of the unit), then its outline (dropped when over
            budget) """
        lang  = prompts.lang
        part  = lambda key, ** kwargs: get_translation(PARTS[key], lang).format(** kwargs)
        pages = sorted({p.page for p in unit.passages if p.page})
        sections = list(dict.fromkeys(p.section for p in unit.passages if p.section))
        position = []
        if pages:
            position.append(part('page_range', first = pages[0], last = pages[-1]) if pages[0] != pages[-1] else part('page', page = pages[0]))
        if sections: position.append(part('sections', sections = ' · '.join(sections)))
        language = language_name(unit.language, lang)
        header = get_translation(HEADER, lang).format(
            title   = unit.title,
            pages   = part('pages', n = unit.pages) if unit.pages else '',
            language    = part('language', language = language) if language else '',
            k = unit.k, n = unit.n,
            position    = part('position', position = ', '.join(position)) if position else ''
        )
        outline = '\n'.join('{}- {}'.format('  ' * (int(level) - 1), title) for level, title, _ in unit.outline)
        return [
            ContextBlock('document', header),
            ContextBlock('outline', outline, trim = (lambda: '') if outline else None, trim_key = 'outline')
        ]

    def toolkit(self, context):
        unit = context.unit
        return DocToolkit(
            context.state, unit, shown = context.shown, prompts = context.prompts, agent = context.agent,
            max_rounds = self.max_rounds, today = None, diff_context = self.diff_context, scope = context.scope,
            tools = self.tools, root = unit.root, title = unit.title, name_length = self.name_length,
            partial = context.partial, slug_length = self.slug_length
        )

    def get_config(self):
        return {** super().get_config(), 'name_length' : self.name_length}

def _braces(text):
    """ `text` as a `str.format` template rendering itself (the description of a family is formatted) """
    return text.replace('{', '{{').replace('}', '}}')

def write_unit(writer, unit, store, model, slot, *, raises = True, embedder = None):
    """ The job of a unit (a worker, or the thread of `open`) : its `WriteResult`, the slot finished whatever happens
        (`raises = False` : a failure is logged, `None`) """
    result = None
    try:
        result = writer.write(unit, store, model = model, embedder = embedder)
        return result
    except Exception:
        if raises: raise
        logger.error('[cards] The documents pass of the unit {} failed'.format(unit.id), exc_info = True)
        return None
    finally:
        slot.finish(result)
