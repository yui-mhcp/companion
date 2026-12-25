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

""" The documents pass (`cards/documents/writer.py`) : its scope per document (its root and sub-cards only, never
another document), its toolkit (the passages `P1…` as evidence with their own messages, the root of the document
imposed — its kind, its description starting with the title —, the names of its cards up to `name_length`, no warning
of a date relative to the unit), its context (the block of the document and its outline, the root and every sub-card
shown, the nearest to the unit first, the passages as the excerpt, the budget) and its prompt version """

import numpy as np
import pytest

from models.nlu.memory.cards import Card, CardStore, Grouping, card_cap
from models.nlu.memory.cards.documents import DOCUMENT_KIND, DocToolkit, owner_title, root_description, short_title, title_prefix
from models.nlu.memory.cards.tools.write import Write
from models.nlu.memory.cards.documents.prompts import EVIDENCE_MESSAGES, HEADER, PARTS
from models.nlu.memory.cards.scope import OWNED
from models.nlu.memory.cards.writer.writer import trim_index

from ._helpers import FAMILY, ROOT, T, document, half_tokens, units, writer
from .._helpers import CharCounter, errors, indexed, run, text

def _store(* cards):
    store = CardStore(None)
    if cards: store.seed([{'name' : c.name, 'kind' : c.kind, 'description' : c.description, 'content' : c.content} for c in cards])
    return store

def test_the_short_title_of_a_document():
    assert short_title('Rapport annuel') == 'Rapport annuel'
    title = 'Partially-Local Federated Learning for Speech Recognition in Context'
    short = short_title(title)
    assert len(short) <= 41 and short.endswith('…') and title.startswith(short[:-1]) and title[len(short) - 1] == ' '
    assert short_title('x' * 60) == 'x' * 40 + '…'
    assert owner_title(title, 'fr') == title_prefix(short, 'fr')

def test_the_root_description():
    assert root_description('Rapport', None, 'fr') == title_prefix('Rapport', 'fr')
    assert root_description('Rapport', 'un rapport sur les ventes', 'fr') == '{} : un rapport sur les ventes'.format(title_prefix('Rapport', 'fr'))
    assert root_description('Rapport', '« Rapport » : les ventes', 'fr') == root_description('Rapport', 'les ventes', 'fr')
    assert root_description('Rapport', 'Rapport — les ventes', 'en') == '"Rapport": les ventes'

def test_the_scope_of_a_unit():
    pass_   = writer()
    scope   = pass_.unit_scope(ROOT, 'Rapport annuel', 'fr')
    assert scope.writable(ROOT) and scope.writable(ROOT + '-methode') and not scope.writable('doc-autre')
    assert not scope.writable('nausicaa') and scope.family.cap == FAMILY.cap and scope.family.kind == DOCUMENT_KIND
    with pytest.raises(ValueError): FAMILY.root_family('nausicaa')
    with pytest.raises(ValueError): writer(family = 'nausicaa')

def test_the_cap_of_the_roots():
    root, sub = Card(ROOT, version = 1), Card(ROOT + '-methode', parent = ROOT, version = 1)
    assert FAMILY.is_root(root) and not FAMILY.is_root(sub) and not FAMILY.is_root(Card('doc', version = 1))
    assert card_cap(sub) == card_cap(Card('nausicaa')) and card_cap(sub) is not None

def _toolkit(store = None, unit = None):
    pass_   = writer()
    unit    = unit or units()[0]
    context = pass_.context(unit, store or _store())
    return pass_.toolkit(context), context

def test_the_toolkit():
    api, context = _toolkit(_store(Card('doc-autre', kind = 'document', description = 'x', content = '- x')))
    assert isinstance(api, DocToolkit) and list(api.bindings()) == ['P{}'.format(i) for i in range(1, len(context.unit.passages) + 1)]

    round_ = run(api, '\n'.join([
        '# P1 : le sujet → racine',
        'write("{}", "un rapport", "- Le rapport parle des ventes. #sujet", evidence=[P1])'.format(ROOT),
        'edit("doc-autre", old=None, new="- Une ligne.", evidence=[P1])',
        'write("{}-un-theme-long-valide", "x", "- y", evidence=[P2])'.format(ROOT),
        'write("{}-{}", "x", "- y", evidence=[P2])'.format(ROOT, 'x' * 60),
        'edit("{}", old=None, new="- Hier, la direction a changé.", evidence=[])'.format(ROOT),
    ]))
    root = api.state.cards[ROOT]
    assert root.kind == DOCUMENT_KIND and root.description == root_description('Rapport annuel', 'un rapport', 'fr')
    assert root.lines == ['- Le rapport parle des ventes. #{}-sujet'.format(ROOT)]
    assert [op.error for op in api.operations] == [None, OWNED, None, 'bad_slug', 'missing_evidence']
    # the rule of a name is told : the slug under its parent, its limit and its length
    long_name = '{}-{}'.format(ROOT, 'x' * 60)
    assert errors(round_)[1].endswith(text(
        Write.messages['bad_slug'], name = long_name, parent = ROOT, slug = 'x' * 60, max = api.slug_length, length = 60
    ))
    assert errors(round_)[-1].endswith(text(EVIDENCE_MESSAGES['missing_evidence']))
    assert api.operations[0].messages == ['{}/p1'.format(context.unit.sha)]

def test_no_warning_of_a_relative_date():
    api, _ = _toolkit()
    run(api, 'write("{}", "x", "- Hier, la direction a changé. #sujet", evidence=[P1])'.format(ROOT))
    round_ = run(api, '# revue\nedit("{}", old=None, new="- Demain, une réunion. #sujet", evidence=[P1])'.format(ROOT))
    from models.nlu.memory.cards.writer.review import check_round
    assert check_round(round_, api.prompts, today = None, relative = False) == []
    assert check_round(round_, api.prompts, today = None)                     # the conversations are warned

def test_the_context():
    doc   = document(6)
    first, second = units(doc, unit_tokens = half_tokens(doc))
    store = _store(
        Card(ROOT, kind = 'document', description = '« Rapport annuel »', content = '- a\n- Methode : fiche doc-rapport-methode.'),
        Card('doc-autre', kind = 'document', description = 'autre', content = '- secret')
    )
    store.seed([{'name' : ROOT + '-methode', 'description' : 'methode', 'content' : '- m', 'updated' : 10.}])
    store.seed([{'name' : ROOT + '-auteurs', 'description' : 'auteurs', 'content' : '- au', 'updated' : 20.}])
    pass_   = writer()
    context = pass_.context(second, store)
    assert context.shown == [ROOT, ROOT + '-auteurs', ROOT + '-methode']           # the most recent sub-card first
    assert 'doc-autre' not in context.index and 'doc-autre' not in context.cards and 'secret' not in context.cards
    assert context.excerpt == second.excerpt() and context.agenda == ''

    header = text(HEADER, title = 'Rapport annuel', pages = text(PARTS['pages'], n = 2), language = text(PARTS['language'], language = 'anglais'),
                  k = 2, n = 2, position = text(PARTS['position'], position = '{}, {}'.format(text(PARTS['page'], page = 2), text(PARTS['sections'], sections = '2. Results'))))
    assert context.blocks['document'].text == header
    assert context.blocks['outline'].text == '- 1. Intro\n- 2. Results'

    kwargs = pass_.prompt_kwargs(context)
    assert kwargs['writer_document'] == header and kwargs['writer_family'] == ROOT and 'DOCS' in kwargs['system']

    # over budget : the sub-cards dropped from the last one, then the outline
    budget  = CharCounter().count_text(pass_.context(second, store).excerpt) + 700
    trimmed = pass_.context(second, store, budget = budget, counter = CharCounter())
    assert trimmed.shown[0] == ROOT and trimmed.trimmed.get('cards') and trimmed.trimmed.get('outline')

class _PassageEmbedder:
    """ One axis per word of the passages of `document` (`word0`…) """
    def embed(self, texts, ** kwargs):
        return np.asarray([[float('word{}'.format(i) in t) + 1e-3 for i in range(6)] for t in texts], dtype = 'float32')

def test_the_sub_cards_nearest_to_the_unit_are_shown_first():
    """ The units of a document share its time : the sub-cards are shown by their nearness to the passages of the unit
        (a card without embedded line first), the farthest dropped by the budget — never by their name """
    doc   = document(6)
    first, second = units(doc, unit_tokens = half_tokens(doc))
    store = _store(Card(ROOT, kind = 'document', description = 'x', content = '- a'))
    for name, word in (('auteurs', 'word0'), ('methode', 'word1'), ('zeta', 'word4')):
        store.seed([{'name' : '{}-{}'.format(ROOT, name), 'description' : name, 'content' : '- {} {}.'.format(name, word), 'parent' : ROOT}], t = T)
    embedder = indexed(store, _PassageEmbedder())
    store.seed([{'name' : ROOT + '-nouveau', 'description' : 'nouveau', 'content' : '- Pas encore embeddée.', 'parent' : ROOT}], t = T)
    pass_   = writer()
    context = pass_.context(second, store, embedder = embedder)
    assert context.shown == [ROOT, ROOT + '-nouveau', ROOT + '-zeta', ROOT + '-auteurs', ROOT + '-methode']
    # its index trimmed in the same order (over budget : the farthest entries omitted first)
    assert context.index_order == context.shown[1 :]
    index, omitted = trim_index(pass_.index_cards(context), [], context.prompts, 160, CharCounter().count_text, order = context.index_order)
    assert omitted and 'zeta' in index and 'methode' not in index
    assert index.endswith(context.prompts.message('index_omitted_other', n = omitted))
    # without embedder : the most recently updated, then by name
    assert pass_.context(second, store).shown[1 :] == [ROOT + '-auteurs', ROOT + '-methode', ROOT + '-nouveau', ROOT + '-zeta']

def test_a_long_sub_card_is_shown_by_its_view():
    """ A sub-card longer than `view_tokens` : its view (without embedder : its first and last lines), the root whole """
    doc   = document(6)
    first, _ = units(doc, unit_tokens = half_tokens(doc))
    lines = ['- Ligne {} de la methode du rapport.'.format(i) for i in range(10)]
    store = _store(Card(ROOT, kind = 'document', description = 'x', content = '\n'.join(lines)))
    store.seed([{'name' : ROOT + '-methode', 'description' : 'methode', 'content' : '\n'.join(lines), 'parent' : ROOT}])
    pass_   = writer(view_tokens = 120)
    context = pass_.context(first, store, counter = CharCounter())
    assert list(context.partial) == [ROOT + '-methode'] and lines[5] not in context.rendered[ROOT + '-methode']
    assert lines[5] in context.rendered[ROOT] and pass_.toolkit(context).partial == {ROOT + '-methode'}

def test_the_prompt_version():
    pass_   = writer()
    prompts = pass_.get_prompts('fr', 'Totoro')
    assert pass_.prompt_version(prompts, 'Totoro') == writer().prompt_version(prompts, 'Totoro')
    assert pass_.prompt_version(prompts, 'Totoro') != writer(name_length = 40).prompt_version(prompts, 'Totoro')
    assert pass_.prompt_version(prompts, 'Totoro') != writer(template = None).prompt_version(writer(template = None).get_prompts('fr', 'Totoro'), 'Totoro')

def test_the_commit_groups_the_root_by_its_cap():
    """ The root of a document over its cap : its largest theme grouped into a sub-card owned by the title """
    pass_   = writer()
    store   = _store()
    api, context = _toolkit(store)
    lines   = '\n'.join('- La ligne {} du thème méthode, assez longue pour peser. #methode'.format(i) for i in range(8))
    run(api, 'write("{}", "un rapport", """{}\n- Le sujet. #sujet""", evidence=[P1])'.format(ROOT, lines))
    owner   = title_prefix('Rapport annuel', 'fr')
    rejected, grouped = store.commit(
        api.operations, unit = 'u1', t = 1., base = context.state, prompts = context.prompts, scope = context.scope,
        grouping = Grouping(count = CharCounter().count_text, cap = lambda card: 300 if card.name == ROOT else None,
                            owner = lambda root: owner if root == ROOT else None)
    )
    assert rejected == [] and [g['target'] for g in grouped] == [ROOT + '-methode']
    sub = store.get(ROOT + '-methode')
    assert sub.parent == ROOT and sub.description.startswith(owner) and len(sub.lines) == 8
