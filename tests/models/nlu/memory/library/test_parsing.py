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

""" The analysis of a document (`library/parsing.py`) : the front page kept as text, the headings of the outline (numbered,
named, by their size) and the sections of the passages, the page headers dropped, the short fragments merged and the long
paragraphs split, the bibliography ending a document, the title (metadata, first heading, name of the file), the language,
and the analysis of a real file (text, markdown) """

from models.nlu.memory.library import DocumentText, build_document, detect_language, document_title, parse_file
from models.nlu.memory.library.parsing import PASSAGE_MAX, bibliography_start, is_reference, split_long

BODY    = 10.

def _para(text, page = 0, size = BODY, ** kwargs):
    return {'text' : text, 'page' : page, 'font_size' : size, ** kwargs}

SENTENCE = 'The method is evaluated on a large corpus of documents from many sources.'

def _pdf():
    return [
        _para('Partially-Local Learning for Devices', size = 18.),
        _para('Anna Martin, Pazu Durand', size = 12.),
        _para('Abstract', size = 11.),
        _para(' '.join([SENTENCE] * 4)),
        _para('Header of the page', is_header = True),
        _para('1. Introduction', size = 11.),
        _para(' '.join([SENTENCE] * 5)),
        _para('2. Methods', page = 1, size = 11.),
        _para('A short fragment'),
        _para('that continues here.'),
        _para(' '.join([SENTENCE] * 40), page = 1)
    ]

def test_the_front_page_and_the_outline():
    document = build_document(_pdf(), sha = 'abc', name = 'icassp 2027 - pfl.pdf')
    texts    = [p.text for p in document.passages]

    # the front page stays text (the title, the authors, `Abstract` : no structural heading before them)
    assert texts[0].startswith('Partially-Local Learning for Devices Anna Martin')
    assert document.outline == [(1, '1. Introduction', 1), (1, '2. Methods', 2)]
    assert [p.section for p in document.passages][-1] == '2. Methods' and document.passages[0].section is None
    assert not any('Header of the page' in text for text in texts)
    assert document.pages == 2 and [p.index for p in document.passages] == list(range(1, len(texts) + 1))

    # the fragments merged, the long paragraph split at its sentences
    assert any('A short fragment that continues here.' in text for text in texts)
    assert all(len(text) <= PASSAGE_MAX for text in texts) and len([p for p in document.passages if p.page == 2 and p.text.startswith(SENTENCE)]) >= 2

def test_the_title_of_a_front_page_in_capitals():
    paragraphs = [
        _para('PARTIALLY-LOCAL FEDERATED LEARNING FOR MOTOR IMAGERY', size = 12.),
        _para('IN MULTI-DEVICE CONTEXT', size = 12.),
        _para('Anna Martin, Pazu Durand', size = 12.),
        _para('ABSTRACT', size = 10.),
        _para(' '.join([SENTENCE] * 4))
    ]
    title = build_document(paragraphs, sha = 'abc', name = 'icassp 2027 - pfl.pdf').title
    assert title == 'Partially-Local Federated Learning for Motor Imagery in Multi-Device Context'

def test_the_title():
    assert build_document(_pdf(), sha = 'abc', name = 'icassp 2027 - pfl.pdf').title == 'Partially-Local Learning for Devices'
    assert document_title('Digital Mirrors', 'Other', 'x.pdf') == 'Digital Mirrors'
    assert document_title('Microsoft Word - rapport.docx', None, 'rapport.docx') == 'rapport'
    assert document_title('Untitled', 'Le grand titre', 'x.pdf') == 'Le grand titre'
    assert document_title(None, None, 'Histoire de la crimino - lexique.docx') == 'Histoire de la crimino - lexique'

def test_the_bibliography():
    refs     = ['[{}] Fox, J. et al. Proceedings of the conference, vol. 3, pp. {} (2020).'.format(i, i) for i in range(1, 7)]
    document = build_document([_para(SENTENCE * 3) for _ in range(6)] + [_para(ref) for ref in refs], sha = 'abc', name = 'a.pdf')
    assert is_reference(refs[0]) and not is_reference(SENTENCE)
    assert document.bibliography is not None and len(document.read_passages) < len(document.passages)
    assert bibliography_start(document.passages[: 3]) == 3

def test_split_long_keeps_whole_sentences():
    chunks = split_long(' '.join([SENTENCE] * 50), max_chars = 300)
    assert all(len(chunk) <= 300 for chunk in chunks) and all(chunk.endswith('.') for chunk in chunks)

def test_the_language():
    assert detect_language('Le chat est sur la table et les enfants sont dans le jardin pour la journée.') == 'fr'
    assert detect_language('The cat is on the table and the children are in the garden for the day.') == 'en'
    assert detect_language('42 3.14') is None

def test_round_trip():
    document = build_document(_pdf(), sha = 'abc', name = 'a.pdf')
    assert DocumentText.from_dict(document.to_dict()) == document

def test_parse_a_text_and_a_markdown_file(tmp_path):
    txt = tmp_path / 'notes de cours.txt'
    txt.write_text('\n\n'.join(['Premier paragraphe des notes, assez long pour rester seul dans son passage.'] * 3), encoding = 'utf-8')
    document = parse_file(str(txt), sha = 'abc')
    assert document.title == 'notes de cours' and len(document.passages) >= 1 and document.pages is None

    md = tmp_path / 'guide.md'
    md.write_text('# Le guide\n\nIntroduction du guide.\n\n## Usage\n\nOn lance la commande.\n', encoding = 'utf-8')
    document = parse_file(str(md), sha = 'def')
    assert document.title == 'Le guide' and [title for _, title, _ in document.outline] == ['Le guide', 'Usage']
    assert document.passages[-1].section == 'Usage' and 'On lance la commande.' in document.passages[-1].text
