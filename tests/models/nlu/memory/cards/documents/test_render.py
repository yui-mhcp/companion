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

""" What the agent reads of its documents (`cards/documents/render.py`) : the entry of the index, the listing (the
folders, the new documents, the largest folders collapsed beyond its budget), `open` (its metadata, its root, the
sub-cards its root does not name, a partial reading, a document beyond the limit), `search` and the notification — the
texts read from the code """

from models.nlu.memory.cards import Card
from models.nlu.memory.cards.documents import render
from models.nlu.memory.library import DISK, UPLOAD, Entry
from models.nlu.memory.utils import dates

from ._helpers import document
from .._helpers import T, TZ

FR = render.get_texts('fr')

def _entry(path, sha = 'a' * 64, origin = UPLOAD, user = 'anna'):
    return Entry(path = path, sha = sha, source = {'origin' : origin, 'user' : user if origin == UPLOAD else None}, t = T, first_t = T)

def test_the_index_line():
    assert render.index_line(0, 0, FR) is None
    assert render.index_line(3, 0, FR) == FR['index_line'].format(files = FR['files_many'].format(n = 3), new = '')
    assert render.index_line(3, 2, FR) == FR['index_line'].format(
        files = FR['files_many'].format(n = 3), new = FR['index_new'].format(new = FR['new_many'].format(n = 2))
    )

def test_the_listing():
    entries = [_entry('rapport.pdf', 'a'), _entry('projets/plan.md', 'b', DISK), _entry('projets/notes.txt', 'c', DISK), _entry('c1/x.txt', 'd')]
    pages   = {'a' : 12}.get
    text    = render.render_listing(entries, FR, pages = pages, is_new = lambda e: e.sha == 'a', lang = 'fr', tz = TZ)
    lines   = text.split('\n')
    day     = dates.format_human(T, 'day', 'fr', tz = TZ)
    assert lines[0] == FR['listing_title'].format(files = FR['files_many'].format(n = 4), new = FR['index_new'].format(new = FR['new_one'].format(n = 1)))
    assert lines[1] == FR['file'].format(name = 'rapport.pdf', pages = FR['pages'].format(n = 12), origin = FR['upload_by'].format(user = 'anna'), date = day, new = FR['new_tag'])
    assert lines[2] == '- c1/' and lines[4] == '- projets/'
    assert lines[5].startswith('  ' + FR['file'].format(name = 'notes.txt', pages = '', origin = FR['disk'], date = day, new = '')[: 12])

    # over budget : the largest folder collapsed first
    collapsed = render.render_listing(
        entries, FR, pages = pages, is_new = lambda e: e.sha == 'a', max_tokens = len(text) - 1, count = len, lang = 'fr', tz = TZ
    )
    assert FR['collapsed'].format(folder = 'projets', files = FR['files_many'].format(n = 2)) in collapsed and '- c1/' in collapsed

    # a folder, an empty one, none
    assert render.render_listing(entries, FR, folder = 'projets', lang = 'fr').split('\n')[0] == FR['folder_title'].format(folder = 'projets', files = FR['files_many'].format(n = 2))
    assert render.render_listing(entries, FR, folder = 'vide') == FR['folder_empty'].format(folder = 'vide')
    assert render.render_listing([], FR) == FR['listing_empty']

def test_open():
    entry = _entry('rapport.pdf')
    doc   = document()
    root  = Card('doc-rapport', kind = 'document', description = '« Rapport annuel » : un rapport', content = '- Une ligne. #doc-rapport-a\n- Methode : fiche doc-rapport-methode. #doc-rapport')
    subs  = [
        Card('doc-rapport-methode', parent = 'doc-rapport'), Card('doc-rapport-auteurs', parent = 'doc-rapport'),
        Card('doc-rapport-a', parent = 'doc-rapport'), Card('doc-rapport-metho', parent = 'doc-rapport')
    ]

    text = render.render_open(entry, FR, root = root, subcards = subs, document = doc, done = 3, total = 3, status = 'cards', lang = 'fr', tz = TZ)
    parts = text.split('\n\n')
    assert parts[0] == render.render_header(entry, FR, pages = 2, language = 'en', lang = 'fr', tz = TZ) and 'anglais' in parts[0]
    assert parts[1] == '### doc-rapport (document) — « Rapport annuel » : un rapport\n- Une ligne.\n- Methode : fiche doc-rapport-methode.'
    # named by a whole word only : neither by a theme (`#doc-rapport-a`) nor inside a longer name
    assert parts[2] == FR['subcards'].format(names = '`doc-rapport-auteurs`, `doc-rapport-a`, `doc-rapport-metho`')
    assert parts[3] == FR['searchable'].format(path = 'rapport.pdf')

    partial = render.render_open(entry, FR, root = None, document = doc, done = 1, total = 3, status = 'cards', lang = 'fr', tz = TZ)
    assert FR['no_cards'] in partial
    assert partial.endswith(FR['partial'].format(done = 1, total = 3, pages = FR['partial_pages'].format(done = 1, total = 2), path = 'rapport.pdf'))

    long = render.render_open(entry, FR, document = doc, status = 'search', lang = 'fr', tz = TZ)
    assert FR['outline'] + '\n- 1. Intro\n- 2. Results' in long and long.endswith(FR['too_long'].format(path = 'rapport.pdf'))
    assert render.render_open(entry, FR, document = None) == FR['unreadable'].format(path = 'rapport.pdf')

def test_search_and_notification():
    doc  = document()
    text = render.render_search('word1', [(doc.sha, doc.passages[1], 0.9)], FR, names = {doc.sha : 'rapport.pdf'}, unindexed = ['x.pdf'])
    assert text.startswith(FR['search_title'].format(query = 'word1'))
    assert '[rapport.pdf{}] {}'.format(FR['search_page'].format(page = 1), doc.passages[1].text) in text
    assert text.endswith(FR['search_partial'].format(paths = 'x.pdf'))
    assert render.render_search('rien', [], FR, names = {}) == FR['search_none'].format(query = 'rien')
    assert render.notification('rapport.pdf', FR, pages = 12) == FR['notification'].format(name = 'rapport.pdf', pages = FR['notification_pages'].format(n = 12))
