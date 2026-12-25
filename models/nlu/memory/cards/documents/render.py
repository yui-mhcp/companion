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
    What the agent reads of its documents — pure code, the texts in French and English (`TEXTS`, resolved for a
    language by `get_texts`) :
        - `index_line`  : the entry `documents` of the index of its memory (`- documents — 14 fichiers, 2 nouveaux
          (read('documents'))`)
        - `render_listing`  : `read('documents')` and `open('<folder>/')` — the folders and files, their pages,
          arrival day, provenance and the tag `nouveau`, within a token budget (the largest folders collapsed
          first : `- projets/ — 12 fichiers (open('projets/'))`)
        - `render_open` : `open(document)` — its metadata (rendered by the code : its file, its pages, its language,
          its arrival), its root card (the themes masked), the sub-cards its root does not name, and the partial
          reading (`7 parties lues sur 15 (≈ 40 pages sur 85)`) ; a document beyond the limit : its outline and an
          invitation to search in it
        - `render_search`   : the passages found (`[rapport.pdf, p. 12] …`)
        - `notification`    : the mention of an attachment in its message (`[Document joint : rapport.pdf — 12 pages,
          dans tes documents]`)
    The dates are rendered in the calendar `tz` of the agent.
"""

from utils.translation import Translation, get_translation
from ...utils import dates
from ..store.grouping import names_card
from ..themes import strip_theme

def _t(fr, en):
    return Translation(fr = fr, en = en)

TEXTS   = {
    'files_one'     : _t('{n} fichier', '{n} file'),
    'files_many'    : _t('{n} fichiers', '{n} files'),
    'new_one'       : _t('{n} nouveau', '{n} new'),
    'new_many'      : _t('{n} nouveaux', '{n} new'),
    'index_line'    : _t("- documents — {files}{new} (`read('documents')`)", "- documents — {files}{new} (`read('documents')`)"),
    'index_new'     : _t(', {new}', ', {new}'),
    'listing_title' : _t('Tes documents ({files}{new}) :', 'Your documents ({files}{new}):'),
    'folder_title'  : _t('Le dossier {folder}/ ({files}) :', 'The folder {folder}/ ({files}):'),
    'listing_empty' : _t("Tu n'as aucun document.", 'You have no documents.'),
    'folder_empty'  : _t('Le dossier {folder}/ est vide.', 'The folder {folder}/ is empty.'),
    'collapsed'     : _t("- {folder}/ — {files} (`open('{folder}/')`)", "- {folder}/ — {files} (`open('{folder}/')`)"),
    'file'          : _t('- {name}{pages} — {origin} le {date}{new}', '- {name}{pages} — {origin} on {date}{new}'),
    'pages'         : _t(', {n} pages', ', {n} pages'),
    'new_tag'       : _t(' [nouveau]', ' [new]'),
    'upload_by'     : _t('envoyé par {user}', 'sent by {user}'),
    'upload'        : _t('envoyé', 'sent'),
    'disk'          : _t('déposé dans ton dossier', 'dropped in your folder'),
    'open_title'    : _t('Document {path}{pages}{language} — {origin} le {date}.', 'Document {path}{pages}{language} — {origin} on {date}.'),
    'language'      : _t(', en {language}', ', in {language}'),
    'no_cards'      : _t("Tu n'as encore rien retenu de ce document.", 'You have not remembered anything of this document yet.'),
    'subcards'      : _t('Ses autres fiches de lecture, à lire avec `read` : {names}.', 'Its other reading cards, to read with `read`: {names}.'),
    'partial'       : _t(
        "Tu en as lu {done} parties sur {total}{pages}. Tu lis la suite en arrière-plan : rouvre-le plus tard (`open('{path}')`) pour la voir.",
        "You have read {done} parts out of {total}{pages}. You read the rest in the background: open it again later (`open('{path}')`) to see it."
    ),
    'partial_pages' : _t(' (≈ {done} pages sur {total})', ' (≈ {done} pages out of {total})'),
    'too_long'      : _t(
        "Ce document est trop long pour que tu en gardes des fiches de lecture : cherche dedans avec `search(…, documents='{path}')`.",
        "This document is too long for you to keep reading cards of it: search in it with `search(…, documents='{path}')`."
    ),
    'searchable'    : _t(
        "Pour une citation exacte ou un chiffre, cherche dedans avec `search(…, documents='{path}')`.",
        "For an exact quote or a figure, search in it with `search(…, documents='{path}')`."
    ),
    'outline'       : _t('Plan :', 'Outline:'),
    'empty_text'    : _t('Ce document ne contient aucun texte lisible (un scan ?).', 'This document contains no readable text (a scan?).'),
    'unreadable'    : _t("Le document {path} n'a pas pu être lu.", 'The document {path} could not be read.'),
    'unknown'       : _t('Aucun document {name!r} dans tes documents.', 'No document {name!r} in your documents.'),
    'candidates'    : _t('Plusieurs documents correspondent à {name!r} : {paths}. Précise lequel.', 'Several documents match {name!r}: {paths}. Say which one.'),
    'close'         : _t(' Documents proches : {paths}.', ' Close documents: {paths}.'),
    'search_none'   : _t('Aucun passage trouvé pour {query!r}.', 'No passage found for {query!r}.'),
    'search_no_doc' : _t('Aucun document ne correspond à {documents!r}.', 'No document matches {documents!r}.'),
    'search_title'  : _t('Passages trouvés pour {query!r} :', 'Passages found for {query!r}:'),
    'search_page'   : _t(', p. {page}', ', p. {page}'),
    'search_partial': _t(
        " (certains documents n'ont pas encore pu être indexés : {paths})", ' (some documents could not be indexed yet: {paths})'
    ),
    'notification'  : _t('[Document joint : {name}{pages}, dans tes documents]', '[Attached document: {name}{pages}, in your documents]'),
    'notification_pages'    : _t(' — {n} pages', ' — {n} pages'),
}

# the languages of a document in the texts of the agent
_LANGUAGES  = {
    'fr' : {'fr' : 'français', 'en' : 'anglais', 'de' : 'allemand', 'es' : 'espagnol', 'it' : 'italien', 'nl' : 'néerlandais', 'pt' : 'portugais'},
    'en' : {'fr' : 'French', 'en' : 'English', 'de' : 'German', 'es' : 'Spanish', 'it' : 'Italian', 'nl' : 'Dutch', 'pt' : 'Portuguese'}
}

def get_texts(lang = None):
    """ The texts in `lang` (English when unknown), `{key : text}` """
    lang = lang if lang in ('fr', 'en') else 'en'
    return {key : get_translation(text, lang) for key, text in TEXTS.items()}

def count_text(texts, key, n):
    """ `n` things of `key` (`files`, `new`) : its singular or plural form """
    return texts['{}_{}'.format(key, 'one' if n == 1 else 'many')].format(n = n)

def new_text(n_new, texts):
    """ `, 2 nouveaux` (`''` : none) """
    return texts['index_new'].format(new = count_text(texts, 'new', n_new)) if n_new else ''

##############################
#           Index            #
##############################

def index_line(n, n_new, texts):
    """ The entry `documents` of the index (`None` without document) """
    if not n: return None
    return texts['index_line'].format(files = count_text(texts, 'files', n), new = new_text(n_new, texts))

##############################
#          Listing           #
##############################

def origin_text(entry, texts):
    """ The provenance of an entry : sent by someone, or dropped in the folder """
    source = entry.source or {}
    if source.get('origin', None) == 'disk': return texts['disk']
    return texts['upload_by'].format(user = source['user']) if source.get('user', None) else texts['upload']

def file_line(entry, texts, *, name = None, pages = None, new = False, lang = 'en', tz = None):
    """ The line of a file in a listing """
    return texts['file'].format(
        name    = name or entry.name,
        pages   = texts['pages'].format(n = pages) if pages else '',
        origin  = origin_text(entry, texts),
        date    = dates.format_human(entry.t, 'day', lang, tz = tz) if entry.t is not None else '?',
        new     = texts['new_tag'] if new else ''
    )

def render_listing(entries, texts, *, folder = None, pages = None, is_new = None, max_tokens = None, count = None, lang = 'en',
                   tz = None):
    """
        The listing of `entries` (`Entry`s) — every one, or those of `folder` — : the files of the folder first, then
        its sub-folders with their files, indented ; beyond `max_tokens` (measured by `count`), the largest
        sub-folders are collapsed into one line each. `pages` : `sha -> int | None`, `is_new` : `entry -> bool`
    """
    pages  = pages or (lambda sha: None)
    is_new = is_new or (lambda entry: False)
    prefix = folder + '/' if folder else ''
    entries = sorted((entry for entry in entries if entry.path.startswith(prefix)), key = lambda entry: entry.path)
    n_new   = sum(1 for entry in entries if is_new(entry))
    if folder is not None and not entries: return texts['folder_empty'].format(folder = folder)
    if not entries: return texts['listing_empty']

    files = count_text(texts, 'files', len(entries))
    title = texts['folder_title'].format(folder = folder, files = files) if folder else texts['listing_title'].format(
        files = files, new = new_text(n_new, texts)
    )

    # `{sub-folder : [entries]}` (the first level under `folder`), `''` : the files of the folder itself
    groups = {}
    for entry in entries:
        rest = entry.path[len(prefix) :]
        groups.setdefault(rest.split('/', 1)[0] if '/' in rest else '', []).append(entry)

    def line(entry, depth):
        relative = entry.path[len(prefix) :]
        name = relative.split('/', 1)[1] if depth and '/' in relative else relative
        return '  ' * depth + file_line(entry, texts, name = name, pages = pages(entry.sha), new = is_new(entry), lang = lang, tz = tz)

    def render(collapsed):
        lines = [title] + [line(entry, 0) for entry in groups.get('', [])]
        for sub in sorted(k for k in groups if k):
            if sub in collapsed:
                lines.append(texts['collapsed'].format(folder = prefix + sub, files = count_text(texts, 'files', len(groups[sub]))))
            else:
                lines.append('- {}/'.format(sub))
                lines.extend(line(entry, 1) for entry in groups[sub])
        return '\n'.join(lines)

    collapsed = set()
    text = render(collapsed)
    if max_tokens is not None and count is not None:
        for sub in sorted((k for k in groups if k), key = lambda k: (-len(groups[k]), k)):
            if count(text) <= max_tokens: break
            collapsed.add(sub)
            text = render(collapsed)
    return text

##############################
#            Open            #
##############################

def language_text(language, texts, lang):
    name = _LANGUAGES.get(lang, _LANGUAGES['en']).get(language, None) if language else None
    return texts['language'].format(language = name) if name else ''

def render_header(entry, texts, *, pages = None, language = None, lang = 'en', tz = None):
    """ The metadata of a document (rendered by the code) : its path, pages, language, provenance and arrival """
    return texts['open_title'].format(
        path    = entry.path,
        pages   = texts['pages'].format(n = pages) if pages else '',
        language    = language_text(language, texts, lang),
        origin  = origin_text(entry, texts),
        date    = dates.format_human(entry.t, 'day', lang, tz = tz) if entry.t is not None else '?'
    )

def render_card_text(card, *, kind_line = '### {name} ({kind}) — {description}'):
    """ A card as the agent reads it : its header, then its lines without their themes """
    return '\n'.join([kind_line.format(name = card.name, kind = card.kind, description = card.description)] + [
        strip_theme(line) for line in card.lines
    ])

def render_open(entry, texts, *, root = None, subcards = (), document = None, done = None, total = None, status = None,
                lang = 'en', tz = None):
    """
        The result of `open(document)` (see the module docstring) :
            - root  : the root card (`None` : nothing written yet) ; `subcards` : its sub-cards (`Card`s), those its
              root does not name are listed
            - document  : the `DocumentText` (`None` : unreadable) ; `status` : the status of its plan (`cards`,
              `search`, `empty`)
            - done / total  : the units read, out of the units of the document (`done < total` : a partial reading)
    """
    if document is None: return texts['unreadable'].format(path = entry.path)
    parts = [render_header(entry, texts, pages = document.pages, language = document.language, lang = lang, tz = tz)]
    if status == 'empty' or document.is_empty:
        parts.append(texts['empty_text'])
        return '\n\n'.join(parts)

    if status != 'cards':
        if document.outline:
            parts.append('\n'.join([texts['outline']] + [
                '{}- {}'.format('  ' * (int(level) - 1), title) for level, title, _ in document.outline
            ]))
        parts.append(texts['too_long'].format(path = entry.path))
        return '\n\n'.join(parts)

    parts.append(render_card_text(root) if root is not None and root.lines else texts['no_cards'])
    unnamed = [card.name for card in subcards if root is None or not names_card(root, card.name)]
    if unnamed: parts.append(texts['subcards'].format(names = ', '.join('`{}`'.format(name) for name in unnamed)))
    if total and done is not None and done < total:
        pages = ''
        if document.pages: pages = texts['partial_pages'].format(done = round(document.pages * done / total), total = document.pages)
        parts.append(texts['partial'].format(done = done, total = total, pages = pages, path = entry.path))
    else:
        parts.append(texts['searchable'].format(path = entry.path))
    return '\n\n'.join(parts)

def render_unknown(name, texts, *, close = ()):
    return texts['unknown'].format(name = name) + (texts['close'].format(paths = ', '.join(close)) if close else '')

def render_candidates(name, entries, texts):
    return texts['candidates'].format(name = name, paths = ', '.join(entry.path for entry in entries))

##############################
#           Search           #
##############################

def render_search(query, results, texts, *, names, unindexed = ()):
    """ The passages found (`results` : `[(sha, Passage, score)]`, `names` : `{sha : path}`) """
    if not results:
        text = texts['search_none'].format(query = query)
    else:
        lines = [texts['search_title'].format(query = query)]
        for sha, passage, _ in results:
            page = texts['search_page'].format(page = passage.page) if passage.page else ''
            lines.append('[{}{}] {}'.format(names.get(sha, sha[:12]), page, passage.text))
        text = '\n\n'.join(lines)
    if unindexed: text += texts['search_partial'].format(paths = ', '.join(unindexed))
    return text

##############################
#        Notification        #
##############################

def notification(name, texts, *, pages = None):
    """ The mention of an attached document in its message """
    return texts['notification'].format(name = name, pages = texts['notification_pages'].format(n = pages) if pages else '')
