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
    The **analysis** of a document (pure code, no model) : `utils.text.parsers` -> `DocumentText`, the passages of
    the document (its text blocks), and **when they exist** its pages and its outline (the titles of its sections)
    — many documents have neither, and nothing downstream depends on them.

    - a heading : numbered (`2.1. Datasets`), named (`Chapitre`, `Document 3 :`…), in capitals or in a font larger
      than the body (a pdf). The **front page** (before the first structural heading : numbered, named, `Abstract`
      / `Introduction`) stays text — else the title and the authors, as large, would vanish from the passages ;
    - the page headers (`is_header`) are dropped, the short fragments merged (same page and section, under
      `PASSAGE_MIN` characters or without a final punctuation), the long paragraphs split at their sentences
      (`PASSAGE_MAX`) ;
    - the **bibliography** ending a document (`bibliography_start` : the density of the markers of a reference)
      is kept for the search, never read by the writing pass (`DocumentText.read_passages`) ;
    - the **title** : the title of the metadata (pdf, docx, html) when plausible, else the first heading of the
      front page (the largest font of a pdf, the first title of a markdown), else the name of the file without
      its extension ;
    - the **language** : the most frequent stop words of the text (`detect_language`, `None` : unknown).
"""

import os
import re
import collections

from dataclasses import dataclass, field, asdict

from ..utils import TokenCounter

# a shorter passage is merged with the next one (same page and section), a longer paragraph split at its sentences
PASSAGE_MIN = 250
PASSAGE_MAX = 1600

# the extensions of the documents (those of `utils.text.parsers` that are documents, not code)
DOCUMENT_EXTENSIONS = ('pdf', 'docx', 'md', 'txt', 'html', 'htm')

@dataclass
class Passage:
    """ A passage of a document : its rank (1-based), its text, its page (1-based, `None` : unknown) and its
        section (`None` : none) """
    index   : int
    text    : str
    page    : int   = None
    section : str   = None

@dataclass
class DocumentText:
    """
        A parsed document (a function of its content only) :
            - sha       : the SHA-256 of the file
            - title     : its title (see the module docstring)
            - language  : its language (an ISO code, `None` : unknown)
            - passages  : its `Passage`s, in order
            - outline   : `[(level, title, page)]` (empty : none)
            - pages     : its number of pages (`None` : none)
            - bibliography  : the rank (0-based) of the first passage of the bibliography ending it (`None` :
              none) : indexed for the search, never read by the writing pass
    """
    sha     : str
    title   : str
    language    : str   = None
    passages    : list  = field(default_factory = list)
    outline : list  = field(default_factory = list)
    pages   : int   = None
    bibliography    : int   = None

    @property
    def read_passages(self):
        """ The passages read by the writing pass : the bibliography excluded """
        return self.passages if self.bibliography is None else self.passages[: self.bibliography]

    @property
    def is_empty(self):
        """ Whether the document has no text (e.g. a scanned pdf) """
        return not self.passages

    def tokens(self, counter = None):
        """ The estimated tokens of its passages (`counter` : a `TokenCounter`, default : the estimate) """
        count = (counter or TokenCounter()).count_text
        return sum(count(p.text) for p in self.passages)

    def passage(self, index):
        """ The passage of rank `index` (1-based), `None` if none """
        return self.passages[index - 1] if 1 <= index <= len(self.passages) else None

    def to_dict(self):
        data = asdict(self)
        data['outline'] = [list(item) for item in self.outline]
        return data

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data['passages'] = [Passage(** p) for p in data.get('passages', [])]
        data['outline']  = [tuple(item) for item in data.get('outline', [])]
        return cls(** {k : v for k, v in data.items() if k in cls.__dataclass_fields__})

##############################
#          Analysis          #
##############################

_NUMBERED   = re.compile(r'^(\d{1,2}(?:\.\d{1,2})*)\.?\s+[A-ZÀ-ÖØ-Ý]')
_NAMED      = re.compile(r'^(?:document|chapitre|chapter|partie|part|section|annexe|appendix)\s+[\w]+\b', re.I)
# the headings that end the front matter of a document (before them, a heading by its capitals or its size stays text)
_FRONT_END  = re.compile(r'^(?:abstract|résumé|summary|introduction)\b', re.I)
_TERMINAL   = tuple('.!?;:»"”)…')
_SENTENCE   = re.compile(r'(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Ý“"«(\[])')

def clean_text(text):
    """ The text of a paragraph on one line : the soft hyphens dropped, the words cut at a line break joined, the
        spaces collapsed """
    text = text.replace('\xa0', ' ').replace('\xad', '')
    text = re.sub(r'(?<=\w)-\s*\n\s*(?=\w)', '-', text)
    text = re.sub(r'\s*\n\s*', ' ', text)
    return re.sub(r'[ \t]+', ' ', text).strip()

def body_size(paragraphs):
    """ The font size of the body : the most frequent one, weighted by characters (`None` : unknown) """
    sizes = collections.Counter()
    for p in paragraphs:
        if p.get('font_size'): sizes[round(float(p['font_size']), 1)] += len(p.get('text', ''))
    return sizes.most_common(1)[0][0] if sizes else None

def heading_level(text, size, body):
    """ `(level, structural)` of a heading (level 1 = top), `(None, False)` : not a heading — by its numbering or
        its name (`structural`), its capitals or its font size """
    if not text or len(text) > 100 or 'http' in text or text.endswith(('.', ',', ';', '=')): return None, False
    letters = sum(c.isalpha() for c in text)
    if letters < 0.5 * len(text.replace(' ', '')): return None, False
    numbered = _NUMBERED.match(text)
    if numbered and len(text) <= 80 and (size is None or body is None or size >= body * 0.97):
        return numbered.group(1).count('.') + 1, True
    if _NAMED.match(text) and len(text) <= 80: return 1, True
    if text.isupper() and 3 <= len(text) <= 40: return 1, bool(_FRONT_END.match(text))
    if size is not None and body is not None and size >= body * 1.08: return 1, False
    return None, False

# the markers of a bibliographic entry : `[12] `, `35. Fox, J.`, `CrossRef`, `pp. 12`, `vol. 3`, `et al.`, `doi`
_REFERENCE  = re.compile(
    r"\[\d{1,3}\]\s|\b\d{1,3}\.\s+[A-Z][\w'’-]+,\s+(?:[A-Z]\.|[A-Z][a-z]+)|CrossRef|\bpp\.\s*\d|\bvol\.\s*\d|"
    r"\bet al\.|\bdoi\b|Proceedings of"
)

def is_reference(text):
    """ Whether a passage looks like a part of a bibliography (at least 3 markers of an entry) """
    return len(_REFERENCE.findall(text)) >= 3

def bibliography_start(passages, min_share = 0.7):
    """ The rank of the first passage of the bibliography ending the document (`len(passages)` : none) : the
        earliest reference passage of the second half from which at least `min_share` of the passages are
        references """
    flags = [is_reference(p.text) for p in passages]
    for i in range(len(passages) // 2, len(passages)):
        if flags[i] and sum(flags[i :]) >= min_share * (len(passages) - i): return i
    return len(passages)

def split_long(text, max_chars = PASSAGE_MAX):
    """ `text` in chunks of whole sentences of at most `max_chars` characters (a longer sentence stays whole) """
    if len(text) <= max_chars: return [text]
    chunks, chunk = [], ''
    for sentence in _SENTENCE.split(text):
        if chunk and len(chunk) + 1 + len(sentence) > max_chars:
            chunks.append(chunk)
            chunk = ''
        chunk = sentence if not chunk else chunk + ' ' + sentence
    if chunk: chunks.append(chunk)
    return chunks

def build_document(paragraphs, *, sha, name, metadata_title = None):
    """ The `DocumentText` of the parsed `paragraphs` (`utils.text.parsers`) of the file `name` (its title, see
        the module docstring) """
    paragraphs = [p for p in paragraphs if p.get('text') and p.get('type', 'text') in ('text', 'list') and not p.get('is_header')]
    body = body_size(paragraphs)

    # the front matter (before the first structural heading : the title, the authors, an abstract) stays text
    blocks, outline, section, front, front_title, front_page = [], [], None, True, None, []
    for p in paragraphs:
        text = clean_text(p['text'])
        if not text: continue
        page = int(p['page']) + 1 if p.get('page', None) is not None else None
        size = float(p['font_size']) if p.get('font_size') else None

        if isinstance(p.get('section', None), (list, tuple)) and p['section']:
            # a markdown / html section : its path of titles
            titles  = [t for t in p['section'] if t]
            current = titles[-1] if titles else None
            if current and current != section:
                section = current
                outline.append((len(titles), current, page))
                if front_title is None: front_title = current
            text = re.sub(r'^#+\s*', '', text) if text.startswith('#') else text
            if text == current: continue
        else:
            level, structural = heading_level(text, size, body)
            front = front and not structural
            if front and size is not None: front_page.append((text, size))
            if level is not None and not front:
                section = text
                outline.append((level, text, page))
                continue

        if blocks:
            last = blocks[-1]
            if last['page'] == page and last['section'] == section and len(last['text']) + 1 + len(text) <= PASSAGE_MAX and (
                len(last['text']) < PASSAGE_MIN or not last['text'].endswith(_TERMINAL)
            ):
                last['text'] += ' ' + text
                continue
        blocks.append({'text' : text, 'page' : page, 'section' : section})

    passages = []
    for block in blocks:
        for chunk in split_long(block['text']):
            passages.append(Passage(index = len(passages) + 1, text = chunk, page = block['page'], section = block['section']))
    pages = max((p.page for p in passages if p.page), default = None)
    start = bibliography_start(passages)
    return DocumentText(
        sha = sha,
        title = document_title(metadata_title, front_title or front_page_title(front_page, body), name),
        language = detect_language(' '.join(p.text for p in passages[: 40])),
        passages = passages,
        outline = outline,
        pages = pages,
        bibliography = start if start < len(passages) else None
    )

def parse_file(path, *, sha, name = None):
    """ The `DocumentText` of the file `path` (`name` : the name of the document, default : its basename) """
    from utils.text.parsers import parse_document

    paragraphs = parse_document(path, cache_dir = None, extract_images = False)
    return build_document(paragraphs, sha = sha, name = name or os.path.basename(path), metadata_title = metadata_title(path))

##############################
#            Title           #
##############################

_SMALL_WORDS    = {
    'a', 'an', 'and', 'as', 'at', 'by', 'for', 'from', 'in', 'into', 'of', 'on', 'or', 'the', 'to', 'with', 'vs',
    'au', 'aux', 'de', 'des', 'du', 'en', 'et', 'la', 'le', 'les', 'ou', 'par', 'pour', 'sur', 'un', 'une'
}

def front_page_title(paragraphs, body, max_chars = 200):
    """ The title of a front page (`[(text, font size)]`, before its first structural heading) : its first paragraph
        in its largest font (at least a heading's), joined with the next ones in the same font while they are in
        capitals like it (a title on several lines), a title in capitals written in title case — `None` : none """
    if not paragraphs or body is None: return None
    largest = max(size for _, size in paragraphs)
    if largest < body * 1.08: return None
    start = next(i for i, (_, size) in enumerate(paragraphs) if size == largest)
    parts = [paragraphs[start][0]]
    upper = parts[0].isupper()
    for text, size in paragraphs[start + 1 :]:
        if size != largest or not upper or not text.isupper() or len(' '.join(parts + [text])) > max_chars: break
        parts.append(text)
    title = ' '.join(parts)
    return title_case(title) if upper else title

def title_case(text):
    """ `text` in capitals written in title case (its small words in lowercase, but the first) """
    words = text.lower().split(' ')
    return ' '.join(
        word if i and word in _SMALL_WORDS else '-'.join(part[:1].upper() + part[1:] for part in word.split('-'))
        for i, word in enumerate(words)
    )

# a title of the metadata that is not one (a default of an editor, a file name)
_DEFAULT_TITLE  = re.compile(r'^(?:untitled|sans titre|document\d*|microsoft word.*|title|titre|\s*)$', re.I)

def metadata_title(path):
    """ The title of the metadata of the file `path` (pdf, docx, html), `None` : none or unreadable """
    ext = os.path.splitext(path)[1].lower().lstrip('.')
    try:
        if ext == 'pdf':
            import pypdfium2

            pdf = pypdfium2.PdfDocument(path)
            try:
                return (pdf.get_metadata_dict() or {}).get('Title', None)
            finally:
                pdf.close()
        elif ext == 'docx':
            from docx import Document

            return Document(path).core_properties.title
        elif ext in ('html', 'htm'):
            with open(path, 'r', encoding = 'utf-8', errors = 'ignore') as f:
                match = re.search(r'<title>(.*?)</title>', f.read(), flags = re.DOTALL | re.I)
            return match.group(1) if match else None
    except Exception:
        return None
    return None

def document_title(metadata, heading, name):
    """ The title of a document : `metadata` when plausible (not a default, not the file name, 4 to 200 characters),
        else `heading` (the first heading of its front page), else `name` without its extension """
    stem = os.path.splitext(os.path.basename(name or ''))[0]
    for candidate in (metadata, heading):
        if not isinstance(candidate, str): continue
        candidate = clean_text(candidate)
        if 4 <= len(candidate) <= 200 and not _DEFAULT_TITLE.match(candidate) and candidate != stem and not re.search(
            r'\.(?:pdf|docx?|md|txt|html?)$', candidate, re.I
        ):
            return candidate
    return stem or name or ''

##############################
#          Language          #
##############################

_STOP_WORDS = {
    'fr' : {'le', 'la', 'les', 'des', 'et', 'est', 'une', 'un', 'du', 'que', 'pour', 'dans', 'qui', 'sur', 'pas', 'au', 'avec', 'sont'},
    'en' : {'the', 'and', 'of', 'to', 'is', 'in', 'that', 'for', 'with', 'are', 'this', 'on', 'as', 'by', 'be', 'it'},
    'de' : {'der', 'die', 'das', 'und', 'ist', 'nicht', 'mit', 'den', 'von', 'zu', 'ein', 'eine', 'auf', 'sich', 'dem'},
    'es' : {'el', 'los', 'las', 'y', 'es', 'del', 'que', 'por', 'con', 'una', 'para', 'como', 'pero', 'su', 'al'},
    'it' : {'il', 'di', 'che', 'e', 'non', 'per', 'una', 'gli', 'sono', 'della', 'con', 'del', 'nel', 'anche', 'come'},
    'nl' : {'de', 'het', 'een', 'en', 'van', 'is', 'dat', 'niet', 'op', 'met', 'voor', 'zijn', 'ook', 'naar', 'aan'},
    'pt' : {'o', 'os', 'da', 'do', 'e', 'que', 'não', 'uma', 'para', 'com', 'em', 'dos', 'das', 'por', 'como'}
}

def detect_language(text, min_hits = 5):
    """ The language of `text` by its stop words (an ISO code), `None` : too few of them """
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    if not words: return None
    counts = {lang : sum(1 for w in words if w in stop) for lang, stop in _STOP_WORDS.items()}
    lang, hits = max(counts.items(), key = lambda item: (item[1], item[0] == 'en', item[0] == 'fr'))
    return lang if hits >= min_hits else None
