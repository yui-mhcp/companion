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
    The **plan** of the reading of a document (pure code) : its root `doc-<slug>` (`root_name`), its record
    (`new_plan` : its tokens, its units, its origin, the speakers of the conversation that received it), and whether it
    is read into cards now (`plan_status`).
"""

import os

from ...library import UPLOAD
from ..themes import slugify
from .reading import CARDS, EMPTY, SEARCH
from .units import unit_bounds

# the family of the cards of the documents (each `doc-<slug>` a root)
DOCUMENT_FAMILY = 'doc'

# the longest slug of the name of a file in a root (its sub-cards `doc-<slug>-<theme>` stay readable), and the small
# words dropped from it
ROOT_SLUG   = 20
_STOP_SLUG  = {'de', 'la', 'le', 'les', 'des', 'du', 'et', 'en', 'un', 'une', 'the', 'and', 'of', 'a', 'an', 'for', 'in', 'to'}

def is_document_card(name):
    """ Whether the card `name` is a card of a document (the namespace `doc-…`) """
    return isinstance(name, str) and name.startswith(DOCUMENT_FAMILY + '-')

def root_name(file_name, sha, taken):
    """ The root of a new document : `doc-<slug>` of the name of its file (its small words dropped, within `ROOT_SLUG`
        characters) — never in the namespace of a root of `taken`, nor holding one in its own (else its words joined,
        then numbered) """
    words = [w for w in slugify(os.path.splitext(file_name or '')[0]).split('-') if w and w not in _STOP_SLUG]
    slug  = ''
    for word in words:
        if slug and len(slug) + 1 + len(word) > ROOT_SLUG: break
        slug = word[: ROOT_SLUG] if not slug else slug + '-' + word
    slug  = slug or sha[:8]

    def free(root):
        return not any(root == other or root.startswith(other + '-') or other.startswith(root + '-') for other in taken)

    compact = slug.replace('-', '')
    for candidate in ['{}-{}'.format(DOCUMENT_FAMILY, slug), '{}-{}'.format(DOCUMENT_FAMILY, compact)] + [
        '{}-{}{}'.format(DOCUMENT_FAMILY, compact, i) for i in range(2, 1000)
    ]:
        if free(candidate): return candidate
    return '{}-{}'.format(DOCUMENT_FAMILY, sha[:16])

def new_plan(sha, document, entry, *, taken, unit_tokens, lang = None, tz = None, agent = None):
    """ The plan of the content `sha` (its `DocumentText`), received as `entry` (its first entry in the catalog, `None` :
        unknown) — `taken` : the roots already given """
    status = EMPTY if document.is_empty else CARDS
    name   = entry.name if entry is not None else document.title
    return {
        'id'    : sha,
        'root'  : root_name(name, sha, taken),
        'title' : document.title,
        'n'     : len(unit_bounds(document, unit_tokens)) if status == CARDS else 0,
        'status'    : status,
        'origin'    : (entry.origin if entry is not None else None) or UPLOAD,
        'path'  : entry.path if entry is not None else None,
        't'     : entry.t if entry is not None else None,
        'tokens'    : document.tokens(),
        'unit_tokens'   : unit_tokens,
        'lang'  : lang,
        'tz'    : str(tz) if tz is not None else None,
        'agent' : agent
    }

def plan_status(plan, *, readable, max_tokens):
    """ Whether the document of `plan` is read into cards now : `empty` (no text), `cards`, else `search` (beyond
        `max_tokens`, or not `readable` : without the pass) — `None` without plan """
    if plan is None: return None
    if plan.get('status', None) == EMPTY: return EMPTY
    if not readable or not plan.get('n', 0) or (plan.get('tokens', None) or 0) > max_tokens: return SEARCH
    return CARDS

def is_incomplete(plan):
    """ Whether `plan` was recorded without its units (its document then not read into cards) """
    return not plan.get('n', 0) and plan.get('status', None) != EMPTY
