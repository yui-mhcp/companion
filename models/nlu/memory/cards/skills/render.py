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
    The texts of the skills of the agent (`CardMemorySkills`) and their renderings :
        - `index_line`  : the entry `skills` of the index of its memory (the names of the skills, the workshops without
                          skill)
        - `call_line`   : the line of the card of a skill (how to call it), the one the prefetch shows
        - `listing`     : `read('skills')`, a line per skill with its call
        - `view`        : `open(skill)`, the card of its workshop, its schema, its documentation, then its call
    The calls shown carry, once per rendering, the sentence telling how their dates are written (`note`, see
    `tools.skills.types_note`).
"""

import json

from utils.translation import Translation, get_translation

def _t(fr, en):
    return Translation(fr = fr, en = en)

TEXTS   = {
    'kind'          : _t('compétence', 'skill'),
    'workshops_one' : _t('{n} compétence pas encore livrée', '{n} skill not delivered yet'),
    'workshops_many'    : _t('{n} compétences pas encore livrées', '{n} skills not delivered yet'),
    'index_line'    : _t(
        "- compétences — {count}, des outils à appeler quand la réponse en dépend : {names}. `read('skills')` donne leur appel.",
        "- skills — {count}, tools to call when the answer depends on them: {names}. `read('skills')` gives their call."
    ),
    'index_more'    : _t('et {n} autres', 'and {n} more'),
    'index_and'     : _t(' et ', ' and '),
    'index_workshops'   : _t(' Et {workshops}.', ' And {workshops}.'),
    'index_line_workshops'  : _t("- compétences — 0, {workshops} (`read('skills')`)", "- skills — 0, {workshops} (`read('skills')`)"),
    'call_line'     : _t("Appelle-la directement : `{call}`.", 'Call it directly: `{call}`.'),
    'beta'          : _t(' (en essai, ici seulement)', ' (being tried, here only)'),
    'listing_title' : _t('Tes compétences ({count}) :', 'Your skills ({count}):'),
    'listing_line'  : _t('- `{call}` : {description}{beta}', '- `{call}`: {description}{beta}'),
    'listing_more'  : _t('- … et {n} autres', '- … and {n} more'),
    'listing_empty' : _t("Tu n'as encore aucune compétence.", 'You have no skill yet.'),
    'listing_hint'  : _t(
        'Appelle-les directement comme tes autres outils, avec les arguments indiqués.',
        'Call them directly like your other tools, with the arguments shown.'
    ),
    'workshops_title'   : _t('Tes compétences pas encore livrées :', 'Your skills not delivered yet:'),
    'workshop_line' : _t('- la fiche `{card}`', '- the card `{card}`'),
    'view_title'    : _t('### {name} — {description}{beta}', '### {name} — {description}{beta}'),
    'view_schema'   : _t('Son schéma :', 'Its schema:'),
    'view_card'     : _t(
        "Le souvenir de sa création est dans la fiche `{card}`.", 'The memory of its creation is in the card `{card}`.'
    )
}

def get_texts(lang):
    return {key : get_translation(text, lang) for key, text in TEXTS.items()}

def count_text(texts, key, n):
    return texts['{}_{}'.format(key, 'one' if n == 1 else 'many')].format(n = n)

def index_line(names, n_workshops, texts, *, count = None, max_tokens = None):
    """ The entry `skills` of the index : the `names` of the skills (within `max_tokens`, `count(text)`, the others
        counted), then the number of the workshops without skill (`None` : neither skill nor workshop) """
    if not names and not n_workshops: return None
    workshops = count_text(texts, 'workshops', n_workshops) if n_workshops else None
    if not names: return texts['index_line_workshops'].format(workshops = workshops)

    kept = list(names)
    if max_tokens is not None and count is not None:
        kept = []
        for name in names:
            if kept and count(', '.join(kept + [name])) > max_tokens: break
            kept.append(name)
    shown = ', '.join(kept)
    if len(kept) < len(names): shown += texts['index_and'] + texts['index_more'].format(n = len(names) - len(kept))
    line = texts['index_line'].format(count = len(names), names = shown)
    return line + (texts['index_workshops'].format(workshops = workshops) if workshops else '')

def call_line(call, texts, *, beta = False):
    """ The line of the card of a skill : how to call it """
    return texts['call_line'].format(call = call) + (texts['beta'] if beta else '')

def listing(lines, workshops, texts, *, count = None, max_tokens = None, note = None):
    """ `read('skills')` : `lines` (`[(call, description, beta, dates)]`, one per skill, `dates` : the types of its
        dates) within `max_tokens` (`count(text)`), the note of the dates of the calls listed (`note(types)`, `None` :
        none), then the cards of the workshops without an active skill """
    if not lines and not workshops: return texts['listing_empty']
    out = []
    if lines:
        out.append(texts['listing_title'].format(count = len(lines)))
        used, kinds = count(out[0]) if count is not None else 0, []
        for i, (call, description, beta, dates) in enumerate(lines):
            line = texts['listing_line'].format(call = call, description = description, beta = texts['beta'] if beta else '')
            cost = count(line) if count is not None else 0
            if max_tokens is not None and count is not None and used + cost > max_tokens and i:
                out.append(texts['listing_more'].format(n = len(lines) - i))
                break
            out.append(line)
            kinds.extend(dates or ())
            used += cost
        out.append(texts['listing_hint'])
        dated = note(kinds) if note is not None and kinds else None
        if dated: out.append(dated)
    if workshops:
        if out: out.append('')
        out.append(texts['workshops_title'])
        out.extend(texts['workshop_line'].format(card = card) for card in workshops)
    return '\n'.join(out)

def view(name, description, schema, body, texts, *, call = None, beta = False, card = None, note = None):
    """ `open(skill)` : its title, the card of its workshop (`None` : none), its schema (the function schema of the
        native tools), its documentation, then how to call it (`call`, the last line, `None` : not shown) and the note of
        its dates (`note`) """
    out = [texts['view_title'].format(name = name, description = description, beta = texts['beta'] if beta else '')]
    if card: out.append(texts['view_card'].format(card = card))
    out.extend([texts['view_schema'], json.dumps(schema, ensure_ascii = False)])
    if body: out.extend(['', body])
    if call:
        out.extend(['', call_line(call, texts)])
        if note: out.append(note)
    return '\n'.join(out)
