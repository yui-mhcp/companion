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
    The **checks** of a post : deterministic, applied to what the agent writes (`write_post`, `write_image_description`,
    its `finish`) and to the edits of an approver alike. Each problem is a `Problem` (`code`, its `text` in the language
    asked), told to the approver with its counts per target and to the agent once (`for_agent` : a target hidden from it
    is never named) :
        - `empty`       : no text ;
        - `too_long`    : longer than a target allows (counted as the target counts, see `counting.py`) — told to the
                          agent as the characters it may keep (`allowed_length`) and how much to remove (`shortening` :
                          a share of its length) ;
        - `alt_missing` / `alt_too_long` : the image of the post without its description, or with a longer one than a
                          target allows ;
        - `too_many_images` : more images than a target takes.
"""

from dataclasses import dataclass

from utils.translation import Translation, get_translation
from .counting import count_graphemes

_TEXTS  = {
    'empty'     : Translation(fr = 'Le post n\'a pas de texte.', en = 'The post has no text.'),
    'too_long'  : Translation(
        fr = 'Le texte est trop long pour {target} : {count} caractères sur {limit}.',
        en = 'The text is too long for {target}: {count} characters out of {limit}.'
    ),
    'too_long_agent'    : Translation(
        fr = 'Ton post est trop long pour la plateforme, qui accepte {limit} caractères au maximum. Raccourcis-le {how}.',
        en = 'Your post is too long for the platform, which takes {limit} characters at most. Shorten it {how}.'
    ),
    # how much to remove, by `SHORTENINGS`
    'a_little'  : Translation(fr = 'un peu', en = 'a little'),
    'a_third'   : Translation(fr = 'd\'un tiers environ', en = 'by about a third'),
    'a_half'    : Translation(fr = 'de moitié environ', en = 'by about half'),
    'two_thirds'    : Translation(fr = 'des deux tiers environ', en = 'by about two thirds'),
    'alt_missing'   : Translation(
        fr = 'L\'image du post n\'a pas de description.', en = 'The image of the post has no description.'
    ),
    'alt_missing_agent' : Translation(
        fr = 'L\'image n\'a pas encore de description : écris-la avec `write_image_description(text)`.',
        en = 'The image has no description yet: write it with `write_image_description(text)`.'
    ),
    'alt_too_long'  : Translation(
        fr = 'La description de l\'image est trop longue : {count} caractères sur {limit}.',
        en = 'The description of the image is too long: {count} characters out of {limit}.'
    ),
    'alt_too_long_agent'    : Translation(
        fr = 'La description de l\'image est trop longue, raccourcis-la un peu.',
        en = 'The description of the image is too long, shorten it a little.'
    ),
    'too_many_images'   : Translation(
        fr = '{target} prend {limit} image(s) au plus.', en = '{target} takes {limit} image(s) at most.'
    )
}

# how much of a post too long the agent is asked to remove : `(share, text)`, the first share at least what must go (the
# share of its length beyond what fits its most demanding target, within `MARGIN` of its limit : a model shortening
# « by half » never lands exactly on it)
SHORTENINGS = ((0.2, 'a_little'), (0.4, 'a_third'), (0.6, 'a_half'), (1., 'two_thirds'))
MARGIN  = 0.9

@dataclass(frozen = True)
class Problem:
    """ A problem of a post : its `code` and its `text` """
    code    : str
    text    : str

def check_post(text, targets, *, alt = None, image = False, lang = 'en', for_agent = False):
    """
        The problems of the post `text` (`[Problem]`, `[]` : none) for its `targets` (`PostTarget`s) : its `alt` (the
        description of its image) when it has an `image`. `for_agent` : what the agent reads (each problem once, a target
        hidden from it never named)
    """
    text, problems = (text or '').strip(), []
    if not text:
        problems.append(_problem('empty', lang))
    else:
        too_long = [target for target in targets if target.count(text) > target.max_length]
        if too_long and for_agent:
            how = get_translation(_TEXTS[shortening(text, too_long)], lang)
            problems.append(_problem('too_long', lang, for_agent = True, how = how, limit = allowed_length(text, too_long)))
        for target in too_long if not for_agent else ():
            problems.append(_problem(
                'too_long', lang, target = target.name, count = target.count(text), limit = target.max_length
            ))

    alt = (alt or '').strip()
    if image:
        if not alt:
            problems.append(_problem('alt_missing', lang, for_agent = for_agent))
        else:
            for target in targets:
                if target.max_alt_length is None: continue
                count = target.count(alt)
                if count > target.max_alt_length:
                    problems.append(_problem(
                        'alt_too_long', lang, for_agent = for_agent, count = count, limit = target.max_alt_length
                    ))
                    break
        for target in targets:
            if target.max_images is not None and target.max_images < 1 and not (for_agent and not target.visible):
                problems.append(_problem('too_many_images', lang, target = target.name, limit = target.max_images))
    return problems

def shortening(text, targets):
    """ How much of `text` to remove for it to fit every target of `targets` (a key of `SHORTENINGS`) """
    share = max((1. - MARGIN * target.max_length / max(1, target.count(text)) for target in targets), default = 0.)
    return next(key for bound, key in SHORTENINGS if share <= bound)

def allowed_length(text, targets):
    """ The characters, as a reader counts them (`count_graphemes`), a text like `text` may have to fit every target of
        `targets` : the limit of each one, brought back from its own count (e.g. an emoji counts 2 on X) """
    length = count_graphemes(text)
    return min(target.max_length * length // max(1, target.count(text)) for target in targets)

def _problem(code, lang, *, for_agent = False, ** kwargs):
    """ The problem `code`, its text for the agent (`{code}_agent`) when it has one """
    key = code + '_agent' if for_agent and code + '_agent' in _TEXTS else code
    return Problem(code, get_translation(_TEXTS[key], lang).format(** kwargs))
