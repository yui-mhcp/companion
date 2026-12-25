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

import re

from .scorer import Scorer

# Frequent function words per language : the detection only counts the words proper to ONE
# language (the shared ones — `a`, `on`, `me`, ... — are removed below), which is enough to
# tell french from english on a conversational answer, without any dependency
_FUNCTION_WORDS = {
    'fr'    : '''
        le la les un une des du au aux ce cet cette ces est sont était être avoir ai as avons avez ont
        et ou mais donc car je tu il elle nous vous ils elles on moi toi lui leur leurs eux
        mon ma mes ton ta tes son sa ses notre nos votre vos pas ne plus que qui quoi dont où
        pour dans sur avec sans sous chez entre vers par très bien aussi comme si oui non
        ça cela ceci tout tous toute toutes rien peut peux faut fait faire vraiment encore
        déjà alors quand parce été sera serait suis es sommes êtes c j l qu n
    ''',
    'en'    : '''
        the a an is are was were be been being have has had do does did will would shall should
        can could may might must and or but so because if then than i you he she it we they me
        him her us them my your his its our their this that these those what which who whom
        whose where when why how not no yes of to in on at by for with from about into over
        very really also just well like there here all any some more most much many it's i'm
        don't you're that's let's
    '''
}

_TOKEN  = re.compile(r"[a-zàâäçéèêëîïôöûùüÿœæ]+(?:'[a-z]+)?")

MIN_HITS    = 3     # below that, the answer is too short to tell (`unknown`, never counted)
MIN_SHARE   = .6    # below that share of the hits, the answer mixes both (`mixed`)


def _proper_words():
    words = {lang : set(text.split()) for lang, text in _FUNCTION_WORDS.items()}
    shared = set.union(* [
        words[a] & words[b] for a in words for b in words if a != b
    ]) if len(words) > 1 else set()
    return {lang : w - shared for lang, w in words.items()}

_WORDS  = _proper_words()


def detect_language(text):
    """ `'fr'` / `'en'` from the function words of `text`, `'mixed'` when no language holds
        `MIN_SHARE` of the hits, `'unknown'` below `MIN_HITS` hits (or no text) """
    if not text: return 'unknown'

    counts = {lang : 0 for lang in _WORDS}
    for token in _TOKEN.findall(text.lower()):
        for part in {token, * token.split("'")}:
            for lang, words in _WORDS.items():
                if part in words: counts[lang] += 1

    total = sum(counts.values())
    if total < MIN_HITS: return 'unknown'

    lang = max(counts, key = counts.get)
    return lang if counts[lang] / total >= MIN_SHARE else 'mixed'


class LanguageScorer(Scorer):
    """
        Does the assistant answer in the **user's** language (the scenario `lang`) ? The
        mechanistic check of `run(scenarios = 'en', lang = 'fr')` : french prompts, english
        speaking user. Heuristic (function-word counts, `fr` / `en` only), deterministic and
        LLM-free ; too-short answers are `unknown` and excluded from the rate.
    """

    name    = 'language'

    def score(self, artifact):
        n, matches, detected_counts, by_lang, mismatches = 0, 0, {}, {}, []
        for record in artifact:
            if record.lang not in _WORDS: continue

            for s, session in enumerate(record.sessions):
                for turn in session.turns:
                    if turn.scripted or turn.predicted is None: continue

                    detected = detect_language(turn.predicted)
                    detected_counts[detected] = detected_counts.get(detected, 0) + 1
                    if detected == 'unknown': continue

                    stats = by_lang.setdefault(record.lang, {'n' : 0, 'matches' : 0})
                    n += 1
                    stats['n'] += 1
                    if detected == record.lang:
                        matches += 1
                        stats['matches'] += 1
                    else:
                        mismatches.append({
                            'scenario_id'   : record.scenario_id,
                            'session'   : s,
                            'turn'      : turn.index,
                            'expected'  : record.lang,
                            'detected'  : detected,
                            'prompt_lang'   : record.prompt_lang
                        })

        if not detected_counts: return {}

        for stats in by_lang.values():
            stats['match_rate'] = stats['matches'] / stats['n']

        return {
            'n'     : n,
            'match_rate'    : matches / n if n else None,
            'detected'  : detected_counts,
            'by_lang'   : by_lang,
            'mismatches'    : mismatches
        }
