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
    The **passages** index of the documents of an agent (for the search) : one vector per passage of a document
    (`{sha}/p{index}`), embedded by the embedder of the cards, in a derived `VectorDatabase` (its entries : `sha`,
    `index`, `model`, `hash` — the text stays in the parsed document). A passage embedded by another model, or from
    another text, is embedded again. Not thread-safe : `DocumentLibrary` calls it under its lock.
"""

from ..utils import open_vector_index, text_hash

class PassageIndex:
    """
        Arguments :
            - path  : the directory of the index (`None` : in memory)
    """
    def __init__(self, path = None):
        self.path   = path
        self.index  = open_vector_index(path, 'id', label = 'library')
        self._changed   = False

    def __len__(self):
        return len(self.index)

    def __repr__(self):
        return '<PassageIndex passages={}>'.format(len(self.index))

    @staticmethod
    def key(sha, index):
        return '{}/p{}'.format(sha, index)

    def missing(self, document, model):
        """ The passages of `document` (a `DocumentText`) without a vector of `model` for their current text """
        missing = []
        for passage in document.passages:
            key = self.key(document.sha, passage.index)
            if key in self.index:
                entry = self.index.get(key)
                if entry.get('model', None) == model and entry.get('hash', None) == text_hash(passage.text): continue
            missing.append(passage)
        return missing

    def is_indexed(self, document, model):
        return not self.missing(document, model)

    def insert(self, document, passages, vectors, model):
        """ Inserts the `vectors` of the `passages` of `document` (a stale vector replaced) """
        if not passages: return
        keys  = [self.key(document.sha, passage.index) for passage in passages]
        stale = [key for key in keys if key in self.index]
        if stale: self.index.multi_pop(stale)
        self.index.multi_insert([
            {'id' : key, 'sha' : document.sha, 'index' : passage.index, 'model' : model, 'hash' : text_hash(passage.text)}
            for key, passage in zip(keys, passages)
        ], vectors = vectors)
        self._changed = True

    def search(self, vector, shas, *, model, max_results, max_per_doc = None):
        """ `[(sha, index, score)]` : the passages of the contents `shas` nearest to `vector` (`(1, dim)`), best
            first — at most `max_per_doc` per document and `max_results` in all """
        shas = list(dict.fromkeys(shas))
        if not shas or not len(self.index): return []
        k = max(max_results * 5, (max_per_doc or max_results) * len(shas))
        k = min(k, len(self.index))
        entries = self.index.search(vector, k = k, filters = {'sha' : shas, 'model' : model})[0]

        results, per_doc = [], {}
        for entry in entries:
            if max_per_doc is not None and per_doc.get(entry['sha'], 0) >= max_per_doc: continue
            per_doc[entry['sha']] = per_doc.get(entry['sha'], 0) + 1
            results.append((entry['sha'], int(entry['index']), float(entry['score'])))
            if len(results) >= max_results: break
        return results

    def save(self):
        if self._changed and self.path:
            self.index.save()
            self._changed = False
