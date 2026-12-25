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

class Translation:
    def __init__(self, *, _args = (), _kwargs = {}, ** kwargs):
        self._args  = _args
        self._kwargs    = _kwargs
        self.translations   = kwargs
    
    def __getitem__(self, lang):
        return get_translation(self.translations, lang).format(* self._args, ** self._kwargs)
    
    def __str__(self):
        return self['en']
    
    def format(self, * args, ** kwargs):
        return Translation(_args = args, _kwargs = kwargs, ** self.translations)


def get_translation(translations, lang):
    if isinstance(translations, Translation): return translations[lang]
    elif isinstance(translations, str):       return translations
    elif len(translations) == 1:              return list(translations.values())[0]
    else:   return translations[lang if lang in translations else 'en']