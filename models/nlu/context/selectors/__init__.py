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

from functools import partial

from utils.generic_utils import import_submodules

_globals = {}
_selectors = {}
for module in import_submodules(__package__):
    for k, v in vars(module).items():
        if k.startswith('select_'):
            _globals[k] = v
            _selectors[k[7:].lower()] = v
        elif k.endswith('Selector'):
            _globals[k] = v
            _selectors[k[:-8].lower()] = v

globals().update(_globals)
del _globals

def get_selector(selector, ** kwargs):
    """ The item selector of `selector` (a name, `{'name' : ...}` + its kwargs, a class or a callable), its kwargs bound """
    if isinstance(selector, dict):
        kwargs.update(selector)
        selector = kwargs.pop('name')
    
    if isinstance(selector, str):
        selector = selector.lower()
        if selector.startswith('select_'):  selector = selector[7:]
        elif selector.endswith('selector'): selector = selector[:-8]
        
        selector = _selectors.get(selector, None)

    if isinstance(selector, type):
        return selector(** kwargs)
    elif callable(selector):
        return selector if not kwargs else partial(selector, ** kwargs)
    else:
        raise ValueError('Unsupported selector : {}'.format(selector))

def select_items(query, items, *, selector = 'last', ** kwargs):
    """
        Runs the item selection strategy (`selector`) on the candidates `items`

        Arguments :
            - query : the formatted user message (matched by the similarity-based selectors)
            - items : the candidates to select from
            - selector  : the selection strategy : a name (see `get_selector`), a `dict` (`{'name' : ...}` + its
                          kwargs), a class, or a callable `selector(query, items, ** kwargs) -> (selected, length)`
            - kwargs    : forwarded to the selector (`conv`, `session`, `tokenizer`, `max_length`, `selected`, ...)
        Return :
            - selected  : the selected items
            - length    : their length in tokens (`None` : measured by no budget)
    """
    if not items: return [], 0

    if isinstance(selector, (str, dict, type)):
        selector = get_selector(selector, ** kwargs)
    
    return selector(query, items, ** kwargs)