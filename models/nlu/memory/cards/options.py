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
    The options of the `cards` memory given as a `dict` over defaults (`grouping`, `views`, `prefetch`, `agenda`,
    `documents`, `publish`) or as the kwargs of a task (`writer`, `themer`, `reorganizer`).
"""

def resolve_options(name, value, defaults, *, nested = (), optional = False):
    """
        The options `name` : `defaults` overridden by the `dict` `value` (`None` / `True` : the defaults).
            - nested    : the keys whose value is itself a `dict` of defaults, merged key by key
            - optional  : `False` switches the options off (`None`), else it is a `ValueError`
        An unknown key is a `ValueError`.
    """
    if value is False:
        if optional: return None
        raise ValueError('The `{}` options cannot be switched off'.format(name))
    value   = {} if value is None or value is True else dict(value)
    unknown = set(value) - set(defaults)
    if unknown:
        raise ValueError('Unknown `{}` option(s) : {} (expected some of {})'.format(name, sorted(unknown), list(defaults)))
    options = {** defaults, ** value}
    for key in nested: options[key] = {** defaults[key], ** (value.get(key, None) or {})}
    return options

def task_kwargs(value):
    """ The kwargs of a background task : `{}` for `None` / `True`, `None` for `False` (no task), else a copy """
    if value is False: return None
    return {} if value is None or value is True else dict(value)
