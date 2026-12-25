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

""" `CardFamily` : the family of cards owned by a writing pass — its configuration (a root slug, never a special
name), its namespace, the root created at its first need (its description, a template), whether its cards are linked
by name, and the families of a memory disjoint (`check_families`). The scope of a pass : `test_scope.py`. """

import pytest

from utils.translation import Translation
from models.nlu.memory.cards import CardFamily, check_families, family_of

FAMILY = CardFamily('lens-x', kind = 'relation', description = {'fr' : '{user} et {agent}', 'en' : '{user} and {agent}'})

def test_build():
    assert CardFamily.build('lens-x') == CardFamily('lens-x')
    assert CardFamily.build({'name' : 'lens-x', 'kind' : 'relation', 'cap' : 300}) == CardFamily('lens-x', kind = 'relation', cap = 300)
    assert CardFamily.build(FAMILY) is FAMILY
    assert CardFamily.build(FAMILY.get_config()) == FAMILY
    for config in (None, {'kind' : 'relation'}, 3):
        with pytest.raises(ValueError): CardFamily.build(config)

@pytest.mark.parametrize('name', ['Lens', 'lens x', '', 'user', 'agent', 'agenda'])
def test_the_root_is_a_free_slug(name):
    with pytest.raises(ValueError): CardFamily(name)

def test_the_namespace():
    assert FAMILY.contains('lens-x') and FAMILY.contains('lens-x-films')
    assert not FAMILY.contains('lens') and not FAMILY.contains('lens-xy') and not FAMILY.contains(None)
    other = CardFamily('autre')
    assert family_of('lens-x-films', [other, FAMILY]) is FAMILY and family_of('velo', [other, FAMILY]) is None

def test_the_root_created_at_its_first_need():
    root = FAMILY.root_card(user = 'anna', agent = 'Totoro', lang = 'fr')
    assert (root.name, root.kind, root.description, root.content, root.version) == ('lens-x', 'relation', 'anna et Totoro', '', 0)
    assert FAMILY.root_card(user = 'anna', agent = 'Totoro', lang = 'en').description == 'anna and Totoro'
    # the description of the template of the pass wins
    assert FAMILY.root_card(user = 'anna', agent = 'Totoro', description = '{agent} : {user}').description == 'Totoro : anna'
    assert CardFamily('lens-x').root_card(user = 'anna').description == 'lens-x'
    translated = CardFamily('lens-x', description = Translation(fr = 'de {user}', en = 'of {user}'))
    assert translated.root_card(user = 'anna', lang = 'fr').description == 'de anna'
    assert translated.get_config()['description'] == {'fr' : 'de {user}', 'en' : 'of {user}'}

def test_linked_by_name():
    assert CardFamily('lens-x').linked and CardFamily('lens-x', name_bonus = 0.2).linked
    assert not CardFamily('lens-x', name_bonus = 0).linked

def test_the_families_of_a_memory_are_disjoint():
    check_families([FAMILY, CardFamily('autre'), CardFamily('lensx')])
    for families in ([FAMILY, CardFamily('lens-x')], [FAMILY, CardFamily('lens-x-films')], [CardFamily('lens-x-films'), FAMILY]):
        with pytest.raises(ValueError): check_families(families)
