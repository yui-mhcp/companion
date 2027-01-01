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

""" The log of the rethemer (`ThemeLog`) : the cards in flight, and the versions already decided. """

from models.nlu.memory.cards.themer import UNTHEMABLE, ThemeLog

def test_a_card_in_flight_is_not_due_until_released():
    log = ThemeLog(None)
    assert log.due('totoro-x', 'theme:totoro-x@3', 2000) and log.claim('totoro-x', 'theme:totoro-x@3')
    # one job per card : neither this version nor the next one while it is in flight
    assert not log.due('totoro-x', 'theme:totoro-x@3', 2000) and not log.claim('totoro-x', 'theme:totoro-x@4')
    log.release('totoro-x', 'theme:totoro-x@3')
    assert log.due('totoro-x', 'theme:totoro-x@3', 2000)

def test_a_decided_version_is_not_due():
    log = ThemeLog(None)
    log.journal({'id' : 'theme:totoro-x@3', 'card' : 'totoro-x', 'outcome' : 'themed', 'tokens_after' : 900})
    assert not log.due('totoro-x', 'theme:totoro-x@3', 2000) and log.due('totoro-x', 'theme:totoro-x@4', 2000)

def test_a_card_relieved_by_another_pass_is_due_again():
    """ `unthemable` at 1000 tokens, brought back under its cap since (`relieved`) : due at its next overflow """
    log = ThemeLog(None)
    log.journal({'id' : 'theme:user-x@1', 'card' : 'user-x', 't' : 10., 'outcome' : UNTHEMABLE, 'tokens_after' : 1000})
    assert not log.due('user-x', 'theme:user-x@2', 700) and log.due('user-x', 'theme:user-x@2', 1250)
    assert log.due('user-x', 'theme:user-x@2', 700, relieved = 10.) and not log.due('user-x', 'theme:user-x@2', 700, relieved = 9.)
