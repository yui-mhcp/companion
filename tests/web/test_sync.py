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

""" Tests for the push of the accounts by the gateway (:mod:`web.sync`) : its secret, its signatures, the pace of its
checks. The exchange with the bot itself is a test of the contract (`test_contract.py`). """

import asyncio

import pytest

from web import sync
from web.sync import AccountsSync, check_secret, signature, verify

SECRET = 'a shared secret of at least 32 characters'

def test_a_short_secret_is_refused():
    with pytest.raises(ValueError):
        check_secret('short')
    assert AccountsSync('http://bot', None, dict).state['state'] == 'disabled'

def test_a_signature_is_bound_to_its_label_and_its_parts():
    key = check_secret(SECRET)
    value = signature(key, sync.PUSH, b'body')
    assert verify(key, value, sync.PUSH, b'body')
    assert not verify(key, value, sync.STATE, b'body') and not verify(key, value, sync.PUSH, b'other')
    assert not verify(key, None, sync.PUSH, b'body')

def test_the_checks_a_client_triggers_are_paced(monkeypatch):
    checks = []
    accounts = AccountsSync('http://bot', SECRET, dict)

    async def fake_sync():
        checks.append(1)
    monkeypatch.setattr(accounts, 'sync', fake_sync)

    async def run():
        accounts.schedule()
        accounts.schedule()                 # within `MIN_INTERVAL` : skipped
        accounts.schedule(force = True)     # a change of the accounts : at once
        await asyncio.sleep(0)
    asyncio.run(run())
    assert len(checks) == 2
