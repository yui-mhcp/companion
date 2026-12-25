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
    The web platform : an HTTP / WebSocket API for a PWA client.

    `WebPlatform`, its rooms (`WebRooms`) and its accounts (`WebAccounts`) are exported lazily (PEP 562) : `protocol` (the wire
    format) only uses the standard library, importable without `numpy` / `fastapi` (e.g. by a test
    client).
"""

__all__ = ['WebAccounts', 'WebPlatform', 'WebRooms']

def __getattr__(name):
    if name == 'WebPlatform':
        from .platform import WebPlatform
        return WebPlatform
    elif name == 'WebRooms':
        from .rooms import WebRooms
        return WebRooms
    elif name == 'WebAccounts':
        from .accounts import WebAccounts
        return WebAccounts
    raise AttributeError('module {!r} has no attribute {!r}'.format(__name__, name))
