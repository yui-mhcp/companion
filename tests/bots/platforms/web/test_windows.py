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

""" Tests for :mod:`bots.platforms.web.windows` : the transports of the loop of Windows, on a fake socket. """

import asyncio

from asyncio.proactor_events import _ProactorBasePipeTransport

import pytest

from bots.platforms.web.windows import handle_resets

class FakeSocket:
    def __init__(self, error = None):
        self.error, self.closed = error, False

    def fileno(self): return -1 if self.closed else 5
    def close(self): self.closed = True
    def shutdown(self, how):
        if self.error is not None: raise self.error

class FakeServer:
    connections = 1

    def _detach(self): self.connections -= 1

def _close(error):
    """ Close a connection whose `shutdown` raises `error` : its socket, its server, the errors reported by the loop """
    sock, server, reported = FakeSocket(error), FakeServer(), []

    async def main():
        loop = asyncio.get_running_loop()
        previous = lambda loop, context: reported.append(context['exception'])
        loop.set_exception_handler(previous)

        transport = _ProactorBasePipeTransport.__new__(_ProactorBasePipeTransport)
        transport._sock, transport._server  = sock, server
        transport._protocol = asyncio.Protocol()
        transport._called_connection_lost   = False
        with handle_resets():
            loop.call_soon(transport._call_connection_lost, None)
            await asyncio.sleep(0.01)
        assert loop.get_exception_handler() is previous
        # never warned as unclosed
        transport._sock = None

    asyncio.run(main())
    return sock, server, reported

@pytest.mark.parametrize('error', (None, ConnectionResetError(10054, 'reset')))
def test_a_reset_connection_is_closed_like_another(error):
    sock, server, reported = _close(error)
    assert sock.closed and server.connections == 0 and not reported

def test_another_error_of_the_closing_is_reported():
    error = OSError('another error')
    assert _close(error)[2] == [error]

def test_a_reset_out_of_the_closing_is_reported():
    error, reported = ConnectionResetError(10054, 'reset'), []
    def fail(): raise error

    async def main():
        loop = asyncio.get_running_loop()
        # without previous handler : the default one of the loop
        loop.default_exception_handler = lambda context: reported.append(context['exception'])
        with handle_resets():
            loop.call_soon(fail)
            await asyncio.sleep(0.01)

    asyncio.run(main())
    assert reported == [error]
