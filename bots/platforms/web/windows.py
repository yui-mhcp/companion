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
    The connections cut by their client, on the event loop of Windows (`asyncio.ProactorEventLoop`).

    When it closes a connection, its transport calls `shutdown` on a socket the client may already have reset (a browser
    does it when it opens a page). The `ConnectionResetError` is then reported with its traceback, and the end of the
    closing is skipped : the socket stays open, and the server waits for this connection when it stops.
"""

import asyncio
import contextlib

@contextlib.contextmanager
def handle_resets():
    """ Finish silently the closing of the connections reset by their client, on the running loop. The other errors go
        to the previous exception handler of the loop, restored at the end """
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def handler(loop, context):
        transport = _reset_transport(context)
        if transport is not None:
            _finish_closing(transport)
        elif previous is not None:
            previous(loop, context)
        else:
            loop.default_exception_handler(context)

    loop.set_exception_handler(handler)
    try:
        yield
    finally:
        loop.set_exception_handler(previous)

def _reset_transport(context):
    """ The transport whose closing failed because its client reset the connection (`None` : another error) """
    if not isinstance(context.get('exception', None), ConnectionResetError): return None
    callback = getattr(context.get('handle', None), '_callback', None)
    if getattr(callback, '__name__', None) != '_call_connection_lost': return None
    return getattr(callback, '__self__', None)

def _finish_closing(transport):
    """ What `_call_connection_lost` does after its `shutdown` """
    sock, server = transport._sock, transport._server
    transport._sock = transport._server = None
    transport._called_connection_lost = True
    if sock is not None: sock.close()
    if server is not None: server._detach()
