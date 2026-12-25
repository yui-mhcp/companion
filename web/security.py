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
    The policy of the pages of the PWA, whatever serves them : the gateway (`web/gateway.py`) or the bot itself on a single
    machine (`web/local.py`). Standard library only.
"""

import re

# the policy of every page : its own scripts only (no inline one), no frame, no plugin. Styles may be inline (the
# accent of the deployment, the login form). `{connect}` : the WebSocket of the app (`'self'` misses it on some
# browsers)
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; "
    "media-src 'self' blob:; font-src 'self'; connect-src 'self'{connect}; worker-src 'self'; manifest-src 'self'; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
SECURITY_HEADERS    = {
    'X-Content-Type-Options'    : 'nosniff',
    'X-Frame-Options'   : 'DENY',
    # never to another origin (`no-referrer` would make the browsers send `Origin: null` with the forms)
    'Referrer-Policy'   : 'same-origin',
    'Cross-Origin-Opener-Policy'    : 'same-origin'
}
_HOST_RE    = re.compile(r'^[A-Za-z0-9.-]+(:\d{1,5})?$')

def security_headers(host):
    """ The headers of an answer to a request sent to `host` (its `Host` header) """
    # the socket of the app, on this host only (behind a proxy, the scheme of the request is not the one of the page)
    connect = ' wss://{0} ws://{0}'.format(host) if _HOST_RE.match(host or '') else ''
    return {'Content-Security-Policy' : CONTENT_SECURITY_POLICY.format(connect = connect), ** SECURITY_HEADERS}
