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
    Always-on front door for a bot on the `WebPlatform`.

    The bot runs on a GPU machine that is powered off most of the time, so everything that must
    answer *even then* is hosted here (typically a raspberry pi on the same LAN) :

        - the PWA itself (the `web` router : app shell, service worker, manifest, static assets) ;
        - the authentication : a login form and a signed, `HttpOnly` session cookie ;
        - the accounts : the only writer of the users file. Its admins create guest accounts from the app (an
          invitation link, the person choosing its own password), give a new link (which revokes the previous
          password) or delete an account ; the bot receives a copy of the accounts without passwords nor tokens
          (`web.sync`, pushed by the gateway : only the gateway knows where the bot is) ;
        - ``POST /wake``, which sends the Wake-on-LAN magic packet to the GPU machine (to every account, or
          to the admins only : `wake`) ;
        - ``GET /status``, which tells the client whether the bot is `off` / `booting` / `ready`, whether its user
          may wake it (`can_wake`) and whether it is an admin of the accounts (`is_admin`).

    This app is **never in the data path** : ``/events`` (the WebSocket, which carries the
    inputs, the audio included) and ``/files/*`` (the images of the thread) are proxied straight
    to the bot by the reverse proxy sitting in front, which only asks `GET /auth/verify` whether a
    request may go through. Nothing heavy therefore transits through this process. The magic
    packet, on the other hand, is a layer-2 broadcast : it cannot be routed through a VPN, hence
    the need for a machine on the bot's own LAN.

    Expected reverse-proxy setup (Caddy, on the same machine) :

        handle /auth/* {
            respond 404                             # forward_auth calls the gateway directly
        }
        @bot path /events /files/*
        handle @bot {
            @foreign {                              # a WebSocket opened by another page
                path /events
                not header Origin https://<the domain>
            }
            route {
                request_header -X-Token             # never the client's own
                forward_auth 127.0.0.1:<gateway port> {
                    uri /auth/verify
                    copy_headers X-Token            # injected on the request sent to the bot
                }
                respond @foreign 403
                reverse_proxy <bot>
            }
        }
        handle {
            reverse_proxy 127.0.0.1:<gateway port> {  # the PWA, /login, /invite, /accounts, /status, /wake
                header_up X-Forwarded-For {client_ip}
            }
        }

    Only `/events` and `/files/*` reach the bot : its route `/internal/accounts` (the accounts pushed by this gateway)
    must never be routed. `/auth/verify` must not be routed publicly either : it answers with the token of the bot,
    which therefore never reaches the browser.

    Security :
        - the only client-side secrets are cookies, `HttpOnly` (out of reach of any script), `__Host-` (never set nor
          overwritten by a sibling domain, e.g. the gateway of another bot), bound to the password of their account
          (changing it, or removing the account, revokes them) and signed with a key derived from `COOKIE_SECRET`
          (rotating it revokes every cookie) ;
        - every request changing something (`POST`, `PUT`, `DELETE`) must come from a page of this origin (its
          `Origin`, else `Sec-Fetch-Site`) : the sibling domains are the same « site », `SameSite` alone lets them in ;
        - every page is served with a strict policy (`web/security.py` : no inline script, no frame) ;
        - an action on the accounts asks the password of the admin again, at most every `ELEVATION_TTL` seconds (the
          elevation cookie) : a stolen session or an injected script never creates an access of its own ;
        - an invitation code is shown once to its admin, in the fragment of its link, valid `INVITE_TTL` seconds and
          used once (only its digest is stored) ;
        - the logins are limited per client (`LoginAttempts`) and slowed down per account (`AccountThrottle`), the
          hashes computed `MAX_HASHING` at a time.

    The login rate limit counts the clients by their address : behind another proxy (e.g. a VPS
    terminating TLS), declare it in Caddy's `trusted_proxies`, so that `{client_ip}` is the real
    client, and keep `FORWARDED_ALLOW_IPS` to the local Caddy (`127.0.0.1`, the default).

    Modules : `app.py` (`create_gateway`), `state.py` (what its routes share), the routes (`session.py`, `invitations.py`,
    `accounts.py`), `machine.py` (the GPU machine), `pages.py` (the forms) and `cli.py` (`main`).

    Standard library + `fastapi` / `uvicorn` only, like the whole `web` package (never `bots`, `utils` nor
    `models`) : the installation on the pi stays minimal.
"""

from .app import create_gateway
from .cli import add_user, delete_user, main, set_password
from .state import cookie_name
