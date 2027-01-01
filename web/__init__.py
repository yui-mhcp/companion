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
    Standalone PWA front-end for a bot on the `WebPlatform` (see `bots.platforms.web.protocol`).

    This package is deliberately self-contained : it ships a single-screen web app (one
    `index.html` + static assets, vanilla ES modules, no build step) and exposes it
    as a plain `fastapi.APIRouter` (`router.py`). It also ships `gateway/`, the always-on front door that
    serves this router, authenticates the clients and wakes the GPU machine up (see its own
    docstring), and `local.py`, which serves it from the bot itself on a single machine.

    The front-end is generic : the name of the assistant, its icon, its accent, its theme and the
    prefix of the local storage keys come from the deployment (`create_router`), so that every bot
    (Kiki, Totoro) serves the same files, and renaming a bot never breaks an installed PWA. So does
    its language (`lang`, English by default) : its texts are those of `locales/<lang>.json` (see
    `i18n.py`), filled in the pages at startup and given to the scripts by `/locale.js`.

    The icon is a file of `static/` or any file of the machine (an absolute path, e.g. in
    `/etc/bots/<name>/`) : it stays out of the repository. A theme is a stylesheet of
    `static/themes/`, loaded after the base one : it redefines its tokens and adds its decorations.
    Both are served under a url versioned by their content (`?v=<hash>`), read once at startup. An avatar is a folder
    out of the repository too (see `avatar.py`), without which the app offers none.

    The router serves everything itself (no `StaticFiles` mount) :
        - ``GET /``                     the app shell (index.html, with the name and the icon)
        - ``GET /config.js``            the per-deployment config (`window.APP_CONFIG`)
        - ``GET /locale.js``            the texts of its language (`window.APP_LOCALE`)
        - ``GET /sw.js``                the service worker, served at the root so its scope is ``/``, told the files of
                                        the app and their version (a digest of their content)
        - ``GET /manifest.webmanifest`` the PWA manifest ("Add to Home Screen"), generated
        - ``GET /icon.<ext>``           the icon of the deployment (wherever its file lives)
        - ``GET /avatar/{path}``        the files of the 3D avatar of the deployment, if any
        - ``GET /static/{path}``        css / js / themes / fonts, path-traversal guarded

    A text is sent compressed, and asked again at each use : the answer is an empty 304 while its content is the one the
    client has (`assets.py`). The files holding a version in their url (the avatar, `static/vendor/`) are kept for good.

    Where it runs : the router is mounted on the **gateway**, not on the bot. The bot machine is
    powered off most of the time, so the app shell has to be served by something that is always
    up ; everything the router serves is static, which makes the split free. The bot is left with
    its API only (``/events``, ``/health``), and the two halves are stitched back together by
    the reverse proxy under a single origin.

    Security posture : nothing served here is a secret. Authentication is the gateway's job (a
    login form and a signed cookie), and the token the bot expects is injected as an
    ``X-Token`` header by the reverse proxy — it never reaches the browser.

    TLS : `getUserMedia` (mic + camera), `crypto.subtle` (the ids of the uploads) and the service
    worker require a secure context. This is provided by the reverse proxy in front of the
    gateway — nothing to configure here.

    Dependencies : the standard library and `fastapi` only, never `bots` (the front-end knows the
    version of the protocol it speaks itself : `PROTOCOL_VERSION` of `static/js/net/protocol.js`).
"""

from .assets import DEFAULT_THEME_COLOR, STATIC_DIR, THEMES_DIR, VENDOR_DIR, icon_asset, theme_asset
from .router import create_router
