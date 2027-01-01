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

""" The pages served before the session : the login form, an invitation. """

import os
import json

from html import escape

from ..assets import DEFAULT_ACCENT, STATIC_DIR, fill, icon_asset, slug, theme_link
from ..i18n import Locale

# the forms, their texts filled in the language of the deployment (`Locale.fill`)
LOGIN_FORM  = '''<form method="post" action="/login">
        <label for="username">{t:login.username}</label>
        <input id="username" name="username" type="text" autocomplete="username"
               autocapitalize="none" autocorrect="off" required autofocus>

        <label for="password">{t:login.password}</label>
        <input id="password" name="password" type="password" autocomplete="current-password" required>

        <button type="submit">{t:login.submit}</button>
      </form>'''
# `{texts}` : those `invite.js` shows
INVITE_FORM = '''<p class="error" id="invite-error" role="alert" hidden></p>
      <form id="invite-form" data-texts="{texts}" hidden>
        <label for="invite-username">{t:invite.username}</label>
        <input id="invite-username" name="username" type="text" autocomplete="username" readonly>

        <label for="invite-password">{t:invite.password}</label>
        <input id="invite-password" name="password" type="password" autocomplete="new-password" minlength="12" required>

        <label for="invite-confirm">{t:invite.confirm}</label>
        <input id="invite-confirm" name="confirm" type="password" autocomplete="new-password" minlength="12" required>

        <button type="submit" id="invite-submit">{t:invite.submit}</button>
      </form>
      <script src="/static/invite.js"></script>'''

def login_content(locale):
    return locale.fill(LOGIN_FORM)

def invite_content(locale):
    return locale.fill(INVITE_FORM).replace('{texts}', escape(json.dumps(locale.get('invite'), ensure_ascii = False)))

def auth_page(name, accent = None, *, icon = None, theme = None, locale = None):
    """ `page(subtitle, content, error = None)` : a form of `name` (the login, an invitation), served before the
        session, its `error` shown as an alert (announced by the screen readers as soon as the page shows it).
        `subtitle` and `error` are keys of `locale`, the texts of the deployment, `icon` / `theme` its `icon_asset` /
        `theme_asset` """
    icon    = icon or icon_asset()
    locale  = locale or Locale()
    with open(os.path.join(STATIC_DIR, 'login.html'), 'r', encoding = 'utf-8') as file:
        # the storage prefix of the preferences of the app (its theme) : the one of its `config.js`
        template = fill(
            file.read().replace('{theme}', theme_link(theme)),
            lang = locale.lang, storage_prefix = slug(name), name = name, accent = accent or DEFAULT_ACCENT, icon = icon['url']
        )

    def render(subtitle, content, error = None):
        alert = '<p class="error" role="alert">{}</p>'.format(escape(locale.t(error))) if error else ''
        return template.replace('{subtitle}', escape(locale.t(subtitle))).replace('{error}', alert).replace('{content}', content)
    return render
