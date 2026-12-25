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
    Your own companion, on your own machine : one process, a config, and a page in your browser.

        python companion.py examples/memory.yaml

    then open http://localhost:8080. The model is downloaded and loaded at the first message.

    The config says who the companion is (its persona, its name `gen_params.agent`, its language `model.lang`), its model
    and its memory : see `examples/`. Its conversations and its memories are written in `data/<name>/` (`--data`) : keep
    this folder to keep them, never share it between two companions running at once.

    The companion answers this machine only, without login (see `web/local.py`). To reach it from a phone, or to share it,
    the web interface is served by a gateway with accounts instead (see `web/gateway.py`).
"""

import os
import re
import secrets
import argparse

from bots.core import Bot
from bots.core.resources import ResourceManager
from bots.features import LLMFeature, TextChat
from bots.platforms.web import WebPlatform
from web.local import HOST, mount_local

DEFAULT_PORT    = 8080
DEFAULT_NAME    = 'Companion'
DEFAULT_USER    = 'User'
# the id of the account of the only user, i.e. of its conversation : its name may change
USER_ID     = 'local'
# the first start downloads the models (several GB)
LOADING_TIMEOUT = 4 * 3600

def build_companion(config, *, port = DEFAULT_PORT, data = None, user = DEFAULT_USER):
    """
        The `Bot` of an experiment config, on the web interface of this machine only

        Arguments :
            - config    : the path of the config (see `examples/`)
            - port      : the port of the page
            - data      : where the conversations and the memories are written (default : `data/<name>`)
            - user      : the name of the user, given to the companion
    """
    # the text documents are read in the messages : no index of their own, which would need another model
    llm     = LLMFeature.from_experiment(config, use_documents = False)
    model   = llm.config['model']
    check_model(model)

    name    = llm.config.get('agent', None) or DEFAULT_NAME
    # drawn at each start : only this process knows it
    token   = secrets.token_urlsafe(32)
    web     = WebPlatform(
        host    = HOST,
        port    = port,
        tokens  = {token : {'user_id' : USER_ID, 'user' : user, 'is_admin' : True}}
    )
    bot = Bot(
        name    = name,
        lang    = (model.get('lang', None) if isinstance(model, dict) else None) or 'en',
        directory   = data or os.path.join('data', slug(name)),
        resources   = ResourceManager({'llm' : llm}, {'text' : ['llm']}, timeout = LOADING_TIMEOUT),
        features    = [TextChat()],
        platforms   = [web]
    )
    mount_local(web.app, token = token, port = port, name = name, lang = bot.lang)
    return bot

def check_model(model):
    """ Raise a `FileNotFoundError` when `llama-server` is needed and not installed (else known at the first message) """
    if not isinstance(model, dict) or model.get('runtime', None) != 'llama_cpp': return
    from runtimes.llama_cpp.server import find_server, is_url

    if not is_url(model.get('path', None)): find_server(model.get('server_path', None))

def slug(name):
    """ The name of the folder of the companion `name` """
    return re.sub(r'[^\w-]+', '-', name.lower()).strip('-') or DEFAULT_NAME.lower()

def main(argv = None):
    parser = argparse.ArgumentParser(description = 'Your own companion, on your own machine')
    parser.add_argument('config', help = 'the config of the companion, e.g. examples/memory.yaml')
    parser.add_argument('--port', type = int, default = DEFAULT_PORT, help = 'the port of the page (default : %(default)s)')
    parser.add_argument('--data', help = 'where its conversations and its memories are written (default : data/<name>)')
    parser.add_argument('--user', default = DEFAULT_USER, help = 'your name, given to the companion (default : %(default)s)')
    args = parser.parse_args(argv)

    try:
        bot = build_companion(args.config, port = args.port, data = args.data, user = args.user)
    except (OSError, ValueError) as e:
        parser.error(str(e))

    print('{} is on http://localhost:{} (Ctrl+C to stop)'.format(bot.name, args.port), flush = True)
    bot.run()

if __name__ == '__main__':
    main()
