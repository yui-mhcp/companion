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

import os

class Feature:
    """
        A capability of a bot, registered by `Bot.register_feature` : its `@command`s, and optionally a
        `handle_text(message)` (the free texts), `modalities` + `handle_exchange(exchange)` (the exchanges of these
        modalities), and the hooks the bot asks its providers (see `Bot`)
    """
    def __init__(self):
        self.bot = None

    @property
    def name(self):
        return self.__class__.__name__.lower().replace('feature', '')

    @property
    def directory(self):
        """ The storage of the feature : `{bot.directory}/{name}` """
        return os.path.join(self.bot.directory, self.name) if self.bot is not None else None

    def set_bot(self, bot):
        self.bot = bot
        return self
