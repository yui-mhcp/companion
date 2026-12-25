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

""" Shared builders of the bot tests : a bot on a recording platform, fake model features, messages. """

import time
import asyncio
import threading

from bots.core.message import Message
from bots.core.bot import Bot
from bots.platforms.platform import Platform
from bots.core.events import ExchangeStatus, State
from bots.core.resources import ResourceManager

PROFILES    = {'text' : ['llm'], 'voice' : ['llm', 'stt', 'tts']}

class RecordingPlatform(Platform):
    """ A platform recording what it sends (`replies`), its admins `admin_ids`, served until `aclose` """
    name    = 'test'

    def __init__(self, ** kwargs):
        super().__init__(** kwargs)
        self.replies    = []
        self.closed = 0
        self._stopped   = None

    async def serve(self):
        self._stopped = asyncio.Event()
        await self._stopped.wait()

    async def aclose(self):
        self.closed += 1
        if self._stopped is not None: self._stopped.set()

    async def send(self, message, text, ** kwargs):
        self.replies.append(text)
        return len(self.replies)

    async def edit(self, message, response, text, ** kwargs):
        self.replies.append(text)
        return response

class RecordingBot(Bot):
    """ A `Bot` on a `RecordingPlatform` (its `admin_ids`, its `replies`) : it records the emitted events """
    def __init__(self, *, admin_ids = (), platforms = (), ** kwargs):
        kwargs.setdefault('name', 'test')
        self.platform = RecordingPlatform(admin_ids = admin_ids)
        super().__init__(platforms = [self.platform, * platforms], ** kwargs)

        self.events     = []
        self.add_listener(lambda origin, event, payload: self.events.append((origin, event, payload)))

    @property
    def replies(self):
        return self.platform.replies

    def of_type(self, kind):
        return [event for _, event, _ in self.events if isinstance(event, kind)]

    def statuses(self, exchange_id = None):
        """ The statuses emitted for `exchange_id` (every exchange if `None`), in order """
        return [
            event.status for event in self.of_type(ExchangeStatus)
            if exchange_id is None or event.exchange_id == exchange_id
        ]

    def states(self):
        return self.of_type(State)

class FakeModel:
    """ A `ProcessFeature`-like model : `start` / `is_running` / `stop`, optionally slow or failing """
    def __init__(self, name, *, ready = True, delay = 0.):
        self.name   = name
        self.ready  = ready
        self.delay  = delay

        self.bot    = None
        self.started    = []
        self.stopped    = 0
        self.stop_kwargs    = []
        self.running    = False
        self.gate   = None

    def set_bot(self, bot):
        self.bot = bot
        return self

    def start(self, ** kwargs):
        self.started.append(kwargs)
        self.running = True
        return self

    def is_running(self, timeout = None):
        if self.gate is not None: self.gate.wait(timeout = 5)
        if self.delay: time.sleep(self.delay)
        return self.ready

    def stop(self, ** kwargs):
        self.stopped += 1
        self.stop_kwargs.append(kwargs)
        self.running = False

    def block(self):
        """ Make `is_running` wait until `release` is called (to observe a pending loading) """
        self.gate = threading.Event()
        return self.gate

class EchoFeature:
    """
        A plain feature (not a `Feature` : those are singletons) handling the given modalities
        by calling `handler(exchange)`, which defaults to recording the exchange
    """
    def __init__(self, modalities = ('text', ), handler = None):
        self.modalities = tuple(modalities)
        self.handler    = handler
        self.handled    = []
        # the content of each input while it is handled (a closed exchange drops its audio)
        self.inputs = []
        self.bot    = None

    def set_bot(self, bot):
        self.bot = bot
        return self

    async def handle_exchange(self, exchange):
        self.handled.append(exchange)
        self.inputs.append(dict(exchange.data))
        if self.handler is not None: await self.handler(exchange)

def make_models(** kwargs):
    return {name : FakeModel(name, ** kwargs.get(name, {})) for name in ('llm', 'stt', 'tts')}

def make_resources(models = None, ** kwargs):
    return ResourceManager(models or make_models(), PROFILES, ** kwargs)

def make_message(user_id = 'anna', *, channel_id = None, context = None, text = '', is_dm = True, platform = 'test'):
    """ A message of `platform` (default : the `RecordingPlatform` of a `RecordingBot`) """
    return Message(
        platform    = platform,
        context = context,
        text    = text,
        user    = user_id.capitalize(),
        user_id = user_id,
        channel = channel_id or user_id,
        channel_id  = channel_id or user_id,
        is_dm   = is_dm
    )
