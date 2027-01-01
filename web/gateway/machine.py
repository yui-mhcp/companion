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

""" The GPU machine of the bot : its state, its Wake-on-LAN. """

import json
import time
import socket
import asyncio
import logging
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

# how long the machine is reported `booting` after a magic packet, before giving up on it
DEFAULT_BOOT_TIMEOUT    = 300
# the bot is one LAN hop away : a health check that does not answer in a second is down
PROBE_TIMEOUT   = 1.5
MAX_PROBE   = 64 * 1024

class BotMachine:
    """
        The GPU machine of the bot, as the power button of the client sees it : `ready` (its `/health` answers),
        `booting` (a magic packet was sent less than `boot_timeout` seconds ago) or `off`

        Arguments :
            - bot_url   : the base url of the bot, as reachable from the gateway
            - mac / broadcast   : the MAC address of the machine (`None` : it is never woken up) and the LAN
                                  broadcast address of its magic packet
            - boot_timeout  : how long a wake-up is given before the machine is reported `off` again
    """
    def __init__(self, bot_url, *, mac = None, broadcast = '255.255.255.255', boot_timeout = DEFAULT_BOOT_TIMEOUT):
        self.bot_url    = bot_url.rstrip('/')
        self.mac    = mac
        self.broadcast  = broadcast
        self.boot_timeout   = boot_timeout
        # the only state of the gateway : what tells a booting machine from one that is off
        self.wake_time  = None

    async def status(self):
        """ `{state, bot, elapsed?}` : `bot` the `/health` of the bot when it is `ready` """
        health = await self.probe()
        if health is not None:
            self.wake_time = None
            return {'state' : 'ready', 'bot' : health}

        elapsed = None if self.wake_time is None else time.time() - self.wake_time
        if elapsed is not None and elapsed > self.boot_timeout:
            logger.warning('The bot did not answer {}s after the magic packet'.format(self.boot_timeout))
            self.wake_time, elapsed = None, None
        return {'state' : 'booting' if elapsed is not None else 'off', 'bot' : None, 'elapsed' : elapsed}

    async def wake(self, username = None):
        """ Send the magic packet unless the bot is up : the new status, `None` without MAC address """
        health = await self.probe()
        if health is not None:
            self.wake_time = None
            return {'state' : 'ready', 'bot' : health}
        if not self.mac: return None

        send_magic_packet(self.mac, self.broadcast)
        self.wake_time = time.time()
        logger.info('Magic packet sent to {} (broadcast {}) by `{}`'.format(self.mac, self.broadcast, username))
        return {'state' : 'booting', 'elapsed' : 0}

    async def probe(self):
        """ The `/health` of the bot, `None` when it does not answer """
        return await asyncio.get_running_loop().run_in_executor(None, _get_json, self.bot_url + '/health')

def send_magic_packet(mac, broadcast = '255.255.255.255', ports = (7, 9)):
    """
        Send a Wake-on-LAN magic packet : six `0xff` bytes followed by the target MAC repeated
        sixteen times, broadcast on the LAN (ports 7 and 9 are both commonly listened to)
    """
    address = mac.replace(':', '').replace('-', '').replace('.', '')
    if len(address) != 12:
        raise ValueError('Invalid MAC address : {}'.format(mac))

    packet = b'\xff' * 6 + bytes.fromhex(address) * 16

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        for port in ports: sock.sendto(packet, (broadcast, port))

def _get_json(url, timeout = PROBE_TIMEOUT):
    try:
        with urllib.request.urlopen(url, timeout = timeout) as response:
            return json.loads(response.read(MAX_PROBE).decode('utf-8'))
    except (urllib.error.URLError, OSError, ValueError):
        # unreachable (powered off), refusing the connection (booting) or answering garbage
        return None
