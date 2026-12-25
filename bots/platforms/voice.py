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
    `VoicePlatform` : a platform with voice channels, the contract of `VoiceCall`.
"""

import numpy as np

from abc import abstractmethod
from dataclasses import dataclass

from .platform import Platform

@dataclass
class Audio:
    """ A chunk of audio of a speaker in a voice channel """
    user    : str
    user_id : str

    channel : str
    channel_id  : str

    server  : str
    server_id   : str

    audio   : np.ndarray

class VoicePlatform(Platform):
    """ A platform whose voice channels a bot joins : it hears each speaker by chunks (`Audio`, `fps` chunks per second
        at `rate`) and plays audio there """
    @property
    def chunk_time(self):
        return 1. / self.fps

    @property
    def chunk_size(self):
        return self.rate // self.fps

    @property
    @abstractmethod
    def fps(self):
        """ The number of chunks per second """

    @property
    @abstractmethod
    def rate(self):
        """ The audio sampling rate """

    @abstractmethod
    async def connect_voice(self, message, callback):
        """ Join the voice channel of `message`, `callback(Audio)` called for each chunk heard : the voice client """

    @abstractmethod
    async def disconnect_voice(self, message):
        """ Leave the voice channel : the voice client, `None` when not in one """

    @abstractmethod
    def play_audio(self, audio, audio_time, rate = None):
        """ Play an audio in the voice channel """

    @abstractmethod
    def stop_playing(self):
        """ Stop playing audio """
