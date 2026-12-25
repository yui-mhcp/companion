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
import logging

from threading import Lock

from loggers import timer
from ..core import command
from .voice_call import VoiceCall
from utils.threading import run_in_thread

logger = logging.getLogger(__name__)

class VideoCall(VoiceCall):
    """
        A `VoiceCall` with the screen of a user : a screenshot (from the `HTTPScreenMirror` at `url`) is taken at each
        transcription (`screenshot_mode = 'stt'`) or answer (`llm`), and attached to the next turn

        Arguments (in addition to `VoiceCall`) :
            - url   : the address of the screen mirror (default : `SCREEN_MIRROR_URL`)
            - screenshot_mode   : when a screenshot is taken (`stt`, `llm`)
    """
    def __init__(self, *, url = None, screenshot_mode = 'stt', ** kwargs):
        self.url = url or os.environ.get('SCREEN_MIRROR_URL')
        self.screenshot_mode    = screenshot_mode
        
        super().__init__(** kwargs)
        
        self._last_frame    = None
        self._frame_index   = 0
        self._screen_mirror = None
        self._screenshot_mutex  = Lock()
    
    @property
    def screenshots_dir(self):
        return os.path.join(self.media_dir, 'screenshots') if self._join_message is not None else None

    def get_frame(self):
        with self._screenshot_mutex:
            frame = self._last_frame
            self._last_frame = None
        return frame

    @run_in_thread
    @timer
    def make_screenshot(self):
        from utils.image import HTTPScreenMirror, save_image
        
        with self._screenshot_mutex:
            if self._last_frame is not None:
                return
            
            if self._screen_mirror is None:
                try:
                    self._screen_mirror = HTTPScreenMirror(self.url)
                    logger.info('Screen mirror initialized !')
                except:
                    return

            self.add_event('[SCREENSHOT] Start')
            _, frame = self._screen_mirror.read()
            if frame is None:
                self._screen_mirror = None
                return
            self.add_event('[SCREENSHOT] End')

            frame = frame[:, :, ::-1]

            index = self._frame_index
            filename = os.path.join(self.screenshots_dir, 'screenshot-{}.png'.format(index))
            self._frame_index   += 1
            self._last_frame    = {
                'image' : filename, 'type' : 'image', 'screenshot' : True, 'raw' : frame
            }

        if logger.isEnabledFor(logging.DEBUG):
            logger.info('Screenshot saved to {}'.format(filename))
        if index == 0:
            os.makedirs(self.screenshots_dir, exist_ok = True)

        save_image(image = frame, filename = filename)
    
    def start_transcript(self, audio, user_id, infos, index):
        async_res = super().start_transcript(audio, user_id, infos, index)
        if self.screenshot_mode == 'stt': self.make_screenshot()
        return async_res

    def _collect_attachments(self, user_id):
        """ The new files of `user_id`, then the last screenshot (replacing the previous one) """
        if self.screenshot_mode == 'llm': self.make_screenshot()
        super()._collect_attachments(user_id)

        frame = self.get_frame()
        if frame is not None:
            logger.info('Adding screenshot to attachments')
            self._attachments['image'] = [
                img for img in self._attachments.get('image', []) if not img.get('screenshot', False)
            ] + [frame]

    @command
    async def screenshot(self, message, ** kwargs):
        self.make_screenshot()