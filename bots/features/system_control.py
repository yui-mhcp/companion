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

import logging
import subprocess

from .feature import Feature
from ..core import Translation, command

logger = logging.getLogger(__name__)

GOODBYE_MESSAGE = Translation(
    en  = "Goodbye :)",
    fr  = "Au revoir :)"
)

REBOOT_MESSAGE  = Translation(
    en  = "See you soon !",
    fr  = "A bientôt !"
)

FAILED_MESSAGE  = Translation(
    en  = "The machine could not be powered off ({code})",
    fr  = "La machine n'a pas pu être éteinte ({code})"
)

DEFAULT_COMMAND = ('sudo', 'shutdown')

class SystemControl(Feature):
    """
        Power the machine off (or reboot it) on an admin's request. The conversations are closed
        first (`Bot.close_sessions` : the final summary and the memory cards of their active
        session), like a notebook closes its session at the end of a chat.

        Arguments :
            - command   : the `shutdown` command, followed by its `-h` / `-r` flag and its time
                          (default : `sudo shutdown`, which needs the right to run it without a
                          password). E.g. `('true', )` runs the whole sequence without powering off
    """
    def __init__(self, *, command = None):
        super().__init__()
        self.command    = tuple(command or DEFAULT_COMMAND)

    @command(description = Translation(
        en  = 'Shutdown the system',
        fr  = 'Eteint le système'
    ), admin = True)
    async def shutdown(self, * args, reboot = False, when = 'now', ** _):
        """
            Close the conversations, then run the `shutdown` command.

            `when` is passed as the TIME argument (`now`, `+5`, `23:30`...) : systemd's
            `shutdown` has no `-t` option, and defaults to `+1` when TIME is omitted
        """
        closed = await self.bot.close_sessions()
        logger.info('{} session(s) closed before the {}'.format(len(closed), 'reboot' if reboot else 'shutdown'))

        args = list(self.command) + ['-r' if reboot else '-h', str(when)]
        result = await self.bot._execute(subprocess.run, args)
        if result.returncode != 0:
            # the machine stays up : it serves the inputs again
            logger.error('`{}` failed with code {}'.format(' '.join(args), result.returncode))
            self.bot.closing = False
            return FAILED_MESSAGE.format(code = result.returncode)

        return GOODBYE_MESSAGE if not reboot else REBOOT_MESSAGE

    @command(description = Translation(
        en  = 'Reboot the system',
        fr  = 'Redémarre le système'
    ), admin = True)
    async def reboot(self, * args, ** kwargs):
        return await self.shutdown(* args, reboot = True, ** kwargs)
