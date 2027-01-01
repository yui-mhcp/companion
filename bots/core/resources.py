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
    The models of a bot, loaded and released **per model**, grouped into profiles.

    The model features (`LLMFeature`, `STTFeature`, `TTSFeature`, ...) are shared by every conversational mode of the
    bot : the `ResourceManager` is their only owner, so that no mode stops a model another one still uses. It provides :
        - one status per model (`off` / `loading` / `ready` / `error`), and the capabilities
          they give : the profiles whose models are all ready ;
        - `ensure(profile)` : loads the missing models of a profile, concurrent calls awaiting
          the same loading. This is what an exchange calls before running (`Bot`), so
          that an input sent to a cold server loads what it needs ;
        - `release(profile)` : stops the models of a profile that its sub-profiles do not use ;
        - the permissions : the `public` profiles may be loaded by anyone, the other ones and
          any release by an admin only ;
        - a `State` event, emitted to every client at each change, and at each progress of a loading (a model with an
          attribute `on_progress`, see `ProcessFeature`).

    Each model is started with its own **fixed** configuration (`start_kwargs`), whatever the
    mode that needs it : a model process is shared, so its configuration cannot depend on the
    mode that started it first.

    A model is only reported `off` once its process has exited : a release followed by a quick
    reload must not run two copies of a model at once (the memory of the first one would not
    be released yet). Conversely, a `ready` model whose process died (a crash) is reported `off`,
    and the next `ensure` loads it again — instead of serving requests to a dead process.
"""

import asyncio
import collections
import logging

from .events import State, UNAUTHORIZED, DOWNLOAD_FAILED, LOADING_FAILED, UNKNOWN_PROFILE
from .exchange import ExchangeError
from .commands import command
from .translation import Translation

logger = logging.getLogger(__name__)

OFF     = 'off'
LOADING = 'loading'
READY   = 'ready'
ERROR   = 'error'

# the stage of a progress (see `events.State`) during which a failure is the one of the network
DOWNLOAD    = 'download'

# loading a model takes minutes : `Process.is_running` is a round-trip that only gets answered
# once the worker starts consuming its input stream, i.e. after the model is loaded
DEFAULT_LOADING_TIMEOUT = 600
# how long a stopped model may take to exit (and release its memory) before being terminated
DEFAULT_STOP_TIMEOUT    = 60

LOADED_MESSAGE  = Translation(
    en = 'Profile `{profile}` is ready', fr = 'Le profil `{profile}` est prêt'
)
RELEASED_MESSAGE    = Translation(
    en = 'Released : {models}', fr = 'Modèles libérés : {models}'
)
NOTHING_RELEASED_MESSAGE    = Translation(
    en = 'Nothing to release', fr = 'Rien à libérer'
)
RESOURCE_ERROR_MESSAGE  = Translation(
    en = 'Error : {code}', fr = 'Erreur : {code}'
)

class ResourceManager:
    """
        Arguments :
            - models    : `{name : feature}`, the model features (anything with `start(**)`,
                          `stop(wait, timeout)` and `is_running(timeout)`, typically a
                          `ProcessFeature`). Their commands are registered by the bot
            - profiles  : `{profile : [model names]}`, in loading order
                          (e.g. `{'text' : ['llm'], 'voice' : ['llm', 'stt', 'tts']}`)
            - public    : the profiles any user may load (the other ones are admin-only)
            - start_kwargs  : `{name : kwargs}`, the fixed configuration of each model
            - timeout   : how long the loading of a model may take, in seconds
            - stop_timeout  : how long a stopped model may take to exit, in seconds
    """
    def __init__(self,
                 models,
                 profiles,
                 *,
                 public = ('text', ),
                 start_kwargs   = None,
                 timeout    = DEFAULT_LOADING_TIMEOUT,
                 stop_timeout   = DEFAULT_STOP_TIMEOUT
                ):
        for profile, names in profiles.items():
            unknown = [name for name in names if name not in models]
            if unknown:
                raise ValueError('Profile `{}` uses unknown models : {}'.format(profile, unknown))

        self.models = dict(models)
        self.profiles   = {profile : list(names) for profile, names in profiles.items()}
        self.public = tuple(public)
        self.start_kwargs   = dict(start_kwargs or {})
        self.timeout    = timeout
        self.stop_timeout   = stop_timeout

        self.bot    = None

        self._states    = {name : OFF for name in self.models}
        self._tasks = {}
        self._progress  = {}    # the last progress of the loading models
        self._failures  = {}    # the error codes of the models whose last loading failed
        self._emissions = set()
        self._ensuring  = collections.Counter()    # the profiles being loaded by an allowed `ensure`

    @property
    def states(self):
        """ The state of each model, a `ready` one whose process died being `off` """
        dead = set(self._dead())
        return {name : OFF if name in dead else state for name, state in self._states.items()}

    @property
    def capabilities(self):
        """ The profiles whose models are all ready """
        states = self.states
        return [
            profile for profile, names in self.profiles.items()
            if all(states[name] == READY for name in names)
        ]

    def set_bot(self, bot):
        self.bot    = bot
        for feature in self.models.values():
            if hasattr(feature, 'set_bot'): feature.set_bot(bot)
        return self

    def get_state(self):
        """ The `State` event describing the models """
        return State(
            models  = self.states, capabilities = self.capabilities, progress = dict(self._progress) or None
        )

    def get_status(self):
        """ The json-able status reported by the platform health endpoint """
        state = self.get_state().to_dict()
        state.pop('type')
        return state

    def has_profile(self, profile):
        return profile in self.profiles

    def get_profiles(self, origin = None):
        """ `{profile : {'models', 'loadable'}}` : the profiles, and whether `origin` may load them """
        return {
            profile : {'models' : list(names), 'loadable' : self.can_load(profile, origin)}
            for profile, names in self.profiles.items()
        }

    def profile_of(self, name):
        """ The smallest profile using the model `name` (`None` if no profile uses it) """
        profiles = [profile for profile, names in self.profiles.items() if name in names]
        return min(profiles, key = lambda p: len(self.profiles[p])) if profiles else None

    def can_load(self, profile, origin = None):
        """ Whether `origin` (a `Message`, `None` for the bot itself) may load `profile` """
        return origin is None or profile in self.public or self._is_admin(origin)

    def is_available(self, profile):
        """ Whether the models of `profile` are ready or being loaded (by a loading of a profile using them all, or one
            at a time) : an input waits for them, whoever its author """
        if profile not in self.profiles: return False
        names = set(self.profiles[profile])
        if any(names <= set(self.profiles[other]) for other, count in self._ensuring.items() if count > 0): return True
        states = self.states
        return all(states[name] == READY or name in self._tasks for name in names)

    def can_release(self, origin = None):
        return origin is None or self._is_admin(origin)

    def sub_profiles(self, profile):
        """ The other profiles whose models are all part of `profile` """
        models = set(self.profiles[profile])
        return [
            other for other, names in self.profiles.items()
            if other != profile and set(names) <= models
        ]

    async def ensure(self, profile, origin = None):
        """
            Load the models of `profile` that are not ready yet, in order (the models being loaded awaited, whoever
            asks)

            Raises an `ExchangeError` (`unknown_profile`, `unauthorized`, `loading_failed` or `download_failed`) :
            it is meant to be called by an exchange, whose final status then carries the code
        """
        self._check_profile(profile)
        await self._reap()

        missing = [name for name in self.profiles[profile] if self._states[name] != READY]
        if not missing: return True

        # a profile being loaded is awaited by anyone : loading one is the permission
        if not self.can_load(profile, origin) and not self.is_available(profile):
            raise ExchangeError(UNAUTHORIZED, 'Not allowed to load the profile `{}`'.format(profile))

        self._ensuring[profile] += 1
        try:
            for name in missing:
                if not await self.load_model(name):
                    code = self._failures.get(name, LOADING_FAILED)
                    raise ExchangeError(code, 'The model `{}` failed to load'.format(name))
        finally:
            self._ensuring[profile] -= 1
            if self._ensuring[profile] <= 0: del self._ensuring[profile]
        return True

    async def ensure_model(self, name, origin = None):
        """ Load the model `name` through its smallest profile (permissions included) """
        profile = self.profile_of(name)
        if profile is None:
            raise ExchangeError(UNKNOWN_PROFILE, 'No profile uses the model `{}`'.format(name))
        return await self.ensure(profile, origin)

    async def load_model(self, name):
        """ Load the model `name` (if not ready yet), and return whether it is ready """
        if self._states[name] == READY: return True

        task = self._tasks.get(name, None)
        if task is None:
            task = self._tasks[name] = asyncio.ensure_future(self._load(name))
        # shielded : a cancelled caller must not cancel a loading other callers are awaiting
        return await asyncio.shield(task)

    async def release(self, profile = None, origin = None):
        """
            Stop the models of `profile` that none of its sub-profiles uses (e.g. releasing
            `voice` keeps the LLM of `text`), or every model if `None`. The open exchanges of
            the affected profiles (an exchange of modality `m` relies on the profile `m`) are
            aborted first, and a loading model is stopped once loaded.
            Returns the names of the stopped models
        """
        if not self.can_release(origin):
            raise ExchangeError(UNAUTHORIZED, 'Not allowed to release the models')

        if profile is None:
            names = list(self.models)
        else:
            self._check_profile(profile)
            kept    = {name for sub in self.sub_profiles(profile) for name in self.profiles[sub]}
            names   = [name for name in self.profiles[profile] if name not in kept]

        # the exchanges relying on a model about to be stopped would fail : abort them first
        active  = {name for name in names if self._states[name] != OFF or name in self._tasks}
        affected    = [p for p, models in self.profiles.items() if set(models) & active]
        if affected and self.bot is not None and getattr(self.bot, 'exchanges', None) is not None:
            await self.bot.exchanges.abort_all(affected)

        stopped = []
        for name in names:
            task = self._tasks.get(name, None)
            if task is not None: await asyncio.shield(task)

            if self._states[name] != OFF:
                await self.bot._execute(self._stop_model, name)
                stopped.append(name)

        if stopped: await self._emit_state()
        return stopped

    def stop(self):
        """ Stop every model (blocking), e.g. when the bot stops : a model still loading is not waited for """
        for name in self.models:
            self._stop_model(name, timeout = 0 if self._states[name] == LOADING else self.stop_timeout)

    def _dead(self):
        """ The `ready` models whose process is not alive anymore (a model without `is_alive` never is) """
        return [
            name for name, state in self._states.items()
            if state == READY and callable(getattr(self.models[name], 'is_alive', None))
            and not self.models[name].is_alive()
        ]

    async def _reap(self):
        """ Stop the `ready` models whose process died (`off`, so that they are loaded again) """
        dead = self._dead()
        for name in dead:
            logger.warning('The process of the model `{}` died : it is reported `off`'.format(name))
            await self.bot._execute(self._stop_model, name)
        if dead: await self._emit_state()

    async def _load(self, name):
        self._failures.pop(name, None)
        if hasattr(self.models[name], 'on_progress'):
            loop = asyncio.get_running_loop()
            self.models[name].on_progress = lambda progress: _call_in(loop, self._set_progress, name, progress)

        await self._set_state(name, LOADING)
        try:
            ready = await self.bot._execute(
                _start_and_check, self.models[name], self.timeout, self.start_kwargs.get(name, {})
            )
        except Exception as e:
            logger.error('The model `{}` failed to load : {}'.format(name, e), exc_info = e)
            ready = False
        finally:
            self._tasks.pop(name, None)

        # a failed model is stopped, but its `error` state is kept : it tells the clients why a
        # capability is missing (until it is released or loaded again)
        if not ready:
            downloading = self._progress.get(name, {}).get('stage', None) == DOWNLOAD
            self._failures[name] = DOWNLOAD_FAILED if downloading else LOADING_FAILED
            await self.bot._execute(self._stop_model, name, ERROR)

        await self._set_state(name, READY if ready else ERROR)
        return ready

    def _stop_model(self, name, state = OFF, *, timeout = None):
        """ Stop the model `name` and wait for it to exit (blocking), at most `timeout` (default : `stop_timeout`) """
        try:
            self.models[name].stop(wait = True, timeout = self.stop_timeout if timeout is None else timeout)
        except Exception as e:
            logger.error('Failed to stop the model `{}` : {}'.format(name, e))
        self._states[name] = state

    async def _set_state(self, name, state):
        logger.info('Model `{}` : {} -> {}'.format(name, self._states[name], state))
        self._states[name] = state
        if state != LOADING: self._progress.pop(name, None)
        await self._emit_state()

    def _set_progress(self, name, progress):
        """ The progress of the loading of `name` (on the loop), a late one being ignored """
        if self._states[name] != LOADING: return
        self._progress[name] = progress
        task = asyncio.ensure_future(self._emit_state())
        self._emissions.add(task)
        task.add_done_callback(self._emissions.discard)

    async def _emit_state(self):
        if self.bot is not None: await self.bot.emit(None, self.get_state())

    def _check_profile(self, profile):
        if profile not in self.profiles:
            raise ExchangeError(UNKNOWN_PROFILE, 'Unknown profile `{}`'.format(profile))

    def _is_admin(self, origin):
        return self.bot is not None and self.bot.is_admin(origin)

    """ Commands (the admin console) """

    @command(description = Translation(
        en = 'Load the models of a profile', fr = "Charge les modèles d'un profil"
    ))
    async def load(self, message, profile = 'text', ** _):
        try:
            await self.ensure(profile, message)
        except ExchangeError as e:
            return RESOURCE_ERROR_MESSAGE.format(code = e.code)
        return LOADED_MESSAGE.format(profile = profile)

    @command(name = 'release', admin = True, description = Translation(
        en = 'Release the models of a profile (all of them by default)',
        fr = "Libère les modèles d'un profil (tous par défaut)"
    ))
    async def release_models(self, message, profile = None, ** _):
        try:
            stopped = await self.release(profile, message)
        except ExchangeError as e:
            return RESOURCE_ERROR_MESSAGE.format(code = e.code)
        if not stopped: return NOTHING_RELEASED_MESSAGE
        return RELEASED_MESSAGE.format(models = ', '.join(stopped))

def _call_in(loop, fn, * args):
    """ Call `fn` in `loop`, from any thread """
    try:
        loop.call_soon_threadsafe(fn, * args)
    except RuntimeError:
        # the bot is stopped
        pass

def _start_and_check(feature, timeout, kwargs):
    return feature.start(** kwargs).is_running(timeout = timeout)
