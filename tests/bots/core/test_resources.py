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

""" Tests for :mod:`bots.core.resources` : loading per model, profiles, permissions, states. """

import asyncio

import pytest

from bots.core.events import DOWNLOAD_FAILED, LOADING_FAILED, UNAUTHORIZED, UNKNOWN_PROFILE, RUNNING
from bots.core.exchange import ExchangeError
from bots.core.resources import ERROR, LOADING, OFF, READY, ResourceManager
from tests.bots._helpers import PROFILES, FakeModel, RecordingBot, make_message, make_models, make_resources

ADMIN   = 'root'

def _bot(** kwargs):
    resources = kwargs.pop('resources', None) or make_resources(** kwargs)
    return RecordingBot(resources = resources, admin_ids = (ADMIN, ))

def _run(bot, coro):
    return asyncio.run(coro)


# --- construction ------------------------------------------------------------------

def test_unknown_model_in_profile_is_rejected():
    with pytest.raises(ValueError):
        ResourceManager({'llm' : None}, {'voice' : ['llm', 'stt']})

def test_initial_state(asserts):
    resources = make_resources()

    asserts.assert_equal({'llm' : OFF, 'stt' : OFF, 'tts' : OFF}, resources.states)
    asserts.assert_equal([], resources.capabilities)
    asserts.assert_equal({'models' : resources.states, 'capabilities' : []}, resources.get_status())

def test_bot_wiring(asserts):
    bot = _bot()

    assert bot.resources.bot is bot
    assert all(model.bot is bot for model in bot.resources.models.values())
    assert 'load' in bot.commands and 'release' in bot.commands

def test_sub_profiles(asserts):
    resources = make_resources()

    asserts.assert_equal(['text'], resources.sub_profiles('voice'))
    asserts.assert_equal([], resources.sub_profiles('text'))


# --- loading -----------------------------------------------------------------------

def test_ensure_loads_only_the_profile_models(asserts):
    bot = _bot()
    _run(bot, bot.resources.ensure('text'))

    models = bot.resources.models
    asserts.assert_equal(1, len(models['llm'].started))
    asserts.assert_equal(0, len(models['stt'].started))
    asserts.assert_equal(READY, bot.resources.states['llm'])
    asserts.assert_equal(['text'], bot.resources.capabilities)

def test_loading_emits_the_states(asserts):
    bot = _bot()
    _run(bot, bot.resources.ensure('text'))

    asserts.assert_equal([LOADING, READY], [state.models['llm'] for state in bot.states()])
    asserts.assert_equal(['text'], bot.states()[-1].capabilities)

def test_ensure_is_a_noop_once_ready(asserts):
    bot = _bot()

    async def main():
        await bot.resources.ensure('text')
        await bot.resources.ensure('text')

    _run(bot, main())
    asserts.assert_equal(1, len(bot.resources.models['llm'].started))

def test_concurrent_ensures_share_a_single_loading(asserts):
    models  = make_models(llm = {'delay' : 0.05})
    bot     = _bot(models = models)

    async def main():
        await asyncio.gather(bot.resources.ensure('text'), bot.resources.ensure('voice'))

    _run(bot, main())

    asserts.assert_equal(1, len(models['llm'].started))
    asserts.assert_equal(['text', 'voice'], bot.resources.capabilities)

def test_start_kwargs_are_forwarded(asserts):
    resources = make_resources(start_kwargs = {'stt' : {'only_process_last' : False}})
    bot = _bot(resources = resources)
    _run(bot, resources.ensure('voice', make_message(ADMIN)))

    asserts.assert_equal([{'only_process_last' : False}], resources.models['stt'].started)
    asserts.assert_equal([{}], resources.models['llm'].started)

def test_failed_loading(asserts):
    models  = make_models(llm = {'ready' : False})
    bot     = _bot(models = models)

    with pytest.raises(ExchangeError) as error:
        _run(bot, bot.resources.ensure('text'))

    asserts.assert_equal(LOADING_FAILED, error.value.code)
    asserts.assert_equal(ERROR, bot.resources.states['llm'])
    # a failed model is stopped, so that a retry starts it again
    asserts.assert_equal(1, models['llm'].stopped)
    asserts.assert_equal([], bot.resources.capabilities)

DOWNLOADING = {'stage' : 'download', 'done' : 1, 'total' : 4, 'step' : 1, 'steps' : 2}
IN_MEMORY   = {'stage' : 'load', 'done' : 0.5, 'total' : 1, 'step' : 2, 'steps' : 2}

def _load_telling(* progress, ready = True):
    """ The bot whose `llm` told `progress` (from its own thread) while it was loading, and the error of this loading """
    models = make_models(llm = {'ready' : ready})
    models['llm'].on_progress = None
    gate, bot = models['llm'].block(), _bot(models = models)

    async def main():
        loading = asyncio.ensure_future(bot.resources.ensure('text'))
        while not models['llm'].started: await asyncio.sleep(0.005)
        for step in progress: await asyncio.to_thread(models['llm'].on_progress, step)
        await asyncio.sleep(0.01)
        gate.set()
        error = (await asyncio.gather(loading, return_exceptions = True))[0]
        # late : its loading is over
        await asyncio.to_thread(models['llm'].on_progress, DOWNLOADING)
        await asyncio.sleep(0.01)
        return error
    return bot, _run(bot, main())

def test_the_progress_of_a_loading_is_emitted_with_the_states(asserts):
    bot, _ = _load_telling(DOWNLOADING, IN_MEMORY)

    asserts.assert_equal(
        [(LOADING, None), (LOADING, {'llm' : DOWNLOADING}), (LOADING, {'llm' : IN_MEMORY}), (READY, None)],
        [(state.models['llm'], state.progress) for state in bot.states()]
    )
    # what a client connected meanwhile is told : nothing once loaded
    assert 'progress' not in bot.resources.get_status()

@pytest.mark.parametrize('progress, code', (
    ((), LOADING_FAILED), ((DOWNLOADING, ), DOWNLOAD_FAILED), ((DOWNLOADING, IN_MEMORY), LOADING_FAILED)
))
def test_a_download_cut_is_told_apart(asserts, progress, code):
    bot, error = _load_telling(* progress, ready = False)

    asserts.assert_equal(code, error.code)
    asserts.assert_equal((ERROR, None), (bot.states()[-1].models['llm'], bot.states()[-1].progress))

def test_unknown_profile(asserts):
    bot = _bot()
    with pytest.raises(ExchangeError) as error:
        _run(bot, bot.resources.ensure('call'))
    asserts.assert_equal(UNKNOWN_PROFILE, error.value.code)


# --- permissions -------------------------------------------------------------------

def test_anyone_may_load_a_public_profile():
    bot = _bot()
    _run(bot, bot.resources.ensure('text', make_message('guest')))

def test_only_an_admin_may_load_a_private_profile(asserts):
    bot = _bot()
    with pytest.raises(ExchangeError) as error:
        _run(bot, bot.resources.ensure('voice', make_message('guest')))

    asserts.assert_equal(UNAUTHORIZED, error.value.code)
    asserts.assert_equal(0, len(bot.resources.models['stt'].started))

    _run(bot, bot.resources.ensure('voice', make_message(ADMIN)))
    asserts.assert_equal(['text', 'voice'], bot.resources.capabilities)

def test_a_loaded_private_profile_may_be_used_by_anyone():
    bot = _bot()
    _run(bot, bot.resources.ensure('voice'))
    # nothing to load : no permission needed
    _run(bot, bot.resources.ensure('voice', make_message('guest')))

def test_only_an_admin_may_release(asserts):
    bot = _bot()
    with pytest.raises(ExchangeError) as error:
        _run(bot, bot.resources.release(None, make_message('guest')))
    asserts.assert_equal(UNAUTHORIZED, error.value.code)


# --- release -----------------------------------------------------------------------

def test_release_keeps_the_models_of_the_sub_profiles(asserts):
    bot = _bot()

    async def main():
        await bot.resources.ensure('voice')
        return await bot.resources.release('voice')

    stopped = _run(bot, main())

    asserts.assert_equal(['stt', 'tts'], stopped)
    asserts.assert_equal({'llm' : READY, 'stt' : OFF, 'tts' : OFF}, bot.resources.states)
    asserts.assert_equal(['text'], bot.resources.capabilities)

def test_release_everything(asserts):
    bot = _bot()

    async def main():
        await bot.resources.ensure('text')
        return await bot.resources.release()

    asserts.assert_equal(['llm'], _run(bot, main()))
    asserts.assert_equal(OFF, bot.resources.states['llm'])
    asserts.assert_equal(OFF, bot.states()[-1].models['llm'])

def test_release_resets_a_failed_model(asserts):
    bot = _bot(models = make_models(llm = {'ready' : False}))

    async def main():
        with pytest.raises(ExchangeError):
            await bot.resources.ensure('text')
        await bot.resources.release()

    _run(bot, main())
    asserts.assert_equal(OFF, bot.resources.states['llm'])

def test_release_aborts_the_exchanges_of_the_affected_profiles(asserts):
    bot = _bot()

    async def main():
        await bot.resources.ensure('voice')
        text    = await bot.exchanges.open(make_message('anna'), 'text')
        voice   = await bot.exchanges.open(make_message('pazu'), 'voice')
        text.status = voice.status = RUNNING
        await bot.resources.release('voice')
        return text, voice

    text, voice = _run(bot, main())

    assert voice.aborted
    assert not text.aborted

def test_release_waits_for_a_pending_loading(asserts):
    models  = make_models()
    bot     = _bot(models = models)
    gate    = models['llm'].block()

    async def main():
        loading = asyncio.ensure_future(bot.resources.ensure('text'))
        await asyncio.sleep(0.01)
        assert bot.resources.states['llm'] == LOADING

        release = asyncio.ensure_future(bot.resources.release())
        await asyncio.sleep(0.01)
        gate.set()
        await loading
        return await release

    asserts.assert_equal(['llm'], _run(bot, main()))
    asserts.assert_equal(OFF, bot.resources.states['llm'])

def test_stop_stops_every_model(asserts):
    bot = _bot()
    _run(bot, bot.resources.ensure('text'))

    bot.stop_providers()
    asserts.assert_equal(1, bot.resources.models['llm'].stopped)
    asserts.assert_equal(OFF, bot.resources.states['llm'])


# --- commands ----------------------------------------------------------------------

def test_load_command(asserts):
    bot = _bot()
    _run(bot, bot.execute_command(make_message('guest'), 'load', 'text'))

    asserts.assert_equal(['text'], bot.resources.capabilities)
    asserts.assert_equal(1, len(bot.replies))

def test_load_command_reports_the_error_code(asserts):
    bot = _bot()
    _run(bot, bot.execute_command(make_message('guest'), 'load', 'voice'))

    assert UNAUTHORIZED in str(bot.replies[-1])

def test_release_command_is_admin_only(asserts):
    bot = _bot()
    _run(bot, bot.resources.ensure('text'))
    _run(bot, bot.execute_command(make_message('guest'), 'release'))

    asserts.assert_equal(READY, bot.resources.states['llm'])

    _run(bot, bot.execute_command(make_message(ADMIN), 'release'))
    asserts.assert_equal(OFF, bot.resources.states['llm'])

def test_profiles_are_copied():
    profiles = {name : list(models) for name, models in PROFILES.items()}
    resources = ResourceManager(make_models(), profiles)

    profiles['text'].append('stt')
    assert resources.profiles['text'] == ['llm']


# --- stop, profiles ----------------------------------------------------------------

def test_a_stopped_model_is_waited_for(asserts):
    bot = _bot(stop_timeout = 7)
    _run(bot, bot.resources.ensure('voice'))
    _run(bot, bot.resources.release('voice'))

    asserts.assert_equal([{'wait' : True, 'timeout' : 7}], bot.resources.models['stt'].stop_kwargs)

def test_a_loading_model_is_not_waited_for_when_the_bot_stops(asserts):
    """ Its loading may take minutes (a download) """
    bot = _bot(stop_timeout = 7)
    bot.resources._states.update(llm = LOADING, stt = READY)
    bot.stop_providers()

    asserts.assert_equal([{'wait' : True, 'timeout' : 0}], bot.resources.models['llm'].stop_kwargs)
    asserts.assert_equal([{'wait' : True, 'timeout' : 7}], bot.resources.models['stt'].stop_kwargs)

def test_get_profiles_tells_what_a_user_may_load(asserts):
    bot = _bot()

    guest = bot.resources.get_profiles(make_message('guest'))
    admin = bot.resources.get_profiles(make_message(ADMIN))

    asserts.assert_equal({'text' : True, 'voice' : False}, {p : infos['loadable'] for p, infos in guest.items()})
    asserts.assert_equal({'text' : True, 'voice' : True}, {p : infos['loadable'] for p, infos in admin.items()})
    asserts.assert_equal(PROFILES['voice'], guest['voice']['models'])

def test_profile_of_is_the_smallest_profile(asserts):
    resources = make_resources()

    asserts.assert_equal(('text', 'voice', None), (
        resources.profile_of('llm'), resources.profile_of('stt'), resources.profile_of('unknown')
    ))

def test_ensure_model_goes_through_its_profile(asserts):
    bot = _bot()
    _run(bot, bot.resources.ensure_model('llm', make_message('guest')))
    asserts.assert_equal(['text'], bot.resources.capabilities)

    # the STT is only part of the private `voice` profile
    with pytest.raises(ExchangeError) as error:
        _run(bot, bot.resources.ensure_model('stt', make_message('guest')))
    asserts.assert_equal(UNAUTHORIZED, error.value.code)


# --- a model whose process died --------------------------------------------------------------

class _MortalModel(FakeModel):
    """ A model whose process may die (`is_alive`) """
    def is_alive(self):
        return self.running

def test_a_dead_model_is_reported_off_then_loaded_again(asserts):
    bot = _bot(models = {** make_models(), 'llm' : _MortalModel('llm')})
    _run(bot, bot.resources.ensure('text'))
    llm = bot.resources.models['llm']

    llm.running = False                                     # the process crashed
    asserts.assert_equal(OFF, bot.resources.states['llm'])
    asserts.assert_equal([], bot.resources.capabilities)

    _run(bot, bot.resources.ensure('text'))                 # the next input loads it again
    asserts.assert_equal((2, 1), (len(llm.started), llm.stopped))
    asserts.assert_equal(READY, bot.resources.states['llm'])
