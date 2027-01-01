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

""" Tests for :mod:`bots.core.exchange` : statuses, concurrency policy and abort of exchanges. """

import asyncio

import pytest

from bots.core.events import (
    ABORTED, ASSISTANT, DONE, ERROR, INTERNAL_ERROR, QUEUED, RUNNING, SUPERSEDED, USER,
    DUPLICATE_EXCHANGE, INVALID_EXCHANGE, DisplayEvent, MessageEvent
)
from bots.core.exchange import Exchange, ExchangeError, ExchangeRegistry
from tests.bots._helpers import RecordingBot, make_message


def _run(coro_fn):
    bot = RecordingBot()
    return asyncio.run(coro_fn(bot, bot.exchanges)), bot

async def _wait(event):
    await asyncio.wait_for(event.wait(), timeout = 2)


# --- lifecycle ---------------------------------------------------------------------

def test_exchange_runs_then_is_done(asserts):
    async def main(bot, registry):
        seen = []
        async def handler(exchange):
            seen.append(exchange.text)

        exchange = await registry.open(make_message(), 'text', data = {'text' : 'hi'})
        await registry.submit(exchange, handler)
        return exchange, seen

    (exchange, seen), bot = _run(main)

    asserts.assert_equal(['hi'], seen)
    asserts.assert_equal([RUNNING, DONE], bot.statuses(exchange.id))
    asserts.assert_equal(DONE, exchange.status)
    asserts.assert_equal(0, len(bot.exchanges))

def test_client_exchange_id_is_kept(asserts):
    async def main(bot, registry):
        return await registry.open(make_message(), 'text', exchange_id = 'client-1')

    exchange, _ = _run(main)
    asserts.assert_equal('client-1', exchange.id)

def test_generated_ids_are_unique():
    async def main(bot, registry):
        return [(await registry.open(make_message(), 'text')).id for _ in range(3)]

    ids, _ = _run(main)
    assert len(set(ids)) == 3

@pytest.mark.parametrize('exchange_id', ('', 'a b', 'x' * 65, 12))
def test_invalid_exchange_id_is_rejected(exchange_id, asserts):
    async def main(bot, registry):
        with pytest.raises(ExchangeError) as error:
            await registry.open(make_message(), 'text', exchange_id = exchange_id)
        return error.value.code

    code, _ = _run(main)
    asserts.assert_equal(INVALID_EXCHANGE, code)

def test_duplicate_open_exchange_id_is_rejected(asserts):
    async def main(bot, registry):
        await registry.open(make_message(), 'text', exchange_id = 'same')
        with pytest.raises(ExchangeError) as error:
            await registry.open(make_message(), 'text', exchange_id = 'same')
        # another channel has its own ids
        await registry.open(make_message('pazu'), 'text', exchange_id = 'same')
        return error.value.code

    code, _ = _run(main)
    asserts.assert_equal(DUPLICATE_EXCHANGE, code)

def test_closed_exchange_id_can_be_reused():
    async def main(bot, registry):
        async def handler(exchange): pass

        await registry.submit(await registry.open(make_message(), 'text', exchange_id = 'a'), handler)
        await registry.open(make_message(), 'text', exchange_id = 'a')

    _run(main)


# --- errors ------------------------------------------------------------------------

def test_exchange_error_gives_its_code(asserts):
    async def main(bot, registry):
        async def handler(exchange):
            raise ExchangeError('not_loaded')

        exchange = await registry.open(make_message(), 'text')
        await registry.submit(exchange, handler)
        return exchange

    exchange, bot = _run(main)

    asserts.assert_equal([RUNNING, ERROR], bot.statuses(exchange.id))
    asserts.assert_equal('not_loaded', exchange.error_code)

def test_unexpected_error_is_internal(asserts):
    async def main(bot, registry):
        async def handler(exchange):
            raise RuntimeError('boom')

        exchange = await registry.open(make_message(), 'text')
        await registry.submit(exchange, handler)
        return exchange

    exchange, bot = _run(main)

    asserts.assert_equal([RUNNING, ERROR], bot.statuses(exchange.id))
    asserts.assert_equal(INTERNAL_ERROR, exchange.error_code)
    asserts.assert_equal(0, len(bot.exchanges))


# --- concurrency policy ------------------------------------------------------------

def test_text_waits_for_the_running_exchange(asserts):
    async def main(bot, registry):
        order, release = [], asyncio.Event()

        async def slow(exchange):
            order.append('first start')
            await _wait(release)
            order.append('first end')

        async def fast(exchange):
            order.append('second')

        first   = await registry.open(make_message(), 'text', exchange_id = 'first')
        task    = asyncio.ensure_future(registry.submit(first, slow))
        await asyncio.sleep(0)

        second  = await registry.open(make_message(), 'text', exchange_id = 'second')
        task2   = asyncio.ensure_future(registry.submit(second, fast))
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(task, task2)
        return order

    order, bot = _run(main)

    asserts.assert_equal(['first start', 'first end', 'second'], order)
    asserts.assert_equal([RUNNING, DONE], bot.statuses('first'))
    asserts.assert_equal([QUEUED, RUNNING, DONE], bot.statuses('second'))

def test_voice_supersedes_the_running_exchange(asserts):
    async def main(bot, registry):
        aborted, started = asyncio.Event(), asyncio.Event()

        async def speaking(exchange):
            exchange.on_abort(aborted.set)
            started.set()
            await _wait(aborted)

        async def answer(exchange): pass

        first   = await registry.open(make_message(), 'text', exchange_id = 'first')
        task    = asyncio.ensure_future(registry.submit(first, speaking))
        await _wait(started)

        second  = await registry.open(make_message(), 'voice', exchange_id = 'second')
        # superseded at `open`, before the new exchange even waits for the lock
        assert first.status == SUPERSEDED and first.aborted
        await registry.submit(second, answer)
        await task

    _, bot = _run(main)

    asserts.assert_equal([RUNNING, SUPERSEDED], bot.statuses('first'))
    asserts.assert_equal([QUEUED, RUNNING, DONE], bot.statuses('second'))

def test_voice_supersedes_pending_voice_but_not_pending_text(asserts):
    async def main(bot, registry):
        release = asyncio.Event()

        async def blocking(exchange):
            await _wait(release)

        async def noop(exchange): pass

        running = await registry.open(make_message(), 'voice', exchange_id = 'running')
        tasks   = [asyncio.ensure_future(registry.submit(running, blocking))]
        await asyncio.sleep(0)

        for exchange_id, modality in (('voice', 'voice'), ('text', 'text')):
            exchange = await registry.open(make_message(), modality, exchange_id = exchange_id)
            tasks.append(asyncio.ensure_future(registry.submit(exchange, noop)))
            await asyncio.sleep(0)

        await registry.open(make_message(), 'voice', exchange_id = 'last')
        release.set()
        await asyncio.gather(* tasks)

    _, bot = _run(main)

    asserts.assert_equal(SUPERSEDED, bot.statuses('running')[-1])
    asserts.assert_equal([QUEUED, SUPERSEDED], bot.statuses('voice'))
    asserts.assert_equal([QUEUED, RUNNING, DONE], bot.statuses('text'))

def test_text_does_not_supersede(asserts):
    async def main(bot, registry):
        first = await registry.open(make_message(), 'voice', exchange_id = 'first')
        first.status = RUNNING
        await registry.open(make_message(), 'text')
        return first

    first, _ = _run(main)
    asserts.assert_equal(RUNNING, first.status)

def test_other_channels_are_untouched(asserts):
    async def main(bot, registry):
        first = await registry.open(make_message('anna'), 'voice')
        first.status = RUNNING
        await registry.open(make_message('pazu'), 'voice')
        return first

    first, _ = _run(main)
    asserts.assert_equal(RUNNING, first.status)

def test_superseding_policy_is_configurable(asserts):
    async def main(bot, _):
        registry = ExchangeRegistry(bot, superseding = ('text', ))
        first = await registry.open(make_message(), 'text')
        first.status = RUNNING
        await registry.open(make_message(), 'text')
        return first

    first, _ = _run(main)
    asserts.assert_equal(SUPERSEDED, first.status)


# --- abort -------------------------------------------------------------------------

def test_abort_running_exchange_emits_a_single_final_status(asserts):
    async def main(bot, registry):
        started = asyncio.Event()
        callbacks = []

        async def handler(exchange):
            exchange.on_abort(lambda: callbacks.append('aborted'))
            started.set()
            # keeps working a little after the abort, then returns normally
            while exchange.is_valid: await asyncio.sleep(0)

        exchange = await registry.open(make_message(), 'voice')
        task = asyncio.ensure_future(registry.submit(exchange, handler))
        await _wait(started)

        aborted = await registry.abort('anna')
        await task
        return exchange, aborted, callbacks

    (exchange, aborted, callbacks), bot = _run(main)

    assert aborted is exchange
    asserts.assert_equal(['aborted'], callbacks)
    asserts.assert_equal([RUNNING, ABORTED], bot.statuses(exchange.id))

def test_abort_queued_exchange_never_runs_it(asserts):
    async def main(bot, registry):
        release, handled = asyncio.Event(), []

        async def blocking(exchange):
            await _wait(release)

        async def handler(exchange):
            handled.append(exchange.id)

        first   = await registry.open(make_message(), 'text', exchange_id = 'first')
        task    = asyncio.ensure_future(registry.submit(first, blocking))
        await asyncio.sleep(0)

        second  = await registry.open(make_message(), 'text', exchange_id = 'second')
        task2   = asyncio.ensure_future(registry.submit(second, handler))
        await asyncio.sleep(0)

        await registry.abort('anna', 'second')
        release.set()
        await asyncio.gather(task, task2)
        return handled

    handled, bot = _run(main)

    asserts.assert_equal([], handled)
    asserts.assert_equal([QUEUED, ABORTED], bot.statuses('second'))
    asserts.assert_equal(0, len(bot.exchanges))

def test_abort_without_exchange_is_a_noop():
    async def main(bot, registry):
        return await registry.abort('anna'), await registry.abort('anna', 'unknown')

    (a, b), bot = _run(main)
    assert a is None and b is None
    assert not bot.events

def test_abort_all_filters_by_modality(asserts):
    async def main(bot, registry):
        text    = await registry.open(make_message('anna'), 'text')
        voice   = await registry.open(make_message('pazu'), 'voice')
        aborted = await registry.abort_all(('voice', ))
        return text, voice, aborted

    (text, voice, aborted), _ = _run(main)

    asserts.assert_equal([voice], aborted)
    asserts.assert_equal(None, text.status)
    asserts.assert_equal(ABORTED, voice.status)

def test_on_abort_is_called_at_once_when_already_aborted(asserts):
    exchange = Exchange('id', make_message(), 'text')
    exchange._abort(ABORTED)

    calls = []
    exchange.on_abort(lambda: calls.append(1))
    asserts.assert_equal([1], calls)

def test_failing_abort_callback_does_not_prevent_the_others(asserts):
    exchange, calls = Exchange('id', make_message(), 'text'), []

    exchange.on_abort(lambda: 1 / 0)
    exchange.on_abort(lambda: calls.append(1))
    exchange._abort(ABORTED)

    asserts.assert_equal([1], calls)

def test_exchange_exposes_its_origin(asserts):
    exchange = Exchange('id', make_message('pazu'), 'text', data = {'text' : 'hi'}, attachments = ['a'])

    asserts.assert_equal('pazu', exchange.user_id)
    asserts.assert_equal('pazu', exchange.channel_id)
    asserts.assert_equal('hi', exchange.text)
    asserts.assert_equal(['a'], exchange.attachments)
    assert exchange.is_valid and not exchange.aborted

def test_abort_all_filters_by_predicate(asserts):
    async def main(bot, registry):
        mine    = await registry.open(make_message('anna', context = 'phone'), 'voice')
        other   = await registry.open(make_message('pazu', context = 'tablet'), 'voice')
        aborted = await registry.abort_all(('voice', ), where = lambda ex: ex.origin.context == 'phone')
        return mine, other, aborted

    (mine, other, aborted), _ = _run(main)

    asserts.assert_equal([mine], aborted)
    asserts.assert_equal(None, other.status)


# --- snapshots ---------------------------------------------------------------------

def test_messages_are_recorded_by_their_exchange(asserts):
    async def main(bot, registry):
        exchange = await registry.open(make_message(), 'text', exchange_id = 'e1')
        for event in (
            MessageEvent('e1', ASSISTANT, 'Bon', index = 0),
            MessageEvent('e1', ASSISTANT, 'Bonjour', final = True, index = 0),
            MessageEvent('e1', USER, 'Salut', final = True),
            MessageEvent('e1', ASSISTANT, 'Encore', index = 1),
            MessageEvent('unknown', ASSISTANT, 'ignored')
        ):
            registry.record('anna', event)
        return exchange

    exchange, _ = _run(main)
    snapshot = exchange.snapshot()

    # the last state of each message, user first then the answers in order
    asserts.assert_equal(
        [('user', 0, 'Salut'), ('assistant', 0, 'Bonjour'), ('assistant', 1, 'Encore')],
        [(m['role'], m['index'], m['text']) for m in snapshot['messages']]
    )
    asserts.assert_equal(('e1', None, 'text'), (snapshot['exchange_id'], snapshot['status'], snapshot['modality']))

def test_snapshot_has_the_recent_then_open_exchanges_of_the_channel(asserts):
    async def main(bot, registry):
        async def noop(exchange): pass

        first = await registry.open(make_message(), 'text', exchange_id = 'first')
        await registry.submit(first, noop)
        second  = await registry.open(make_message(), 'text', exchange_id = 'second')
        await registry.open(make_message('pazu'), 'text', exchange_id = 'other')
        return registry.snapshot('anna')

    snapshot, _ = _run(main)

    asserts.assert_equal([('first', DONE), ('second', None)], [(s['exchange_id'], s['status']) for s in snapshot])

def test_the_snapshot_holds_what_the_calls_showed():
    async def main(bot, registry):
        await registry.open(make_message(), 'text', exchange_id = 'e1')
        for i in range(2): registry.record_display('anna', DisplayEvent('e1', {'title' : str(i)}, call_id = 'c', tool = 't'))
        assert registry.record_display('anna', DisplayEvent('other', {'title' : 'x'})) is None
        return registry.snapshot('anna')

    (snapshot, ), _ = _run(main)
    assert snapshot['displays'] == [{'call_id' : 'c', 'tool' : 't', 'display' : {'title' : title}} for title in '01']

def test_closed_exchanges_are_remembered_without_their_audio(asserts):
    async def main(bot, registry):
        async def noop(exchange): pass

        exchange = await registry.open(make_message(), 'voice', exchange_id = 'v1', data = {'audio' : [0.] * 10})
        await registry.submit(exchange, noop)
        return exchange, registry.recent('anna', 'v1'), registry.recent('pazu', 'v1')

    (exchange, recent, other), _ = _run(main)

    assert recent is exchange and other is None
    asserts.assert_equal({}, exchange.data)

def test_recent_exchanges_are_bounded(asserts):
    async def main(bot, registry):
        async def noop(exchange): pass

        registry = ExchangeRegistry(bot, recent = 2)
        for i in range(3):
            await registry.submit(await registry.open(make_message(), 'text', exchange_id = 'e{}'.format(i)), noop)
        return [s['exchange_id'] for s in registry.snapshot('anna')], registry.recent('anna', 'e0')

    (ids, oldest), _ = _run(main)

    asserts.assert_equal(['e1', 'e2'], ids)
    assert oldest is None

def test_exchange_keeps_its_resolved_files(asserts):
    exchange = Exchange('id', make_message(), 'text', attachments = ['a'], files = ['/x/a.jpg'])
    asserts.assert_equal(['/x/a.jpg'], exchange.files)

def test_a_new_session_empties_the_snapshot_but_keeps_the_ids(asserts):
    async def main(bot, registry):
        async def handler(exchange): pass
        await registry.submit(await registry.open(make_message(), 'text', exchange_id = 'before'), handler)
        running = await registry.open(make_message(), 'text', exchange_id = 'running')
        # longer than the precision of the clock of Windows
        await asyncio.sleep(0.03)
        registry.new_session('anna')
        await registry.submit(await registry.open(make_message(), 'text', exchange_id = 'after'), handler)
        return [s['exchange_id'] for s in registry.snapshot('anna')], registry.recent('anna', 'before')

    (ids, before), _ = _run(main)
    # the open exchange stays : its answer is still coming
    asserts.assert_equal(['running', 'after'], ids)
    asserts.assert_equal('before', before.id)

def test_the_history_is_merged_into_the_snapshot(asserts):
    def past(exchange_id, created):
        return {'exchange_id' : exchange_id, 'status' : DONE, 'created' : created, 'messages' : []}

    async def main(bot, registry):
        async def handler(exchange): pass
        exchange = await registry.open(make_message(), 'text', exchange_id = 'live')
        await registry.submit(exchange, handler)
        history = [past('old', exchange.created - 10), past('live', exchange.created - 5)]
        return registry.snapshot('anna', history)

    snapshot, _ = _run(main)
    asserts.assert_equal(['old', 'live'], [s['exchange_id'] for s in snapshot])
    # the registry knows `live` better than the history
    asserts.assert_equal('text', snapshot[1]['modality'])
