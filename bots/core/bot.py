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
    `Bot` : the engine of a bot, independent of the platforms it runs on.
"""

import os
import signal
import inspect
import logging
import asyncio
import threading
import collections
import dataclasses

from functools import partial
from collections import defaultdict
from multiprocessing import cpu_count
from concurrent.futures import ThreadPoolExecutor

from .commands import Commands, command, command_name, get_commands, parse_command
from .commands import refusal as command_refusal, runs_on
from .document_manager import DocumentManager, QuotaExceeded
from .events import (
    ADMIN_ACTIONS, ASLEEP, CLOSED, INNER_ACTIONS, LOG, QUOTA, REVIEW, TEXT, UNAUTHORIZED, UNAVAILABLE,
    UNKNOWN_ATTACHMENT, UNSUPPORTED_MODALITY, USER, ERROR, DisplayEvent, ExchangeStatus, MessageEvent, SessionEvent
)
from .exchange import ExchangeError, ExchangeRegistry
from .message import GROUP_KIND, INNER_SEPARATOR, channel_key, conversation_kind
from .people import People, Refused
from .translation import Translation

logger = logging.getLogger(__name__)

MEGA = 1024 ** 2

HELLO_MESSAGE   = Translation(
    en  = 'Hello {username} !',
    fr  = 'Bonjour {username} !'
)
HELP_MESSAGE    = Translation(
    en  = "Here are the available commands :{commands}",
    fr  = "Voici les commandes disponibles :{commands}"
)
PARSER_ERROR_MESSAGE    = Translation(
    en  = 'An error occured while parsing the command',
    fr  = 'Une erreur est survenue en parsant la commande'
)
UNKNOWN_CMD_MESSAGE = Translation(
    en  = "The command {command} is not available !",
    fr  = "La commande {command} n'est pas disponible !"
)
PLATFORM_COMMAND_MESSAGE    = Translation(
    en  = "The command {command} is only available on {platform}",
    fr  = "La commande {command} n'est disponible que sur {platform}"
)
UNAUTHORIZED_COMMAND_MESSAGE    = Translation(
    en  = "You are not allowed to use this command",
    fr  = "Vous ne pouvez pas utiliser cette commande"
)
ERROR_MESSAGE   = Translation(
    en  = "An error occured while executing the command",
    fr  = "Une erreur est survenue lors de l'exécution de la commande"
)
REJECTED_FILE_MESSAGE   = Translation(
    en  = "These files have not been saved : {rejected}",
    fr  = "Ces fichiers n'ont pas pu être sauvés : {rejected}"
)

# how many channels remember their last origin (see `conversation_origins`)
MAX_ORIGINS = 256

# the delay before the next try of a platform that failed (see `_serve_platform`), doubled at each failure up to its
# maximum, in seconds
PLATFORM_RETRY      = 5.
PLATFORM_RETRY_MAX  = 300.
# how long the platforms may take to stop once asked to (`stop`), in seconds
PLATFORM_STOP_TIMEOUT   = 10.
# how long the exchanges in progress may take to finish when the bot is asked to stop (SIGTERM), before being aborted
EXCHANGE_STOP_TIMEOUT   = 60.

class Bot:
    """
        The engine of a bot : its features, its commands, its models (`ResourceManager`), its exchanges, the files of
        its users, and the people it knows. It runs on one or several **platforms** (`bots.platforms.Platform` : the
        web, Discord, …), each one turning what it receives into `Message`s for the bot (`handle_message`,
        `open_exchange`) and rendering what the bot emits for them (`emit`, `reply`).

        A message is admitted first (`refusal`, by its `People`), then run as a command (`execute_command`) or routed
        to the text handlers of the features (`handle_text`). The inputs of a modality are exchanges (`open_exchange` /
        `run_exchange`), handled by the feature of that modality — an input of a room of a platform whose inputs are
        exchanges (the web) goes through the decision of speech first (`open_exchange(speech = True)`).

        Its features (`register_feature`) bring their commands, their `handle_text`, the handler of their `modalities`,
        and the **hooks** the bot asks its providers (the features, then the models of the `ResourceManager`, see
        `hooks`) : `close_sessions`, `history`, `memory_admin`, `room_memory`, `update_tables`, `known_names`, `app_commands`,
        `speech_decision`, `hear_message`, `claim`, `hand_over`, `handed_over`, `exchange_hold`, `inner_conversations`,
        `inner_action`.

        A channel may hold **inner conversations** (`Message.inner`, e.g. a workshop opened by a tool of the agent) :
        their exchanges are keyed by `message.channel_key`, their conversation is `{conversation of the channel}~{name}`
        (`conversation_key`), their audience is the one of their channel.

        Arguments :
            - name / lang   : the name of the bot, the language of its messages
            - directory : its storage : `users/{user_id}/{channel_id}/` (the files of the users), `channels/` (the agent)
            - people    : the `People` it knows (default : none, every message admitted, a conversation per channel)
            - max_size_per_user : the quota of the files of a user
            - features / commands   : its features, its extra commands (`@command` callables)
            - resources : optional `ResourceManager`, the owner of the models : an exchange of modality `m` first
              ensures the profile `m` (when it exists). Its commands and those of its models are registered
            - superseding   : the modalities whose input supersedes the running exchange of its channel
            - platforms : the platforms it runs on (see `add_platform`)
            - max_workers   : the workers of its `executor`
    """
    def __init__(self,
                 name   = None,
                 lang   = 'en',
                 *,

                 directory  = None,
                 people = None,
                 max_size_per_user  = 50 * MEGA,

                 features   = None,
                 commands   = None,
                 resources  = None,
                 superseding    = ('voice', ),
                 platforms  = (),

                 max_workers    = cpu_count()
                ):
        self.lang   = lang
        self.name   = name or self.__class__.__name__
        self.directory  = directory or self.name.lower()
        self.people = people if people is not None else People()
        self.max_workers    = max_workers

        self.commands   = Commands()
        self.features   = []
        self.listeners  = []
        self.text_handlers  = []
        self.exchange_handlers  = {}
        self.register_command(get_commands(self))
        if commands: self.register_command(list(commands))
        for feature in features or (): self.register_feature(feature)

        self.resources  = resources
        if resources is not None:
            resources.set_bot(self)
            self.register_command(get_commands(resources))
            for model in resources.models.values():
                self.register_command(get_commands(model))
        self._check_models()

        self.document_manager   = DocumentManager(self.users_dir, max_size_per_user)

        self._loop  = None
        self._executor  = None

        self.channel_locks  = defaultdict(asyncio.Lock)
        self.exchanges  = ExchangeRegistry(self, superseding = superseding)
        # set while the conversations are closed before the machine powers off : no new input
        self.closing    = False

        self.platforms  = {}
        for platform in platforms or (): self.add_platform(platform)

        # the last admitted message of each channel (`conversation_origins`)
        self._origins   = collections.OrderedDict()
        self._platform_tasks    = []
        # set by `request_stop` : the bot stops, its exchanges are aborted
        self._stop_requested    = None
        self._abort_requested   = None
        # the tasks run in the background (`schedule`)
        self._background    = set()

    @property
    def loop(self):
        if self._loop is None:
            self._loop = asyncio.get_event_loop()
        return self._loop

    @property
    def executor(self):
        if self._executor is None:
            self._executor = ThreadPoolExecutor(self.max_workers)
        return self._executor

    @property
    def users_dir(self):
        return os.path.join(self.directory, 'users')

    @property
    def channels_dir(self):
        return os.path.join(self.directory, 'channels')

    """ Platforms """

    def add_platform(self, platform):
        """ Run the bot on `platform` (a `Platform`) : its messages are handled by this bot, what is emitted for them
            rendered by it (`platform_of`). One platform per name. Return `platform` """
        name = getattr(platform, 'name', None)
        if not name or name in self.platforms:
            raise ValueError('The bot cannot run on the platform {!r} : no name, or already one of the bot'.format(name))
        platform.set_bot(self)
        self.platforms[name] = platform
        return platform

    def platform_of(self, origin):
        """ The platform of the message `origin` (its `platform`, else the only platform of the bot) : a `LookupError`
            when the bot has none """
        name = getattr(origin, 'platform', None)
        if name in self.platforms: return self.platforms[name]
        if name is None and len(self.platforms) == 1: return next(iter(self.platforms.values()))
        raise LookupError('The bot has no platform {!r}'.format(name))

    """ Rendering """

    def resolve(self, text, ** kwargs):
        """ `text` in `self.lang` when it is a `Translation`, formatted with `kwargs` """
        if kwargs: text = text.format(** kwargs)
        return text[self.lang] if isinstance(text, Translation) else text

    async def reply(self, message, text, ** kwargs):
        """ Reply to `message` on its platform, `text` possibly a `Translation` : what the platform sent (what `edit`
            takes) """
        return await self.platform_of(message).send(message, self.resolve(text), ** kwargs)

    async def edit(self, message, response, text, ** kwargs):
        """ Edit `response` (what `reply` returned) on the platform of `message`, `text` possibly a `Translation` """
        return await self.platform_of(message).edit(message, response, self.resolve(text), ** kwargs)

    async def react(self, message, emoji):
        """ React to `message` with `emoji` on its platform : whether it did. Never raises """
        try:
            return bool(await self.platform_of(message).react(message, emoji))
        except Exception as e:
            logger.warning('The reaction to a message of {} failed : {}'.format(getattr(message, 'channel_id', None), repr(e)))
            return False

    async def emit(self, origin, event, payload = None):
        """
            Emit a typed `event` (see `bots.core.events`) : seen by every listener, then rendered by the platform of
            `origin` — by every platform for a bot-level event —, unless it is a `LOG` one. Never raises

            Arguments :
                - origin    : the `Message` the event relates to, `None` for a bot-level event (e.g. a `State`)
                - event     : the `Event`
                - payload   : optional binary content (e.g. the audio of a `Segment`)
        """
        if isinstance(event, MessageEvent) and origin is not None:
            self.exchanges.record(channel_key(origin), event)
        elif isinstance(event, DisplayEvent) and origin is not None:
            self.exchanges.record_display(channel_key(origin), event)
        elif isinstance(event, SessionEvent) and origin is not None and event.action == CLOSED:
            self.exchanges.new_session(channel_key(origin))

        for listener in list(self.listeners):
            try:
                listener(origin, event, payload)
            except Exception as e:
                logger.error('Event listener `{}` failed : {}'.format(getattr(listener, '__qualname__', listener), e))

        if event.audience == LOG: return

        try:
            platforms = list(self.platforms.values()) if origin is None else [self.platform_of(origin)]
        except LookupError as e:
            logger.error('Failed to emit {} : {}'.format(event, e))
            return
        for platform in platforms:
            try:
                await platform.render(origin, event, payload)
            except Exception as e:
                logger.error('Failed to emit {} on {} : {}'.format(event, platform.name, e), exc_info = e)

    def add_listener(self, listener):
        """ Register `listener(origin, event, payload)`, called for every emitted event """
        self.listeners.append(listener)
        return listener

    def remove_listener(self, listener):
        if listener in self.listeners: self.listeners.remove(listener)

    """ Providers : the features and the models """

    def register_feature(self, feature):
        """ Add `feature` : its commands, its `handle_text`, the handler of each of its `modalities` (its
            `handle_exchange`, one per modality) """
        feature.set_bot(self)
        self.features.append(feature)
        self.register_command(get_commands(feature))
        if hasattr(feature, 'handle_text'):
            self.text_handlers.append(feature.handle_text)
        for modality in getattr(feature, 'modalities', ()):
            if modality in self.exchange_handlers:
                raise ValueError('The modality `{}` already has a handler'.format(modality))
            self.exchange_handlers[modality] = feature.handle_exchange

    def register_command(self, command, ** kwargs):
        """ Register a command (see `Commands.register`) """
        self.commands.register(command, ** kwargs)

    def hooks(self, name):
        """ The hooks `name` of the providers (their callable attributes `name`), in their order """
        return [hook for hook in (getattr(provider, name, None) for provider in self._providers()) if callable(hook)]

    def _hook(self, name):
        """ The first hook `name`, `None` when no provider exposes it """
        hooks = self.hooks(name)
        return hooks[0] if hooks else None

    def _providers(self):
        """ The features, then the models of the `ResourceManager` """
        providers = list(self.features)
        if self.resources is not None: providers.extend(self.resources.models.values())
        return providers

    def _check_models(self):
        """ A provider whose class is `unique` (e.g. a model process : two instances would load the model twice) is
            registered once, the same instance shared by the features and the `ResourceManager` """
        seen = {}
        for provider in self._providers():
            if not getattr(type(provider), 'unique', False): continue
            other = seen.setdefault(type(provider), provider)
            if other is not provider:
                raise ValueError('The bot has two `{}` : a model is shared, give the same instance'.format(
                    type(provider).__name__
                ))

    """ The people : identity, admission, admins """

    def identity(self, origin):
        """ `(conv_id, user_id)` of `origin` (see `People.identity`), its room described by its platform. Raises a
            `Refused` """
        platform = self.platform_of(origin)
        return self.people.identity(
            origin, platform = platform.name, room_scopes = platform.room_scopes, channel_members = platform.channel_members
        )

    def audience(self, origin):
        """ The people who may read the conversation of `origin` (see `People.audience`), its room described by its
            platform — `None` : unknown (a failure logged) """
        try:
            platform = self.platform_of(origin)
            return self.people.audience(origin, platform = platform.name, channel_members = platform.channel_members)
        except Exception as e:
            logger.error('The audience of a message of {} is unknown : {}'.format(origin.channel_id, repr(e)))
            return None

    def refusal(self, origin):
        """ The code refusing `origin` before anything is done for it (`People.identity`), `None` : admitted. A failure
            refuses (`internal`) """
        try:
            self.identity(origin)
        except Refused as e:
            return e.code
        except Exception as e:
            logger.error('The admission of a message of {} failed : {}'.format(origin.channel_id, repr(e)))
            return 'internal'
        return None

    def admit(self, origin):
        """ Raise an `ExchangeError` (`unauthorized`) when `origin` is refused (`refusal`) """
        code = self.refusal(origin)
        if code is not None: raise ExchangeError(UNAUTHORIZED, 'Refused ({})'.format(code))

    def input_refusal(self, origin):
        """ The code refusing the input `origin` (a text, an exchange) by its platform (`Platform.input_refusal`, e.g. a
            locked room), `None` : accepted. Checked after the admission (`refusal`) """
        try:
            return self.platform_of(origin).input_refusal(origin)
        except LookupError:
            return None

    def is_admin(self, origin):
        """ Whether the author of `origin` is an admin : of its platform, or a person admin """
        user_id = getattr(origin, 'user_id', None)
        if user_id is None: return False
        try:
            platform = self.platform_of(origin)
        except LookupError:
            return False
        return self.is_admin_account(platform.name, user_id)

    def is_admin_account(self, platform, user_id):
        """ Whether the account `user_id` of the platform named `platform` is an admin """
        if user_id is None or platform not in self.platforms: return False
        return self.platforms[platform].is_admin(user_id) or self.people.is_admin(platform, str(user_id))

    async def _refused(self, message, code):
        """ A message refused by `refusal` : its ids logged, its platform told (`Platform.refused`) """
        logger.info('[admission] {} message of {} in {} refused : {}'.format(
            getattr(message, 'platform', None), message.user_id, message.channel_id, code
        ))
        await self.platform_of(message).refused(message, code)

    def _remember(self, origin):
        """ Keep `origin` as the last message of its channel (see `conversation_origins`) : never a message of an inner
            conversation (its sessions are closed with it, never by `close_sessions`) """
        channel_id = getattr(origin, 'channel_id', None)
        if channel_id is None or getattr(origin, 'inner', None) is not None: return
        self._origins.pop(channel_id, None)
        self._origins[channel_id] = origin
        while len(self._origins) > MAX_ORIGINS: self._origins.popitem(last = False)

    """ Messages and commands """

    async def handle_message(self, message):
        """
            A message of a platform (or a command of a client) : admitted first (`refusal`), its files saved, then run
            as a command (`execute_command`) or routed to the text handlers (`handle_text`). On a platform without
            `strict_commands`, a text is a command only when `Commands.runs_in_chat` says so (a malformed one too : its
            syntax error). A channel whose inputs are refused (`input_refusal`, e.g. a locked room) takes the commands of
            an admin only
        """
        code = self.refusal(message)
        if code is not None: return await self._refused(message, code)
        self._remember(message)

        closed = self.input_refusal(message)
        if closed is not None and not self.is_admin(message): return await self._refused(message, closed)

        if message.files:
            saved, rejected = await self.document_manager.save_attachments(
                message.user_id, message.channel_id, message.files, is_admin = self.is_admin(message)
            )
            logger.info('Get files from user {} on channel {} :\n  Saved : {}\n  Rejected : {}'.format(
                message.user, message.channel, saved, rejected
            ))
            # the user is told, the message still goes through
            if rejected: await self.reply(message, REJECTED_FILE_MESSAGE.format(rejected = rejected))

        strict = self.platform_of(message).strict_commands
        try:
            command, args, kwargs = parse_command(message.text.strip())
        except Exception as e:
            logger.error('An error occured while parsing `{}` : {}'.format(message.text, e))
            if strict or self._runs_in_chat(message, command_name(message.text)):
                return await self.reply(message, PARSER_ERROR_MESSAGE)
            command = None

        if command and not strict and not self._runs_in_chat(message, command): command = None
        if not command: return await self.handle_text(message)

        return await self.execute_command(message, command, * args, ** kwargs)

    async def execute_command(self, message, command, * args, ** kwargs):
        """ Run the registered `command` on behalf of `message`, its platform and its permissions checked """
        if command not in self.commands:
            return await self.reply(message, UNKNOWN_CMD_MESSAGE.format(command = command))
        elif not runs_on(self.commands[command], self._platform_name(message)):
            return await self.reply(message, PLATFORM_COMMAND_MESSAGE.format(
                command = command, platform = self.commands[command].platform
            ))

        logger.info('Parsed command from user `{}` (id: {}) on server `{}` `#{}` : {}{}{}'.format(
            message.user, message.user_id, message.server, message.channel, command,
            '' if not args else ' - {}'.format(args),
            '' if not kwargs else ' - {}'.format(kwargs)
        ))

        if not self.may_run(message, self.commands[command]):
            return await self.reply(message, UNAUTHORIZED_COMMAND_MESSAGE)

        try:
            result = await self._execute(self.commands[command], message, * args, ** kwargs)
            if isinstance(result, (str, Translation)):
                return await self.reply(message, result)
        except Exception as e:
            logger.error('An error occured while executing `{}` : {}'.format(command, e))
            await self.reply(message, ERROR_MESSAGE)
            raise e

    def may_run(self, message, command):
        """ Whether the author of `message` may run `command` (in a room, a user who is not an admin runs the commands
            for everyone only, see `commands.refusal`) """
        return command_refusal(
            command, is_admin = self.is_admin(message), is_dm = getattr(message, 'is_dm', False)
        ) is None

    async def handle_text(self, message):
        """ Route a free text to every text handler : a handler returning a `str` / `Translation` is replied """
        for handler in self.text_handlers:
            try:
                result = await self._execute(handler, message)
            except Exception as e:
                logger.error('An error occured in text handler `{}` : {}'.format(getattr(handler, '__qualname__', handler), e))
                continue

            if isinstance(result, (str, Translation)):
                await self.reply(message, result)

    def _runs_in_chat(self, message, command):
        return self.commands.runs_in_chat(command, is_dm = getattr(message, 'is_dm', False), is_admin = self.is_admin(message))

    def _platform_name(self, message):
        return self.platform_of(message).name

    """ Exchanges """

    async def start_exchange(self, message, modality, *, exchange_id = None, ** kwargs):
        """ Open then run a new exchange : the final `Exchange`, `None` if it could not be opened """
        exchange = await self.open_exchange(message, modality, exchange_id = exchange_id, ** kwargs)
        if exchange is None: return None
        return await self.run_exchange(exchange)

    async def open_exchange(self, message, modality, *, exchange_id = None, attachments = (), speech = False, ** kwargs):
        """
            Open a new exchange of `modality` for `message` (see `ExchangeRegistry.open` : the supersession applied at
            once). An input that cannot be opened (no handler, refused by `refusal`, invalid or duplicate id, unknown
            attachment, the bot closing) gets an `error` status. An input re-sent with the id of a recently closed
            exchange is replayed instead (its messages, then its final status)

            With `speech`, a text input of a room goes through the decision of speech first (the `speech_decision`
            hook, taken at its arrival) : an input it leaves is opened, its message emitted, then closed at once with
            the status `heard`, and given to the `hear_message` hook (in the background) — never run

            Arguments :
                - message   : the `Message` of the input
                - modality  : `text`, `voice`, ...
                - exchange_id   : the id chosen by the client, `None` for a new one
                - attachments   : the ids of its uploads (resolved to their paths : `Exchange.files`)
                - speech    : whether the decision of speech applies (the inputs of a room of a platform without
                  `handle_text`, e.g. the web)
                - kwargs    : forwarded to `Exchange` (`data`)
            Return :
                - exchange  : the open `Exchange`, or `None` (not opened, replayed or heard)
        """
        try:
            if self.closing:
                raise ExchangeError(UNAVAILABLE, 'The conversations are being closed')
            elif modality not in self.exchange_handlers:
                raise ExchangeError(UNSUPPORTED_MODALITY, 'No handler for `{}`'.format(modality))

            code = self.refusal(message)
            if code is not None:
                raise ExchangeError(UNAUTHORIZED, 'The input is refused ({})'.format(code))
            code = self.input_refusal(message)
            if code is not None:
                raise ExchangeError(code, 'The input is refused by its platform ({})'.format(code))
            self._remember(message)

            previous = self.exchanges.recent(channel_key(message), exchange_id)
            if previous is not None:
                await self._replay(message, previous)
                return None

            files   = self.resolve_attachments(message, attachments)
            heard   = speech and modality == TEXT and self._is_heard(message)
            exchange = await self.exchanges.open(
                message, modality, exchange_id = exchange_id, attachments = attachments, files = files, ** kwargs
            )
            if not heard: return exchange

            await self._hear(exchange)
            return None
        except ExchangeError as e:
            logger.info('Rejected a `{}` input from {} : {}'.format(modality, message.user, e))
            await self.emit(message, ExchangeStatus(
                exchange_id = exchange_id, status = ERROR, modality = modality, error_code = e.code
            ))
            return None

    def _is_heard(self, message):
        """ Whether the decision of speech leaves the message `message` of a room or of an inner conversation (the
            `speech_decision` hook : `None` for a message the agent does not answer). Answered without hook, and in a DM
            (out of its inner conversations) """
        if conversation_kind(message) != GROUP_KIND and getattr(message, 'inner', None) is None: return False
        decide = self._hook('speech_decision')
        return decide is not None and decide(message) is None

    async def _hear(self, exchange):
        """ The open `exchange` of an input left by the decision of speech : its message emitted (the thread of its
            room), its status `heard`, then the message given to the `hear_message` hook in the background """
        await self.emit(exchange.origin, MessageEvent(
            exchange.id, USER, exchange.text or '',
            final   = True,
            attachments = exchange.attachments or None,
            files   = exchange.attached_files or None,
            user    = exchange.user,
            user_id = None if exchange.user_id is None else str(exchange.user_id)
        ))
        await self.exchanges.close_heard(exchange)

        hear = self._hook('hear_message')
        if hear is not None: self.schedule(hear(exchange.origin, exchange_id = exchange.id))

    def schedule(self, coro):
        """ Run the coroutine `coro` in the background, a reference kept until it ends, its failure logged """
        task = asyncio.ensure_future(coro)
        self._background.add(task)
        task.add_done_callback(self._background_done)
        return task

    def _background_done(self, task):
        self._background.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error('A background task failed : {}'.format(repr(task.exception())), exc_info = task.exception())

    async def run_exchange(self, exchange):
        """ Run an open `exchange` once its conversation is free (see `ExchangeRegistry.submit`) : held first by the
            `exchange_hold(exchange)` hook (an awaitable, `None` : not held — e.g. a conversation suspended on an inner
            conversation), then the profile of its modality ensured (when the `ResourceManager` has one), then the
            handler of its modality """
        return await self.exchanges.submit(exchange, self._handle_exchange, hold = self._hook('exchange_hold'))

    async def _handle_exchange(self, exchange):
        if self.resources is not None and self.resources.has_profile(exchange.modality):
            # a model its author may not load : the assistant sleeps until an admin loads it
            if not self.resources.is_available(exchange.modality) and not self.resources.can_load(exchange.modality, exchange.origin):
                raise ExchangeError(ASLEEP, 'The profile `{}` is not loaded'.format(exchange.modality))
            if exchange.text and exchange.modality not in self.resources.capabilities:
                # its handler emits the message of its user, maybe in minutes : a client connected meanwhile must see it
                self.exchanges.record(exchange.channel_key, exchange.user_message(exchange.text))
            await self.resources.ensure(exchange.modality, exchange.origin)
            if not exchange.is_valid: return

        await self.exchange_handlers[exchange.modality](exchange)

    async def _replay(self, origin, exchange):
        """ Emit again the messages then the final status of a closed `exchange` """
        logger.info('Exchange {} is already closed : replayed'.format(exchange.id))
        for message in exchange.ordered_messages():
            await self.emit(origin, message)
        await self.emit(origin, ExchangeStatus(
            exchange_id = exchange.id,
            status  = exchange.status,
            modality    = exchange.modality,
            error_code  = exchange.error_code,
            resumes = exchange.inner_resumed
        ))

    def resolve_attachments(self, message, attachments):
        """ The paths of the uploads `attachments` of the user of `message`, in the folder of its channel (see
            `DocumentManager.place`), or an `ExchangeError` """
        files = []
        for file_id in attachments or ():
            path = self.document_manager.place(message.user_id, message.channel_id, file_id)
            if path is None:
                raise ExchangeError(UNKNOWN_ATTACHMENT, 'Unknown attachment : {}'.format(file_id))
            files.append(path)
        return files

    async def save_upload(self, message, file_id, data, extension, *, name = None):
        """ Store an upload of the user of `message` (see `DocumentManager.save_upload`), off the event loop : its path.
            Raises an `ExchangeError` (`quota`) when the user has no room left """
        try:
            return await self._execute(
                self.document_manager.save_upload,
                message.user_id, message.channel_id, file_id, data, extension,
                name = name, is_admin = self.is_admin(message)
            )
        except QuotaExceeded as e:
            raise ExchangeError(QUOTA, str(e))

    """ Conversations """

    def conversation_key(self, origin):
        """ The conversation of `origin` (`identity` : e.g. the DM of a known person, whatever its channel), its channel
            when it is refused — `{conversation}~{inner}` for an inner conversation (`Message.inner`) """
        try:
            key = self.identity(origin)[0]
        except Exception:
            key = origin.channel_id
        inner = getattr(origin, 'inner', None)
        return key if inner is None else '{}{}{}'.format(key, INNER_SEPARATOR, inner)

    def conversation_lock(self, origin):
        """ The lock serializing the inputs of the conversation of `origin` (by `conversation_key`) """
        return self.channel_locks[self.conversation_key(origin)]

    def conversation_origins(self):
        """ A bare message (without content) of each conversation the bot may have to close : the last admitted message
            of each channel, then the conversations its platforms always have (`Platform.known_origins`), one per
            conversation """
        origins = [dataclasses.replace(origin, text = '', files = [], data = {}) for origin in self._origins.values()]
        for platform in self.platforms.values(): origins.extend(platform.known_origins())

        unique = {}
        for origin in origins: unique.setdefault(self.conversation_key(origin), origin)
        return list(unique.values())

    async def close_sessions(self):
        """ Close the conversations before the machine powers off : the inputs refused from now on (`unavailable`),
            the open exchanges aborted, then the `close_sessions(origins)` hooks run on `conversation_origins`. Never
            raises. Return the closed sessions """
        self.closing = True
        await self.exchanges.abort_all()

        closed, origins = [], self.conversation_origins()
        for close_sessions in self.hooks('close_sessions'):
            try:
                closed.extend(await close_sessions(origins) or [])
            except Exception as e:
                logger.error('Failed to close the sessions : {}'.format(repr(e)))
        return closed

    async def get_history(self, origin):
        """ The past exchanges of the conversation of `origin` (the `history(origin)` hook), in the shape of
            `ExchangeRegistry.snapshot`. `[]` when no provider has it, or when it fails """
        history = self._hook('history')
        if history is None: return []
        try:
            return list(await history(origin) or [])
        except Exception as e:
            logger.error('Failed to load the history of {} : {}'.format(origin.channel_id, e))
            return []

    async def memory_admin(self, origin, action, ** kwargs):
        """ An action of the administration of the memory (`ADMIN_ACTIONS`), run by the `memory_admin` hook : its
            json-able result. Reserved to the admins : raises an `ExchangeError` (`unauthorized`, `unavailable` without
            hook, or the code of the hook) """
        if not self.is_admin(origin):
            raise ExchangeError(UNAUTHORIZED, 'The administration of the memory is reserved to the admins')
        elif action not in ADMIN_ACTIONS:
            raise ValueError('Unknown action of the administration : {!r}'.format(action))

        memory_admin = self._hook('memory_admin')
        if memory_admin is None: raise ExchangeError(UNAVAILABLE, 'No memory to administer')
        return await memory_admin(origin, action, ** kwargs)

    async def room_memory(self, origin):
        """ The memory of the room of `origin` (the `room_memory` hook : its cards, read only), for a member of it (the
            platform says who may name the room) : admitted first. Raises an `ExchangeError` (`unauthorized` — a DM
            too —, `unavailable` without hook) """
        self.admit(origin)
        if conversation_kind(origin) != GROUP_KIND: raise ExchangeError(UNAUTHORIZED, 'The memory of a room only')

        room_memory = self._hook('room_memory')
        if room_memory is None: raise ExchangeError(UNAVAILABLE, 'No memory to read')
        return await room_memory(origin)

    async def inner_conversations(self, origin):
        """ The inner conversations of the channel of `origin` its clients show (the `inner_conversations(origin)` hook :
            `[{inner, status, tool, description, exchange_id, speakers, approvers}]`, the fields of an `InnerEvent`).
            `[]` when no provider has them, or when it fails """
        inner_conversations = self._hook('inner_conversations')
        if inner_conversations is None: return []
        try:
            return list(await inner_conversations(origin) or [])
        except Exception as e:
            logger.error('Failed to list the inner conversations of {} : {}'.format(origin.channel_id, repr(e)))
            return []

    async def inner_action(self, origin, action, *, reason = None, edits = None, reviewed = None):
        """ An action of the author of `origin` on its inner conversation (`origin.inner`, `INNER_ACTIONS` : an approval,
            an abandon, … — a decision of its delivery with the version of the review it was taken on, `reviewed`, and
            the `edits` of the delivery ; `REVIEW` : the read of that review), run by the `inner_action` hook, which
            checks who may decide it : its json-able result. Admitted first : raises an `ExchangeError` (`unauthorized`,
            `unavailable` without hook, or the code of the hook) """
        self.admit(origin)
        if action not in INNER_ACTIONS and action != REVIEW:
            raise ValueError('Unknown action on an inner conversation : {!r}'.format(action))
        if getattr(origin, 'inner', None) is None: raise ValueError('An action on an inner conversation names it (`inner`)')

        inner_action = self._hook('inner_action')
        if inner_action is None: raise ExchangeError(UNAVAILABLE, 'No inner conversation')
        return await inner_action(origin, action, reason = reason, edits = edits, reviewed = reviewed)

    async def update_tables(self, names = None, channels = None, *, overwrite = True):
        """ Add entries to the tables of the agent (`{user_id : name}`, `{channel_id : description}`) through the
            `update_tables` hook : its result. Raises an `ExchangeError` (`unavailable`) without hook """
        update_tables = self._hook('update_tables')
        if update_tables is None: raise ExchangeError(UNAVAILABLE, 'No table to update')
        return await update_tables(names = names, channels = channels, overwrite = overwrite)

    def known_names(self, ids):
        """ `{id : name}` of the `ids` (people, accounts) whose name the agent knows, through the `known_names` hook
            (`{}` without hook) """
        known_names = self._hook('known_names')
        return dict(known_names(list(ids))) if known_names is not None else {}

    """ Life cycle """

    def run(self):
        """ Run the bot on its platforms until they all stop, or until SIGINT / SIGTERM (blocking) """
        asyncio.run(self.serve())

    async def serve(self):
        """ Run the bot on the running loop (see `run`) : `start`, then `stop` once its platforms are over or a stop is
            requested (`request_stop`) """
        if not self.platforms: raise RuntimeError('The bot {} has no platform'.format(self.name))

        self._stop_requested, self._abort_requested = asyncio.Event(), asyncio.Event()
        restore = self._install_signal_handlers()
        try:
            await self.start()
            stop = asyncio.ensure_future(self._stop_requested.wait())
            pending = set(self._platform_tasks)
            while pending and not stop.done():
                done, _ = await asyncio.wait(pending | {stop}, return_when = asyncio.FIRST_COMPLETED)
                pending -= done
            stop.cancel()
        finally:
            await self.stop()
            for fn in restore: fn()

    def request_stop(self, *, abort = False):
        """ Ask `serve` to stop the bot, once its exchanges in progress are finished (see `stop`). `abort` : at once,
            even when it is already stopping """
        logger.info('The bot {} is asked to stop{}'.format(self.name, ' at once' if abort else ''))
        if self._stop_requested is None: return
        if abort: self._abort_requested.set()
        self._stop_requested.set()

    def bind_loop(self):
        """ Bind the bot to the running loop : the results of the model sub-processes are handed back to it """
        self._loop = asyncio.get_running_loop()
        return self._loop

    async def start(self):
        """ Serve every platform on the running loop (see `_serve_platform`) """
        self.bind_loop()
        self.closing = False
        for platform in self.platforms.values():
            self._platform_tasks.append(asyncio.ensure_future(self._serve_platform(platform)))

    async def stop(self):
        """
            Refuse the new inputs (`closing`), leave `EXCHANGE_STOP_TIMEOUT` seconds to the exchanges in progress (none if
            `request_stop(abort = True)`) and abort the others, stop the platforms (`aclose`, then their tasks once they
            ended or after `PLATFORM_STOP_TIMEOUT`), then the providers (`stop_providers`). Never raises

            An aborted exchange is not remembered by the agent, a finished one is
        """
        self.closing = True
        # the platforms still give the answers to their clients
        await self._finish_exchanges()
        await self._abort_exchanges()
        for platform in self.platforms.values():
            try:
                await platform.aclose()
            except Exception as e:
                logger.error('Failed to stop the platform `{}` : {}'.format(platform.name, repr(e)))

        tasks, self._platform_tasks = self._platform_tasks, []
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout = PLATFORM_STOP_TIMEOUT)
            for task in pending: task.cancel()
            await asyncio.gather(* tasks, return_exceptions = True)
        # the ones opened meanwhile : a model finishes its requests before it stops
        await self._abort_exchanges()
        self.stop_providers()

    async def _finish_exchanges(self):
        """ Wait for the end of the open exchanges, at most `EXCHANGE_STOP_TIMEOUT` seconds or until an abort is requested """
        if not len(self.exchanges): return
        if self._abort_requested is None: self._abort_requested = asyncio.Event()
        if self._abort_requested.is_set(): return

        logger.info('Waiting for the end of {} exchange(s)'.format(len(self.exchanges)))
        waits = [asyncio.ensure_future(self.exchanges.wait_closed()), asyncio.ensure_future(self._abort_requested.wait())]
        try:
            await asyncio.wait(waits, timeout = EXCHANGE_STOP_TIMEOUT, return_when = asyncio.FIRST_COMPLETED)
        finally:
            for future in waits: future.cancel()

    async def _abort_exchanges(self):
        try:
            await self.exchanges.abort_all()
        except Exception as e:
            logger.error('Failed to abort the exchanges : {}'.format(repr(e)), exc_info = e)

    def stop_providers(self):
        """ Stop the features and the models (their processes), and the executor """
        for feature in self.features:
            if hasattr(feature, 'stop'): feature.stop()
        if self.resources is not None:
            self.resources.stop()
        if self._executor is not None:
            self._executor.shutdown(wait = False)
            self._executor = None

    async def _serve_platform(self, platform):
        """
            Serve `platform` until its `serve` returns. A failure is tried again after `PLATFORM_RETRY` seconds, doubled
            at each failure up to `PLATFORM_RETRY_MAX` (reset after a try that lasted that long) ; a failure the
            platform tells permanent (`is_permanent_failure`) stops it. Never raises
        """
        loop, delay = asyncio.get_running_loop(), PLATFORM_RETRY
        while True:
            start = loop.time()
            try:
                await platform.serve()
                return
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if platform.is_permanent_failure(e):
                    logger.error('The platform `{}` stopped : {}'.format(platform.name, repr(e)), exc_info = e)
                    return
                if loop.time() - start >= PLATFORM_RETRY_MAX: delay = PLATFORM_RETRY
                # the traceback of the first failure of a series only
                logger.warning('The platform `{}` failed : {} — tried again in {:.0f} s'.format(
                    platform.name, repr(e), delay
                ), exc_info = e if delay == PLATFORM_RETRY else None)
            await asyncio.sleep(delay)
            delay = min(delay * 2, PLATFORM_RETRY_MAX)

    def _install_signal_handlers(self):
        """ SIGTERM (a service manager) requests the stop of the bot, SIGINT (Ctrl+C) its stop at once (in the main
            thread only) : the functions removing the handlers. The loops of Windows have no signal handler : the ones of the process are used there """
        if threading.current_thread() is not threading.main_thread(): return []
        loop, restore = asyncio.get_running_loop(), []
        for sig in (signal.SIGINT, signal.SIGTERM):
            request_stop = partial(self.request_stop, abort = sig == signal.SIGINT)
            try:
                loop.add_signal_handler(sig, request_stop)
                restore.append(partial(loop.remove_signal_handler, sig))
            except NotImplementedError:
                previous = signal.signal(sig, partial(_call_in_loop, loop, request_stop))
                restore.append(partial(signal.signal, sig, previous))
            except RuntimeError:
                pass
        return restore

    async def _execute(self, fn, * args, ** kwargs):
        """ Await `fn(*args, **kwargs)` : a coroutine function directly, any other in `executor` (off the loop) """
        if inspect.iscoroutinefunction(fn):
            return await fn(* args, ** kwargs)
        return await asyncio.get_running_loop().run_in_executor(self.executor, partial(fn, * args, ** kwargs))

    """ Commands of every bot """

    @command(description = Translation(en = "Say hello :)", fr = "Dis bonjour :)"))
    async def hello(self, message):
        return HELLO_MESSAGE.format(username = message.user)

    @command(description = Translation(en = "Display the commands", fr = "Affiche les commandes"))
    async def help(self, message):
        commands = self.commands.available(self._platform_name(message), is_admin = self.is_admin(message))
        return HELP_MESSAGE.format(commands = ''.join(
            "\n- {}\t: {}".format(name, cmd.get_doc(self.lang)) for name, cmd in commands.items()
        ))

    @command(admin = True, description = Translation(en = "Kill running processes", fr = "Termine les processus actifs"))
    async def kill(self, message):
        """ Stop the model processes (e.g. a model that no longer answers) : the next input loads them again """
        self.stop_providers()

def _call_in_loop(loop, fn, * _):
    """ A signal handler of the process (`* _` : the signal and its frame) calling `fn` in `loop` """
    loop.call_soon_threadsafe(fn)
