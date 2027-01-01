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
    The typed events a bot emits while it serves its users (`Bot.emit`).

    They are the platform-agnostic vocabulary of an exchange (a user input and the bot's
    response, see `bots.core.exchange`) : a feature emits *what happens* — the status of an
    exchange, the text of a message, a spoken segment — and each platform decides *how* to
    render it. A web client receives them as typed json messages ; a chat platform renders
    the few that make sense as plain messages (`Platform.render`).

    Every event has an `audience`, fixed by its type, which tells a platform where to send it :
        - `ORIGIN`  : the client that started the exchange only (e.g. the audio of a segment,
                      which only the device that asked for it must play)
        - `CHANNEL` : every client of the channel (e.g. the text of a message, so that the
                      thread stays in sync on every device of a user)
        - `ALL`     : every connected client (e.g. the state of the models)
        - `LOG`     : never sent to a client, only seen by the listeners (traces)
"""

import time

from typing import ClassVar
from dataclasses import dataclass, field, fields

ORIGIN  = 'origin'
CHANNEL = 'channel'
ALL     = 'all'
LOG     = 'log'

""" Modalities : how the user expresses an input """

TEXT    = 'text'
VOICE   = 'voice'

MODALITIES  = (TEXT, VOICE)

""" Exchange statuses """

QUEUED  = 'queued'
RUNNING = 'running'
DONE    = 'done'
ABORTED = 'aborted'
SUPERSEDED  = 'superseded'
ERROR   = 'error'
# an input of a room the assistant heard without answering it (the decision of speech left it)
HEARD   = 'heard'

FINAL_STATUSES  = (DONE, ABORTED, SUPERSEDED, ERROR, HEARD)

""" Exchange error codes """

INTERNAL_ERROR  = 'internal'
QUOTA   = 'quota'
EMPTY_INPUT = 'empty_input'
UNAUTHORIZED    = 'unauthorized'
LOADING_FAILED  = 'loading_failed'
# the download of a model was cut : loading it again resumes it
DOWNLOAD_FAILED = 'download_failed'
UNKNOWN_PROFILE = 'unknown_profile'
INVALID_EXCHANGE    = 'invalid_exchange'
DUPLICATE_EXCHANGE  = 'duplicate_exchange'
UNSUPPORTED_MODALITY    = 'unsupported_modality'
UNKNOWN_ATTACHMENT  = 'unknown_attachment'
UNAVAILABLE = 'unavailable'
# the input (its text and its attachments) does not fit in the context of the model
TOO_LONG    = 'too_long'
# the room of the input is locked : the assistant takes no part in it until an admin unlocks it
LOCKED  = 'locked'
# the model of the input is not loaded, and its author may not load it : an admin has to (e.g. `public = ()`)
ASLEEP  = 'asleep'
# the inner conversation of the input or of the action is closed (or unknown) : its exchanges are over
INNER_CLOSED    = 'inner_closed'
# the action on an inner conversation is no longer valid in its status (e.g. its delivery already approved)
INNER_STATUS    = 'inner_status'
# the delivery of an inner conversation is decided while one of its agents works : its work may change
INNER_BUSY      = 'inner_busy'
# the edits of the delivery of an inner conversation are refused by its tool (its reason in the detail)
INNER_EDITS     = 'inner_edits'
# the delivery of an inner conversation changed since it was reviewed : the decision names what it no longer is
INNER_STALE     = 'inner_stale'
# the review of the delivery of an inner conversation could not be made by its tool : nothing is approved without it
INNER_REVIEW    = 'inner_review'

""" The administration of the memory (`Bot.memory_admin`) : its actions, and the codes of their failures """

SPACES  = 'spaces'
CONVERSATION    = 'conversation'
JOURNAL = 'journal'
RETRACT = 'retract'
SHARE   = 'share'

ADMIN_ACTIONS   = (SPACES, CONVERSATION, JOURNAL, RETRACT, SHARE)

UNKNOWN_CONVERSATION    = 'unknown_conversation'
UNKNOWN_LINE    = 'unknown_line'
NOT_RETRACTABLE = 'not_retractable'
NOT_SHAREABLE   = 'not_shareable'

""" The actions on an inner conversation (`Bot.inner_action`) : the approvals of its opening and of its delivery, its
    end decided by a person """

APPROVE_OPEN    = 'approve_open'
REFUSE_OPEN     = 'refuse_open'
APPROVE_CLOSE   = 'approve_close'
REFUSE_CLOSE    = 'refuse_close'
ABANDON         = 'abandon'
INTERRUPT       = 'interrupt'

INNER_ACTIONS   = (APPROVE_OPEN, REFUSE_OPEN, APPROVE_CLOSE, REFUSE_CLOSE, ABANDON, INTERRUPT)
# the read of the review of the delivery of an inner conversation (its approvers : the `inner` request, answered with it)
REVIEW  = 'review'

""" What happens to an inner conversation (the `action` of an `InnerEvent`) """

OPENED  = 'opened'
CHANGED = 'changed'
RESUMED = 'resumed'
# what an agent of the inner conversation is doing (`InnerEvent.activity`), its other fields left out
AGENT_ACTIVITY  = 'activity'

""" Message roles """

USER    = 'user'
ASSISTANT   = 'assistant'

""" Session actions, and why a session ended """

CLOSED  = 'closed'

EXPLICIT    = 'explicit'
INACTIVITY  = 'inactivity'

@dataclass
class Event:
    """
        Base class of the events : a dataclass whose fields are the json-able content of the
        event, plus two class-level attributes, its `type` and its `audience`
    """
    type    : ClassVar[str] = None
    audience    : ClassVar[str] = CHANNEL

    def to_dict(self):
        """ The json-able content of the event : its `type` + its fields (`None` ones dropped) """
        content = {'type' : self.type}
        for f in fields(self):
            value = getattr(self, f.name)
            if value is not None: content[f.name] = value
        return content

@dataclass
class ExchangeStatus(Event):
    """ The new status of an exchange (one of the statuses above). The resumption of a conversation after its inner
        conversation names it (`resumes`) """
    type    : ClassVar[str] = 'exchange'

    exchange_id : str
    status  : str
    modality    : str   = None
    error_code  : str   = None
    resumes : str   = None

    @property
    def is_final(self):
        return self.status in FINAL_STATUSES

@dataclass
class MessageEvent(Event):
    """
        A message of the thread : the transcription of the user's input, or an answer of the
        assistant. `text` is the **cumulated** text so far (idempotent : a client may miss an
        intermediate update), and `final` tells whether it is complete

        An exchange may hold several messages of a same role (e.g. the successive generations
        of an answer) : `index` tells them apart, `(exchange_id, role, index)` identifying a
        message. `attachments` are the ids of the files of the user's message, `files` their
        description when known (`[{id, name, kind}]`, `kind` : `image` or `document`). In a room, a
        message of a user names its author (`user`, `user_id`)
    """
    type    : ClassVar[str] = 'message'

    exchange_id : str
    role    : str
    text    : str
    final   : bool  = False
    index   : int   = 0
    attachments : list  = None
    files   : list  = None
    user    : str   = None
    user_id : str   = None

    @property
    def key(self):
        return (self.role, self.index)

""" Activities : what the assistant does while it answers (the `action` of an `Activity`) """

READING = 'reading'
# the exchange waits for the agent, in another conversation
WAITING = 'waiting'
# the exchange waits for the end of the inner conversation its conversation is suspended on (`target` : its name)
IN_INNER    = 'in_inner'
# the agent closes the inner conversation its conversation resumes after (`target` : its name)
CLOSING     = 'closing'

""" The kinds of the files of a message (`MessageEvent.files`) """

IMAGE       = 'image'
DOCUMENT    = 'document'

@dataclass
class Activity(Event):
    """
        What the assistant is doing in an exchange, while its answer waits for it (e.g. `reading` the
        document `target`, `done` parts out of `total`) — the events of its turn (`Turn.notify`).
        Transient : neither recorded by the exchange nor in a snapshot, it is over with the next
        message of the assistant or the final status of the exchange
    """
    type    : ClassVar[str] = 'activity'

    exchange_id : str
    action  : str
    target  : str   = None
    done    : int   = None
    total   : int   = None

    @classmethod
    def from_event(cls, exchange_id, event):
        """ The `Activity` of the event `event` of a turn (`None` : not an activity) """
        if not isinstance(event, dict) or not isinstance(event.get('action', None), str): return None
        return cls(
            exchange_id, event['action'], target = _optional(event, 'target', str),
            done = _optional(event, 'done', int), total = _optional(event, 'total', int)
        )

@dataclass
class DisplayEvent(Event):
    """
        What a call of the assistant shows beside the conversation in an exchange (e.g. the weather it read), told as soon
        as the call is made : the id of the call, its `tool` and its `display` (`{title, summary, blocks}`, see
        `InnerEvent.display`). Kept by the exchange, in its snapshot (`displays`) — an interrupted exchange keeps what it
        showed, like its text
    """
    type    : ClassVar[str] = 'display'

    exchange_id : str
    display : dict
    call_id : str   = None
    tool    : str   = None

@dataclass
class Segment(Event):
    """
        A spoken segment of the answer : its text and its audio, carried as the payload of the
        emission (`Bot.emit(..., payload = audio)`). Sent to the origin only
    """
    type    : ClassVar[str] = 'segment'
    audience    : ClassVar[str] = ORIGIN

    exchange_id : str
    index   : int
    text    : str
    rate    : int   = None

@dataclass
class Notice(Event):
    """
        A free-text message which is not part of the thread : the answer of a command (`/help`,
        `/memory`, ...), shown to the user who typed it. `id` identifies the notice when it is
        later edited (same `id`, new `text`), and `ref` is the reference the client gave to the
        message that caused it
    """
    type    : ClassVar[str] = 'notice'
    audience    : ClassVar[str] = ORIGIN

    text    : str
    id  : int   = None
    ref : str   = None

@dataclass
class ChannelNotice(Notice):
    """ A `Notice` for every client of the channel (e.g. the pause of a room, which every member must know of) """
    audience    : ClassVar[str] = CHANNEL

@dataclass
class SessionEvent(Event):
    """
        A change of the conversation session of a channel, sent to every client of the channel
        so that their threads agree. `closed` : the session `session_id` ended at `end` (its
        last activity), for `reason` — `explicit` (a new conversation asked, a close before the
        machine powers off) or `inactivity` (the next input opens a new session). A thread
        shows it as a boundary : what follows belongs to a new session
    """
    type    : ClassVar[str] = 'session'

    action  : str
    session_id  : str   = None
    end     : float = None
    reason  : str   = None

@dataclass
class InnerEvent(Event):
    """
        What happens to an inner conversation of a channel (see `Message.inner`), sent to every client of the channel :
        `opened` by a call of the agent (`exchange_id` : the exchange of the call), its status `changed` (an approval,
        the agent proposing its delivery, …), `resumed` (its conversation goes on with its outcome). The other fields
        are its state at that time :
            - inner     : its id (technical : its channel, its key)
            - name      : its readable name, given by its tool once known (`None` : none yet)
            - status    : `proposed`, `open`, `pending_validation`, `delivered`, `refused`, `abandoned`, `interrupted`
            - tool / description    : the tool that opened it, what the place is
            - speakers  : the ids of the people who may speak in it (`None` : anyone of the channel)
            - agents    : the ids of the agents taking part in it (`agent:…`)
            - approvers : `{'open' : [ids], 'close' : [ids]}`, the ids of the people approving its opening and its
                          delivery (`None` : nobody has to)
            - events    : its journal, oldest first (`[{event, by, by_name, time, status, reason}]`, `by` : the id of
                          the person who decided it, `@agent` for the agent, `None` for the bot itself)
            - event     : the event of its journal that caused it (`{event, by, by_name, time, status, reason}`, and
                          the differences of the texts of its delivery an approver edited : `edits`, `edited_by`,
                          `edited_by_name`)
            - display   : what its tool shows of it while it lives (`{title, summary, blocks}`, a media by the id of its
                          upload ; without `blocks` : nothing), sent again as soon as it changes, before the end of
                          the turn changing it (`None` : not known now, what the clients have is kept)
            - reviewable: whether its delivery has something to review (its review is asked by the `review` action)
            - waiting   : whether it waits for a person (its agents stopped by the cap of their exchanges or their
                          budget)
            - activity  : what an agent of it is doing (`{agent, name, action, target}`, `action` `None` : nothing) —
                          alone in an event `activity`
    """
    type    : ClassVar[str] = 'inner'

    action  : str
    inner   : str
    name    : str   = None
    status  : str   = None
    tool    : str   = None
    description : str   = None
    exchange_id : str   = None
    speakers    : list  = None
    agents  : list  = None
    approvers   : dict  = None
    events  : list  = None
    event   : dict  = None
    display     : dict  = None
    reviewable  : bool  = None
    waiting : bool  = None
    activity    : dict  = None

@dataclass
class State(Event):
    """
        The state of the server : the status of each model (`off` / `loading` / `ready` /
        `error`), and the capabilities they provide (the profiles that are fully loaded)

        `progress` : `{model : {stage, done, total, step, steps}}`, of the loading models which tell it (`stage` :
        `download`, in bytes, or `load`, the share of a `total` of 1 ; the step `step` among `steps` : a model may load
        another one before it)
    """
    type    : ClassVar[str] = 'state'
    audience    : ClassVar[str] = ALL

    models  : dict  = field(default_factory = dict)
    capabilities    : list  = field(default_factory = list)
    progress    : dict  = None

@dataclass
class Trace(Event):
    """
        A timing mark of an exchange (e.g. `stt_start`, `first_segment`), only seen by the
        listeners : it is what allows to rebuild the latency chain of an exchange from a log
    """
    type    : ClassVar[str] = 'trace'
    audience    : ClassVar[str] = LOG

    name    : str
    exchange_id : str   = None
    time    : float = field(default_factory = time.time)
    data    : dict  = None

def _optional(content, key, kind):
    value = content.get(key, None)
    return value if isinstance(value, kind) and not isinstance(value, bool) else None
