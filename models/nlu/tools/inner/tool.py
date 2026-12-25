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
    `InnerTool` : a tool of the agent that **opens an inner conversation** (an `InnerConversation`, see
    `conversations/inner.py`) — a place with its rules, its state and its delivery, where its members and the agent
    work, after which the turn that called it resumes with its outcome.

    Calling it does not run the inner conversation : the call emits a `Suspension` (an effect, see `effects.py`), and
    the turn ends on the round holding it (`ToolRound.stop`). When the turn is committed, the inner conversation is
    found again (`find_inner`) or created with the policy of the tool, and the conversation is suspended on it
    (`BaseLLM`). Its outcome is given back by the resumption of the conversation (`BaseLLM.infer(resume = ...)`),
    formatted by `output`.

    **The name of an inner conversation** : its id (`{tool}-{n}`) is technical, never shown to the agent ; its `name`
    (the `Conversation.name` of the inner conversation) is the readable one the tool gives (`inner_name`), as soon as it
    knows it — e.g. the argument `key` of the call, or what the inner conversation produced so far. A name, once given,
    is kept : the cards of the inner conversation are written under it (see `memory/cards/inner/`), and the same name
    opens the same inner conversation again (`find_inner`, the argument `key` naming the inner conversation, its id
    accepted too).

    **The hooks** (none is required) receive an `InnerContext` (`ctx` : the inner conversation, the language of their
    texts, the resources of the request, the turn, the tools called, the state of the inner conversation, see
    `context.py`). Three kinds :

    - **events** : `on_event(name, ctx, ** data)` calls the handler `on_{name}` when the tool defines it — what
      happened, nothing is returned :
        - `on_open(ctx)`    : the inner conversation is opened (created or opened again), when the turn of the call is
                              committed ;
        - `on_{event}(ctx, record)` : an event of its journal (`approve_open`, `refuse_open`, `finish`, `approve_close`,
          `refuse_close`, `abandon`, `interrupt`, `delivery_failed`), once recorded ;
        - `on_close(ctx)`   : the inner conversation is closed for the resumption of its parent (its status final).
    - **the read face** : what the engine asks the tool, typed (see `results.py`) :
        - inner_name(ctx)       : the name of an inner conversation without one (default : the argument `key` of its
                                  opening)
        - describe(ctx)         : what the place is (its description, rendered to the agent in the inner conversation :
                                  `place`)
        - workspace(ctx)        : the folder its agents work in (`None` : none)
        - agent_resources(ctx)  : what its agents are given besides (`None` : nothing) : `{repository, path}`
        - tools(ctx)            : the tools of the inner conversation the agent may call in it (besides `finish` /
                                  `abandon`)
        - agent_view(ctx)       : what the agent sees of the inner conversation now (a text placed in the last message
                                  of each turn, never recorded : e.g. a board)
        - notices(ctx)          : `[Notice]`, what the agent hears as soon as it is true, each key once per opening
        - ready(ctx)            : why the agent may not propose the delivery yet (`None` : it may)
        - finish_prompt(ctx)    : what the agent is asked when it proposed the delivery without a word
        - display(ctx)          : `View`, what the clients show of the inner conversation while it lives (`None` :
                                  nothing) : blocks any client renders, told again as soon as a call changes the state
        - preview(ctx)          : `View`, what its approvers read before deciding its delivery (`None` : nothing)
        - editable(ctx)         : `[EditableText]`, the texts of the delivery its approvers may edit
        - outcome(ctx)          : the result of an inner conversation closed without delivery (`None` : none)
        - output(ctx, closing)  : the text given back to the parent at its resumption (`Closing`)
    - **commands** : what the tool does, with a contract of its own :
        - edit(ctx, edits)  : writes the edits of an approver (`{key : text}`, already checked against its `editable`
                              texts : `check_edits`) — all checked before any is written (`EditRefused`). Default : the
                              edits written in the state of the inner conversation under their keys
        - deliver(ctx)      : its delivery, when it is approved : the structured `result` given back to the parent
                              (`DeliveryRefused` : the inner conversation stays open, with the reason)

    ```python
    class CreatePost(InnerTool):
        name    = 'create_post'
        key     = 'name'
        place   = Translation(fr = '...', en = '...')
        policy  = InnerPolicy(approve_open = ('admin', ), approve_close = ('admin', ), family = 'post')

        def call(self, name : str = None):
            return self.open_inner(name = name)

        def tools(self, ctx):
            return [WritePost(ctx)]

        def editable(self, ctx):
            return [EditableText('text', ctx.state.get('text', ''), max_length = 300)]

        def deliver(self, ctx):
            return {'url' : publish(ctx.state['text'])}
    ```

    **The review of a delivery** (`review`) : its `preview` and its `editable` texts, with a `version` (a hash of what
    it shows). An approver approves the delivery (`approve_close`) or asks for changes (`refuse_close`) with the version
    they reviewed (refused when the work changed since : `review_stale`) and their edits (`apply_edits` : checked, then
    written by `edit`, before the delivery is made) : the event journals what they changed.

    In the inner conversation, the agent proposes its delivery with `finish` and abandons it with `abandon` (`agent_tools`, offered
    by `BaseLLM` in the turns of an inner conversation opened by a tool, with the `tools` of the inner conversation) : both emit a
    `InnerDecision`, recorded when the turn is committed, and end the turn on the round of the call.
"""

import json

from typing import Any, Dict
from dataclasses import dataclass, field

from utils.translation import Translation, get_translation
from ...dates import format_duration
from ...conversations.inner import InnerPolicy
from ...conversations.refusal import EDITS_INVALID, TurnRefused
from ..effects import current_effects, emit_effect
from ..tool import Tool
from ..views import View
from .review import check_edits, editable_texts, review_version, text_diff

@dataclass
class Suspension:
    """ The opening of an inner conversation asked by a call of `tool` (its name) : its `policy`, the `arguments` of the
        call, the tool itself (`source`, never persisted), the id of the call (`call_id`, set by the executor) and the
        inner conversation opened (`inner_id`, its id : set when the turn is committed, an inner conversation found again
        or a new one) """
    tool    : str
    policy  : InnerPolicy
    arguments   : Dict[str, Any]    = field(default_factory = dict)
    source  : Any   = field(default = None, repr = False, compare = False)
    call_id : str   = None
    inner_id    : str   = None

    def to_record(self):
        return {'tool' : self.tool, 'inner_id' : self.inner_id, 'call_id' : self.call_id}

@dataclass
class InnerDecision:
    """ An event of the inner conversation of the turn decided by the agent (`finish` / `abandon`), with its `reason` :
        the turn ends on the round of the call when `stop` — unless the agent said nothing yet in the turn and the event
        has a `prompt` : the result of its call is then `prompt`, and a last pass without calls follows it """
    event   : str
    reason  : str   = None
    call_id : str   = None
    stop    : bool  = True
    prompt  : str   = None

class DeliveryRefused(Exception):
    """ The delivery of an inner conversation failed (`InnerTool.deliver`) : the inner conversation stays open, the
        agent reads `reason` """
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason

class EditRefused(Exception):
    """ An edited text of the delivery of an inner conversation refused by its tool (`InnerTool.edit`) : nothing is
        written, the approver reads `reason` """
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason

# the texts of the outcome given back to the parent (`InnerTool.output`) : a sentence per status of the closed
# inner conversation (`{reason}` : the reason of the decision that closed it, see `with_reason`), then its result and
# its summaries
_OUTPUT     = {
    'delivered'     : Translation(
        fr = 'Le fil est terminé : son résultat est livré.', en = 'The thread is over: its result is delivered.'
    ),
    'succeeded'     : Translation(
        fr = 'La session s\'est terminée avec succès en {duration}.',
        en = 'The session ended successfully in {duration}.'
    ),
    'refused'       : Translation(
        fr = 'L\'ouverture du fil a été refusée{reason}.', en = 'The opening of the thread was refused{reason}.'
    ),
    'abandoned'     : Translation(fr = 'Le fil a été abandonné{reason}.', en = 'The thread was abandoned{reason}.'),
    'interrupted'   : Translation(fr = 'Le fil a été interrompu{reason}.', en = 'The thread was interrupted{reason}.'),
    'closed'        : Translation(
        fr = 'Le fil est fermé ({status}){reason}.', en = 'The thread is closed ({status}){reason}.'
    ),
    'reason'        : Translation(fr = ' : {reason}', en = ': {reason}'),
    'result'        : Translation(fr = 'Résultat : {result}', en = 'Result: {result}'),
    'summaries'     : Translation(
        fr = 'Voici un résumé de ce qui s\'est passé :', en = 'Here is a summary of what happened:'
    )
}

class InnerTool(Tool):
    """
        A tool opening an inner conversation (see the module docstring). Arguments (besides those of `Tool`) :
            - policy    : the `InnerPolicy` of its inner conversations (default : the class attribute), e.g. the policy
                          of a tool configured by its caller : `CreatePost(policy = replace(CreatePost.policy,
                          implicit_approval = False))` — a `dict` : the fields of an `InnerPolicy`
            - place     : what an inner conversation of the tool is (a `str`, a `Translation` or `{lang : text}`,
                          default : the class attribute) : the description of its inner conversations, rendered to the
                          agent in them
        Class attributes : `key`, the argument of the call naming an inner conversation (`None` : its inner
        conversations are never opened again) ; `place`. Its `call` returns `open_inner(...)`
    """
    policy  = InnerPolicy()
    key     = None
    place   = None
    messages    = {
        'opened'    : Translation(
            fr = 'Le fil est ouvert. La conversation reprendra quand il sera fermé.',
            en = 'The thread is open. The conversation resumes once it is closed.'
        ),
        'one_inner'     : Translation(
            fr = 'Un seul fil peut être ouvert à la fois.', en = 'A single thread may be opened at a time.'
        )
    }

    def __init__(self, function = None, *, policy = None, place = None, ** kwargs):
        super().__init__(function, ** kwargs)
        if isinstance(policy, dict): policy = InnerPolicy(** policy)
        if policy is not None:
            if not isinstance(policy, InnerPolicy):
                raise ValueError('The `policy` of an `InnerTool` is an `InnerPolicy`, got {!r}'.format(policy))
            self.policy = policy
        if place is not None: self.place = place

    def refusal(self, conv, *, roles = None, caller = None):
        """
            Why a call made in `conv` could not open an inner conversation (a code, `None` : it could) — the tool is
            then not offered (`BaseLLM`) :
                - `inner`       : `conv` is an inner conversation (an inner conversation has no inner conversation)
                - `audience`    : the audience of `conv` is unknown (nobody may be shown the inner conversation)
                - `readers`     : a person the policy names (a member, an approver) is not among the readers of `conv`,
                                  e.g. the admins in the DM of another person (`InnerPolicy.unreachable`)
            `roles` and `caller` : the roles given by the caller of the turn, and the author of the turn
        """
        if getattr(conv, 'is_inner', False): return 'inner'
        audience = conv.known_audience
        if not audience: return 'audience'
        if self.policy.unreachable(roles, caller = caller, audience = audience): return 'readers'
        return None

    def open_inner(self, ** arguments):
        """ Asks the opening of an inner conversation (a `Suspension`, see the module docstring) : `arguments`, what the
            call received (recorded with the inner conversation : its `key` names it). Returns `None` (the call has no
            result : the turn ends on it) """
        if any(isinstance(effect, Suspension) for effect in current_effects()):
            raise self.error('one_inner')
        emit_effect(Suspension(tool = self.name, policy = self.policy, arguments = dict(arguments), source = self))
        self.log('opened')
        return None

    def find_inner(self, inner_convs, arguments):
        """ The inner conversation among `inner_convs` (the inner conversations of the conversation, `InnerConversation`s)
            the call with `arguments` opens again (`None` : a new one) : one of this tool whose name is the argument
            `key`, else whose id it is """
        value = arguments.get(self.key, None) if self.key else None
        if not isinstance(value, str) or not value.strip(): return None
        value = value.strip()
        mine  = [inner for inner in inner_convs if (inner.opener or {}).get('tool', None) == self.name]
        return next((inner for inner in mine if inner.name == value), None) or next(
            (inner for inner in mine if inner.inner_id == value), None
        )

    ##############################
    #           Events           #
    ##############################

    def on_event(self, name, ctx, ** data):
        """ Dispatches the event `name` of the inner conversation of `ctx` to the handler `on_{name}`, if the tool
            defines one """
        handler = getattr(self, 'on_' + name, None)
        if handler is not None: handler(ctx, ** data)

    def on_open(self, ctx):
        """ The inner conversation is opened (created or opened again), when the turn of the call is committed """

    ##############################
    #          Read face         #
    ##############################

    def inner_name(self, ctx):
        """ The name of the inner conversation, which has none yet (`None` : still unknown) : the argument `key` of its
            opening """
        if not self.key: return None
        value = ((ctx.inner.opener or {}).get('arguments', None) or {}).get(self.key, None)
        return value.strip() if isinstance(value, str) and value.strip() else None

    def describe(self, ctx):
        """ What the inner conversation is (its description, `None` : none) : the `place` of the tool in the language of
            `ctx` """
        if self.place is None: return None
        return get_translation(self.place, ctx.lang).strip() or None

    def workspace(self, ctx):
        """ The folder the agents of the inner conversation work in (`None` : none) """
        return None

    def agent_resources(self, ctx):
        """ What the agents of the inner conversation are given besides their `workspace` (`None` : nothing) :
            `{repository, path}` — the folder they read, the folders first on their `PATH` """
        return None

    def tools(self, ctx):
        """ The tools the agent may call in the inner conversation, besides `finish` / `abandon` (none by default) """
        return []

    def agent_view(self, ctx):
        """ What the agent sees of the inner conversation now (`None` : nothing) : a text placed in the last message of
            each of its turns, computed again at each turn and never recorded (e.g. the board of a game) """
        return None

    def notices(self, ctx):
        """ `[Notice]` : what the agent of the inner conversation hears as soon as it is true (e.g. a skill ready to be
            tried, and how to call it), each key once per opening — recorded by the model before the next message of the
            inner conversation """
        return []

    def ready(self, ctx):
        """ Why the agent may not propose the delivery yet (`None` : it may), e.g. a skill it never tried
            (`ctx.calls`) : its `finish` is then an error telling why """
        return None

    def finish_prompt(self, ctx):
        """ What the agent is asked when it proposed the delivery without saying anything in its turn : the result of its
            `finish`, followed by a last pass without calls (`None` : the turn ends on the call) """
        return None

    def display(self, ctx):
        """ What the clients show of the inner conversation while it lives (a `View`, `None` : nothing) : read by
            everyone in it, never what a player may not know """
        return None

    def preview(self, ctx):
        """ What the approvers of its delivery read before deciding it (a `View`, `None` : nothing) """
        return None

    def editable(self, ctx):
        """ The texts of its delivery its approvers may edit (`[EditableText]`, none by default) """
        return []

    def outcome(self, ctx):
        """ The result of the inner conversation, closed without delivery (abandoned, interrupted, …), `None` : none """
        return None

    def output(self, ctx, closing):
        """
            The text given back to the parent when it resumes (the result of the call), from how the inner conversation
            ended (`closing`, a `Closing`) : a sentence telling its status — a delivery opened by how long its session
            took (see `succeeded`) —, with the reason of the decision that closed it unless it was delivered, its
            structured result, then its last summaries. A subclass formats its own outcome
        """
        status, lang = closing.status, ctx.lang
        key   = status if status in _OUTPUT and status not in ('closed', 'succeeded') else 'closed'
        lines = [with_reason(_OUTPUT[key], None if status == 'delivered' else closing.reason, lang, status = status)]
        if status == 'delivered' and closing.duration is not None:
            lines[0] = succeeded(closing.duration, lang) + ' ' + lines[0]
        result = closing.result
        if result is not None:
            if not isinstance(result, str): result = json.dumps(result, ensure_ascii = False)
            lines.append(get_translation(_OUTPUT['result'], lang).format(result = result))
        lines.extend(self.summary_lines(closing.summaries, lang))
        return '\n'.join(lines)

    ##############################
    #          Commands          #
    ##############################

    def edit(self, ctx, edits):
        """ Writes the `edits` of an approver (`{key : text}`, each changing one of the `editable` texts) where the
            delivery reads them, all checked before any is written (`EditRefused`, its reason in the language of `ctx`)
            — by default in the state of the inner conversation, under their keys """
        ctx.state.update(edits)

    def deliver(self, ctx):
        """ The delivery of the inner conversation, approved : its structured result (json-able, `None` : none), given
            back to its parent. Raises `DeliveryRefused` when it fails (the inner conversation stays open), its reason
            in the language of `ctx` """
        return None

    ##############################
    #          Review            #
    ##############################

    def review(self, ctx):
        """
            What the approvers of the delivery review before deciding it (`None` : nothing) : `{preview,
            editable, version}`, its `preview` (the JSON of the `View`, `None` : none), its `editable` texts, and its
            `version` (a hash of both : what an approval names, see `apply_edits`)
        """
        preview  = self.preview(ctx)
        editable = editable_texts(self.editable(ctx))
        if preview is None and not editable: return None
        if not isinstance(preview, (View, type(None))):
            raise TypeError('The preview of an inner conversation is a `View`, got {!r}'.format(preview))
        review = {
            'preview' : preview.to_dict() if preview is not None else None, 'editable' : [text.to_dict() for text in editable]
        }
        review['version'] = review_version(review)
        return review

    def reviewable(self, ctx):
        """ Whether the delivery has something to review (see `review`) """
        return self.review(ctx) is not None

    def apply_edits(self, ctx, edits):
        """
            Writes the `edits` of an approver (`{key : text}`) to the delivery : checked against its `editable` texts
            (`check_edits` : a known key, a string within its bound), then written by `edit` — which refuses them all
            before writing any (`EditRefused`) : `TurnRefused` (`edits_invalid`, its reason in the language of `ctx`).
            A text left as it was is skipped. Returns the differences of the texts written (`{key : difference}`)
        """
        if not edits: return {}
        fields  = editable_texts(self.editable(ctx))
        changed = check_edits(fields, edits, lang = ctx.lang)
        if not changed: return {}
        try:
            self.edit(ctx, dict(changed))
        except EditRefused as e:
            raise TurnRefused(EDITS_INVALID, str(e.reason))
        before = {field.key : field.text for field in fields}
        return {key : text_diff(before[key], text, key) for key, text in changed.items()}

    def summary_lines(self, summaries, lang = 'en'):
        """ « Voici un résumé de ce qui s'est passé : » then one line per summary (`[]` : none) """
        summaries = [text for text in summaries or () if text]
        if not summaries: return []
        return [get_translation(_OUTPUT['summaries'], lang)] + [
            '- {}'.format(text.strip().replace('\n', '\n  ')) for text in summaries
        ]

def tool_families(tools):
    """ The families of cards the `InnerTool`s among `tools` (tools or toolkits) declare (`InnerPolicy.family`) :
        `[{name, ...}]`, each family once (the last description of a name) """
    families = {}
    for item in tools or ():
        leaves = item.leaves() if hasattr(item, 'leaves') else [item]
        for leaf in leaves:
            if not isinstance(leaf, InnerTool): continue
            spec = leaf.policy.family_spec
            if spec is not None: families[spec['name']] = spec
    return list(families.values())

def succeeded(duration, lang = 'en'):
    """ « La session s'est terminée avec succès en 40 min. » : how long a delivered session took (`duration`, in
        seconds) """
    return get_translation(_OUTPUT['succeeded'], lang).format(duration = format_duration(duration, lang))

def with_reason(text, reason, lang = 'en', ** kwargs):
    """ `text` (a `Translation` with a field `{reason}` before its final period) in `lang`, formatted with `kwargs` and
        the `reason` of a decision (`None` / blank : none) — the reason on a single line, after « : », ending the
        sentence with its own final mark """
    reason = ' '.join(str(reason or '').split())
    text   = get_translation(text, lang)
    if not reason: return text.format(reason = '', ** kwargs)
    if reason[-1] in '.!?…':
        if reason[-1] == '.': reason = reason[: -1].rstrip()
        else: text = text[: -1] if text.endswith('.') else text
    return text.format(reason = get_translation(_OUTPUT['reason'], lang).format(reason = reason), ** kwargs)
